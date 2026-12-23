//! Depth textures and their colour twins around a call: what must be copied
//! into the twin before it, back into the depth after it, and what may wait.
//!
//! Invariant: at any call that may read a depth texture, its latest contents
//! are in the depth image or in a twin the call reads instead; a copy back is
//! deferred only while no reader of the depth image is recorded.

use super::*;

/// The twins and pooled images [`twin_uses`] finds: each twinned depth
/// texture with the planes its views name and (Wave 17A) the subresources
/// they name ([`crate::vk_tex::twin::sub_mask`]).
pub(super) type TwinUses = (
    Vec<(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)>,
    Vec<Arc<crate::vk_tex::TexImage>>,
);

/// Wave 17A: the subresources ([`crate::vk_tex::twin::sub_mask`]) an
/// unordered view `v` of twin image `img` names, as `vkdesc::look` reads the
/// view (one mip; its layers); all of them when it cannot say.
fn twin_view_mask(v: &crate::descriptor::View, img: &crate::vk_tex::TexImage) -> u64 {
    use crate::descriptor::View;
    let words: Option<[u32; 10]> = match v {
        View::Shader(_, d) | View::Unordered(_, _, d) => *d,
        View::Placed(_, _, d) => d[..10].try_into().ok(),
        _ => None,
    };
    let (tm, tl) = (img.desc.mips.max(1), img.desc.layers.max(1));
    match crate::vkdesc::look(words.as_ref(), true, &img.desc) {
        Ok(l) => crate::vk_tex::twin::sub_mask(tm, tl, l.base_mip, l.mips, l.base_layer, l.layers),
        Err(_) => crate::vk_tex::twin::ALL_SUBS,
    }
}

/// Wave 17A: which entries of `pending` a dispatch must copy back before
/// it runs (`true`): all but those the dispatch writes (`writes`) and
/// reads through no shader view (`reads`: the textures its table SRVs
/// name; `None`: it may read any texture, so every one goes back).
#[cfg(test)]
pub(super) fn twins_settle_plan<K>(
    pending: &[K],
    writes: &[K],
    reads: Option<&[K]>,
    same: impl Fn(&K, &K) -> bool,
) -> Vec<bool> {
    twins_settle_why(pending, writes, reads, false, same)
        .into_iter()
        .map(|s| s != Settle::Stay)
        .collect()
}

/// W40-4: why [`twins_settle_why`] sends a pending copy back before a
/// dispatch, or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Settle {
    /// It stays pending.
    Stay,
    /// The dispatch reads the view heap by index (or has no translation):
    /// it may read any texture.
    Heap,
    /// Its table SRVs name the texture.
    Srv,
    /// Without the lazy rule: the dispatch does not write the texture.
    Unwritten,
}

/// `VICTORY_VK_TWIN_LAZY_BACK` (on; `=0`: a pending copy back goes before
/// every dispatch that does not write its texture, as Wave 17A; flips by
/// bench lap). Run 2339 (f~4620, f~6496): `twin_back_deferred=0`, up to
/// 20 GB/10 s of twin traffic and 30 full barriers a frame, each pending
/// depth twin copied back before the next unrelated dispatch.
fn twin_lazy_back_on() -> bool {
    crate::toggled!("VICTORY_VK_TWIN_LAZY_BACK", on)
}

/// [`twin_lazy_back_on`], for the twin traffic line.
pub(crate) fn twin_lazy_back_enabled() -> bool {
    twin_lazy_back_on()
}

/// [`twins_settle_plan`] with the reason, and (W40-4) with `lazy` a pending
/// copy back goes only before a dispatch that may read its texture: one
/// that reads the view heap by index (`reads` is `None`) or whose table
/// SRVs name it. A dispatch that does not name it leaves it pending; draws,
/// copies and the other calls flush every pending copy first
/// (`Side::flush_deferred`), as does Close.
pub(super) fn twins_settle_why<K>(
    pending: &[K],
    writes: &[K],
    reads: Option<&[K]>,
    lazy: bool,
    same: impl Fn(&K, &K) -> bool,
) -> Vec<Settle> {
    pending
        .iter()
        .map(|p| {
            let Some(reads) = reads else {
                return Settle::Heap;
            };
            if reads.iter().any(|r| same(r, p)) {
                Settle::Srv
            } else if !lazy && !writes.iter().any(|w| same(w, p)) {
                Settle::Unwritten
            } else {
                Settle::Stay
            }
        })
        .collect()
}

/// Wave 17A: the textures `shader`'s table SRVs name under `roots`, or
/// `None` when it may read others too (no translation, or it reads the view
/// heap by index).
pub(super) fn srv_textures(
    roots: &[Root],
    shader: &crate::pipeline::Shader,
) -> Option<Vec<Arc<VkTexture>>> {
    let t = shader.translated()?;
    let mut out: Vec<Arc<VkTexture>> = Vec::new();
    for u in t.used.iter() {
        match u.root {
            RootType::ResourceHeap => return None,
            RootType::Table if u.kind == victory_shader::ResourceType::Srv => {
                let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(tex) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                        .as_ref()
                        .and_then(crate::vkdesc::texture_of)
                else {
                    continue;
                };
                if !out.iter().any(|o| Arc::ptr_eq(o, &tex)) {
                    out.push(tex);
                }
            }
            _ => {}
        }
    }
    Some(out)
}

/// Wave 17A: the deferred copy back of `p` into its depth texture.
pub(super) fn twin_copy_back(b: &Backend, rec: &mut Recorder, p: TwinPending) {
    if let Some(tw) = p.tex.twin() {
        let image = p.tex.texture();
        tw.record_copy_scoped(&b.dev, rec, &image, false, p.planes, p.mask);
        crate::vk_tex::twin::TWIN17[crate::vk_tex::twin::T_FLUSHED].fetch_add(1, Relaxed);
    }
}

/// Wave 17A: before a dispatch's binds: the pending copies back it may not
/// run ahead of ([`twins_settle_plan`]) are recorded; the others stay.
pub(super) fn twins_settle(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
    pending: &mut Vec<TwinPending>,
    roots: &[Root],
    shader: &crate::pipeline::Shader,
) {
    if pending.is_empty() {
        return;
    }
    let plan = {
        let keys: Vec<&Arc<VkTexture>> = pending.iter().map(|p| &p.tex).collect();
        let writes: Vec<&Arc<VkTexture>> = uses.iter().map(|u| &u.0).collect();
        let reads = srv_textures(roots, shader);
        let reads: Option<Vec<&Arc<VkTexture>>> = reads.as_ref().map(|r| r.iter().collect());
        twins_settle_why(
            &keys,
            &writes,
            reads.as_deref(),
            twin_lazy_back_on(),
            |a, b| Arc::ptr_eq(a, b),
        )
    };
    if plan.iter().all(|&s| s == Settle::Stay) {
        return;
    }
    use crate::vk_tex::twin::{T_FLUSH_HEAP, T_FLUSH_OTHER, T_FLUSH_SETTLE, T_FLUSH_SRV, TWIN17};
    for (p, why) in std::mem::take(pending).into_iter().zip(plan) {
        let split = match why {
            Settle::Stay => {
                pending.push(p);
                continue;
            }
            Settle::Heap => T_FLUSH_HEAP,
            Settle::Srv => T_FLUSH_SRV,
            Settle::Unwritten => T_FLUSH_OTHER,
        };
        TWIN17[T_FLUSH_SETTLE].fetch_add(1, Relaxed);
        TWIN17[split].fetch_add(1, Relaxed);
        twin_copy_back(b, rec, p);
    }
}

/// Before a call that writes `uses`: each depth texture drawn into since its
/// twins last took it is copied into them.
pub(super) fn twins_before(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
) {
    for (tex, _, _) in uses {
        if let Some(tw) = tex.twin()
            && tw.take_stale()
        {
            let image = tex.texture();
            tw.record_copy(&b.dev, rec, &image, true, crate::vk_tex::twin::Planes::Both);
        }
    }
}

/// After the call: the planes it wrote go back into the depth textures.
pub(super) fn twins_after(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
) {
    for (tex, planes, _) in uses {
        if let Some(tw) = tex.twin() {
            let image = tex.texture();
            tw.record_copy(&b.dev, rec, &image, false, *planes);
        }
    }
}

/// Wave 17A [`twins_before`]: only the stale subresources of the views the
/// dispatch writes are copied into the twins, and none into a twin that
/// holds this recording's newer writes (`pending`) or whose depth texture
/// this recording just discarded (`fresh`).
pub(super) fn twins_before_w17(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
    pending: &[TwinPending],
    fresh: &[Arc<VkTexture>],
) {
    use crate::vk_tex::twin::{T_INTO_SKIPPED, TWIN17};
    for (tex, planes, mask) in uses {
        let Some(tw) = tex.twin() else {
            continue;
        };
        let pending_mask = pending
            .iter()
            .find(|p| Arc::ptr_eq(&p.tex, tex))
            .map(|p| p.mask);
        let in_pending = pending_mask.is_some();
        let in_fresh = fresh.iter().any(|f| Arc::ptr_eq(f, tex));
        // The first uses, for the next wave: which textures, which views,
        // what state the twin was in.
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.load(Relaxed) < 192 && SAID.fetch_add(1, Relaxed) < 192 {
            let (tm, tl) = tw.shape();
            tracing::info!(
                texture = tex.id(),
                mips = tm,
                layers = tl,
                planes = ?planes,
                view_mask = format_args!("{mask:#x}"),
                stale = tw.any_stale(),
                pending = in_pending,
                fresh = in_fresh,
                pending_n = pending.len(),
                "vk twin use (W17A, the first 192)"
            );
        }
        // W40-4 (`VICTORY_VK_TWIN_LAZY_BACK`): a pending twin holds this
        // recording's newer writes of its pending subresources only; the
        // others this dispatch's views name that are stale are copied in
        // (with the lazy rule a twin stays pending across many dispatches,
        // which may write other mips or layers of it).
        if let (Some(pm), false, true) = (pending_mask, in_fresh, twin_lazy_back_on()) {
            let want = tw.take_stale_mask(*mask & !pm);
            if want != 0 {
                let image = tex.texture();
                tw.record_copy_scoped(
                    &b.dev,
                    rec,
                    &image,
                    true,
                    crate::vk_tex::twin::Planes::Both,
                    want,
                );
                TWIN17[crate::vk_tex::twin::T_INTO_PENDING].fetch_add(1, Relaxed);
            }
            if tw.any_stale() {
                TWIN17[T_INTO_SKIPPED].fetch_add(1, Relaxed);
            }
            continue;
        }
        let held = in_pending || in_fresh;
        if held {
            // The stale marks stay: a later recording copies them in.
            if tw.any_stale() {
                TWIN17[T_INTO_SKIPPED].fetch_add(1, Relaxed);
            }
            continue;
        }
        let had = tw.any_stale();
        let want = tw.take_stale_mask(*mask);
        if want != 0 {
            let image = tex.texture();
            tw.record_copy_scoped(
                &b.dev,
                rec,
                &image,
                true,
                crate::vk_tex::twin::Planes::Both,
                want,
            );
        } else if had {
            TWIN17[T_INTO_SKIPPED].fetch_add(1, Relaxed);
        }
    }
}

/// Wave 17A [`twins_after`]: the planes and subresources the dispatch wrote
/// stay in the twins, pending ([`Side::flush_twins`]), except a pooled
/// depth image's (an alias handover must never find a copy back behind it):
/// copied back at once, as before but scoped.
pub(super) fn twins_after_w17(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
    pending: &mut Vec<TwinPending>,
    fresh: &mut Vec<Arc<VkTexture>>,
) {
    use crate::vk_tex::twin::{Planes, T_BACK_DEFERRED, TWIN17};
    for (tex, planes, mask) in uses {
        let Some(tw) = tex.twin() else {
            continue;
        };
        fresh.retain(|f| !Arc::ptr_eq(f, tex));
        let image = tex.texture();
        if image.alias().is_some() {
            tw.record_copy_scoped(&b.dev, rec, &image, false, *planes, *mask);
            continue;
        }
        match pending.iter_mut().find(|p| Arc::ptr_eq(&p.tex, tex)) {
            Some(p) => {
                if p.planes != *planes {
                    p.planes = Planes::Both;
                }
                p.mask |= *mask;
                TWIN17[T_BACK_DEFERRED].fetch_add(1, Relaxed);
            }
            None => pending.push(TwinPending {
                tex: tex.clone(),
                planes: *planes,
                mask: *mask,
            }),
        }
    }
}

/// Main 12-04: the depth textures with colour twins (`vk_tex::twin`) that
/// `shaders` name through table UAVs, each once, with the planes named
/// (with twins on); and (main 12-07, with `vk_alias_own` on) the alias-pool
/// images they name so, each once.
///
/// And the texback textures they name so (`crate::vk_texback`) go into
/// `back`, each once.
pub(super) fn twin_uses(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    back: &mut Vec<Arc<VkTexture>>,
) -> TwinUses {
    let mut uses = (Vec::new(), Vec::new());
    twin_uses_into(roots, shaders, back, &mut uses, false);
    uses
}

/// [`twin_uses`] into `uses` (both cleared first, their room kept), walked
/// as [`each_table_uav`] does with `opt`.
pub(super) fn twin_uses_into(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    back: &mut Vec<Arc<VkTexture>>,
    uses: &mut TwinUses,
    opt: bool,
) {
    use crate::vk_tex::twin::Planes;
    let (out, pooled) = uses;
    out.clear();
    pooled.clear();
    let twins_on = crate::vk_tex::twin::twins_on();
    let alias_on = crate::vk_alias_own::on();
    let back_on = crate::texback::any();
    if !twins_on && !alias_on && !back_on {
        return;
    }
    each_table_uav(shaders, opt, |slot, offset| {
        let Some((v, tex)) = table_uav_texture(roots, slot, offset) else {
            return;
        };
        crate::vk_texback::note(back, &tex);
        if alias_on {
            let img = tex.texture();
            if img.alias().is_some() && !pooled.iter().any(|o| Arc::ptr_eq(o, &img)) {
                pooled.push(img);
            }
        }
        if !twins_on {
            return;
        }
        let (planes, mask) = {
            let Some(tw) = tex.twin() else {
                return;
            };
            let format = crate::vkdesc::view_format_of(&v);
            let Some((img, planes)) = tw.for_view(format) else {
                return;
            };
            (planes, twin_view_mask(&v, img))
        };
        match out.iter_mut().find(|(t, _, _)| Arc::ptr_eq(t, &tex)) {
            Some((_, p, m)) => {
                if *p != planes {
                    *p = Planes::Both;
                }
                *m |= mask;
            }
            None => out.push((tex, planes, mask)),
        }
    });
}
