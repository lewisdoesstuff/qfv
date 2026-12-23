//! Unordered views reached through descriptor tables: the buffers claimed as
//! written, the textures read back or pooled.

use super::*;

/// `VICTORY_VK_UAV_TARGETS=1` (main 12-03, run 1219: the lit target t30
/// holds only the forward draws; the deferred lighting writes it through a
/// UAV, which the target log does not see): each texture UAV a dispatch's
/// tables name, resolved as the heap would, counted per texture (or per
/// shader when it resolves to no texture).
/// Whether table UAV buffers are claimed as GPU writes (on unless
/// `VICTORY_VK_TABLE_UAV_CLAIM=0`).
pub(super) fn table_uav_claim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TABLE_UAV_CLAIM").map_or(true, |v| v != "0"))
}

/// The largest table UAV view claimed as a GPU write, bytes
/// (`VICTORY_VK_TABLE_UAV_CLAIM_MAX_MB`, default 64; 0 is no cap). Run 1328 (CB_VERIFY): the card-base mask does not keep a 174 MB heap-wide view from copying card zeros over live title pointers (the +0x4e9b54a crash); run 1249: 16 MiB broke a 50 MB skinned buffer.
fn table_uav_claim_max() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_VK_TABLE_UAV_CLAIM_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(64)
            << 20
    })
}

/// Wave 12B: each table UAV of `shaders` as (root slot, table dword), each
/// shader's in its `used` order; with `opt` from its facts (the same list,
/// found once). A shader with no translation gives none.
pub(super) fn each_table_uav(
    shaders: &[Arc<crate::pipeline::Shader>],
    opt: bool,
    mut f: impl FnMut(u8, u32),
) {
    for shader in shaders {
        if opt && let Some(facts) = shader.vk_facts() {
            for &(slot, offset) in facts.table_uavs.iter() {
                f(slot, offset);
            }
            continue;
        }
        let Some(t) = shader.translated() else {
            continue;
        };
        for u in t
            .used
            .iter()
            .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
        {
            f(u.slot, u.table_offset_dwords);
        }
    }
}

/// main 12-03 (run 1231: gpu_owned=0, fetched=0; the HUD's glyphs, the
/// frame-to-frame geometry spikes): a writable buffer a program reaches
/// through a descriptor table is a GPU write, as D3D12 notes it
/// (`draw.rs`, `shadow.gpu_writes`). vk claimed only root windows and root
/// UAVs, so what shaders wrote through the heap never went back to the
/// title, and the next upload of that memory put the title's stale bytes
/// over the card's.
///
/// Returns whether every buffer UAV the programs reach through tables was
/// declared (`false`: some write could not be named, so a dispatch must be
/// taken as writing anywhere).
///
/// Wave 12B: the table UAVs walked as [`each_table_uav`] does with `opt`.
pub(super) fn claim_table_uavs_opt(
    rec: &mut Recorder,
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    opt: bool,
) -> bool {
    if !table_uav_claim_on() {
        return false;
    }
    let mut complete = shaders.iter().all(|s| s.translated().is_some());
    static CLAIMS: AtomicU64 = AtomicU64::new(0);
    let skip = table_uav_write_skip_on();
    let verify = victory_vk::mem::copyback::verify_on();
    for shader in shaders {
        // Wave H8e: skip shaders with zero table UAVs BEFORE checking
        // `table_uav_writes` so non-storing graphics shaders don't contend on
        // the global `SKIPPED` atomic across all render worker threads.
        if opt && shader.vk_facts().is_some_and(|f| f.table_uavs.is_empty()) {
            continue;
        }
        let stores = shader.translated().map(|t| t.stores);
        if !table_uav_writes(stores, skip) {
            // W40-2: a shader that cannot store to buffer memory writes none
            // of its table UAV buffers (D3D12's `!stores` gate); `complete`
            // stands (no write of it is unnamed).
            static SKIPPED: AtomicU64 = AtomicU64::new(0);
            std::thread_local! {
                static SKIP_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
            }
            let first = SKIPPED.load(Relaxed) == 0;
            if let Some((before, after)) =
                add_batched(&SKIPPED, &SKIP_HERE, u64::from(!first) * 63 + 1)
                && (before == 0 || before.ilog2() != after.ilog2())
            {
                tracing::info!(
                    count = after,
                    shader = %shader.hash,
                    "vk: table UAVs of a shader that stores to no buffer not claimed as GPU writes \
                     (VICTORY_VK_TABLE_UAV_WRITE_SKIP)"
                );
            }
            continue;
        }
        each_table_uav(std::slice::from_ref(shader), opt, |slot, offset| {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                complete = false;
                return;
            };
            let Some(v) = crate::descriptor::view(table + u64::from(offset) * 4) else {
                complete = false;
                return;
            };
            if let crate::vkdesc::Plan::Buffer {
                address,
                len,
                writable: true,
                ..
            } = crate::vkdesc::plan(&v, |r| {
                crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
            }) && len > 0
            {
                if table_uav_claim_max() != 0 && len > table_uav_claim_max() {
                    // Run 1248 (VICTORY_VK_CB_VERIFY=1): a 174 MB view over a
                    // pool of title CPU data, claimed whole, was copied back
                    // over live title pointers (the +0x4e9b54a crash).
                    static SKIPPED: AtomicU64 = AtomicU64::new(0);
                    let n = SKIPPED.fetch_add(1, Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::info!(
                            count = n,
                            address = format_args!("{address:#x}"),
                            len,
                            "vk: a table UAV buffer too large to claim as a GPU write (VICTORY_VK_TABLE_UAV_CLAIM_MAX_MB)"
                        );
                    }
                    complete = false;
                    return;
                }
                if verify {
                    // W40-2 (`VICTORY_VK_CB_VERIFY=1` only): the claiming shader.
                    rec.note_gpu_write_by(
                        Range::new(address, len),
                        "table-uav",
                        &shader.hash,
                        stores.unwrap_or(true),
                    );
                } else {
                    rec.note_gpu_write_as(Range::new(address, len), "table-uav");
                }
                // Counted from each thread's count (vk-render-words-opt);
                // the first claim at once, for its line.
                std::thread_local! {
                    static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
                }
                let first = CLAIMS.load(Relaxed) == 0;
                if let Some((before, after)) =
                    add_batched(&CLAIMS, &HERE, u64::from(!first) * 63 + 1)
                {
                    // Past a power of two from 1024 (`before` is then over 0).
                    if after >= 1024 && before.ilog2() != after.ilog2() {
                        tracing::info!(
                            count = after,
                            "vk: table UAV buffers claimed as GPU writes"
                        );
                    } else if before == 0 {
                        tracing::info!(
                            address = format_args!("{address:#x}"),
                            len,
                            "vk: the first table UAV buffer claimed as a GPU write"
                        );
                    }
                }
            }
        });
    }
    complete
}

/// `VICTORY_VK_TABLE_UAV_WRITE_SKIP` (on; `=0`: every shader's table UAV
/// buffers are claimed, as before; flips by bench lap). Run 2340: every hot
/// zero-change copy-back stall (576 of 576 pages, 0 bytes changed) was a
/// `table-uav` claim.
fn table_uav_write_skip_on() -> bool {
    crate::toggled!("VICTORY_VK_TABLE_UAV_WRITE_SKIP", on)
}

/// Whether [`claim_table_uavs_opt`] claims a shader's table UAV buffers:
/// `stores` is its translation's ([`crate::pipeline::Translated::stores`];
/// `None`: not translated, which may store). With `skip`, a shader known to
/// store to no buffer claims none. Image stores do not count (`stores`
/// leaves them out), so only this claim reads it: the texback, twin and
/// alias walks ([`each_table_uav`]) are unchanged.
pub(super) fn table_uav_writes(stores: Option<bool>, skip: bool) -> bool {
    !skip || stores != Some(false)
}

/// The view a table UAV at (root slot, table dword) names, if it is an
/// unordered-access view of a texture (what the twin, alias and texback
/// walks look at).
pub(super) fn table_uav_texture(
    roots: &[Root],
    slot: u8,
    offset: u32,
) -> Option<(crate::descriptor::View, Arc<VkTexture>)> {
    let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
        return None;
    };
    let v = crate::descriptor::view(table + u64::from(offset) * 4)?;
    if !matches!(
        v,
        crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
    ) {
        return None;
    }
    let tex = crate::vkdesc::texture_of(&v)?;
    Some((v, tex))
}

/// The texback textures (`crate::vk_texback`) `shaders` name through table
/// UAVs, into `back` (each once), walked as [`each_table_uav`] does with
/// `opt`. Nothing to walk while no kind is wanted.
pub(super) fn back_uavs_opt(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    back: &mut Vec<Arc<VkTexture>>,
    opt: bool,
) {
    if !crate::texback::any() {
        return;
    }
    each_table_uav(shaders, opt, |slot, offset| {
        if let Some((_, tex)) = table_uav_texture(roots, slot, offset) {
            crate::vk_texback::note(back, &tex);
        }
    });
}

/// Main 12-07: the alias-pool images `shaders` name through table UAVs
/// (`vk_alias_own`), each once.
pub(super) fn pooled_uavs(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
) -> Vec<Arc<crate::vk_tex::TexImage>> {
    let mut out = Vec::new();
    pooled_uavs_into(roots, shaders, &mut out, false);
    out
}

/// [`pooled_uavs`] into `out` (cleared first, its room kept), walked as
/// [`each_table_uav`] does with `opt`.
pub(super) fn pooled_uavs_into(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    out: &mut Vec<Arc<crate::vk_tex::TexImage>>,
    opt: bool,
) {
    out.clear();
    each_table_uav(shaders, opt, |slot, offset| {
        let Some((_, tex)) = table_uav_texture(roots, slot, offset) else {
            return;
        };
        let img = tex.texture();
        if img.alias().is_some() && !out.iter().any(|o| Arc::ptr_eq(o, &img)) {
            out.push(img);
        }
    });
}
