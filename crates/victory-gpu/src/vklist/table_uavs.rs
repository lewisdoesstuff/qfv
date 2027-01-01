//! Unordered views reached through descriptor tables: the buffers claimed as
//! written, the textures read back or pooled.

use super::*;

mod memo;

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

/// Whose table UAVs a walk looks at.
#[derive(Clone, Copy)]
pub(super) enum TableUavs<'a> {
    /// These shaders' ([`each_table_uav`]).
    Of(&'a [Arc<crate::pipeline::Shader>], bool),
    /// A pipeline's that is dispatched with.
    Known(&'a DispatchFacts),
}

impl TableUavs<'_> {
    #[inline]
    pub(super) fn each(self, mut f: impl FnMut(u8, u32)) {
        match self {
            TableUavs::Of(shaders, opt) => each_table_uav(shaders, opt, f),
            TableUavs::Known(facts) => facts.table_uavs().for_each(|(s, o)| f(s, o)),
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
    for shader in shaders {
        // Wave H8e: skip shaders with zero table UAVs BEFORE checking
        // `table_uav_writes` so non-storing graphics shaders don't contend on
        // the global `SKIPPED` atomic across all render worker threads.
        if opt && shader.vk_facts().is_some_and(|f| f.table_uavs.is_empty()) {
            continue;
        }
        let stores = shader.translated().map(|t| t.stores);
        let of = TableUavs::Of(std::slice::from_ref(shader), opt);
        complete &= claim(rec, roots, of, stores, || &shader.hash);
    }
    complete
}

/// [`claim_table_uavs_opt`] of a pipeline that is dispatched with, whose shader's
/// hash is `hash`.
#[inline]
pub(super) fn claim_known_uavs<'h>(
    rec: &mut Recorder,
    roots: &[Root],
    facts: &DispatchFacts,
    hash: impl Fn() -> &'h str,
) -> bool {
    table_uav_claim_on()
        && (facts.uav_roots == 0
            || claim(
                rec,
                roots,
                TableUavs::Known(facts),
                Some(facts.stores),
                hash,
            ))
}

/// Claims the table UAVs `uavs` of a shader of hash `hash` that `stores`; whether
/// each could be named.
fn claim<'h>(
    rec: &mut Recorder,
    roots: &[Root],
    uavs: TableUavs,
    stores: Option<bool>,
    hash: impl Fn() -> &'h str,
) -> bool {
    static CLAIMS: AtomicU64 = AtomicU64::new(0);
    let memo = memo::on();
    let verify = victory_vk::mem::copyback::verify_on();
    let mut complete = true;
    if !table_uav_writes(stores, table_uav_write_skip_on()) {
        // W40-2: a shader that cannot store to buffer memory writes none
        // of its table UAV buffers (D3D12's `!stores` gate); `complete`
        // stands (no write of it is unnamed).
        static SKIPPED: AtomicU64 = AtomicU64::new(0);
        std::thread_local! {
            static SKIP_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        let first = SKIPPED.load(Relaxed) == 0;
        if let Some((before, after)) = add_batched(&SKIPPED, &SKIP_HERE, u64::from(!first) * 63 + 1)
            && (before == 0 || before.ilog2() != after.ilog2())
        {
            tracing::info!(
                count = after,
                shader = %hash(),
                "vk: table UAVs of a shader that stores to no buffer not claimed as GPU writes \
                 (VICTORY_VK_TABLE_UAV_WRITE_SKIP)"
            );
        }
        return complete;
    }
    uavs.each(|slot, offset| {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                complete = false;
                return;
            };
            let at = table + u64::from(offset) * 4;
            let kind = placed(at);
            if kind == Some(PlacedKind::Texture) {
                // No buffer to claim.
                return;
            }
            let words = || crate::descriptor::record_words(at);
            let written = if memo && kind == Some(PlacedKind::Buffer) {
                memo::written(words())
            } else if memo
                && at != 0
                && let Some(named) = memo::entry(words())
            {
                Some(named.written)
            } else {
                crate::descriptor::view(at).map(|v| written_by(&v))
            };
            let Some(written) = written else {
                complete = false;
                return;
            };
            if let Some((address, len)) = written {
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
                        hash(),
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
    complete
}

/// The buffer range that a program writes through the unordered view `v`, if any.
fn written_by(v: &crate::descriptor::View) -> Option<(u64, u64)> {
    match crate::vkdesc::plan(v, |r| {
        crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
    }) {
        crate::vkdesc::Plan::Buffer {
            address,
            len,
            writable: true,
            ..
        } if len > 0 => Some((address, len)),
        _ => None,
    }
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

/// What the view of placed memory at a table entry is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlacedKind {
    Buffer,
    Texture,
}

/// Whether the record at `handle` names placed memory, and of which kind: its
/// kind bits say it. (Nearly every view of the title's is placed. Each walk of a
/// call's table UAVs built the whole view, 120 bytes from the table of shapes, to
/// find that it was of the other kind.)
#[inline]
pub(super) fn placed(handle: u64) -> Option<PlacedKind> {
    placed_words(handle).map(|(kind, _)| kind)
}

/// [`placed`] returning the already-read `[u32; 3]` record words so callers
/// do not invoke `record_words(handle)` a second time.
#[inline]
pub(super) fn placed_words(handle: u64) -> Option<(PlacedKind, [u32; 3])> {
    use crate::descriptor::{RecordKind, VIEW_TAG, is_placed_texture, record_kind, record_words};
    if handle == 0 {
        return None;
    }
    let words = record_words(handle);
    if words[0] != VIEW_TAG || record_kind(words) != RecordKind::Placed {
        return None;
    }
    let kind = if is_placed_texture(words) {
        PlacedKind::Texture
    } else {
        PlacedKind::Buffer
    };
    Some((kind, words))
}

/// What [`table_uav_texture`] found: the view, or the record that names it whole.
pub(super) enum Found {
    View(crate::descriptor::View),
    Record([u32; 3]),
}

impl Found {
    /// The view. (Few of the walks need it, and it is 120 bytes.)
    pub(super) fn view(self) -> Option<crate::descriptor::View> {
        match self {
            Found::View(v) => Some(v),
            Found::Record(words) => crate::descriptor::view_of_words(words),
        }
    }
}

/// The view a table UAV at (root slot, table dword) names, if it is an
/// unordered-access view of a texture (what the twin, alias and texback
/// walks look at).
pub(super) fn table_uav_texture(
    roots: &[Root],
    slot: u8,
    offset: u32,
) -> Option<(Found, Arc<VkTexture>)> {
    let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
        return None;
    };
    let at = table + u64::from(offset) * 4;
    let pw = placed_words(at);
    if matches!(pw, Some((PlacedKind::Buffer, _))) {
        return None;
    }
    if let Some((_, words)) = pw
        && memo::on()
    {
        let tex = crate::vk_tex::global().lookup(&memo::texture(words)?)?;
        return Some((Found::Record(words), tex));
    }
    if at != 0 && memo::on() {
        let words = crate::descriptor::record_words(at);
        if let Some(named) = memo::entry(words) {
            let tex = crate::vk_tex::global().lookup(&named.texture?)?;
            return Some((Found::Record(words), tex));
        }
    }
    let v = crate::descriptor::view(at)?;
    if !matches!(
        v,
        crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
    ) {
        return None;
    }
    let tex = crate::vkdesc::texture_of(&v)?;
    Some((Found::View(v), tex))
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
        // (Few are pooled: check lock-free mirror before taking `cur.read()`.)
        if tex.is_aliased()
            && let Some(img) = tex.texture_if(|i| i.alias().is_some())
            && !out.iter().any(|o| Arc::ptr_eq(o, &img))
        {
            out.push(img);
        }
    });
}
