//! Uploads hashed so that unchanged bytes are not uploaded again, whole
//! subresources and stripes of one.
//!
//! Invariant: a digest or stripe hash kept on an image describes the bytes
//! that image holds; an upload that cannot say so clears it.

use super::*;

// ---- Re-upload content hashes (main 12-07) ----------------------------------
//
// Runs 1624/1628: 1.9-6.8 GB of re-uploads every 10 s, most of them static
// BC1/BC3 mip chains (1024x1024 m9 f71/f72 and the like) re-uploaded once a
// frame, level 0 each time, with `hash_skip_mb=0`. The marks are real marks:
// the title's streamer unmaps and maps pool pages under them all the time
// (`remaps` in the source line grew faster than `marks`), a hot neighbour
// shares a guarded unit (`collateral_faults`), DirectStorage writes the same
// bytes again. None of these change what the texture shows, and the old
// content-hash skip could not see it: it ran only for re-uploads of 4 MiB or
// more (a 1024x1024 BC1 level 0 is 512 KiB) after 4 of them, and kept one
// hash list per texture that only that path wrote, so a later plain upload
// (or a residency swap's new image) left hashes that no longer described
// the image.
//
// Now: every re-upload of a sampled-only texture is hashed (the bytes are
// read once more, before any staging, detile or copy), and a subresource
// whose bytes hash as the image's last upload of it is not uploaded. The
// rules that make the skip safe:
//
// - The hashes live on the image ([`TexImage::hashes`]); a swap's new image
//   has none.
// - After any hook upload, each subresource done either takes the hash of
//   the bytes staged for it, keeps its hash (skipped: the image has those
//   bytes), or loses it (uploaded without a hash): [`settle_hashes`].
// - Only sampled-only textures the card never wrote, off the alias pool
//   ([`hash_gate`]): nothing but the hook writes their image.
// - The guard is re-armed before the bytes are read (as for any upload), so
//   a store after the hash faults and marks the texture again.
//
// A texture whose bytes do change on every re-upload (a target the title
// reads through a sampled view of its memory) stops being hashed after
// [`HASH_MISS_LIMIT`] misses in a row and is probed once every
// [`HASH_PROBE_EVERY`] re-uploads after that.
//
// `VICTORY_VK_REUP_HASH=0`: no hashing, every marked subresource uploads.

/// Hashed re-uploads in a row that skipped nothing before a texture is only
/// probed ([`HASH_PROBE_EVERY`]).
pub(crate) const HASH_MISS_LIMIT: u32 = 8;
/// A texture past [`HASH_MISS_LIMIT`] is hashed once every this many
/// re-uploads.
pub(crate) const HASH_PROBE_EVERY: u32 = 16;

/// The re-upload content-hash skip (`VICTORY_VK_REUP_HASH`, on; `=0` off).
pub(crate) fn reup_hash_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REUP_HASH").map_or(true, |v| v.trim() != "0"))
}

/// What [`hash_gate`] looks at, for one upload of one texture.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HashAsk {
    /// [`reup_hash_on`], and the card can hash (`supports_batch_upload`).
    pub on: bool,
    /// No render, depth or storage usage.
    pub sampled_only: bool,
    /// The card wrote the texture ([`card_wrote`]).
    pub card_wrote: bool,
    /// The image is on the alias pool (its memory is shared).
    pub aliased: bool,
    /// Some subresource asked was uploaded before (a re-upload).
    pub reupload: bool,
    /// `VkTexture::hash_misses`: hashed re-uploads in a row that skipped
    /// nothing, then (past [`HASH_MISS_LIMIT`]) one more for each re-upload
    /// let through unhashed.
    pub misses: u32,
}

/// Whether an upload is hashed (and may skip what is unchanged).
pub(crate) fn hash_gate(a: HashAsk) -> bool {
    hash_eligible(a) && !backing_off(a.misses)
}

/// Everything but the miss streak.
fn hash_eligible(a: HashAsk) -> bool {
    a.on && a.sampled_only && !a.card_wrote && !a.aliased && a.reupload
}

/// Past the miss limit, and not a probe's turn.
fn backing_off(misses: u32) -> bool {
    misses >= HASH_MISS_LIMIT && (misses - HASH_MISS_LIMIT) % HASH_PROBE_EVERY != 0
}

/// An image's hashes after a hook upload. `done`: the subresources the
/// upload did (asked, not left not done; skipped ones included); `fresh`:
/// the hashes of the bytes staged for them; `skipped`: the ones the hash
/// skipped. A done subresource in `fresh` takes that hash, a skipped one
/// keeps its own, any other loses its hash (its bytes went in unhashed).
/// Subresources not done keep theirs (the image was not written there).
pub(crate) fn settle_hashes(
    store: &mut Vec<(u32, u64)>,
    done: &[u32],
    fresh: &[(u32, u64)],
    skipped: &[u32],
) {
    store.retain(|(s, _)| {
        !done.contains(s) || skipped.contains(s) || fresh.iter().any(|(f, _)| f == s)
    });
    for &(s, h) in fresh {
        if !done.contains(&s) {
            continue;
        }
        match store.iter_mut().find(|(k, _)| *k == s) {
            Some(slot) => slot.1 = h,
            None => store.push((s, h)),
        }
    }
}

/// vk-reup-narrow: an image's kept stripe hashes after a hook upload that
/// asked for `asked` and did `done` (asked, not left not done; skipped ones
/// included), with `fresh` the stripe hashes of the bytes staged and
/// `skipped` the ones the hash skipped. Like [`settle_hashes`], and also a
/// subresource asked and not done loses its stripes: that ask took its
/// marks, so the next one may come with no range over the bytes that moved.
/// Only subresources of more than one stripe are kept (one stripe is the
/// whole hash).
pub(crate) fn settle_stripes(
    store: &mut Vec<(u32, Vec<u64>)>,
    asked: &[u32],
    done: &[u32],
    fresh: Vec<(u32, Vec<u64>)>,
    skipped: &[u32],
) {
    // Sorted sets: an array texture asks for thousands of subresources at
    // once (no scan of one list per entry of another).
    let sorted = |v: &[u32]| {
        let mut s = v.to_vec();
        s.sort_unstable();
        s
    };
    let (asked, done, skipped) = (sorted(asked), sorted(done), sorted(skipped));
    let has = |v: &[u32], s: u32| v.binary_search(&s).is_ok();
    // The new stripes taken: of subresources done and staged (not skipped).
    let mut fresh: Vec<(u32, Vec<u64>)> = fresh
        .into_iter()
        .filter(|(s, _)| has(&done, *s) && !has(&skipped, *s))
        .collect();
    fresh.sort_unstable_by_key(|e| e.0);
    let renewed = |s: u32| fresh.binary_search_by_key(&s, |e| e.0).is_ok();
    // Kept as they are: not asked, or asked and skipped (the image has the
    // bytes they describe). Anything renewed is put back below.
    store.retain(|(s, _)| {
        !renewed(*s) && (!has(&asked, *s) || (has(&done, *s) && has(&skipped, *s)))
    });
    store.extend(fresh.into_iter().filter(|(_, v)| v.len() > 1));
}

/// vk-reup-narrow: the [`tex::Narrow`]s of an upload of `subs` of `shape`,
/// asked through `ranges` (its marks) and `whole` (asked whole: pending,
/// deferred, a revived or first upload): each subresource not in `whole`
/// that `kept` (the image's [`settle_stripes`]) has stripes of, with the
/// marks over it.
pub(crate) fn narrow_plan(
    shape: &tex::Texture,
    subs: &[u32],
    whole: &BTreeSet<u32>,
    ranges: &[Range],
    kept: &[(u32, Vec<u64>)],
) -> Vec<tex::Narrow> {
    // A first upload (nothing kept) or one asked whole: nothing to narrow,
    // and no walk of the marks per subresource (a load uploads thousands).
    let Some(src) = shape.desc.source.as_ref().filter(|_| !kept.is_empty()) else {
        return Vec::new();
    };
    subs.iter()
        .filter(|s| !whole.contains(s))
        .filter_map(|&s| {
            let (_, stripes) = kept.iter().find(|(k, _)| *k == s)?;
            let (off, len) = *src.subresources.get(s as usize)?;
            let start = src.address.checked_add(off)?;
            let own = Range {
                start,
                end: start.checked_add(len)?,
            };
            let dirty: Vec<Range> = ranges
                .iter()
                .filter(|r| own.intersect(r).is_some())
                .copied()
                .collect();
            if dirty.is_empty() {
                return None;
            }
            Some(tex::Narrow {
                index: s,
                stripes: stripes.clone(),
                dirty,
            })
        })
        .collect()
}

// ---- vk-reup-killer (12-09): every eligible upload hashed ------------------
//
// Run 1762 (canal-fast): `hashed_mb` was 10-40% of `reup_mb`. Past
// `HASH_MISS_LIMIT` misses a texture was let through unhashed 15 times in
// 16, so an unchanged re-upload after a run of changes was copied anyway;
// a first upload was never hashed, so the first re-upload of unchanged
// bytes (DirectStorage writing the same bytes again) could not skip; and a
// hashed miss read its bytes twice (hash, then copy).
//
// Now (`VICTORY_VK_REUP_FUSED`, on; `=0`: the 12-07 gate above) every
// upload of an eligible texture (sampled-only, the card never wrote it,
// off the alias pool) is hashed, and the miss streak only picks *when*:
//
// - a first upload: `CopyOnly` (hashed by the staging copy itself, no read
//   of its own; a CPU detile from class A memory gets no hash);
// - a re-upload after a skip (or the first): `First` (hash, then copy only
//   what changed: a skip costs one read);
// - a re-upload after a miss: `Fused` (hash while copying: one read; a
//   match found by the copy gives its ring pieces back).
//
// The skip rule is the 12-07 one in every mode: a subresource whose digest
// is the image's own last-upload digest of it ([`settle_hashes`]).

/// `VICTORY_VK_REUP_FUSED` (on; `=0` off).
pub(crate) fn reup_fused_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REUP_FUSED").map_or(true, |v| v.trim() != "0"))
}

/// How an upload is hashed (`None`: not at all). `fused`: [`reup_fused_on`].
pub(crate) fn hash_mode(a: HashAsk, fused: bool) -> Option<tex::HashMode> {
    if !fused {
        return hash_gate(a).then_some(tex::HashMode::First);
    }
    if !(a.on && a.sampled_only && !a.card_wrote && !a.aliased) {
        return None;
    }
    Some(if !a.reupload {
        tex::HashMode::CopyOnly
    } else if a.misses == 0 {
        tex::HashMode::First
    } else {
        tex::HashMode::Fused
    })
}

/// Whether a source of `class` can be hashed: its bytes are read on the CPU
/// (not class C, which the card reads).
pub(crate) fn hash_class_ok(class: SourceClass) -> bool {
    class != SourceClass::ClassC
}

/// W39-1: whether a re-upload (`reupload`) that would be hashed is let
/// through unhashed ([`stream_write`]; `on`: [`stream_write::on`]). Moves
/// the texture's bypass run on when it is.
pub(super) fn hash_bypass(on: bool, state: &AtomicU32, reupload: bool) -> bool {
    on && reupload && stream_write::step(state) == stream_write::Step::Bypass
}

/// How `t`'s upload of `subs` into `cur` is hashed ([`hash_mode`]), and
/// whether a hashed mode was dropped for [`stream_write`] (W39-1). With
/// the 12-07 gate (`VICTORY_VK_REUP_FUSED=0`), an eligible upload let
/// through unhashed (backing off) moves the streak on, so the probe comes
/// round.
pub(super) fn hash_decide(
    card: &dyn TexCard,
    t: &VkTexture,
    cur: &TexImage,
    subs: &[u32],
) -> (Option<tex::HashMode>, bool) {
    let mode = hash_decide_mode(card, t, cur, subs);
    // `First` / `Fused` are re-uploads (a first upload is `CopyOnly`); the
    // 12-07 gate backs off on its own.
    let hashed_reup = matches!(mode, Some(tex::HashMode::First | tex::HashMode::Fused));
    if reup_fused_on() && hash_bypass(stream_write::on(), &t.stream_write, hashed_reup) {
        TEX_HOOK_STATS.hash_bypass_n.fetch_add(1, Relaxed);
        return (None, true);
    }
    (mode, false)
}

/// [`hash_decide`] before the W39-1 bypass.
fn hash_decide_mode(
    card: &dyn TexCard,
    t: &VkTexture,
    cur: &TexImage,
    subs: &[u32],
) -> Option<tex::HashMode> {
    let on = reup_hash_on() && card.supports_batch_upload();
    if !on || t.handle {
        return None;
    }
    if !t.sampled_only {
        TEX_HOOK_STATS.gate_not_so.fetch_add(1, Relaxed);
        return None;
    }
    // vk-tex-hook-opt (run 1882: the UI glyph caches #47/#48, A8 2048x2048
    // and 1024x1024 in class C, refreshed every frame as `hm=First` with
    // `sk=0 mi=0`): a class C source is read on the card (`tex`'s class C
    // branch hashes nothing: a CPU read of the BAR runs at 3-11 MB/s), so a
    // hash mode only cloned the image's (empty) hashes, planned narrows and
    // logged a `First` that never ran. Not hashed, and counted as such.
    if !hash_class_ok(t.class) {
        TEX_HOOK_STATS.gate_class_c.fetch_add(1, Relaxed);
        return None;
    }
    let fused = reup_fused_on();
    let reupload = {
        let seen = lock(&t.uploaded);
        subs.iter().any(|s| seen.contains(s))
    };
    if !reupload && !fused {
        return None;
    }
    let a = HashAsk {
        on,
        sampled_only: true,
        card_wrote: card_wrote(t),
        aliased: cur.alias().is_some(),
        reupload,
        misses: t.hash_misses.load(Relaxed),
    };
    if a.card_wrote {
        TEX_HOOK_STATS.gate_card_wrote.fetch_add(1, Relaxed);
    } else if a.aliased {
        TEX_HOOK_STATS.gate_aliased.fetch_add(1, Relaxed);
    }
    let mode = hash_mode(a, fused);
    if mode.is_none() && !fused && hash_eligible(a) {
        t.hash_misses.fetch_add(1, Relaxed);
    }
    mode
}

/// Changed stripes of hot textures' re-uploads (diagnostics only): the
/// stripe hashes of each `(texture, subresource)`'s last hashed staging.
/// Bounded: emptied when it passes [`STRIPE_DIAG_MAX`] entries.
static STRIPE_DIAG: OnceLock<Mutex<HashMap<(u32, u32), Vec<u64>>>> = OnceLock::new();
const STRIPE_DIAG_MAX: usize = 1024;
/// A texture's re-uploads before its changed stripes are measured.
pub(super) const STRIPE_DIAG_HOT: u32 = 8;

/// Compares `fresh` stripe hashes with the last ones kept for the same
/// subresources: `(changed, compared)` stripes. Keeps a copy of `fresh`.
pub(super) fn stripe_changes(id: u32, fresh: &[(u32, Vec<u64>)]) -> (u64, u64) {
    let map = STRIPE_DIAG.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = lock(map);
    if g.len() > STRIPE_DIAG_MAX {
        g.clear();
    }
    let (mut chg, mut tot) = (0u64, 0u64);
    for (sub, new) in fresh {
        // One not seen before starts empty: it adds to neither count.
        let old = g.entry((id, *sub)).or_default();
        if old.len() == new.len() {
            tot += new.len() as u64;
            chg += old.iter().zip(new).filter(|(a, b)| a != b).count() as u64;
        }
        old.clone_from(new);
    }
    (chg, tot)
}

/// After a hook upload of `t` into `cur`: the image's hashes
/// ([`settle_hashes`]), the miss streak, and the 10 s split's counters.
/// `prev`: the hashes the upload compared with (`None`: not hashed);
/// `fresh` / `skipped` / `skipped_bytes` from its `PreparedUpload`.
pub(super) fn after_upload(
    t: &VkTexture,
    cur: &TexImage,
    done: &[u32],
    prev: Option<&[(u32, u64)]>,
    fresh: &[(u32, u64)],
    skipped: &[u32],
    skipped_bytes: u64,
) {
    {
        let mut store = lock(&cur.hashes);
        if !store.is_empty() || !fresh.is_empty() {
            settle_hashes(&mut store, done, fresh, skipped);
        }
    }
    let Some(prev) = prev else {
        return;
    };
    // A miss is a staged subresource that had a hash, and other bytes now
    // (one with no hash yet could not have been skipped).
    let missed = fresh.iter().any(|(s, _)| prev.iter().any(|(p, _)| p == s));
    let src = cur.desc.source.as_ref();
    let fresh_bytes: u64 = fresh
        .iter()
        .filter_map(|(s, _)| src.and_then(|src| src.subresources.get(*s as usize)))
        .map(|sub| sub.1)
        .sum();
    TEX_HOOK_STATS
        .hashed_bytes
        .fetch_add(fresh_bytes + skipped_bytes, Relaxed);
    if !skipped.is_empty() {
        t.hash_misses.store(0, Relaxed);
        TEX_HOOK_STATS
            .hash_skip_subs
            .fetch_add(skipped.len() as u64, Relaxed);
        TEX_HOOK_STATS
            .hash_skip_bytes
            .fetch_add(skipped_bytes, Relaxed);
        HASH_SKIP_TOTAL[0].fetch_add(skipped.len() as u64, Relaxed);
        HASH_SKIP_TOTAL[1].fetch_add(skipped_bytes, Relaxed);
    } else if missed {
        t.hash_misses.fetch_add(1, Relaxed);
    }
}

/// vk-reup-narrow: [`settle_stripes`] on `cur`'s kept stripes after a hook
/// upload that asked for `asked` (see [`after_upload`] for the rest).
pub(super) fn keep_stripes(
    cur: &TexImage,
    asked: &[u32],
    done: &[u32],
    fresh: Vec<(u32, Vec<u64>)>,
    skipped: &[u32],
) {
    let mut store = lock(&cur.stripes);
    if !store.is_empty() || !fresh.is_empty() {
        settle_stripes(&mut store, asked, done, fresh, skipped);
    }
}

/// vk-reup-narrow: an upload of `subs` into `cur` failed: their marks are
/// gone with it, so their kept stripes go too (the digests stay: the image
/// still holds what they describe).
pub(super) fn forget_stripes(cur: &TexImage, subs: &[u32]) {
    let mut store = lock(&cur.stripes);
    if !store.is_empty() {
        store.retain(|(s, _)| !subs.contains(s));
    }
}

/// `VICTORY_VK_REUP_NARROW` (on; `=0`: every hashed subresource is hashed
/// whole, as before vk-reup-narrow).
pub(crate) fn reup_narrow_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REUP_NARROW").map_or(true, |v| v.trim() != "0"))
}

// ---- vk-dirty-stripe-upload (12-09): changed stripes only ------------------
//
// Run 1765's `chg=`: the biggest re-uploaded textures change 0.7-14% of
// their 64 KiB stripes between uploads (run 1882, house-pan: #58034,
// 2048x2048 R9G9B9E5, 1.1%, 1.3 GB a 10 s), yet a changed subresource was
// staged, detiled and copied whole. The image keeps the stripe hashes of
// what it holds (`TexImage::stripes`, settled with its digests:
// [`settle_stripes`]); the hashed upload offers those of its large
// subresources (`HashPlan::prev_stripes`), and `tex` stages only the
// rectangles over the stripes that changed (`tex::partial`;
// `VICTORY_VK_PARTIAL_UPLOAD=0`: off). `tex` uses a list only while it
// combines to the image's digest of that subresource (the digest the skip
// already trusts).

/// A texture whose last offers all changed too much: offered again once
/// every this many uploads (a probe), past this many in a row.
const PARTIAL_DENSE_LIMIT: u32 = 2;
const PARTIAL_PROBE_EVERY: u32 = 8;

/// Whether `t`'s hashed upload offers the image's stripe hashes. Free in
/// `First` mode (it hashes first anyway); otherwise a changed subresource
/// offered them is hashed before its copy instead of by it (a read of its
/// own when it changed too much to go in part), so a texture whose recent
/// offers all went whole is offered them only on a probe.
pub(super) fn partial_offer(t: &VkTexture, mode: tex::HashMode) -> bool {
    if !tex::partial::on() {
        return false;
    }
    if mode == tex::HashMode::First {
        return true;
    }
    partial_offer_after(t.partial_dense.load(Relaxed))
}

/// [`partial_offer`] for a non-`First` mode after `dense` dense offers in a
/// row.
fn partial_offer_after(dense: u32) -> bool {
    dense < PARTIAL_DENSE_LIMIT || (dense - PARTIAL_DENSE_LIMIT) % PARTIAL_PROBE_EVERY == 0
}

/// The kept stripes (`kept`, the image's) of the subresources of `subs`
/// (ascending) large enough to go in part.
pub(super) fn partial_stripes(kept: Vec<(u32, Vec<u64>)>, subs: &[u32]) -> Vec<(u32, Vec<u64>)> {
    let min = (tex::partial::MIN_BYTES >> 16) as usize;
    kept.into_iter()
        .filter(|(s, v)| v.len() >= min && subs.binary_search(s).is_ok())
        .collect()
}

/// After a hashed upload: the dense streak ([`partial_offer`]) and the 10 s
/// split's partial counters. `offered`: the upload had the image's stripes.
pub(super) fn note_partial(t: &VkTexture, offered: bool, subs: u32, saved: u64, dense: u32) {
    if subs > 0 {
        t.partial_dense.store(0, Relaxed);
    } else if dense > 0 || (!offered && tex::partial::on()) {
        t.partial_dense.fetch_add(1, Relaxed);
    }
    TEX_HOOK_STATS.part_subs.fetch_add(u64::from(subs), Relaxed);
    TEX_HOOK_STATS.part_saved.fetch_add(saved, Relaxed);
    TEX_HOOK_STATS
        .part_dense
        .fetch_add(u64::from(dense), Relaxed);
}

/// Since the start: subresource uploads the re-upload hash skipped, and
/// their bytes.
pub(crate) static HASH_SKIP_TOTAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
