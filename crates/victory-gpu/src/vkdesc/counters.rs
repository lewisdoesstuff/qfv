//! What the descriptor side did since the process began, and why a record
//! named no view. Counts are batched per thread and added to the shared ones
//! now and then: a reader sees them late, never wrong.

use super::*;

// ---- counters ---------------------------------------------------------

/// What the descriptor side did since the process began (H01-H09).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Descriptors written to the view heap for a buffer (constant, storage
    /// or texel).
    pub written: u64,
    /// Null descriptors written for a record that names nothing usable
    /// (gone, unknown, empty, a format with no mapping, a resolve miss).
    pub nulls: u64,
    /// Texture views that got a null until P2's textures exist.
    pub textures_pending: u64,
    /// Addresses a descriptor named that resolved to nothing (the resolver
    /// counts them too).
    pub resolve_misses: u64,
    /// Samplers written to the sampler heap.
    pub sampler_writes: u64,
    /// Slots the sync path found changed in a placed heap (H08).
    pub raw_slots: u64,
    /// Slots copied inside the view heap (`Heap::copy_slots`, H07).
    pub copied_slots: u64,
    /// Records for a shader-visible heap that is not victory-vk's.
    pub extra_heap_writes: u64,
    /// Shader-visible heaps made after the first of their kind.
    pub extra_heaps: u64,
    /// Claimed heaps whose memory the kernel does not write-watch: raw
    /// writes there are not seen.
    pub untracked_heaps: u64,
    /// Writes victory-vk's heaps refused (a slot past their end, a sampler
    /// slot taken by a static sampler).
    pub refused: u64,
    /// Records that are no view of their heap's kind (a sampler in the view
    /// heap, a view in the sampler heap).
    pub unsupported: u64,
    /// r1s (run 1137: title records the mirror never wrote, even after the
    /// sync): records of ours that name no view, by why. A slot that never
    /// held anything is left as it is for them (zero bytes, which is not a
    /// null for every kind): an entry whose generation went, a placed view
    /// whose shape is unknown, another kind.
    pub gone_entries: u64,
    pub unknown_shapes: u64,
    pub other_kinds: u64,
    /// Nonzero records that are not ours (no `VIEW_TAG`).
    pub not_ours: u64,
    /// r1v: typed views written to the texel array (binding 1).
    pub texels: u64,
}

pub(super) const N: usize = 17;
pub(super) static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
pub(super) const WRITTEN: usize = 0;
pub(super) const NULLS: usize = 1;
pub(super) const TEXTURES_PENDING: usize = 2;
pub(super) const RESOLVE_MISSES: usize = 3;
pub(super) const SAMPLER_WRITES: usize = 4;
pub(super) const RAW_SLOTS: usize = 5;
pub(super) const COPIED_SLOTS: usize = 6;
pub(super) const EXTRA_HEAP_WRITES: usize = 7;
pub(super) const EXTRA_HEAPS: usize = 8;
pub(super) const UNTRACKED_HEAPS: usize = 9;
pub(super) const REFUSED: usize = 10;
pub(super) const UNSUPPORTED: usize = 11;
const GONE_ENTRIES: usize = 12;
const UNKNOWN_SHAPES: usize = 13;
const OTHER_KINDS: usize = 14;
pub(super) const NOT_OURS: usize = 15;
pub(super) const TEXELS: usize = 16;

pub(super) fn count(which: usize, n: u64) {
    // Tests read the counters right after what they count.
    const BATCH: u32 = if cfg!(test) { 1 } else { 256 };
    thread_local! {
        static LOCAL: std::cell::RefCell<([u64; N], u32)> =
            const { std::cell::RefCell::new(([0; N], 0)) };
    }
    let _ = LOCAL.try_with(|c| {
        let mut guard = c.borrow_mut();
        guard.0[which] += n;
        guard.1 += 1;
        if guard.1 >= BATCH {
            for i in 0..N {
                if guard.0[i] != 0 {
                    COUNTS[i].fetch_add(guard.0[i], Relaxed);
                    guard.0[i] = 0;
                }
            }
            guard.1 = 0;
        }
    });
}

/// The counters now.
pub(crate) fn counts() -> Counts {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    Counts {
        written: c(WRITTEN),
        nulls: c(NULLS),
        textures_pending: c(TEXTURES_PENDING),
        resolve_misses: c(RESOLVE_MISSES),
        sampler_writes: c(SAMPLER_WRITES),
        raw_slots: c(RAW_SLOTS),
        copied_slots: c(COPIED_SLOTS),
        extra_heap_writes: c(EXTRA_HEAP_WRITES),
        extra_heaps: c(EXTRA_HEAPS),
        untracked_heaps: c(UNTRACKED_HEAPS),
        refused: c(REFUSED),
        unsupported: c(UNSUPPORTED),
        gone_entries: c(GONE_ENTRIES),
        unknown_shapes: c(UNKNOWN_SHAPES),
        other_kinds: c(OTHER_KINDS),
        not_ours: c(NOT_OURS),
        texels: c(TEXELS),
    }
}

/// Why record words `words` name no view (r1s), `None` if they name one.
/// The kind is the generation word's top two bits (`descriptor/record_words.rs`:
/// 0 an entry, 1 a constant, 2 a placed view).
pub(crate) fn no_view_why(words: [u32; 3]) -> Option<&'static str> {
    if words == [0; 3] {
        return Some("zero");
    }
    if words[0] != crate::descriptor::VIEW_TAG {
        return Some("not ours");
    }
    if crate::descriptor::view_of_words(words).is_some() {
        return None;
    }
    Some(match words[2] >> 30 {
        0 => "gone entry",
        2 => "unknown shape",
        _ => "other kind",
    })
}

pub(super) fn count_no_view(words: [u32; 3]) {
    match no_view_why(words) {
        Some("gone entry") => count(GONE_ENTRIES, 1),
        Some("unknown shape") => count(UNKNOWN_SHAPES, 1),
        Some("other kind") => count(OTHER_KINDS, 1),
        Some("not ours") => count(NOT_OURS, 1),
        _ => {}
    }
}

/// r1s: why the view-heap slot `index`, whose title record is `record`, is
/// not written by the mirror: the record names no view (and why), or it
/// names one but the slot's last-seen record is this one (mirrored as
/// nothing before, never retried), or neither (the sync never saw it).
pub(crate) fn unwritten_why(index: u32, record: &[u8]) -> &'static str {
    let Some(words) = words_of(record) else {
        return "short";
    };
    if let Some(why) = no_view_why(words) {
        return why;
    }
    let seen = table(false)
        .slots
        .get(index as usize)
        .is_some_and(|s| s.seen.load(Relaxed) == fingerprint(words));
    if seen {
        "seen as nothing"
    } else {
        "not synced"
    }
}

/// Runs `say` the first time `flag` is seen unset.
pub(super) fn once(flag: &AtomicBool, say: impl FnOnce()) {
    if !flag.load(Relaxed) && !flag.swap(true, Relaxed) {
        say();
    }
}
