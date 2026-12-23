//! What the card's writer did, and why a record stayed on the CPU.

use super::*;

// ---- counters ----------------------------------------------------------------------

pub(super) const C_FLUSHES: usize = 0;
pub(super) const C_PAGES: usize = 1;
pub(super) const C_SLOTS: usize = 2;
pub(super) const C_STAGE_BYTES: usize = 3;
pub(super) const C_COPY_NS: usize = 4;
pub(super) const C_PREFILTER_NS: usize = 5;
pub(super) const C_GPU: usize = 6;
pub(super) const C_EXC_TEX: usize = 7;
pub(super) const C_EXC_CLASS_B: usize = 8;
pub(super) const C_EXC_STATE: usize = 9;
pub(super) const C_EXC_OTHER: usize = 10;
pub(super) const C_CLAIMS: usize = 11;
pub(super) const C_RELEASES: usize = 12;
pub(super) const C_REPOINTS: usize = 13;
pub(super) const C_FALLBACK: usize = 14;
pub(super) const C_COPIES: usize = 15;
pub(super) const C_SINGLES: usize = 16;
pub(super) const C_DEFERRED: usize = 17;
pub(super) const C_VERIFY_OK: usize = 18;
pub(super) const C_VERIFY_BAD: usize = 19;
pub(super) const C_VERIFY_SKIP: usize = 20;
pub(super) const C_CPU_NS: usize = 21;
pub(super) const C_EXC_DICT_IMG: usize = 22;
pub(super) const C_EXC_DICT_TEXEL: usize = 23;
pub(super) const C_EXC_DICT_BUSY: usize = 24;
pub(super) const C_EXC_DICT_CAP: usize = 25;
/// Done by the pre-filter on CPU slots: unchanged records, and records not
/// ours over an empty slot or (lazy) nonzero ones.
pub(super) const C_CPU_UNCH: usize = 26;
pub(super) const C_CPU_LAZY: usize = 27;
/// Buffer views handed over from a CPU slot holding an image (its image
/// let go of here).
pub(super) const C_IMG_CLAIMS: usize = 28;
/// The CPU path's calls (one a page with CPU slots).
pub(super) const C_CPU_CALLS: usize = 29;
/// VERIFY: skipped as staged again by a later batch, or deferred.
pub(super) const C_VERIFY_LATER: usize = 30;
pub(super) const C_VERIFY_DEFER: usize = 31;
/// V3: records the card takes as typed buffer views (binding 1 too); CPU
/// slots handed over holding a texel descriptor (binding 1 the card's).
pub(super) const C_GPU_TEXEL: usize = 32;
pub(super) const C_TX_SEEDS: usize = 33;
/// V3: what `exc_dict_texel` still holds, by the plan: a sampler, an
/// acceleration structure, an image null, a typed view the card cannot make
/// (no texel array, an unbound or homeless range now), anything else, a typed
/// view whose card address moved since its entry was packed.
pub(super) const C_DX_SAMPLER: usize = 34;
pub(super) const C_DX_ACCEL: usize = 35;
pub(super) const C_DX_NULL_IMG: usize = 36;
pub(super) const C_DX_TEXEL_CPU: usize = 37;
pub(super) const C_DX_OTHER: usize = 38;
pub(super) const C_DX_MOVED: usize = 39;
/// V3: images let go of in batches (one reverse-map hold per page).
pub(super) const C_LEAVE_BATCHES: usize = 40;
/// VERIFY: binding 1 checked (typed views and texel nulls).
pub(super) const C_VERIFY_B1: usize = 41;
/// V4: texture views the card made (slots); dictionary texture views over
/// slots outside the ring (the CPU's); card texture views not handed over
/// (a pending binding 2 write or drop of the slot); VERIFY's binding 2.
pub(super) const C_GPU_IMG: usize = 42;
pub(super) const C_IMG_SKIP_STATIC: usize = 43;
pub(super) const C_IMG_BUSY: usize = 44;
pub(super) const C_VERIFY_B2: usize = 45;
/// V4 part 3: the pre-filter's split (`pf=[...]`): images let go of, the
/// batch's lock and arena table, the runs taken, and the rest (the loop).
pub(super) const C_PF_IMG_NS: usize = 46;
pub(super) const C_PF_LOCK_NS: usize = 47;
pub(super) const C_PF_STAGE_NS: usize = 48;
pub(super) const N: usize = 49;
pub(super) static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
pub(super) fn add(i: usize, n: u64) {
    if n != 0 {
        COUNTS[i].fetch_add(n, Relaxed);
    }
}

/// A sync of the heaps began (the 10 s line's `flushes`).
pub(crate) fn count_flush() {
    add(C_FLUSHES, 1);
}

/// A repoint's slots (the CPU path's, behind any pending card write).
pub(crate) fn count_repoints(slots: u64) {
    add(C_REPOINTS, slots);
}

/// Counts a staging's tallies.
pub(super) fn count_tally(t: &Tally) {
    add(C_GPU, t.gpu);
    add(C_EXC_TEX, t.tex);
    add(C_EXC_DICT_IMG, t.dict[DictWhy::Img.idx()]);
    add(C_EXC_DICT_TEXEL, t.dict[DictWhy::Texel(0).idx()]);
    add(C_EXC_DICT_BUSY, t.dict[DictWhy::Busy.idx()]);
    add(C_EXC_DICT_CAP, t.dict[DictWhy::Cap.idx()]);
    add(C_GPU_TEXEL, t.texel);
    add(C_TX_SEEDS, t.tx_seeds);
    add(C_DX_SAMPLER, t.dx[W_SAMPLER as usize]);
    add(C_DX_ACCEL, t.dx[W_ACCEL as usize]);
    add(C_DX_NULL_IMG, t.dx[W_NULL_IMG as usize]);
    add(C_DX_TEXEL_CPU, t.dx[W_TEXEL_CPU as usize]);
    add(C_DX_OTHER, t.dx[W_OTHER as usize] + t.dx[0]);
    add(C_DX_MOVED, t.dx[W_MOVED as usize]);
    add(C_EXC_STATE, t.state);
    add(C_EXC_OTHER, t.other);
    add(C_CLAIMS, t.claims + t.img_claims);
    add(C_IMG_CLAIMS, t.img_claims);
    add(C_RELEASES, t.releases);
    add(C_CPU_UNCH, t.unch);
    add(C_CPU_LAZY, t.lazy);
    add(C_GPU_IMG, t.img);
    add(C_IMG_BUSY, t.img_busy);
    add(C_IMG_SKIP_STATIC, t.dict[DictWhy::ImgStatic.idx()]);
}
