//! The builder's counters: since the start, by reason, and per 10 s.

use super::*;

/// Wave H16b counters since the start: `[structures evicted by the title's
/// frees, their host bytes, BLASes evicted by range overlap at a build,
/// their host bytes]`.
pub(crate) static H16B: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const H_FREED_N: usize = 0;
pub(crate) const H_FREED_B: usize = 1;
pub(crate) const H_RANGE_N: usize = 2;
pub(crate) const H_RANGE_B: usize = 3;

/// Counters of the builder since the process began: `[blas builds, tlas
/// builds, copies, geometries kept inactive, builds skipped, tlas lookups
/// built, tlas lookups empty, evictions]`.
pub fn counters() -> [u64; 8] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const S_BLAS: usize = 0;
pub(crate) const S_TLAS: usize = 1;
pub(crate) const S_COPY: usize = 2;
pub(crate) const S_INACTIVE: usize = 3;
pub(crate) const S_SKIPPED: usize = 4;
pub(crate) const S_HIT: usize = 5;
pub(crate) const S_EMPTY: usize = 6;
pub(crate) const S_EVICT: usize = 7;

/// Cumulative GPU remap miss counters harvested from completed TLAS builds:
/// `[0]` non-zero console BLAS VA missed, `[1]` non-zero instance mask cleared,
/// `[2]` null console BLAS VA (`0`), `[3]` active miss (non-zero VA and mask).
pub(crate) static REMAP_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) static SKIP_WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) const W_BLAS_EMPTY: usize = 0;
pub(crate) const W_BLAS_INACTIVE: usize = 1;
pub(crate) const W_BLAS_ERR: usize = 2;
pub(crate) const W_TLAS_EMPTY: usize = 3;
pub(crate) const W_TLAS_RESOLVE: usize = 4;
pub(crate) const W_TLAS_ERR: usize = 5;
pub(crate) const W_GEOM_AABB: usize = 6;
pub(crate) const W_GEOM_VFMT16: usize = 7;
pub(crate) const W_GEOM_VFMT_OTHER: usize = 8;
pub(crate) const W_GEOM_IFMT53: usize = 9;
pub(crate) const W_GEOM_IFMT_OTHER: usize = 10;
pub(crate) const W_GEOM_RESOLVE: usize = 11;

/// 10 s counters of the builder ([`log_10s`]; swapped to 0 at each line).
pub(crate) static RT10: [AtomicU64; R_N] = [const { AtomicU64::new(0) }; R_N];
/// Recordings that made an `RtKeep` (command buffers with structure work).
pub(crate) const R_CBS: usize = 0;
/// Title structure calls recorded (`execute_op`) and their CPU ns.
pub(crate) const R_OPS: usize = 1;
pub(crate) const R_OPS_NS: usize = 2;
/// BLAS builds into a new structure (full builds), in place into the one
/// at their address (`VICTORY_VK_RT_INPLACE=1`), and refits
/// (`VICTORY_VK_RT_REFIT=1`; in place or into a new one).
pub(crate) const R_BLAS_NEW: usize = 3;
pub(crate) const R_BLAS_INPLACE: usize = 4;
pub(crate) const R_BLAS_REFIT: usize = 5;
/// The title's BLAS requests: with `PERFORM_UPDATE`, with `ALLOW_UPDATE`,
/// at an address whose last build had the same descriptors and flags, and
/// at one whose structure has the same shape (counts and formats).
pub(crate) const R_T_UPDATE: usize = 6;
pub(crate) const R_T_ALLOW: usize = 7;
pub(crate) const R_SAME_DESC: usize = 8;
pub(crate) const R_SAME_SHAPE: usize = 9;
/// TLAS builds; their BLAS remap tables made and taken from the cache, and
/// the CPU ns of making them (the map walk, the table, the stores).
pub(crate) const R_TLAS: usize = 10;
pub(crate) const R_REMAP_MADE: usize = 11;
pub(crate) const R_REMAP_REUSED: usize = 12;
pub(crate) const R_REMAP_NS: usize = 13;
/// Title geometry decoded on the CPU (meshlet indices, quantised vertices)
/// and its ns.
pub(crate) const R_DECODE: usize = 14;
pub(crate) const R_DECODE_NS: usize = 15;
/// Host structures made and handed to the retire queue.
pub(crate) const R_AS_MADE: usize = 16;
pub(crate) const R_AS_FREED: usize = 17;
/// `RtKeep` drops (a recording's end, on the thread that resets the list
/// or retires it) and their ns (liveness harvest, scratch back to the
/// pool or stock, the structures let go).
pub(crate) const R_KEEP_DROP: usize = 18;
pub(crate) const R_KEEP_DROP_NS: usize = 19;
/// TLAS build calls (one a run, `tlas_run`): `tlas` over this is the TLASes
/// per call.
pub(crate) const R_TLAS_BATCHES: usize = 20;
/// TLAS slot refreshes recorded (`Heap::record_refresh_accel`, the tagged
/// compare-and-swap), the slots they name, and refreshes that could not be
/// recorded (no tags or program: the slots keep what the CPU wrote).
pub(crate) const R_REFRESH: usize = 21;
pub(crate) const R_REFRESH_SLOTS: usize = 22;
pub(crate) const R_REFRESH_ERR: usize = 23;
/// TLAS builds into the structure already at their console address
/// (`VICTORY_VK_RT_TLAS_INPLACE`); `tlas` less this made a new one.
pub(crate) const R_TLAS_INPLACE: usize = 24;
/// Decodes of [`R_DECODE`] given a kept copy of the same bytes, decoded
/// into a new kept block, and decoded into the scratch (the cache full);
/// `VICTORY_VK_RT_DECODE_CACHE`.
pub(crate) const R_DECODE_HIT: usize = 25;
pub(crate) const R_DECODE_MISS: usize = 26;
pub(crate) const R_DECODE_FALLBACK: usize = 27;
/// `VirtualQuery` calls of the decode's readability checks.
pub(crate) const R_VQ: usize = 28;
/// BLAS requests not built: the structure at their address was built from
/// the same descriptors and the same decoded bytes (`VICTORY_VK_RT_SKIP_SAME`).
pub(crate) const R_BLAS_SKIP: usize = 29;
/// BLAS requests with the descriptors and shape of the structure at their
/// address whose content is not known (a geometry the card reads from title
/// memory as it is), built.
pub(crate) const R_SAME_UNKNOWN: usize = 30;
/// Wave 16A audit: the vertex buffers of the BLAS requests read from title
/// memory as they are (not decoded), by the memory class of their home (A
/// in PC memory, B section views on the card, C card memory; 3 = not
/// resolved), and their bytes ([`vb_class_slot`]).
pub(crate) const R_VB_CLASS: usize = 31;
pub(crate) const R_VB_CLASS_B: usize = 35;
/// Wave 16A audit: title structure calls (ops) recorded with nothing else
/// recorded since the previous op in the same recording (no draw, dispatch,
/// copy, clear or value write between): ops a deferred merge could fold
/// into one build call.
pub(crate) const R_OPS_ADJ: usize = 39;
/// Wave 16A: `VirtualQuery` calls the per-batch memo answered
/// (`decode::readable_len`).
pub(crate) const R_VQ_MEMO: usize = 40;
/// Wave 16A: decoded blocks made in card memory (`decode::DecodeCache`) and
/// TLAS remap tables staged in card memory.
pub(crate) const R_DECODE_BAR: usize = 41;
pub(crate) const R_TABLE_BAR: usize = 42;
/// Wave 17A (`VICTORY_VK_W17A_OPT`): title build calls (ops) folded into
/// the pending batch of the one before (`vklist::Side::record_rt_op`), and
/// the batches recorded (each one `execute_op`: one `external`, one build
/// call a run of BLASes); `ops` counts batches with the switch on.
pub(crate) const R_W17_MERGED: usize = 43;
pub(crate) const R_W17_BATCHES: usize = 44;
/// Wave 17A: title ops seen by the merge (folded or not, copies included).
pub(crate) const R_W17_OPS_IN: usize = 45;
/// Triangle geometries built whose descriptor names a `Transform3x4`
/// (counted with `VICTORY_VK_RT_TRANSFORM` off too: does the title use
/// them?); of those, with the switch on, the matrices read where they are
/// (`direct`), copied into the build's scratch (`staged`), and unreadable or
/// not finite (the geometry left inactive, `missing`).
pub(crate) const R_TX_SEEN: usize = 46;
pub(crate) const R_TX_DIRECT: usize = 47;
pub(crate) const R_TX_STAGED: usize = 48;
pub(crate) const R_TX_MISSING: usize = 49;
/// Triangle geometries with the winding-flip bit (bit 15 of the vertex
/// stride) on an indexed geometry that is not a meshlet one (where only the
/// meshlet decoder applies it).
pub(crate) const R_FLIP_NON_MESHLET: usize = 50;
/// GPU remap miss counters harvested in the 10 s window (see [`REMAP_STATS`]).
pub(crate) const R_REMAP_MISS: usize = 51;
pub(crate) const R_MASK_CLEARED: usize = 52;
pub(crate) const R_REMAP_NULL: usize = 53;
pub(crate) const R_ACTIVE_MISS: usize = 54;
/// Async static BLAS compaction: queried, compacted, bytes saved (10 s).
pub(crate) const R_COMPACT_QUERIED: usize = 55;
pub(crate) const R_COMPACT_DONE: usize = 56;
pub(crate) const R_COMPACT_SAVED_B: usize = 57;
/// LRU-evicted BLASes an instance named (queued to be built again) and
/// those built again from their recipes (`recipes`).
pub(crate) const R_NAMED_AFTER_EVICT: usize = 58;
pub(crate) const R_REBUILT_AFTER_EVICT: usize = 59;
/// `DecodeCache` hits served directly from a verified `HYBRID_B` `FINAL`
/// page-generation stamp (zero `VirtualQuery`, zero host read, zero hash).
pub(crate) const R_DECODE_FINAL_HIT: usize = 60;
/// `readable_len` / decode checks answered lock-free from `HYBRID_B` slab
/// metadata (zero `VirtualQuery`).
pub(crate) const R_VQ_HYBRID: usize = 61;
/// `finals_decommit`ed `HYBRID_B` ranges synchronously rehydrated from sparse
/// VRAM on `DecodeCache` miss or direct decode.
pub(crate) const R_HYBRID_REHYDRATE: usize = 62;
pub(super) const R_N: usize = 63;

/// Cumulative bytes reclaimed by async static BLAS compaction.
pub(super) static COMPACT_SAVED_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Copies dropped: their original was replaced or written meanwhile
/// (`finish_moves`).
pub(super) static MOVES_DROPPED: AtomicU64 = AtomicU64::new(0);
/// Map entries switched to a defrag clone (`finish_moves`).
pub(super) static DEFRAG_SWAPPED: AtomicU64 = AtomicU64::new(0);

/// [`R_VB_CLASS`]'s slot of a vertex buffer's home class (`None`: it did
/// not resolve).
#[cfg(windows)]
pub(crate) fn vb_class_slot(class: Option<victory_mem::Class>) -> usize {
    match class {
        Some(victory_mem::Class::InPlace) => 0,
        Some(victory_mem::Class::Section) => 1,
        Some(victory_mem::Class::CardArena) => 2,
        None => 3,
    }
}

pub(crate) fn rt10(i: usize, n: u64) {
    RT10[i].fetch_add(n, Ordering::Relaxed);
}

/// The builder's 10 s line (`vk RT: 10 s`), with hardware RT active only:
/// from `descriptor`'s 10 s split, beside it.
pub fn log_10s() {
    #[cfg(windows)]
    if let Some(m) = host::manager_if_made() {
        m.log_10s();
    }
    // Wave 16A audit (any vk run): the recorder's copies by site.
    #[cfg(windows)]
    if crate::backend::on() {
        crate::vk_tex::twin::log_copy_sites();
    }
}

/// Counts one event, and says the first of each power of two.
pub(super) fn count(i: usize, what: &str) {
    let n = STATS[i].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        if i == S_SKIPPED && n >= 128 {
            tracing::info!(
                count = n,
                blas_empty = SKIP_WHY[W_BLAS_EMPTY].load(Ordering::Relaxed),
                blas_inactive = SKIP_WHY[W_BLAS_INACTIVE].load(Ordering::Relaxed),
                blas_err = SKIP_WHY[W_BLAS_ERR].load(Ordering::Relaxed),
                tlas_empty = SKIP_WHY[W_TLAS_EMPTY].load(Ordering::Relaxed),
                tlas_resolve = SKIP_WHY[W_TLAS_RESOLVE].load(Ordering::Relaxed),
                tlas_err = SKIP_WHY[W_TLAS_ERR].load(Ordering::Relaxed),
                geom_aabb = SKIP_WHY[W_GEOM_AABB].load(Ordering::Relaxed),
                geom_vfmt16 = SKIP_WHY[W_GEOM_VFMT16].load(Ordering::Relaxed),
                geom_vfmt_other = SKIP_WHY[W_GEOM_VFMT_OTHER].load(Ordering::Relaxed),
                geom_ifmt53 = SKIP_WHY[W_GEOM_IFMT53].load(Ordering::Relaxed),
                geom_ifmt_other = SKIP_WHY[W_GEOM_IFMT_OTHER].load(Ordering::Relaxed),
                geom_resolve = SKIP_WHY[W_GEOM_RESOLVE].load(Ordering::Relaxed),
                "vk RT: {what}"
            );
        } else {
            tracing::info!(count = n, "vk RT: {what}");
        }
    }
}
