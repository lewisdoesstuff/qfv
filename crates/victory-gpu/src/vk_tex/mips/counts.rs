//! The layer's counters, and the uses it refused.

use super::*;

/// Why a handle's use was refused (counted, said once a kind).
#[derive(Clone, Copy)]
pub(super) enum Premise {
    /// Not of a handle's shape, or never handed out.
    Unknown,
    /// Released.
    Stale,
    /// A mip call of a loaded handle, or the other way.
    OtherKind,
    /// A read or issue with no change open.
    NoChange,
    /// A level's bytes in no read whole, or a read past its range.
    Place,
    /// A read that failed, or a handle released with reads to land.
    Unlanded,
    /// A landing past its region, or of bytes landed already.
    Outside,
    /// An image the card did not make, or an item that failed.
    Card,
    /// A view or object of another description than the handle's.
    OtherDesc,
    /// A CPU reader's level not to be had.
    NotRead,
}

const PREMISES: usize = 10;
pub(super) static PREMISE_COUNT: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];
static PREMISE_SAID: [AtomicBool; PREMISES] = [const { AtomicBool::new(false) }; PREMISES];

pub(super) fn premise(kind: Premise, what: impl FnOnce() -> String) {
    let i = kind as usize;
    PREMISE_COUNT[i].fetch_add(1, Relaxed);
    if !PREMISE_SAID[i].swap(true, Relaxed) {
        tracing::warn!("mips: {}", what());
    }
}

// The counters of the periodic line.
pub(super) static HANDED: AtomicU64 = AtomicU64::new(0);
pub(super) static HANDED_LOADED: AtomicU64 = AtomicU64::new(0);
pub(super) static RELEASED: AtomicU64 = AtomicU64::new(0);
pub(super) static CHANGES: AtomicU64 = AtomicU64::new(0);
pub(super) static READS: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static READS_SAVED: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);
pub(super) static FOUND: AtomicU64 = AtomicU64::new(0);
pub(super) static KEPT_DROPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static SHOWS: AtomicU64 = AtomicU64::new(0);
pub(super) static ITEMS: AtomicU64 = AtomicU64::new(0);
pub(super) static UPLOADED_SUBS: AtomicU64 = AtomicU64::new(0);
pub(super) static RETRIES: AtomicU64 = AtomicU64::new(0);
/// Uses of a handle with no image yet ([`texture`]).
pub(super) static NULLS: AtomicU64 = AtomicU64::new(0);
/// Handles that took the image of the handle before them ([`succeed()`]).
pub(super) static INHERITED: AtomicU64 = AtomicU64::new(0);
/// Brand-new handles shown immediately from the kept store at `hand_out`.
pub(super) static FOUND_IMMEDIATE: AtomicU64 = AtomicU64::new(0);
/// `swap_levels` calls whose handle still had no shown image at swap-in.
pub(super) static SWAP_UNSHOWN: AtomicU64 = AtomicU64::new(0);

/// Bytes of streamed texture levels the title has had read into our memory
/// so far (`read_mb` of the periodic line, exact): the stats overlay's `TEX`
/// rate is the difference of two looks. One load.
pub(crate) fn read_bytes_total() -> u64 {
    READ_BYTES.load(Relaxed)
}
pub(super) static VIEWS: AtomicU64 = AtomicU64::new(0);
pub(super) static LEVEL_IMAGES: AtomicU64 = AtomicU64::new(0);
pub(super) static REGION_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static OBJECTS: AtomicU64 = AtomicU64::new(0);
pub(super) static LIVE: AtomicU32 = AtomicU32::new(0);
