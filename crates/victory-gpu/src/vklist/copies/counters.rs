//! What was recorded and skipped, and why.

use super::*;

// ---- counters ---------------------------------------------------------

/// Why a copy, clear, resolve or barrier was skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The recording is not open or failed earlier.
    NoRecording,
    /// A buffer range has no card home (or runs past it).
    Unresolved,
    /// A range, subresource or argument the call names is outside what it
    /// names, or missing.
    Bounds,
    /// The formats cannot be copied between as they are (`copy_format`):
    /// outside one view family, a footprint of another texel size,
    /// multi-plane depth, another sample count.
    Format,
    /// A footprint the card cannot take: a row pitch that is not whole texel
    /// blocks, an offset that is not a multiple of the texel block, a box
    /// that is not whole blocks.
    Alignment,
    /// The two sides are one range of one buffer or image.
    Overlap,
    /// No vk texture could be made.
    NoTexture,
    /// A combination of resource kinds a copy does not have.
    Kind,
    /// A resolve between sample counts it does not take.
    Samples,
    /// A clear of a handle with no view record.
    NoTarget,
    /// A clear of a format the card cannot render to.
    Unrenderable,
    /// Nothing to do: an empty extent, or rectangles that are all outside.
    Empty,
    /// A subresource the image does not hold (residency keeps levels
    /// `first_level..`): skipped.
    NotHeld,
}

const WHYS: usize = 13;
const WHY_NAMES: [&str; WHYS] = [
    "recording not open",
    "no card home for a buffer range",
    "outside what it names",
    "copy_format",
    "footprint alignment",
    "overlapping sides",
    "no vk texture",
    "resource kinds not copied",
    "resolve samples",
    "no view record to clear",
    "unrenderable format",
    "nothing to copy or clear",
    "level not held (residency)",
];

/// What was recorded since the process began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Barriers handed to the recorder (a call's barriers are one memory
    /// barrier there).
    pub barriers: u64,
    /// Enhanced barrier groups, each recorded as one global barrier.
    pub coarse_barriers: u64,
    /// Calls that named a buffer, so got one unordered access barrier.
    pub buffer_barriers: u64,
    /// Barriers of a type this build does not know (left out).
    pub unknown_barriers: u64,
    /// Buffer to buffer copies (`CopyBufferRegion`, `CopyMemoryToMemoryX`,
    /// `CopyResource` of buffers).
    pub buffer_copies: u64,
    /// Texture to texture copies, whole resources or regions.
    pub texture_copies: u64,
    /// Footprints in buffers copied into textures.
    pub uploads: u64,
    /// Textures copied into footprints in buffers (read backs).
    pub readbacks: u64,
    /// Resolves.
    pub resolves: u64,
    /// Render target clears.
    pub color_clears: u64,
    /// Depth and stencil clears.
    pub depth_clears: u64,
    /// Skipped, by [`Why`].
    pub skipped: [u64; WHYS],
}

#[derive(Clone, Copy)]
pub(super) enum K {
    Barriers,
    Coarse,
    BufferBarriers,
    UnknownBarriers,
    BufferCopies,
    TextureCopies,
    Uploads,
    Readbacks,
    Resolves,
    ColorClears,
    DepthClears,
    /// r1z2 depth-plane copies between formats through device-local scratch
    /// (`VICTORY_VK_TRIP_VRAM`) and through host staging.
    TripsVram,
    TripsStaged,
    /// Buffer copies whose two sides overlap in one card buffer: moved
    /// through the trip buffer (memmove), and those of one range onto
    /// itself (nothing to do).
    OverlapMoves,
    OverlapSame,
}
const KINDS: usize = K::OverlapSame as usize + 1;

/// `VICTORY_VK_TRIP_VRAM` (default on; `=0` host staging): a depth or
/// stencil plane copied between two formats (r1z2) goes through the
/// recording's device-local trip buffer ([`victory_vk::list::Recorder::
/// trip_buffer`]) with a transfer-to-transfer barrier between its two
/// halves, instead of host-cached staging (system memory: run 1787's card
/// time, ~17 such copies a frame, ~63 us a half over the bus) and a coarse
/// barrier. The same commands and bytes; the title's barriers order the
/// images as for a direct copy.
pub(super) fn trip_vram_on() -> bool {
    crate::toggled!("VICTORY_VK_TRIP_VRAM", on)
}

/// The buffer (and offset in it) a copy between formats goes through.
pub(super) struct TripThrough {
    pub(super) buffer: vk::Buffer,
    pub(super) offset: u64,
}

pub(super) static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static SKIPPED: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];

pub(super) fn count(which: K, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

/// Counts a skip and says it the first time, per reason.
pub(super) fn skip(why: Why, what: &str) {
    SKIPPED[why as usize].fetch_add(1, Relaxed);
    static SAID: [AtomicBool; WHYS] = [const { AtomicBool::new(false) }; WHYS];
    if !SAID[why as usize].swap(true, Relaxed) {
        tracing::warn!(
            reason = WHY_NAMES[why as usize],
            what,
            "vk: a copy, clear, resolve or barrier is skipped (said once per reason)"
        );
    }
}

/// Mirror fix (12-19, run 2420: one `CopyResource` a frame skipped as
/// "overlapping sides" from the mirror's first frame on): says an overlapping
/// copy's sides, the first [`OVERLAP_SAID`] times.
pub(super) fn say_overlap(what: std::fmt::Arguments<'_>) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < OVERLAP_SAID {
        tracing::warn!(
            frame = crate::frame::current(),
            "vk: an overlapping copy: {what}"
        );
    }
}
const OVERLAP_SAID: u64 = 8;

/// The counters.
pub(crate) fn counts() -> Counts {
    let c = |k: K| COUNTS[k as usize].load(Relaxed);
    Counts {
        barriers: c(K::Barriers),
        coarse_barriers: c(K::Coarse),
        buffer_barriers: c(K::BufferBarriers),
        unknown_barriers: c(K::UnknownBarriers),
        buffer_copies: c(K::BufferCopies),
        texture_copies: c(K::TextureCopies),
        uploads: c(K::Uploads),
        readbacks: c(K::Readbacks),
        resolves: c(K::Resolves),
        color_clears: c(K::ColorClears),
        depth_clears: c(K::DepthClears),
        skipped: std::array::from_fn(|i| SKIPPED[i].load(Relaxed)),
    }
}

/// The counters as a line, once per 600 frames.
pub(super) fn log_now() {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let bucket = crate::frame::current() / 600;
    if bucket == 0 || LOGGED.fetch_max(bucket, Relaxed) >= bucket {
        return;
    }
    let n = counts();
    tracing::info!(
        barriers = n.barriers,
        coarse_barriers = n.coarse_barriers,
        buffer_barriers = n.buffer_barriers,
        unknown_barriers = n.unknown_barriers,
        buffer_copies = n.buffer_copies,
        texture_copies = n.texture_copies,
        uploads = n.uploads,
        readbacks = n.readbacks,
        resolves = n.resolves,
        color_clears = n.color_clears,
        depth_clears = n.depth_clears,
        trips_vram = COUNTS[K::TripsVram as usize].load(Relaxed),
        trips_staged = COUNTS[K::TripsStaged as usize].load(Relaxed),
        overlap_moves = COUNTS[K::OverlapMoves as usize].load(Relaxed),
        overlap_same = COUNTS[K::OverlapSame as usize].load(Relaxed),
        held_depth_clears = ?super::super::held_clear::counts(),
        skipped = ?n.skipped,
        "vk copies, clears and barriers (per 600 frames)"
    );
}
