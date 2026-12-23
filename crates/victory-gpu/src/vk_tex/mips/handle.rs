//! What a handle is, and what the title asks for with one.

use super::*;

// ---- handles ---------------------------------------------------------------

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle.
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

pub(super) const INDEX_BITS: u32 = 24;
const RECORD_MASK: u64 = (1 << (INDEX_BITS + 16)) - 1;

pub(super) fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

/// The index and generation of `value`, if it has a handle's shape.
pub(super) fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some((
        (value & ((1 << INDEX_BITS) - 1)) as u32,
        (value >> INDEX_BITS) as u16,
    ))
}

/// What a handle stands for (LARP's kinds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for (LARP's `Range`).
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key.
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// views carry it (device 0x230's resource words).
    pub desc: [u32; 14],
    /// The first title level the range holds once its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level ([`cpu_image`]).
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted to
    /// start at `first` (the title's cube view of a whole range).
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]).
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's image: its content and its first level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Name {
    pub(super) path: u32,
    pub(super) index: u32,
    pub(super) first: u32,
}

/// A loaded texture at its place (LARP's `Loaded`).
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (a name for the diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, and their size.
    pub memory: usize,
    pub size: u64,
    /// The prefix the title's CPU row reader can address.
    pub row_prefix_len: usize,
}

/// A plain image of a texture's level: tight rows (of blocks for a block
/// compressed format), slices in order (LARP's `CpuImage`).
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's) or
    /// slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks), and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}
