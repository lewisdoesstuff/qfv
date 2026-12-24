//! What a texture is looked up by.

// ---- keys -----------------------------------------------------------------

/// What a texture is looked up by.
///
/// The discriminant is part of the hash, which picks the lookup's shard and
/// the order a map of keys is walked in. `Handle`'s 2 dates from a third kind
/// of key between the two; it stays so that neither moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(isize)]
pub(crate) enum TexKey {
    /// R01 / R03 / R04: the resource object (its address, as
    /// `PLACED_TEXTURES` stores resources).
    Resource(usize) = 0,
    /// A streamed texture under a handle of the engine hooks
    /// ([`super::mips`]: a mip handle, or a loaded texture's).
    Handle(u64) = 2,
}
