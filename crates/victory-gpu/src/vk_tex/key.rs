//! What a texture is looked up by.

// ---- keys -----------------------------------------------------------------

/// What a texture is looked up by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TexKey {
    /// R01 / R03: the resource object (its address, as `PLACED_TEXTURES`
    /// stores resources).
    Resource(usize),
    /// R04: a texture the title placed at an address, by address and
    /// description words ([`placed_key`]).
    Placed { address: u64, desc: [u32; 14] },
    /// A streamed texture under a handle of the engine hooks
    /// ([`mips`]: a mip handle, or a loaded texture's).
    Handle(u64),
}

/// The R04 key. Words 1 and 13 of the description are the filler of its
/// layout (what the title's stack held): zeroed, as `texture_at_asked` does,
/// unless `keep_filler` (`VICTORY_PLACED_FILLER=1`).
pub(crate) fn placed_key(address: u64, desc: &[u32; 14], keep_filler: bool) -> TexKey {
    let mut desc = *desc;
    if !keep_filler {
        desc[1] = 0;
        desc[13] = 0;
    }
    TexKey::Placed { address, desc }
}
