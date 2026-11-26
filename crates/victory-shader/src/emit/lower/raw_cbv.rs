//! Renderer port 5 (`VICTORY_PORT_CBV=1`, [`crate::emit::constants_raw`]): a
//! constant buffer a descriptor table names is read as raw bytes.
//!
//! Every table that holds a constant buffer a shader reads is made afresh for
//! the draw (`victory_gpu::draw`'s tables), and with the switch the host makes
//! each constant buffer there a raw view: on 16 bytes, where the title's bytes
//! lie in their copy, rather than a constant buffer view on 256 of a copy
//! filled at submission. So such a read must be a raw one through the same
//! slot. Root constant buffers and those picked from the heap by index stay
//! constant buffers (their slots and root views are made as before).

use super::*;

impl Lower<'_> {
    /// Whether the constant buffer `src` is read as raw bytes: the switch is
    /// on and each descriptor it can be is loaded from a table.
    pub(super) fn table_constants_raw(&self, src: &Source) -> bool {
        if !crate::emit::constants_raw() {
            return false;
        }
        let leaves = src.leaves();
        !leaves.is_empty()
            && leaves.iter().all(|leaf| match leaf {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| p.root == RootType::Table),
                _ => false,
            })
    }
}
