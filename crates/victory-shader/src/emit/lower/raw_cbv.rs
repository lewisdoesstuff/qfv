//! Renderer port 5 (`VICTORY_PORT_CBV`): the constant buffers descriptor tables
//! name, which the host makes afresh for each draw (`victory_gpu::draw`'s
//! tables).
//!
//! - `1` ([`crate::emit::constants_raw`]): read as raw bytes. The host makes
//!   each constant buffer there a raw view, on 16 bytes where the title's
//!   bytes lie in their copy, rather than a constant buffer view on 256 of a
//!   copy filled at submission. Run 339: ~9 ms more of the card a frame (a
//!   raw load misses NVIDIA's constant cache).
//! - `aligned` ([`crate::emit::constants_aligned`]): read as constant buffers
//!   still, the host's view made on 256 bytes below the title's address; the
//!   shader adds the 16-byte rows it starts early by, which the host keeps per
//!   slot in the root SRV `t<SLOT_CBV_ROWS>`.
//!
//! Root constant buffers and those picked from the heap by index are made and
//! read as before.

use super::*;

impl Lower<'_> {
    /// Whether each descriptor `src` can be is loaded from a table.
    fn table_sourced(&self, src: &Source) -> bool {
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

    /// Whether the constant buffer `src` is read as raw bytes
    /// (`VICTORY_PORT_CBV=1`, a table's).
    pub(super) fn table_constants_raw(&self, src: &Source) -> bool {
        crate::emit::constants_raw() && self.table_sourced(src)
    }

    /// `VICTORY_PORT_CBV=aligned`: the 16-byte rows the host's view of the
    /// table constant buffer `src` starts before its bytes (a dword read from
    /// `t<SLOT_CBV_ROWS>` at its heap index), or `None` (not a table's, or
    /// the switch off).
    pub(super) fn constant_rows(&mut self, src: &Source) -> Result<Option<V>, Why> {
        if !crate::emit::constants_aligned() || !self.table_sourced(src) {
            return Ok(None);
        }
        let slot = match src {
            Source::Phi { block, args } => self.descriptor_phi(*block, args, false, 8, None)?,
            _ => self.lane_heap_index(src, false)?,
        };
        let c = self.cur;
        // Inside the table whatever the index: a root view has no bounds.
        let last = self.s.m.i32(crate::emit::SLOT_CBV_ROWS_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(crate::emit::SLOT_CBV_ROWS);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        Ok(Some(self.as_int(f)))
    }

    /// Byte address `a` moved on by `rows` 16-byte rows.
    pub(super) fn row_bytes(&mut self, a: V, rows: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let bytes = self.s.m.bin(c, Bin::Shl, rows, four);
        self.s.m.bin(c, Bin::Add, a, bytes)
    }
}
