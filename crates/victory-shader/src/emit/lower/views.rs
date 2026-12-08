//! The title addresses of buffer views whose descriptors the code reads as data (to walk the
//! memory behind them: ray-tracing structures), from a table the host fills when it binds a
//! descriptor table, or from its table by heap slot for a view picked at an index the code
//! computes. Moved out of `lower.rs` unchanged (file size limit).

use super::{Attr, Bin, Lower, V};
use crate::native::{ResourceType, RootType};
use crate::resource::Site;

impl Lower<'_> {
    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    pub(super) fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use crate::emit::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// [`Self::view_address`], else [`Self::slot_address`] (a view picked at an index the
    /// code computes).
    pub(super) fn any_view_address(&mut self, site: Site) -> Option<(V, V)> {
        if let Some(x) = self.view_address(site) {
            return Some(x);
        }
        self.slot_address(site)
    }

    /// The title address of the buffer view descriptor load `site` reads, low and high
    /// dword, from the host's table by heap slot ([`crate::emit::shader::SLOT_ADDRESSES_AT`]): for
    /// a view in a table or the heap at an index the code computes, read in the current
    /// block. None for a load [`Self::heap_index`] cannot place.
    pub(super) fn slot_address(&mut self, site: Site) -> Option<(V, V)> {
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if !matches!(rp.root, RootType::Table | RootType::ResourceHeap) {
            return None;
        }
        let index = self.heap_index(site, 0, false).ok()?;
        let c = self.cur;
        let last = self.s.m.i32(crate::emit::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        let three = self.s.m.i32(3);
        let byte = self.s.m.bin(c, Bin::Shl, slot, three);
        let at = self.s.m.i32(crate::emit::shader::SLOT_ADDRESSES_AT);
        let byte = self.s.m.bin(c, Bin::Add, byte, at);
        // `VICTORY_VK_BINDLESS_VIEWS`: a view table entry's own address.
        let byte = self.bindless_table_byte(index, byte, crate::emit::shader::VT_REC_ADDR);
        let h = self.s.root_srv_handle(crate::emit::shader::SLOT_STRIDES);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(3);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        Some((self.as_int(lo), self.as_int(hi)))
    }
}
