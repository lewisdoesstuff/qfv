//! `VICTORY_RECORD_INDEX=1` (off by default; part of the shader cache's
//! key): C2 of the clean-slate review (cpath/C2-RECORD-INDEX.md). A view the
//! code picks from the view heap at an index it computes (root type
//! `ResourceHeap`, and per-lane fetched descriptors) is found by the host
//! index its 32-byte record carries: the title's record holds, besides our
//! tag and the view's own words (dwords 0-2), dword 3: the host index `h`
//! of the record's entry (the low
//! [`crate::emit::shader::RECORD_INDEX_BITS`]) and that entry's generation
//! `g` above it, written by the host's heap sync (one dword, so the host
//! sets it with one compare-and-swap of dwords 0-3 against the title's own
//! copies). The record is read from the bound view heap's title memory on
//! the card (root SRV [`crate::emit::shader::SLOT_RECORDS`]); `g` is
//! checked against the host's generation table
//! ([`crate::emit::shader::RECORD_GEN_AT`] in the strides SRV), so a record
//! whose entry is gone (or not ours at all, dword 3 zero) reads the null
//! slot. Unlike 2b-1 (`slot_view.rs`) the host keeps no table by title
//! slot: copying a record copies its index.
//!
//! Tables (root type `Table`) and samplers are as before (C2 step 2).

use super::{Attr, Bin, Lower, Tag, V, pred};

/// Whether heap-picked views are found by their record's host index.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        TEST_ON.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_RECORD_INDEX").is_some_and(|v| v == "1"))
    }
}

#[cfg(test)]
thread_local! {
    /// The switch in this test thread (off unless a test sets it).
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Lower<'_> {
    /// The host index of the view whose record is at title heap slot
    /// `slot` of the bound view heap, or `u32::MAX` (the null slot after
    /// the clamp every view index takes) when the record names none that
    /// lives: dword 3 of the record from the records SRV, its generation
    /// checked against the host's table.
    pub(super) fn record_index(&mut self, slot: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        // Records past the host heap's last slot are not copied: clamp to
        // the records the copy holds (the null slot's own record is zeros).
        let limit = crate::emit::shader::view_heap_limit();
        let last = self.s.m.i32(if limit == 0 {
            crate::emit::shader::SLOT_STRIDES_COUNT - 1
        } else {
            limit
        });
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let five = self.s.m.i32(5);
        let byte = self.s.m.bin(c, Bin::Shl, slot, five);
        let twelve = self.s.m.i32(12);
        let byte = self.s.m.bin(c, Bin::Add, byte, twelve);
        let records = self.s.root_srv_handle(crate::emit::shader::SLOT_RECORDS);
        let iu = self.s.m.undef(i32t);
        let one = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[records, byte, iu, one, align],
        );
        let word = self.s.m.extract(c, r, 0);
        let word = self.as_int(word);
        // The host index (below 2^20: inside the generation table and the
        // heap's clamp alike) and the generation above it.
        let mask = self
            .s
            .m
            .i32((1 << crate::emit::shader::RECORD_INDEX_BITS) - 1);
        let hc = self.s.m.bin(c, Bin::And, word, mask);
        let bits = self.s.m.i32(crate::emit::shader::RECORD_INDEX_BITS);
        let g = self.s.m.bin(c, Bin::LShr, word, bits);
        let two = self.s.m.i32(2);
        let gbyte = self.s.m.bin(c, Bin::Shl, hc, two);
        let at = self.s.m.i32(crate::emit::shader::RECORD_GEN_AT);
        let gbyte = self.s.m.bin(c, Bin::Add, gbyte, at);
        let strides = self.s.root_srv_handle(crate::emit::shader::SLOT_STRIDES);
        let lives = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[strides, gbyte, iu, one, align],
        );
        let lives = self.s.m.extract(c, lives, 0);
        let lives = self.as_int(lives);
        // Generation 0 is never given out, and the table's dword 0 is
        // u32::MAX, which no generation is: a zero dword 3 fails here.
        let same = self.s.m.cmp(c, pred::EQ, lives, g);
        let null = self.s.m.i32(u32::MAX);
        let v = self.s.m.select(c, same, hc, null);
        self.s.slot_viewed.insert(v);
        v
    }
}
