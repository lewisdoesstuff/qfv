//! `VICTORY_SLOT_VIEW=1` (off by default; part of the shader cache's key):
//! a view the code picks from the view heap at an index it computes (root
//! type `ResourceHeap`) is found through the host's table of views by title
//! slot ([`crate::emit::shader::SLOT_VIEW_AT`] in the `SLOT_STRIDES` root
//! SRV) instead of at the title slot itself: the host keeps one descriptor
//! per distinct view, made once, and writes only the table's dword when the
//! title copies a record into a slot (structural review 11-27, item 2b-1;
//! design-2b-slot-lookup-2026-11-27.md). What the host index names (the
//! view's descriptor, its stride and title address in the same SRV) is read
//! at that index, so the stride and address tables are by host index too.
//! A table's views (root type `Table`) are found the same way: the host
//! gives a table of title slots their byte offset as before, and a table it
//! made in dynamic slots of its own an offset into a region of the table
//! that names those slots as they are. Samplers are as before.

use super::{Attr, Bin, Lower, Tag, V, pred};

/// Whether heap-picked views go through the host's table.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        TEST_ON.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_SLOT_VIEW").is_some_and(|v| v == "1"))
    }
}

/// Kinds of site [`Lower::slot_view`] reads the table for, for
/// [`keep`]: a view picked from the heap at a scalar index, one read
/// through a table, one each lane fetched with a global load.
pub(crate) const HEAP: u8 = 1;
pub(crate) const TABLE: u8 = 2;
pub(crate) const FETCHED: u8 = 4;

/// `VICTORY_SLOT_VIEW_KEEP` (diagnostic, a translation switch): at the
/// sites it names the table is read as with `VICTORY_SLOT_VIEW=1` (its
/// view declared, bound and loaded), but the index used is the title
/// slot, unless the value read is `u32::MAX`, which no entry is. `1`:
/// every site; else a comma list of `heap`, `table`, `fetched`. Tells a
/// wrong value read from the table from a fault of reading it at all, and
/// which kind of site reads it wrong (runs 558, 562).
pub(crate) fn keep(site: u8) -> bool {
    #[cfg(test)]
    {
        TEST_KEEP.with(std::cell::Cell::get) && site != 0
    }
    #[cfg(not(test))]
    {
        static MASK: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mask = *MASK.get_or_init(|| {
            let v = std::env::var("VICTORY_SLOT_VIEW_KEEP").unwrap_or_default();
            if v == "1" {
                return HEAP | TABLE | FETCHED;
            }
            v.split(',').fold(0, |m, w| {
                m | match w.trim() {
                    "heap" => HEAP,
                    "table" => TABLE,
                    "fetched" => FETCHED,
                    _ => 0,
                }
            })
        });
        mask & site != 0
    }
}

/// `VICTORY_SLOT_VIEW_NONUNIFORM=1` (diagnostic, a translation switch): a
/// heap index read from the table makes its handle with
/// `NonUniformResourceIndex`, as if each lane's read were its own. Runs
/// 558 (index = the read: no clouds or waves) and 574 (index = slot where
/// the read matched, else null: clouds and waves, posterised) differ only
/// in how the read is used, which a wave taking one lane's read for all
/// would explain.
pub(crate) fn nonuniform() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_SLOT_VIEW_NONUNIFORM").is_some_and(|v| v == "1")
        })
    }
}

/// `VICTORY_SLOT_VIEW_VERIFY` (diagnostic, a translation switch, for the
/// host's `VICTORY_SLOT_VIEW_IDENTITY=1`, whose table names each slot
/// itself): at the kinds of site it names (as [`keep`]) the index is the
/// title slot when the value read is that slot, and the null slot
/// (`u32::MAX`, clamped there) when it is not. A view gone where the
/// lookup read something else.
pub(crate) fn verify(site: u8) -> bool {
    #[cfg(test)]
    {
        let _ = site;
        false
    }
    #[cfg(not(test))]
    {
        static MASK: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mask = *MASK.get_or_init(|| {
            let v = std::env::var("VICTORY_SLOT_VIEW_VERIFY").unwrap_or_default();
            v.split(',').fold(0, |m, w| {
                m | match w.trim() {
                    "1" => HEAP | TABLE | FETCHED,
                    "heap" => HEAP,
                    "table" => TABLE,
                    "fetched" => FETCHED,
                    _ => 0,
                }
            })
        });
        mask & site != 0
    }
}

#[cfg(test)]
thread_local! {
    /// [`keep`] in this test thread.
    pub(crate) static TEST_KEEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// The switch in this test thread (off unless a test sets it).
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Lower<'_> {
    /// The host index of the view at title heap slot `slot`, read from the
    /// host's table in the current block: dword `slot` (clamped to the
    /// table) at [`crate::emit::shader::SLOT_VIEW_AT`].
    pub(super) fn slot_view(&mut self, slot: V, site: u8) -> V {
        let c = self.cur;
        let last = self.s.m.i32(crate::emit::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        // UMin: lanes that compute no index read inside the table too.
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let at = self.s.m.i32(crate::emit::shader::SLOT_VIEW_AT);
        let byte = self.s.m.bin(c, Bin::Add, byte, at);
        let h = self.s.root_srv_handle(crate::emit::shader::SLOT_STRIDES);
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
        let read = self.as_int(f);
        // (the index heap_handle receives: the read, or what is made of
        // it below)
        if verify(site) {
            let null = self.s.m.i32(u32::MAX);
            let same = self.s.m.cmp(c, pred::EQ, read, slot);
            let v = self.s.m.select(c, same, slot, null);
            self.s.slot_viewed.insert(v);
            return v;
        }
        if keep(site) {
            let never = self.s.m.i32(u32::MAX);
            let is = self.s.m.cmp(c, pred::EQ, read, never);
            let v = self.s.m.select(c, is, read, slot);
            self.s.slot_viewed.insert(v);
            return v;
        }
        self.s.slot_viewed.insert(read);
        read
    }
}
