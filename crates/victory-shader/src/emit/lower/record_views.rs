//! `VICTORY_RECORD_VIEWS=1` (off by default; part of the shader cache's
//! key; with `VICTORY_SLOT_VIEW=1`): R2 option (d), D1
//! (cpath/R2-OPTION-D.md). A view read through a table is found by its
//! record on the card (views picked from the heap at an index the code
//! computes stay SLOT_VIEW's):
//!
//! - a slot at or past [`crate::emit::RECORD_DYNAMIC_BASE`] is a host slot
//!   as it is (`slot - base`): a table the host made in dynamic slots;
//! - else the title slot's record is read from the bound view heap's title
//!   memory on the card (root SRV [`crate::emit::shader::SLOT_RECORDS`],
//!   pushed at each submission's start), its dwords 1-2 (`i`, `g`) are
//!   hashed to their group of the record map (root SRV
//!   [`crate::emit::SLOT_RECORD_MAP`]), and the entry of the bucket whose
//!   key matches is the host index;
//! - a record not of ours, or one the map does not hold (its group was
//!   full, or the push did not carry it), reads SLOT_VIEW's table at the
//!   slot, as `VICTORY_SLOT_VIEW=1` alone does.
//!
//! The map is the host's (`descriptor::host::record_map`): an entry is in
//! it from when the heap sync made it until its grave is done, so a
//! submission finds every record the title wrote before it, wherever the
//! title copied it, with no host work by slot.
//!
//! `VICTORY_RECORD_VIEWS_VERIFY=1`: the index used is SLOT_VIEW's (the
//! picture as with `VICTORY_SLOT_VIEW=1`), and each title-slot read adds to
//! the counters of root UAV [`crate::emit::SLOT_RECORD_VERIFY`] what the
//! map would have given, one atomic a read into its class: dword 0 found
//! and right, 1 found an entry made for another key (wrong), 2 found right
//! where the fallback's entry was made for another key (stale: what the
//! map fixes), 3 a record of ours the map missed, 4 not a record of ours.
//! Samplers are as before.

use super::{Attr, Bin, Lower, Tag, V, pred};
use crate::emit::{
    RECORD_DYNAMIC_BASE, RECORD_MAP_BUCKET, RECORD_MAP_GROUPS_LOG2, RECORD_MAP_KEYS_AT,
    RECORD_MAP_WAYS, RECORD_VIEW_TAG, SLOT_RECORD_MAP, SLOT_RECORD_VERIFY,
};

/// Whether views are found through the record map.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        TEST_ON.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_RECORD_VIEWS").is_some_and(|v| v == "1"))
    }
}

/// `VICTORY_RECORD_ROOTS=1` (with `VICTORY_SLOT_VIEW=1`; part of the cache's
/// key): review3 step 4 in one translation. A table's or heap-picked view of
/// the view list is read at its own host slot when the strides buffer's
/// generation table says it is live, else at SLOT_VIEW's (slice A: the host
/// fills the table or leaves it zero); a table's constant buffers are root
/// CBVs and its buffers read untyped root SRVs (slices K and P,
/// `lower/raw_cbv.rs`), whatever the host binds them to.
pub(crate) fn roots() -> bool {
    #[cfg(test)]
    {
        TEST_ROOTS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            super::slot_view::on()
                && std::env::var_os("VICTORY_RECORD_ROOTS").is_some_and(|v| v == "1")
        })
    }
}

/// Whether table and heap-picked views go through [`Lower::record_view`].
pub(crate) fn hooked() -> bool {
    on() || roots()
}

/// Whether the map is only verified (SLOT_VIEW's index used).
pub(crate) fn verify() -> bool {
    #[cfg(test)]
    {
        TEST_VERIFY.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_RECORD_VIEWS_VERIFY").is_some_and(|v| v == "1")
        })
    }
}

#[cfg(test)]
thread_local! {
    /// The switches in this test thread (off unless a test sets them).
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static TEST_VERIFY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Slice 0 of review3 step 4 (cost only, tests): a table's title slot
    /// is read by its record's host index (`record_index`: dword 3, the
    /// generation checked, else the null slot), with no SLOT_VIEW table and
    /// no record map.
    pub(crate) static TEST_INDEX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// With `TEST_INDEX`: a record whose index fails its generation reads
    /// SLOT_VIEW's table (one shader set for slice A's host switch on and off).
    pub(crate) static TEST_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `VICTORY_RECORD_ROOTS` in this test thread.
    pub(crate) static TEST_ROOTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Lookups emitted in this test thread: at a table's user-data address
    /// (in the entry block), at a load's own address (fetched ones apart).
    pub(crate) static LOOKUPS: std::cell::Cell<[u32; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// The entry a lookup that found nothing gives.
const MISS: u32 = u32::MAX;

impl Lower<'_> {
    /// Three dwords at byte `byte` of the raw root SRV `h`.
    fn load3(&mut self, h: V, byte: V) -> [V; 3] {
        let [a, b, c, _] = self.load_n(h, byte, 7);
        [a, b, c]
    }

    /// Four dwords at byte `byte` of the raw root SRV `h`.
    fn load4(&mut self, h: V, byte: V) -> [V; 4] {
        self.load_n(h, byte, 15)
    }

    /// The dwords `mask` names at byte `byte` of the raw root SRV `h`
    /// (the others undefined).
    fn load_n(&mut self, h: V, byte: V, mask: u8) -> [V; 4] {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(mask);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        [0, 1, 2, 3].map(|k| {
            let f = self.s.m.extract(c, r, k);
            self.as_int(f)
        })
    }

    /// The host index of the view at slot `slot` (title or dynamic) of the
    /// bound view heap, through the record map (module note).
    pub(super) fn record_view(&mut self, slot: V, site: u8) -> V {
        #[cfg(test)]
        if site == super::slot_view::FETCHED {
            LOOKUPS.with(|n| {
                let mut v = n.get();
                v[2] += 1;
                n.set(v);
            });
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // A table in dynamic slots: the host slot as it is.
        let base = k(self, RECORD_DYNAMIC_BASE);
        let dynamic = self.s.m.cmp(c, pred::IUGE, slot, base);
        let host_dynamic = self.s.m.bin(c, Bin::Sub, slot, base);
        // A dynamic slot reads title slot 0's record and table dword, unused
        // (not one past the ends of either).
        let zero = k(self, 0);
        let slot = self.s.m.select(c, dynamic, zero, slot);
        #[cfg(test)]
        if TEST_INDEX.with(std::cell::Cell::get) {
            let mut found = self.record_index(slot);
            if TEST_FALLBACK.with(std::cell::Cell::get) {
                let fallback = self.slot_view(slot, site);
                let miss = k(self, u32::MAX);
                let missed = self.s.m.cmp(c, pred::EQ, found, miss);
                found = self.s.m.select(c, missed, fallback, found);
            }
            let v = self.s.m.select(c, dynamic, host_dynamic, found);
            self.s.slot_viewed.insert(v);
            return v;
        }
        // SLOT_VIEW's index, for records the map does not hold.
        let fallback = self.slot_view(slot, site);
        // The title slot's record (clamped to the records the copy holds).
        let limit = crate::emit::shader::view_heap_limit();
        let last = k(
            self,
            if limit == 0 {
                crate::emit::shader::SLOT_STRIDES_COUNT - 1
            } else {
                limit
            },
        );
        let title = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(title, Tag::Clamp);
        let five = k(self, 5);
        let byte = self.s.m.bin(c, Bin::Shl, title, five);
        let records = self.s.root_srv_handle(crate::emit::shader::SLOT_RECORDS);
        let [tag, i, g] = self.load3(records, byte);
        if roots() && !on() {
            let found = self.view_index(tag, i, g, fallback);
            let v = self.s.m.select(c, dynamic, host_dynamic, found);
            self.s.slot_viewed.insert(v);
            return v;
        }
        // Its group (`crate::emit::record_map_group`).
        let golden = k(self, 0x9E37_79B1);
        let h = self.s.m.bin(c, Bin::Mul, g, golden);
        let h = self.s.m.bin(c, Bin::Xor, i, h);
        let mix = k(self, 0x85EB_CA6B);
        let h = self.s.m.bin(c, Bin::Mul, h, mix);
        let shift = k(self, 32 - RECORD_MAP_GROUPS_LOG2);
        let group = self.s.m.bin(c, Bin::LShr, h, shift);
        let line = k(self, (RECORD_MAP_WAYS * RECORD_MAP_BUCKET).trailing_zeros());
        let at = self.s.m.bin(c, Bin::Shl, group, line);
        // The group's keys (two loads) and entries (one): the entry of the
        // bucket whose key matches (`crate::emit::record_map_word`).
        let map = self.s.root_srv_handle(SLOT_RECORD_MAP);
        let sixteen = k(self, 16);
        let thirty_two = k(self, 32);
        let at2 = self.s.m.bin(c, Bin::Add, at, sixteen);
        let at3 = self.s.m.bin(c, Bin::Add, at, thirty_two);
        let [i0, g0, i1, g1] = self.load4(map, at);
        let [i2, g2, i3, g3] = self.load4(map, at2);
        let entries = self.load4(map, at3);
        let mut found = k(self, MISS);
        for (w, (bi, bg)) in [(i0, g0), (i1, g1), (i2, g2), (i3, g3)]
            .into_iter()
            .enumerate()
            .rev()
        {
            let si = self.s.m.cmp(c, pred::EQ, bi, i);
            let sg = self.s.m.cmp(c, pred::EQ, bg, g);
            let same = self.s.m.bin(c, Bin::And, si, sg);
            found = self.s.m.select(c, same, entries[w], found);
        }
        let _ = RECORD_MAP_BUCKET;
        let ours_tag = k(self, RECORD_VIEW_TAG);
        let ours = self.s.m.cmp(c, pred::EQ, tag, ours_tag);
        let miss = k(self, MISS);
        let held = self.s.m.cmp(c, pred::NE, found, miss);
        let hit = self.s.m.bin(c, Bin::And, ours, held);
        let resolved = self.s.m.select(c, hit, found, fallback);
        let used = if verify() {
            self.record_view_counts(dynamic, hit, ours, found, fallback, i, g);
            fallback
        } else {
            resolved
        };
        let v = self.s.m.select(c, dynamic, host_dynamic, used);
        self.s.slot_viewed.insert(v);
        v
    }

    /// `VICTORY_RECORD_ROOTS` (slice A): the host slot of the view the record
    /// `[tag, i, g]` names, if it is one of the view list's (kind 0, index
    /// below [`crate::emit::shader::RECORD_VIEW_SLOTS`]) whose generation the
    /// host's table holds; else `fallback` (SLOT_VIEW's). Both dwords are the
    /// API's own record write: nothing is written into title memory.
    fn view_index(&mut self, tag: V, i: V, g: V, fallback: V) -> V {
        use crate::emit::shader::{
            RECORD_GEN_AT, RECORD_VIEW_BASE_AT, RECORD_VIEW_SLOTS, SLOT_STRIDES,
        };
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let ours_tag = k(self, RECORD_VIEW_TAG);
        let ours = self.s.m.cmp(c, pred::EQ, tag, ours_tag);
        let thirty = k(self, 30);
        let kind = self.s.m.bin(c, Bin::LShr, g, thirty);
        let zero = k(self, 0);
        let listed = self.s.m.cmp(c, pred::EQ, kind, zero);
        let slots = k(self, RECORD_VIEW_SLOTS);
        let small = self.s.m.cmp(c, pred::IULT, i, slots);
        let at = self.s.m.select(c, small, i, zero);
        let two = k(self, 2);
        let gbyte = self.s.m.bin(c, Bin::Shl, at, two);
        let gen_at = k(self, RECORD_GEN_AT);
        let gbyte = self.s.m.bin(c, Bin::Add, gbyte, gen_at);
        let strides = self.s.root_srv_handle(SLOT_STRIDES);
        let [lives, _, _, _] = self.load_n(strides, gbyte, 1);
        let base_at = k(self, RECORD_VIEW_BASE_AT);
        let [base, _, _, _] = self.load_n(strides, base_at, 1);
        let same = self.s.m.cmp(c, pred::EQ, lives, g);
        let ok = self.s.m.bin(c, Bin::And, ours, listed);
        let ok = self.s.m.bin(c, Bin::And, ok, small);
        let ok = self.s.m.bin(c, Bin::And, ok, same);
        let host = self.s.m.bin(c, Bin::Add, base, i);
        self.s.m.select(c, ok, host, fallback)
    }

    /// `VICTORY_RECORD_VIEWS_VERIFY`: the counters of one title-slot read
    /// (module note), added in [`crate::emit::SLOT_RECORD_VERIFY`].
    #[allow(clippy::too_many_arguments)]
    fn record_view_counts(
        &mut self,
        dynamic: V,
        hit: V,
        ours: V,
        found: V,
        fallback: V,
        i: V,
        g: V,
    ) {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let map = self.s.root_srv_handle(SLOT_RECORD_MAP);
        // The key the entry at host index `e` was made for (clamped to
        // the table; the null index reads its last pair, never a key).
        let key_of = |l: &mut Self, e: V| -> (V, V) {
            let last = k(l, (1 << 21) - 1);
            let i32t = l.s.t.i32;
            let e =
                l.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[e, last]);
            l.s.m.tag(e, Tag::Clamp);
            let three = k(l, 3);
            let byte = l.s.m.bin(c, Bin::Shl, e, three);
            let keys = k(l, RECORD_MAP_KEYS_AT);
            let byte = l.s.m.bin(c, Bin::Add, byte, keys);
            let [ki, kg, _] = l.load3(map, byte);
            (ki, kg)
        };
        let is_key = |l: &mut Self, (ki, kg): (V, V)| -> V {
            let si = l.s.m.cmp(c, pred::EQ, ki, i);
            let sg = l.s.m.cmp(c, pred::EQ, kg, g);
            l.s.m.bin(c, Bin::And, si, sg)
        };
        let found_key = key_of(self, found);
        let found_right = is_key(self, found_key);
        let fallback_key = key_of(self, fallback);
        let fallback_right = is_key(self, fallback_key);
        // One count a read, by class (exclusive): 0 found and right, 1
        // found wrong, 2 found right where the fallback was stale, 3 a
        // record of ours missed, 4 not a record of ours; a dynamic slot
        // adds nothing.
        let t = self.s.m.bool(true);
        let title = self.s.m.bin(c, Bin::Xor, dynamic, t);
        let mut class = k(self, 4);
        let missed = k(self, 3);
        class = self.s.m.select(c, ours, missed, class);
        let stale = k(self, 2);
        let right = k(self, 0);
        let fine = self.s.m.select(c, fallback_right, right, stale);
        let wrong = k(self, 1);
        let found_class = self.s.m.select(c, found_right, fine, wrong);
        class = self.s.m.select(c, hit, found_class, class);
        let two = k(self, 2);
        let byte = self.s.m.bin(c, Bin::Shl, class, two);
        let (one, zero) = (k(self, 1), k(self, 0));
        let value = self.s.m.select(c, title, one, zero);
        let uav = self.s.root_uav_handle(SLOT_RECORD_VERIFY);
        let iu = self.s.m.undef(self.s.t.i32);
        let add = k(self, 0);
        let i32t = self.s.t.i32;
        self.s.op(
            c,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32t,
            78,
            &[uav, add, byte, iu, iu, value],
        );
    }
}
