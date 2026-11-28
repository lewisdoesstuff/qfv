//! `VICTORY_RECORD_VIEWS=1` (off by default; part of the shader cache's
//! key; with `VICTORY_SLOT_VIEW=1`): R2 option (d), D1
//! (cpath/R2-OPTION-D.md). A view read through a table, or picked from the
//! heap at an index the code computes, is found by its record on the card:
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
//! map would have given: dword 0 reads, 1 hits, 2 hits whose entry was made
//! for another key (wrong), 3 hits whose fallback entry was made for
//! another key (stale: what the map fixes), 4 records of ours the map
//! missed. Samplers are as before.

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
}

/// The entry a lookup that found nothing gives.
const MISS: u32 = u32::MAX;

impl Lower<'_> {
    /// Three dwords at byte `byte` of the raw root SRV `h`.
    fn load3(&mut self, h: V, byte: V) -> [V; 3] {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(7);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        [0, 1, 2].map(|k| {
            let f = self.s.m.extract(c, r, k);
            self.as_int(f)
        })
    }

    /// The host index of the view at slot `slot` (title or dynamic) of the
    /// bound view heap, through the record map (module note).
    pub(super) fn record_view(&mut self, slot: V, site: u8) -> V {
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
        // Its group (`crate::emit::record_map_group`).
        let golden = k(self, 0x9E37_79B1);
        let h = self.s.m.bin(c, Bin::Mul, g, golden);
        let h = self.s.m.bin(c, Bin::Xor, i, h);
        let sixteen = k(self, 16);
        let hs = self.s.m.bin(c, Bin::LShr, h, sixteen);
        let h = self.s.m.bin(c, Bin::Xor, h, hs);
        let mix = k(self, 0x85EB_CA6B);
        let h = self.s.m.bin(c, Bin::Mul, h, mix);
        let thirteen = k(self, 13);
        let hs = self.s.m.bin(c, Bin::LShr, h, thirteen);
        let h = self.s.m.bin(c, Bin::Xor, h, hs);
        let shift = k(self, 32 - RECORD_MAP_GROUPS_LOG2);
        let group = self.s.m.bin(c, Bin::LShr, h, shift);
        let line = k(self, (RECORD_MAP_WAYS * RECORD_MAP_BUCKET).trailing_zeros());
        let at = self.s.m.bin(c, Bin::Shl, group, line);
        // The group's buckets: the entry of the one whose key matches.
        let map = self.s.root_srv_handle(SLOT_RECORD_MAP);
        let mut found = k(self, MISS);
        for w in (0..RECORD_MAP_WAYS).rev() {
            let off = k(self, w * RECORD_MAP_BUCKET);
            let byte = self.s.m.bin(c, Bin::Add, at, off);
            let [bi, bg, be] = self.load3(map, byte);
            let si = self.s.m.cmp(c, pred::EQ, bi, i);
            let sg = self.s.m.cmp(c, pred::EQ, bg, g);
            let same = self.s.m.bin(c, Bin::And, si, sg);
            found = self.s.m.select(c, same, be, found);
        }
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
        let t = self.s.m.bool(true);
        let title = self.s.m.bin(c, Bin::Xor, dynamic, t);
        let wrong = self.s.m.bin(c, Bin::Xor, found_right, t);
        let stale = self.s.m.bin(c, Bin::Xor, fallback_right, t);
        let unheld = self.s.m.bin(c, Bin::Xor, hit, t);
        let counts = [
            title,
            self.s.m.bin(c, Bin::And, title, hit),
            {
                let w = self.s.m.bin(c, Bin::And, hit, wrong);
                self.s.m.bin(c, Bin::And, title, w)
            },
            {
                let s = self.s.m.bin(c, Bin::And, hit, found_right);
                let s = self.s.m.bin(c, Bin::And, s, stale);
                self.s.m.bin(c, Bin::And, title, s)
            },
            {
                let m = self.s.m.bin(c, Bin::And, ours, unheld);
                self.s.m.bin(c, Bin::And, title, m)
            },
        ];
        let uav = self.s.root_uav_handle(SLOT_RECORD_VERIFY);
        let iu = self.s.m.undef(self.s.t.i32);
        let add = k(self, 0);
        let (one, zero) = (k(self, 1), k(self, 0));
        let i32t = self.s.t.i32;
        for (n, flag) in counts.into_iter().enumerate() {
            let value = self.s.m.select(c, flag, one, zero);
            let byte = k(self, 4 * n as u32);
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
}
