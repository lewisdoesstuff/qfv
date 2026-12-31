//! A fast, non-keyed hasher for the hot tables keyed by small integers
//! (main 12-04, WPR run 1298: SipHash in `PageTable::take_newly_named` and
//! the residency policy was ~3% of the process CPU). The keys are ids and
//! page numbers the title cannot choose freely, so no flooding resistance is
//! needed. The multiply-rotate of rustc's FxHasher.

use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut c = bytes.chunks_exact(8);
        for w in c.by_ref() {
            self.add(u64::from_le_bytes(w.try_into().unwrap_or([0; 8])));
        }
        for &b in c.remainder() {
            self.add(u64::from(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.add(i as u8 as u64);
    }
    #[inline]
    fn write_i16(&mut self, i: i16) {
        self.add(i as u16 as u64);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add(i as u32 as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
    #[inline]
    fn write_isize(&mut self, i: isize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuild>;
pub type FxHashSet<T> = std::collections::HashSet<T, FxBuild>;

/// `VICTORY_MEM_FX_TABLES` (default on; `=0`: SipHash as before): the guard
/// and ownership tables hash with [`FxHasher`]. Run 1676: their locks are
/// taken per page and per run by the submit thread's arm, judge, plan and
/// claim, and per fault by the title's threads; SipHash-1-3 on an 8-byte
/// page key is several times the Fx multiply, all of it inside those locks.
pub fn fx_tables_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_FX_TABLES").map_or(true, |v| v != "0"))
}

/// Builds [`FxHasher`]s, or std's SipHash with `VICTORY_MEM_FX_TABLES=0`
/// (decided per table, at its `default()`).
#[derive(Clone)]
pub struct SwitchBuild(Option<std::collections::hash_map::RandomState>);

impl Default for SwitchBuild {
    fn default() -> Self {
        SwitchBuild((!fx_tables_on()).then(std::collections::hash_map::RandomState::new))
    }
}

/// [`SwitchBuild`]'s hasher.
pub enum SwitchHasher {
    Fx(FxHasher),
    Sip(std::collections::hash_map::DefaultHasher),
}

impl std::hash::BuildHasher for SwitchBuild {
    type Hasher = SwitchHasher;
    #[inline]
    fn build_hasher(&self) -> SwitchHasher {
        match &self.0 {
            None => SwitchHasher::Fx(FxHasher::default()),
            Some(s) => SwitchHasher::Sip(s.build_hasher()),
        }
    }
}

impl Hasher for SwitchHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        match self {
            SwitchHasher::Fx(h) => h.write(bytes),
            SwitchHasher::Sip(h) => h.write(bytes),
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        match self {
            SwitchHasher::Fx(h) => h.write_u8(i),
            SwitchHasher::Sip(h) => h.write_u8(i),
        }
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        match self {
            SwitchHasher::Fx(h) => h.write_u16(i),
            SwitchHasher::Sip(h) => h.write_u16(i),
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        match self {
            SwitchHasher::Fx(h) => h.write_u32(i),
            SwitchHasher::Sip(h) => h.write_u32(i),
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        match self {
            SwitchHasher::Fx(h) => h.write_u64(i),
            SwitchHasher::Sip(h) => h.write_u64(i),
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        match self {
            SwitchHasher::Fx(h) => h.write_usize(i),
            SwitchHasher::Sip(h) => h.write_usize(i),
        }
    }
    #[inline]
    fn write_i8(&mut self, i: i8) {
        match self {
            SwitchHasher::Fx(h) => h.write_i8(i),
            SwitchHasher::Sip(h) => h.write_i8(i),
        }
    }
    #[inline]
    fn write_i16(&mut self, i: i16) {
        match self {
            SwitchHasher::Fx(h) => h.write_i16(i),
            SwitchHasher::Sip(h) => h.write_i16(i),
        }
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        match self {
            SwitchHasher::Fx(h) => h.write_i32(i),
            SwitchHasher::Sip(h) => h.write_i32(i),
        }
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        match self {
            SwitchHasher::Fx(h) => h.write_i64(i),
            SwitchHasher::Sip(h) => h.write_i64(i),
        }
    }
    #[inline]
    fn write_isize(&mut self, i: isize) {
        match self {
            SwitchHasher::Fx(h) => h.write_isize(i),
            SwitchHasher::Sip(h) => h.write_isize(i),
        }
    }
    #[inline]
    fn finish(&self) -> u64 {
        match self {
            SwitchHasher::Fx(h) => h.finish(),
            SwitchHasher::Sip(h) => h.finish(),
        }
    }
}

pub type SwitchHashMap<K, V> = std::collections::HashMap<K, V, SwitchBuild>;
pub type SwitchHashSet<T> = std::collections::HashSet<T, SwitchBuild>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_maps_store_and_find_small_keys() {
        let mut m: FxHashMap<(u32, u32), u64> = FxHashMap::default();
        for i in 0..1_000u32 {
            m.insert((i / 7, i), u64::from(i) * 3);
        }
        assert_eq!(m.len(), 1_000);
        for i in 0..1_000u32 {
            assert_eq!(m.get(&(i / 7, i)), Some(&(u64::from(i) * 3)));
        }
        assert!(!m.contains_key(&(0, 1_001)));
    }

    #[test]
    fn fx_signed_writes_and_high_bit_sharding_spread_aligned_keys() {
        let mut counts = [0usize; 64];
        for i in 0..6400usize {
            let mut h = FxHasher::default();
            h.write_isize(0);
            h.write_usize(0x1_0000_0000 + i * 0x100);
            counts[((h.finish() >> 24) as usize) & 63] += 1;
        }
        assert!(
            counts.iter().all(|&c| (80..=120).contains(&c)),
            "uneven shard distribution: {counts:?}"
        );
    }
}
