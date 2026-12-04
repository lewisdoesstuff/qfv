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
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuild>;
pub type FxHashSet<T> = std::collections::HashSet<T, FxBuild>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_maps_store_and_find_small_keys() {
        let mut m: FxHashMap<(u32, u32), u64> = FxHashMap::default();
        for i in 0..10_000u32 {
            m.insert((i / 7, i), u64::from(i) * 3);
        }
        assert_eq!(m.len(), 10_000);
        for i in 0..10_000u32 {
            assert_eq!(m.get(&(i / 7, i)), Some(&(u64::from(i) * 3)));
        }
        assert!(!m.contains_key(&(0, 10_001)));
    }
}
