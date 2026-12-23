//! A short list kept in place, for operands: most instructions have few.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Deref, DerefMut};

/// Up to `N` items in place, more on the heap.
#[derive(Clone)]
pub enum Small<T, const N: usize> {
    Here(u8, [T; N]),
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> Small<T, N> {
    pub fn new() -> Self {
        Small::Here(0, [T::default(); N])
    }

    pub fn push(&mut self, x: T) {
        match self {
            Small::Here(n, items) if usize::from(*n) < N => {
                items[usize::from(*n)] = x;
                *n += 1;
            }
            Small::Here(_, items) => {
                let mut v = Vec::with_capacity(N * 2 + 2);
                v.extend_from_slice(items);
                v.push(x);
                *self = Small::Heap(v);
            }
            Small::Heap(v) => v.push(x),
        }
    }

    pub fn remove(&mut self, k: usize) -> T {
        match self {
            Small::Here(n, items) => {
                let x = items[..usize::from(*n)][k];
                items.copy_within(k + 1..usize::from(*n), k);
                *n -= 1;
                x
            }
            Small::Heap(v) => v.remove(k),
        }
    }
}

impl<T: Copy + Default, const N: usize> Default for Small<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> From<&[T]> for Small<T, N> {
    fn from(s: &[T]) -> Self {
        if s.len() <= N {
            let mut items = [T::default(); N];
            items[..s.len()].copy_from_slice(s);
            Small::Here(s.len() as u8, items)
        } else {
            Small::Heap(s.to_vec())
        }
    }
}

impl<T: Copy + Default, const N: usize> FromIterator<T> for Small<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut s = Self::new();
        for x in iter {
            s.push(x);
        }
        s
    }
}

impl<T, const N: usize> Deref for Small<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Small::Here(n, items) => &items[..usize::from(*n)],
            Small::Heap(v) => v,
        }
    }
}

impl<T, const N: usize> DerefMut for Small<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Small::Here(n, items) => &mut items[..usize::from(*n)],
            Small::Heap(v) => v,
        }
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Small<T, N> {
    fn eq(&self, o: &Self) -> bool {
        **self == **o
    }
}
impl<T: Eq, const N: usize> Eq for Small<T, N> {}
impl<T: Hash, const N: usize> Hash for Small<T, N> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (**self).hash(h)
    }
}
impl<T: fmt::Debug, const N: usize> fmt::Debug for Small<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_past_its_place_and_shrinks() {
        let mut s: Small<u32, 2> = Small::new();
        for i in 0..5 {
            s.push(i);
        }
        assert_eq!(&s[..], &[0, 1, 2, 3, 4]);
        assert_eq!(s.remove(1), 1);
        assert_eq!(&s[..], &[0, 2, 3, 4]);
        let mut h: Small<u32, 4> = Small::from(&[7, 8, 9][..]);
        assert_eq!(h.remove(0), 7);
        assert_eq!(&h[..], &[8, 9]);
        // Equal and hashed alike wherever the items are.
        let heap = Small::<u32, 4>::Heap(vec![8, 9]);
        assert_eq!(h, heap);
        let hash = |s: &Small<u32, 4>| {
            let mut d = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut d);
            d.finish()
        };
        assert_eq!(hash(&h), hash(&heap));
    }
}

/// A map for small keys that hashes them by one multiplication a word: the passes ask often, and
/// nobody chooses the keys against them.
pub type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<Fast>>;

#[derive(Default)]
pub struct Fast(u64);

impl Fast {
    fn word(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl Hasher for Fast {
    fn finish(&self) -> u64 {
        // (the map takes the low bits for the place and the high ones for the tag)
        self.0 ^ self.0 >> 32
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0; 8];
            w[..c.len()].copy_from_slice(c);
            self.word(u64::from_le_bytes(w));
        }
    }
    fn write_u8(&mut self, x: u8) {
        self.word(u64::from(x));
    }
    fn write_u32(&mut self, x: u32) {
        self.word(u64::from(x));
    }
    fn write_u64(&mut self, x: u64) {
        self.word(x);
    }
    fn write_usize(&mut self, x: usize) {
        self.word(x as u64);
    }
}
