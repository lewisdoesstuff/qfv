//! `shadow::extent` without the tables' lock on the render workers' path
//! (WPR 1736 / uProf 1737 at `canal-pan`: `shadow::extent` was the top self
//! hotspot of 4 of the 5 title render workers, 11.95% L1 misses).
//!
//! The answer is the same as the walk of [`super::BUFFERS`] it replaces:
//! among the [`LOOK`] title buffers with the highest (start, resource) key at
//! or below `(address, usize::MAX)`, the first going down whose end is past
//! `address`, else none. It is read from a flat copy of the buffers' starts and
//! ends ([`Snap`]), rebuilt after the buffers change ([`super::BUFFERS_GEN`]):
//! a binary search in contiguous memory, no lock, no B-tree pointers. Each
//! answer also gives the whole range of addresses with that same answer, which
//! a thread keeps (both buffers found and misses: a root view outside every
//! title buffer was asked again on every draw).

/// How many buffers at or below the address the walk looks at.
pub(super) const LOOK: usize = 64;

/// The title buffers' extents at one count of [`super::BUFFERS_GEN`], in key
/// order ((start, resource)).
pub(super) struct Snap {
    /// The [`super::BUFFERS_GEN`] count the copy is of.
    pub(super) count: u64,
    starts: Vec<u64>,
    ends: Vec<u64>,
    /// `reach[i]`: the largest end among buffers `0..=i` (no buffer up to `i`
    /// holds an address at or past it).
    reach: Vec<u64>,
}

/// An answer of [`Snap::find`] and the addresses `[lo, hi)` that all have it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Found {
    pub(super) lo: u64,
    pub(super) hi: u64,
    /// (start, length) of the buffer, as `extent` gives it.
    pub(super) extent: Option<(u64, u64)>,
}

impl Snap {
    /// From the buffers' (start, end) in key order.
    pub(super) fn build(count: u64, buffers: impl ExactSizeIterator<Item = (u64, u64)>) -> Snap {
        let n = buffers.len();
        let mut snap = Snap {
            count,
            starts: Vec::with_capacity(n),
            ends: Vec::with_capacity(n),
            reach: Vec::with_capacity(n),
        };
        let mut reach = 0;
        for (start, end) in buffers {
            debug_assert!(snap.starts.last().is_none_or(|&s| s <= start));
            reach = reach.max(end);
            snap.starts.push(start);
            snap.ends.push(end);
            snap.reach.push(reach);
        }
        snap
    }

    pub(super) fn len(&self) -> usize {
        self.starts.len()
    }

    /// What the walk finds for `address`, and the addresses around it that
    /// find the same.
    pub(super) fn find(&self, address: u64) -> Found {
        // The buffers whose start is at or below the address: `..idx`.
        let idx = self.starts.partition_point(|&s| s <= address);
        // Every address below the next start sees the same buffers.
        let hi = self.starts.get(idx).copied().unwrap_or(u64::MAX);
        if idx == 0 {
            return Found {
                lo: 0,
                hi,
                extent: None,
            };
        }
        let floor = self.starts[idx - 1];
        if self.reach[idx - 1] <= address {
            // None of them reaches the address (nor any address up to `hi`).
            return Found {
                lo: floor.max(self.reach[idx - 1]),
                hi,
                extent: None,
            };
        }
        // Ends of the buffers passed over: an address below one of them
        // would have found that buffer.
        let mut passed = 0;
        for i in (idx.saturating_sub(LOOK)..idx).rev() {
            let end = self.ends[i];
            if end > address {
                let start = self.starts[i];
                return Found {
                    lo: floor.max(passed),
                    hi: hi.min(end),
                    extent: Some((start, end - start)),
                };
            }
            passed = passed.max(end);
        }
        Found {
            lo: floor.max(passed),
            hi,
            extent: None,
        }
    }
}

/// Answers a thread keeps per count of [`super::BUFFERS_GEN`].
pub(super) const KEPT: usize = 8;

/// A thread's copy of the snapshot and its last answers.
pub(super) struct Local {
    pub(super) snap: Option<std::sync::Arc<Snap>>,
    pub(super) kept: [Found; KEPT],
    pub(super) next: usize,
}

/// A kept slot that holds no address (`lo > hi`).
pub(super) const EMPTY: Found = Found {
    lo: 1,
    hi: 0,
    extent: None,
};

impl Local {
    pub(super) const fn new() -> Local {
        Local {
            snap: None,
            kept: [EMPTY; KEPT],
            next: 0,
        }
    }

    /// A kept answer for `address`.
    #[inline]
    pub(super) fn kept(&self, address: u64) -> Option<Option<(u64, u64)>> {
        self.kept
            .iter()
            .find(|f| f.lo <= address && address < f.hi)
            .map(|f| f.extent)
    }

    pub(super) fn keep(&mut self, found: Found) {
        self.kept[self.next % KEPT] = found;
        self.next = self.next.wrapping_add(1);
    }

    /// A new snapshot: the answers kept were of the old one.
    pub(super) fn take(&mut self, snap: std::sync::Arc<Snap>) {
        self.snap = Some(snap);
        self.kept = [EMPTY; KEPT];
        self.next = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::{Found, LOOK, Local, Snap};
    use std::collections::BTreeMap;

    /// The walk `extent` made of the tables (`shadow::extent_walk`).
    fn walk(map: &BTreeMap<(u64, usize), u64>, address: u64) -> Option<(u64, u64)> {
        map.range(..=(address, usize::MAX))
            .rev()
            .take(LOOK)
            .find(|&(_, &end)| end > address)
            .map(|(k, &end)| (k.0, end - k.0))
    }

    fn snap(map: &BTreeMap<(u64, usize), u64>) -> Snap {
        Snap::build(0, map.iter().map(|(k, &end)| (k.0, end)))
    }

    /// Every address of interest: each start and end, one either side, and 0
    /// and the top.
    fn probes(map: &BTreeMap<(u64, usize), u64>) -> Vec<u64> {
        let mut out = vec![0, 1, u64::MAX - 1];
        for (k, &end) in map {
            for a in [k.0, end] {
                out.extend([a.saturating_sub(1), a, a.saturating_add(1)]);
            }
            out.push(k.0 + (end.saturating_sub(k.0)) / 2);
        }
        out
    }

    /// The same answer as the walk, and every address of the range said to
    /// share it does.
    fn check(map: &BTreeMap<(u64, usize), u64>) {
        let s = snap(map);
        for a in probes(map) {
            let f = s.find(a);
            assert_eq!(f.extent, walk(map, a), "address {a:#x} in {map:x?}");
            assert!(f.lo <= a && a < f.hi, "{a:#x} outside its own range {f:x?}");
            for b in [f.lo, f.hi - 1, f.lo + (f.hi - f.lo) / 2] {
                assert_eq!(
                    walk(map, b),
                    f.extent,
                    "{b:#x} in the range of {a:#x} ({f:x?}) answers otherwise; {map:x?}"
                );
            }
        }
    }

    fn map(buffers: &[(u64, usize, u64)]) -> BTreeMap<(u64, usize), u64> {
        buffers.iter().map(|&(s, r, end)| ((s, r), end)).collect()
    }

    #[test]
    fn extent_snap_empty_answers_none_everywhere() {
        let s = snap(&BTreeMap::new());
        assert_eq!(
            s.find(0x1234),
            Found {
                lo: 0,
                hi: u64::MAX,
                extent: None
            }
        );
    }

    #[test]
    fn extent_snap_adjacent_and_gaps() {
        check(&map(&[
            (0x1000, 1, 0x2000),
            (0x2000, 2, 0x3000),
            (0x5000, 3, 0x5001),
            (0x9000, 4, 0x9000), // empty
        ]));
    }

    #[test]
    fn extent_snap_overlapping_and_nested_take_the_highest_start() {
        check(&map(&[
            (0x1000, 1, 0x10000),
            (0x2000, 2, 0x3000),
            (0x2800, 3, 0x2900),
            (0x4000, 4, 0x20000),
            (0x4000, 9, 0x5000), // a second buffer sharing a start: the higher resource first
            (0x4000, 5, 0x30000),
            (0x6000, 6, 0x6100),
        ]));
    }

    #[test]
    fn extent_snap_looks_at_only_the_64_below_as_the_walk() {
        // A big buffer with 70 small ones after it: past the 64th the walk no
        // longer sees the big one.
        let mut b = vec![(0x1000u64, 0usize, 0x100_0000u64)];
        for i in 0..70u64 {
            b.push((
                0x2000 + i * 0x100,
                1 + i as usize,
                0x2000 + i * 0x100 + 0x10,
            ));
        }
        let m = map(&b);
        check(&m);
        let s = snap(&m);
        // Between the small buffers below the 64th: the big one.
        assert_eq!(
            s.find(0x2000 + 10 * 0x100 + 0x80).extent,
            Some((0x1000, 0xff_f000))
        );
        // Past 64 small ones: nothing, as the walk.
        assert_eq!(s.find(0x2000 + 69 * 0x100 + 0x80).extent, None);
    }

    #[test]
    fn extent_snap_matches_the_walk_on_random_tables() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..400 {
            let n = (rnd() % 200) as usize;
            // Small spaces so that buffers overlap, nest and share starts.
            let space = [0x1_0000u64, 0x10_0000, 0x1000_0000][round % 3];
            let mut b = Vec::new();
            for r in 0..n {
                let start = rnd() % space;
                let len = match rnd() % 4 {
                    0 => 0,
                    1 => rnd() % 0x100,
                    2 => rnd() % 0x1_0000,
                    _ => rnd() % space,
                };
                b.push((start, r, start + len));
            }
            check(&map(&b));
        }
    }

    /// Through the real tables: registered and released buffers (at addresses
    /// no other test uses) answer as the walk, before and after each change.
    #[test]
    fn extent_snap_follows_registrations_as_the_walk() {
        use crate::title_buffers::{extent, extent_tree, register, unregister};
        let base = 0x7ab0_0000_0000u64;
        let bufs = [
            (0x0u64, 0x10_0000u64),
            (0x1000, 0x1000),
            (0x1800, 0x100),
            (0x3000, 0x2000),
            (0x3000, 0x8000),
            (0x20_0000, 0x10),
        ];
        let probes: Vec<u64> = (0..0x21_0000u64)
            .step_by(0x80)
            .chain(bufs.iter().flat_map(|&(s, l)| [s, s + l - 1, s + l]))
            .map(|a| base + a)
            .collect();
        let agree = |what: &str| {
            // Twice: the second time from the answers the thread kept.
            for _ in 0..2 {
                for &a in &probes {
                    assert_eq!(extent(a), extent_tree(a), "{what}: {a:#x}");
                }
            }
        };
        for (i, &(s, l)) in bufs.iter().enumerate() {
            register(base as usize + i, base + s, l);
            agree("after a registration");
        }
        for (i, &(s, _)) in bufs.iter().enumerate().rev() {
            unregister(base as usize + i, base + s);
            agree("after a release");
        }
        assert_eq!(extent(base + 0x1000), None);
    }

    #[test]
    fn extent_snap_kept_answers_are_dropped_with_their_snapshot() {
        let m = map(&[(0x1000, 1, 0x2000)]);
        let s = std::sync::Arc::new(snap(&m));
        let mut local = Local::new();
        assert_eq!(local.kept(0x1800), None);
        local.take(s.clone());
        local.keep(s.find(0x1800));
        local.keep(s.find(0x8000));
        assert_eq!(local.kept(0x1fff), Some(Some((0x1000, 0x1000))));
        assert_eq!(
            local.kept(0x2000),
            Some(None),
            "the miss past it is kept too"
        );
        assert_eq!(
            local.kept(0xfff),
            None,
            "below the first start: not asked yet"
        );
        local.take(s);
        assert_eq!(local.kept(0x1800), None);
    }
}
