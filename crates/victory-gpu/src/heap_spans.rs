//! The ranges the pass over the heap's buffer views keeps per slot
//! (`draw::State::heap_buffers`), and per host copy the span they cover,
//! kept up to date as ranges come and go (on by default since base30, after
//! run 259: spans 1.0-1.7 ms a frame against 6-9; `VICTORY_HEAP_SPANS=0`:
//! the spans are built from every range each pass, as before).
//!
//! Built each pass, the spans walked some 115,000-122,000 kept ranges for
//! about 4,500 copies: 6-9 ms a frame on a recording thread (runs 248,
//! 256). Here each copy counts the ranges that start and end at each
//! offset, so a copy's span is its lowest start and highest end, and a pass
//! walks the copies only. The idea is fxceless 895a23bc's (`heap_pass.rs`,
//! fork pull request #523: a copy's span worked out again when one of its
//! slots went) and upstream's bindless `ends`; this is a re-make for this
//! pass's own bookkeeping.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

/// A hasher for slot numbers and pointers (a multiply and a rotate per
/// word): the default one was most of an insert's or remove's cost, some
/// 0.1 us each, two of them for each slot the pass looks at.
#[derive(Default)]
pub(crate) struct Quick(u64);

impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// A map with [`Quick`] for its hasher (slot numbers, addresses, keys made
/// of those): the default one is SipHash, some 20 ns a word.
pub(crate) type Map<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;

/// A set with [`Quick`] for its hasher.
pub(crate) type Set<K> = std::collections::HashSet<K, BuildHasherDefault<Quick>>;

/// Whether the spans are kept as ranges come and go (`VICTORY_HEAP_SPANS=0`:
/// not).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPANS").is_none_or(|v| v != "0"))
}

/// A copy's ranges: how many start and end at each offset.
struct Tally<C> {
    copy: C,
    starts: BTreeMap<u64, u32>,
    ends: BTreeMap<u64, u32>,
}

fn add(counts: &mut BTreeMap<u64, u32>, at: u64) {
    *counts.entry(at).or_default() += 1;
}

fn take(counts: &mut BTreeMap<u64, u32>, at: u64) {
    if let Some(n) = counts.get_mut(&at) {
        *n -= 1;
        if *n == 0 {
            counts.remove(&at);
        }
    }
}

/// `VICTORY_HEAP_DENSE` (toggled!, live, on by default since run 950's
/// in-run A/B at the house: wall -0.6 +-1.3, 3/4 cycles, p99 -2.4, GPU
/// queued -1.3, the heap pass's slot work ~15 % less, picture clean; lands
/// under the 11-30 rule; =0 off): the pass's per-slot maps
/// ([`Ranges`]' slots, the records seen: [`Records`]) are arrays indexed by
/// slot number, not hash maps. The pass looks at its slots in order, once a
/// frame, so its maps have left the caches by then: in the house (run 744)
/// finding the slots to make took 11.5-13.7 ms a pass for ~19,500 slots,
/// some 0.6 us each, against ~0.05 us each for the same steps with warm
/// maps (bench_the_pass_shape). A flip takes effect at the next pass, which
/// moves what is kept from one form to the other.
pub(crate) fn dense() -> bool {
    crate::toggled!("VICTORY_HEAP_DENSE", on)
}

/// Per slot number a value: a hash map, or an array indexed by slot
/// number ([`dense`]).
pub(crate) enum PerSlot<V> {
    Map(Map<u32, V>),
    Dense { values: Vec<Option<V>>, len: usize },
}

impl<V> Default for PerSlot<V> {
    fn default() -> Self {
        PerSlot::Map(Map::default())
    }
}

impl<V> PerSlot<V> {
    pub(crate) fn get(&self, slot: u32) -> Option<&V> {
        match self {
            PerSlot::Map(m) => m.get(&slot),
            PerSlot::Dense { values, .. } => values.get(slot as usize)?.as_ref(),
        }
    }

    pub(crate) fn insert(&mut self, slot: u32, value: V) -> Option<V> {
        match self {
            PerSlot::Map(m) => m.insert(slot, value),
            PerSlot::Dense { values, len } => {
                let at = slot as usize;
                if at >= values.len() {
                    let grown = (at + 1).max(values.len() + values.len() / 2);
                    values.resize_with(grown, || None);
                }
                let was = values[at].replace(value);
                *len += usize::from(was.is_none());
                was
            }
        }
    }

    pub(crate) fn remove(&mut self, slot: u32) -> Option<V> {
        match self {
            PerSlot::Map(m) => m.remove(&slot),
            PerSlot::Dense { values, len } => {
                let was = values.get_mut(slot as usize)?.take();
                *len -= usize::from(was.is_some());
                was
            }
        }
    }

    pub(crate) fn contains(&self, slot: u32) -> bool {
        self.get(slot).is_some()
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            PerSlot::Map(m) => m.len(),
            PerSlot::Dense { len, .. } => *len,
        }
    }

    pub(crate) fn clear(&mut self) {
        match self {
            PerSlot::Map(m) => m.clear(),
            PerSlot::Dense { values, len } => {
                values.clear();
                *len = 0;
            }
        }
    }

    /// The slot numbers held whose number is `phase` mod `every` (every
    /// one with `every` 1).
    pub(crate) fn numbers(&self, phase: u64, every: u64) -> Vec<u32> {
        match self {
            PerSlot::Map(m) => m
                .keys()
                .copied()
                .filter(|&s| u64::from(s) % every == phase)
                .collect(),
            PerSlot::Dense { values, .. } => (phase as usize..values.len())
                .step_by(every as usize)
                .filter(|&s| values[s].is_some())
                .map(|s| s as u32)
                .collect(),
        }
    }

    pub(crate) fn values(&self) -> Box<dyn Iterator<Item = &V> + '_> {
        match self {
            PerSlot::Map(m) => Box::new(m.values()),
            PerSlot::Dense { values, .. } => Box::new(values.iter().flatten()),
        }
    }

    /// In the form [`dense`] says (`on`), what it holds moved over.
    pub(crate) fn set_dense(&mut self, on: bool) {
        match (&mut *self, on) {
            (PerSlot::Map(m), true) => {
                let most = m.keys().max().map_or(0, |&s| s as usize + 1);
                let mut values: Vec<Option<V>> = Vec::new();
                values.resize_with(most, || None);
                let len = m.len();
                for (s, v) in m.drain() {
                    values[s as usize] = Some(v);
                }
                *self = PerSlot::Dense { values, len };
            }
            (PerSlot::Dense { values, .. }, false) => {
                let mut m = Map::default();
                for (s, v) in std::mem::take(values).into_iter().enumerate() {
                    if let Some(v) = v {
                        m.insert(s as u32, v);
                    }
                }
                *self = PerSlot::Map(m);
            }
            _ => {}
        }
    }
}

/// Per slot the record (the title's three words) it held at its last look.
pub(crate) type Records = PerSlot<[u32; 3]>;

/// Per slot the copy (`C`, named by a key: one copy, one key, while it is
/// held here) and the range `[from, to)` its view reads; with `tally`, per
/// copy the counts its span is read from.
pub(crate) struct Ranges<C> {
    slots: PerSlot<(usize, C, u64, u64)>,
    copies: Map<usize, Tally<C>>,
    tally: bool,
}

impl<C: Clone> Ranges<C> {
    pub(crate) fn new(tally: bool) -> Self {
        Ranges {
            slots: PerSlot::default(),
            copies: Map::default(),
            tally,
        }
    }

    fn counted(&mut self, key: usize, copy: &C, from: u64, to: u64, add_it: bool) {
        if !self.tally {
            return;
        }
        if add_it {
            let t = self.copies.entry(key).or_insert_with(|| Tally {
                copy: copy.clone(),
                starts: BTreeMap::new(),
                ends: BTreeMap::new(),
            });
            add(&mut t.starts, from);
            add(&mut t.ends, to);
        } else if let Some(t) = self.copies.get_mut(&key) {
            take(&mut t.starts, from);
            take(&mut t.ends, to);
            if t.starts.is_empty() {
                self.copies.remove(&key);
            }
        }
    }

    pub(crate) fn insert(&mut self, slot: u32, key: usize, copy: C, from: u64, to: u64) {
        self.remove(slot);
        self.counted(key, &copy, from, to, true);
        self.slots.insert(slot, (key, copy, from, to));
    }

    /// [`Ranges::insert`], unless `slot` already holds this copy's range
    /// `[from, to)`: then nothing changes. Whether it changed.
    pub(crate) fn set(&mut self, slot: u32, key: usize, copy: C, from: u64, to: u64) -> bool {
        if let Some(&(k, _, f, t)) = self.slots.get(slot)
            && (k, f, t) == (key, from, to)
        {
            return false;
        }
        self.insert(slot, key, copy, from, to);
        true
    }

    pub(crate) fn remove(&mut self, slot: u32) {
        if let Some((key, copy, from, to)) = self.slots.remove(slot) {
            self.counted(key, &copy, from, to, false);
        }
    }

    /// Keeps the slots `keep` says yes to (tests: what [`Ranges::retain_phase`]
    /// must match).
    #[cfg(test)]
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
        let gone: Vec<u32> = self
            .slots
            .numbers(0, 1)
            .into_iter()
            .filter(|&s| !keep(s))
            .collect();
        for slot in gone {
            self.remove(slot);
        }
    }

    /// Of the slots whose number is `phase` mod 16, keeps those `keep`
    /// says yes to (the others' ranges go); how many went. A walk over
    /// every slot kept.
    pub(crate) fn retain_phase(&mut self, phase: u64, mut keep: impl FnMut(u32) -> bool) -> usize {
        let gone: Vec<u32> = self
            .slots
            .numbers(phase, 16)
            .into_iter()
            .filter(|&s| !keep(s))
            .collect();
        for &slot in &gone {
            self.remove(slot);
        }
        gone.len()
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.copies.clear();
    }

    pub(crate) fn contains(&self, slot: u32) -> bool {
        self.slots.contains(slot)
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// The slots kept in the form [`dense`] says (`on`).
    pub(crate) fn set_dense(&mut self, on: bool) {
        self.slots.set_dense(on);
    }

    /// The range kept for `slot`: key, from, to.
    #[cfg(test)]
    pub(crate) fn range(&self, slot: u32) -> Option<(usize, u64, u64)> {
        self.slots.get(slot).map(|&(k, _, f, t)| (k, f, t))
    }

    /// Per copy, the span its slots' ranges cover: `key -> (copy, from, to)`.
    pub(crate) fn spans(&self) -> HashMap<usize, (C, u64, u64)> {
        if self.tally {
            return self
                .copies
                .iter()
                .filter_map(|(&key, t)| {
                    let from = *t.starts.keys().next()?;
                    let to = *t.ends.keys().next_back()?;
                    Some((key, (t.copy.clone(), from, to)))
                })
                .collect();
        }
        // As before: from every range.
        let mut spans: HashMap<usize, (C, u64, u64)> = HashMap::new();
        for (key, copy, from, to) in self.slots.values() {
            let span = spans
                .entry(*key)
                .or_insert_with(|| (copy.clone(), *from, *to));
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        spans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kept spans equal spans built from every range, whatever comes and goes.
    /// `set` keeps what a drop and a put keep, and leaves a slot that holds
    /// the same copy's same range alone.
    #[test]
    fn set_keeps_what_remove_and_insert_keep() {
        for (tally, dense) in [(false, false), (true, false), (false, true), (true, true)] {
            let (mut a, mut b) = (Ranges::<u32>::new(tally), Ranges::<u32>::new(tally));
            a.set_dense(dense);
            b.set_dense(!dense);
            let steps: [(u32, usize, u64, u64); 6] = [
                (1, 10, 0, 64),
                (2, 10, 32, 96),
                (1, 10, 0, 64),
                (2, 11, 0, 16),
                (3, 10, 128, 256),
                (1, 10, 8, 64),
            ];
            let mut changed = Vec::new();
            for &(slot, key, from, to) in &steps {
                a.remove(slot);
                a.insert(slot, key, key as u32, from, to);
                changed.push(b.set(slot, key, key as u32, from, to));
            }
            assert_eq!(changed, [true, true, false, true, true, true]);
            let sorted = |r: &Ranges<u32>| {
                let mut v: Vec<_> = r.spans().into_iter().collect();
                v.sort_unstable();
                v
            };
            assert_eq!(sorted(&a), sorted(&b));
            assert_eq!(a.len(), b.len());
            b.remove(2);
            a.remove(2);
            assert_eq!(sorted(&a), sorted(&b));
        }
    }

    #[test]
    fn kept_spans_match_spans_built_from_every_range() {
        let mut kept = Ranges::<u8>::new(true);
        let mut built = Ranges::<u8>::new(false);
        // (`VICTORY_HEAP_DENSE`: the kept one changes form now and then.)
        let mut flips = 0u64;
        // A small generator, so that the test is the same every time.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for step in 0..20_000u64 {
            let slot = next(500) as u32;
            match next(10) {
                0..=5 => {
                    let key = next(12) as usize;
                    let from = next(1 << 20);
                    let to = from + 1 + next(4096);
                    kept.insert(slot, key, key as u8, from, to);
                    built.insert(slot, key, key as u8, from, to);
                }
                6..=7 => {
                    kept.remove(slot);
                    built.remove(slot);
                }
                8 => {
                    let m = next(16);
                    let keep = next(3) as u32;
                    kept.retain_phase(m, |s| s % 3 == keep);
                    built.retain(|s| u64::from(s) % 16 != m || s % 3 == keep);
                }
                _ if step % 997 == 0 => {
                    kept.clear();
                    built.clear();
                }
                _ => {}
            }
            if step % 1500 == 0 {
                flips += 1;
                kept.set_dense(flips % 2 == 1);
                built.set_dense(flips % 3 == 1);
            }
            assert_eq!(kept.len(), built.len());
            assert_eq!(kept.spans(), built.spans(), "step {step}");
        }
        assert!(flips > 10);
    }

    /// The records kept per slot answer the same in either form, across
    /// changes of form.
    #[test]
    fn records_answer_the_same_in_either_form() {
        let (mut map, mut dense) = (Records::default(), Records::default());
        dense.set_dense(true);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for step in 0..20_000u64 {
            let slot = next(3000) as u32;
            let record = [slot, next(4) as u32, 0];
            if next(5) == 0 {
                assert_eq!(map.remove(slot), dense.remove(slot));
            } else {
                assert_eq!(map.insert(slot, record), dense.insert(slot, record));
            }
            assert_eq!(map.len(), dense.len());
            if step % 2500 == 0 {
                dense.set_dense(false);
                assert_eq!(map.len(), dense.len());
                dense.set_dense(true);
            }
        }
        for s in 0..3000 {
            assert_eq!(map.get(s), dense.get(s));
        }
        assert_eq!(map.numbers(3, 16).len(), dense.numbers(3, 16).len());
    }

    /// The heap pass's bookkeeping in the house's shape (run 744: ~19,500
    /// slots looked at a pass, ~8,000 of them made again, ~132,000 kept
    /// ranges over ~4,200 copies), each step timed alone, maps against
    /// dense arrays. `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_the_pass_shape() {
        use std::time::Instant;
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        const SLOTS: u64 = 650_000;
        let mut kept_slots: Vec<u32> = (0..132_000).map(|_| rnd(SLOTS) as u32).collect();
        kept_slots.sort_unstable();
        kept_slots.dedup();
        let range = |r: &mut dyn FnMut(u64) -> u64| {
            let from = r(1 << 24) * 256;
            (r(4200) as usize, from, from + 256 + r(64) * 256)
        };
        for tally in [true, false] {
            let mut ranges = Ranges::<u64>::new(tally);
            let mut seen: Map<u32, [u32; 3]> = Map::default();
            let mut dense_seen: Vec<Option<[u32; 3]>> = vec![None; SLOTS as usize];
            let mut dense_slots: Vec<Option<(usize, u64, u64, u64)>> = vec![None; SLOTS as usize];
            for &s in &kept_slots {
                let (k, f, t) = range(&mut rnd);
                ranges.insert(s, k, k as u64, f, t);
                seen.insert(s, [s, 1, 0]);
                dense_seen[s as usize] = Some([s, 1, 0]);
                dense_slots[s as usize] = Some((k, k as u64, f, t));
            }
            let passes = 20;
            let mut t = [0u128; 8];
            for pass in 0..passes {
                let mut look: Vec<u32> = (0..19_500)
                    .map(|_| kept_slots[rnd(kept_slots.len() as u64) as usize])
                    .collect();
                look.sort_unstable();
                look.dedup();
                let changed: Vec<bool> = look.iter().map(|_| rnd(100) < 41).collect();
                let rec = |s: u32, c: bool| [s, if c { 2 + pass } else { 1 }, 0];
                let a = Instant::now();
                let mut n = 0;
                for (&s, &c) in look.iter().zip(&changed) {
                    n += usize::from(ranges.contains(s));
                    if seen.insert(s, rec(s, c)) == Some(rec(s, c)) {
                        n += 1;
                    }
                }
                let b = Instant::now();
                for (&s, &c) in look.iter().zip(&changed) {
                    n += usize::from(dense_slots[s as usize].is_some());
                    let old = dense_seen[s as usize].replace(rec(s, c));
                    if old == Some(rec(s, c)) {
                        n += 1;
                    }
                }
                let c0 = Instant::now();
                // Made again: dropped while found, put back once made
                // (half the same range as before).
                let mut put = Vec::new();
                for (&s, &c) in look.iter().zip(&changed) {
                    if c {
                        let same = rnd(2) == 0;
                        let r = if same { ranges.range(s) } else { None }
                            .unwrap_or_else(|| range(&mut rnd));
                        put.push((s, r));
                    }
                }
                let c1 = Instant::now();
                for &(s, _) in &put {
                    ranges.remove(s);
                }
                let d = Instant::now();
                for &(s, (k, f, t)) in &put {
                    ranges.insert(s, k, k as u64, f, t);
                }
                let e = Instant::now();
                // The quick way: only `set`, which leaves the same alone.
                for &(s, (k, f, t)) in &put {
                    ranges.set(s, k, k as u64, f, t);
                }
                let f0 = Instant::now();
                let spans = ranges.spans();
                let g = Instant::now();
                n += spans.len();
                std::hint::black_box(n);
                t[0] += (b - a).as_micros();
                t[1] += (c0 - b).as_micros();
                t[2] += (d - c1).as_micros();
                t[3] += (e - d).as_micros();
                t[4] += (f0 - e).as_micros();
                t[5] += (g - f0).as_micros();
                t[6] += put.len() as u128;
                t[7] += look.len() as u128;
            }
            let p = passes as u128;
            println!(
                "tally {tally}: per pass of {} slots ({} made again): maps contains+seen {} us, dense {} us; drop {} us, put {} us, set (same again) {} us; spans {} us",
                t[7] / p,
                t[6] / p,
                t[0] / p,
                t[1] / p,
                t[2] / p,
                t[3] / p,
                t[4] / p,
                t[5] / p
            );
        }
    }
}
