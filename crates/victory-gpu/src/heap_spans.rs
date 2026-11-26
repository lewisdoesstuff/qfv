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

/// Per slot the copy (`C`, named by a key: one copy, one key, while it is
/// held here) and the range `[from, to)` its view reads; with `tally`, per
/// copy the counts its span is read from.
pub(crate) struct Ranges<C> {
    slots: HashMap<u32, (usize, C, u64, u64)>,
    copies: HashMap<usize, Tally<C>>,
    tally: bool,
    /// The slots kept, by their number mod 16: the sweep's sixteenth
    /// ([`Ranges::retain_phase`]) without a walk over all of them (3 % of
    /// `State::bind` in run 265's profile, on the thread of the pass).
    phases: [std::collections::HashSet<u32>; 16],
}

impl<C: Clone> Ranges<C> {
    pub(crate) fn new(tally: bool) -> Self {
        Ranges {
            slots: HashMap::new(),
            copies: HashMap::new(),
            tally,
            phases: Default::default(),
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
        self.phases[slot as usize % 16].insert(slot);
        self.slots.insert(slot, (key, copy, from, to));
    }

    pub(crate) fn remove(&mut self, slot: u32) {
        if let Some((key, copy, from, to)) = self.slots.remove(&slot) {
            self.counted(key, &copy, from, to, false);
            self.phases[slot as usize % 16].remove(&slot);
        }
    }

    /// Keeps the slots `keep` says yes to (tests: what [`Ranges::retain_phase`]
    /// must match).
    #[cfg(test)]
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
        let gone: Vec<u32> = self.slots.keys().copied().filter(|&s| !keep(s)).collect();
        for slot in gone {
            self.remove(slot);
        }
    }

    /// Of the slots whose number is `phase` mod 16, keeps those `keep`
    /// says yes to (the others' ranges go).
    pub(crate) fn retain_phase(&mut self, phase: u64, mut keep: impl FnMut(u32) -> bool) {
        let gone: Vec<u32> = self.phases[phase as usize % 16]
            .iter()
            .copied()
            .filter(|&s| !keep(s))
            .collect();
        for slot in gone {
            self.remove(slot);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.copies.clear();
        self.phases = Default::default();
    }

    pub(crate) fn contains(&self, slot: u32) -> bool {
        self.slots.contains_key(&slot)
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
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
    #[test]
    fn kept_spans_match_spans_built_from_every_range() {
        let mut kept = Ranges::<u8>::new(true);
        let mut built = Ranges::<u8>::new(false);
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
            assert_eq!(kept.len(), built.len());
            assert_eq!(kept.spans(), built.spans(), "step {step}");
        }
    }
}
