//! What the target views ask on every `OMSetRenderTargets` and answer without
//! a lock: whether the card renders to a format, and whether a depth image has
//! been named in the log.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

/// Vulkan formats with a byte of their own in [`Renderable`]: the core ones
/// (0..=184). An extension's (1000...) are kept in a list.
const CORE: usize = 256;

const NO: u8 = 1;
const YES: u8 = 2;

/// Whether the card renders to a format, as colour (0) or depth (1).
///
/// The answer is the device's and never changes, so two threads that ask for
/// the same format at once write the same byte.
pub(super) struct Renderable {
    /// 0 until asked, then [`NO`] or [`YES`].
    core: [[AtomicU8; CORE]; 2],
    others: Mutex<Vec<(i32, bool, bool)>>,
}

impl Renderable {
    pub(super) const fn new() -> Renderable {
        Renderable {
            core: [const { [const { AtomicU8::new(0) }; CORE] }; 2],
            others: Mutex::new(Vec::new()),
        }
    }

    /// The answer for `format`, from `ask` the first time.
    pub(super) fn get(&self, format: i32, depth: bool, ask: impl FnOnce() -> bool) -> bool {
        let byte = usize::try_from(format)
            .ok()
            .and_then(|f| self.core[usize::from(depth)].get(f));
        let Some(byte) = byte else {
            let mut others = self.others.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&(_, _, ok)) = others.iter().find(|&&(f, d, _)| (f, d) == (format, depth)) {
                return ok;
            }
            let ok = ask();
            others.push((format, depth, ok));
            return ok;
        };
        match byte.load(Relaxed) {
            0 => {
                let ok = ask();
                byte.store(if ok { YES } else { NO }, Relaxed);
                ok
            }
            known => known == YES,
        }
    }
}

/// The first `most` distinct handles, each told once.
pub(super) struct FirstSeen {
    seen: Mutex<Option<HashSet<u64>>>,
    most: usize,
    /// `most` were told: nothing more is.
    full: AtomicBool,
}

impl FirstSeen {
    pub(super) const fn new(most: usize) -> FirstSeen {
        FirstSeen {
            seen: Mutex::new(None),
            most,
            full: AtomicBool::new(false),
        }
    }

    /// Whether `handle` is new and one of the first `most`.
    ///
    /// `last` is the caller's last handle this said no to: a handle once in
    /// the set stays in it, so the same one again needs no lock.
    pub(super) fn first(&self, handle: u64, last: &Cell<Option<u64>>) -> bool {
        if self.full.load(Relaxed) || last.get() == Some(handle) {
            return false;
        }
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashSet::new);
        if seen.len() >= self.most {
            self.full.store(true, Relaxed);
            return false;
        }
        let new = seen.insert(handle);
        last.set(Some(handle));
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_format_is_asked_for_once_for_each_use() {
        let known = Renderable::new();
        // A core format, the last with a byte, the first without, and an
        // extension's.
        for format in [0, 97, 255, 256, 1_000_340_000, -1] {
            for (depth, ok) in [(false, true), (true, false)] {
                let asked = Cell::new(0);
                for _ in 0..3 {
                    let got = known.get(format, depth, || {
                        asked.set(asked.get() + 1);
                        ok
                    });
                    assert_eq!(got, ok, "format {format}, depth {depth}");
                }
                assert_eq!(asked.get(), 1, "format {format}, depth {depth}");
            }
        }
    }

    #[test]
    fn threads_asking_at_once_all_get_the_devices_answer() {
        let known = Renderable::new();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for format in 0..300 {
                        for depth in [false, true] {
                            let ok = (format % 3 == 0) != depth;
                            assert_eq!(known.get(format, depth, || ok), ok);
                        }
                    }
                });
            }
        });
    }

    /// The handles told are those of a set under a lock, whatever each caller
    /// remembers: the first `most` distinct ones, once.
    #[test]
    fn the_first_handles_are_told_once_and_then_no_more() {
        let seen = FirstSeen::new(5);
        let callers = [Cell::new(None), Cell::new(None)];
        let mut plain = HashSet::new();
        let handles = [7u64, 7, 9, 7, 0, 0, 3, 9, 4, 11, 4, 12, 12];
        for (i, &h) in handles.iter().enumerate() {
            let want = plain.len() < 5 && plain.insert(h);
            assert_eq!(seen.first(h, &callers[i % 2]), want, "call {i}, handle {h}");
        }
        assert!(seen.full.load(Relaxed));
    }

    #[test]
    fn threads_naming_the_same_handles_tell_each_once() {
        use std::sync::atomic::AtomicUsize;
        let seen = FirstSeen::new(512);
        let told: Vec<AtomicUsize> = (0..100).map(|_| AtomicUsize::new(0)).collect();
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let (seen, told) = (&seen, &told);
                s.spawn(move || {
                    let last = Cell::new(None);
                    for i in 0..1000u64 {
                        let h = (i * (t + 1)) % 100;
                        if seen.first(h, &last) {
                            told[h as usize].fetch_add(1, Relaxed);
                        }
                    }
                });
            }
        });
        assert!(told.iter().all(|n| n.load(Relaxed) == 1));
    }
}
