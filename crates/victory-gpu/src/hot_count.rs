//! Counters bumped per record, batched per thread (lock audit,
//! `D:/src/victory-notes/lock-audit-2026-11-28.md`).
//!
//! Run 688's trace (release): 3.4 ms a frame of the recording threads sat
//! right after a `lock inc` on a static, most of it statistics counters
//! that every recorder bumps once or twice per record (`shadow::LOOKUPS`
//! and `FRONT_HITS` in `lookup`, `readable_once`'s counts in
//! `draw::readable`, `host::retire`'s count in every slot write), and
//! another 2-3 ms a frame on the submitting thread, the wide helpers and
//! the heap sync. Each bump takes the counter's line from whichever core
//! bumped it last. With [`on`] a thread adds to its own tally and puts it
//! into the shared counter every [`EVERY`] bumps, so a frame line reads at
//! most `EVERY` bumps per thread short.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bumps a thread keeps before it adds them to the shared counter.
const EVERY: u32 = 256;
/// Counters a thread keeps tallies for at once (by address): [`PLACES`],
/// or with [`stripes`] all of [`PLACES_MOST`].
const PLACES: usize = 16;
const PLACES_MOST: usize = 64;

/// `VICTORY_COUNT_STRIPES` (toggled!, off by default; an A/B bit; reaudit
/// 12-01, Neon's data-layout audit #6 and the Aspect port check): 64 tally
/// places a thread, not 16 (counters whose addresses meet in one place put
/// their tallies into the shared counter at every turn), and the per-draw and
/// per-record statistics counters still bumped on one shared line from every
/// recording thread go through [`add`] ([`bump`]): `list`'s draws and
/// dispatches, `draw`'s dropped, `descriptor`'s views named whole,
/// `list_defer`'s calls kept, `SPANS_QUICK`'s found. Frame lines read them at
/// most [`EVERY`] bumps a thread short, as the others.
pub(crate) fn stripes() -> bool {
    crate::toggled!("VICTORY_COUNT_STRIPES")
}

/// One bump of a statistics counter: batched with [`stripes`], else at once.
#[inline]
pub(crate) fn bump(counter: &'static AtomicU64) {
    if stripes() {
        add(counter, 1);
    } else {
        counter.fetch_add(1, Relaxed);
    }
}

/// `VICTORY_HOT_COUNTS` (on by default since run 707, `=0` off; flips with
/// the in-run A/B): counters bumped
/// per record are batched per thread.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_HOT_COUNTS", on)
}

struct Tally {
    places: [Cell<(usize, u64, u32)>; PLACES_MOST],
}

impl Drop for Tally {
    fn drop(&mut self) {
        for p in &self.places {
            put(p);
        }
    }
}

thread_local! {
    static TALLY: Tally = const {
        Tally { places: [const { Cell::new((0, 0, 0)) }; PLACES_MOST] }
    };
}

fn put(place: &Cell<(usize, u64, u32)>) {
    let (at, n, _) = place.replace((0, 0, 0));
    if at != 0 && n != 0 {
        // SAFETY: `at` is the address of a static counter (`add` takes
        // `&'static`).
        unsafe { &*(at as *const AtomicU64) }.fetch_add(n, Relaxed);
    }
}

/// Adds `n` to `counter`: at once, or through this thread's tally with
/// [`on`].
#[inline]
pub(crate) fn add(counter: &'static AtomicU64, n: u64) {
    if !on() {
        counter.fetch_add(n, Relaxed);
        return;
    }
    let at = std::ptr::from_ref(counter) as usize;
    let kept = TALLY.try_with(|t| {
        let places = if stripes() { PLACES_MOST } else { PLACES };
        let place = &t.places[(at >> 3) % places];
        let (held, sum, bumps) = place.get();
        if held != at {
            put(place);
            place.set((at, n, 1));
        } else if bumps + 1 >= EVERY {
            place.set((at, sum + n, bumps + 1));
            put(place);
        } else {
            place.set((at, sum + n, bumps + 1));
        }
    });
    if kept.is_err() {
        counter.fetch_add(n, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tallies_reach_the_counter() {
        static C: AtomicU64 = AtomicU64::new(0);
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..1000 {
                        if on() {
                            add(&C, 1);
                        } else {
                            C.fetch_add(1, Relaxed);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // Each thread's tally went in when the thread ended.
        assert_eq!(C.load(Relaxed), 4000);
    }
}
