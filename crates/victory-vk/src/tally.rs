//! Per-thread batched counters for the recording hot path (vk-delete-rec,
//! 12-08; WPR `1684-vk-pipe-depth8-wpr`).
//!
//! The title records on five render threads at once. Every draw used to add
//! to a handful of process-wide `AtomicU64`s (draws, dispatches, unset
//! arguments, clamps, drains, set-2 bytes ...), so each draw made several
//! locked read-modify-writes on cache lines the other four threads were
//! writing too. [`add`] keeps the sum in a small table of this thread's own
//! and adds it to the counter at [`flush`] (a recording's close and finish,
//! and every reader that wants its own thread's numbers), or when another
//! counter takes its slot. A thread that ends flushes what it holds.
//!
//! The counters stay plain `static AtomicU64`s: readers (`swap`, `load`) are
//! unchanged and see what each thread had at its last flush.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// Slots per thread. Counters of one array sit 8 bytes apart, so up to this
/// many of them never share a slot.
const SLOTS: usize = 64;

type Slot = Cell<(Option<&'static AtomicU64>, u64)>;

struct Local {
    slots: [Slot; SLOTS],
}

impl Local {
    fn flush(&self) {
        for s in &self.slots {
            if let (Some(c), n) = s.take()
                && n != 0
            {
                c.fetch_add(n, Ordering::Relaxed);
            }
        }
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static LOCAL: Local = const {
        Local {
            slots: [const { Cell::new((None, 0)) }; SLOTS],
        }
    };
}

#[inline]
fn slot_of(c: &'static AtomicU64) -> usize {
    (std::ptr::from_ref(c) as usize >> 3) % SLOTS
}

/// Adds `n` to `counter`, batched on this thread until [`flush`].
#[inline]
pub fn add(counter: &'static AtomicU64, n: u64) {
    if n == 0 {
        return;
    }
    let done = LOCAL.try_with(|l| {
        let slot = &l.slots[slot_of(counter)];
        match slot.get() {
            (Some(c), held) if std::ptr::eq(c, counter) => slot.set((Some(c), held + n)),
            (other, held) => {
                if let Some(c) = other
                    && held != 0
                {
                    c.fetch_add(held, Ordering::Relaxed);
                }
                slot.set((Some(counter), n));
            }
        }
    });
    if done.is_err() {
        // The thread is ending: straight to the counter.
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

/// Adds what this thread holds to the counters.
pub fn flush() {
    let _ = LOCAL.try_with(Local::flush);
}

#[cfg(test)]
mod tests {
    use super::*;

    static A: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static B: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn vk_cpu_tally_holds_until_flush_and_sums_every_counter() {
        for _ in 0..10 {
            add(&A[0], 1);
            add(&A[1], 2);
        }
        add(&A[2], 0);
        add(&B, 7);
        // Held on this thread (unless a slot was shared, which only flushes
        // early): never more than added.
        assert!(A[0].load(Ordering::Relaxed) <= 10);
        flush();
        assert_eq!(A[0].load(Ordering::Relaxed), 10);
        assert_eq!(A[1].load(Ordering::Relaxed), 20);
        assert_eq!(A[2].load(Ordering::Relaxed), 0);
        assert_eq!(B.load(Ordering::Relaxed), 7);
        flush();
        assert_eq!(A[0].load(Ordering::Relaxed), 10);
    }

    #[test]
    fn vk_cpu_tally_flushes_when_a_thread_ends() {
        static C: AtomicU64 = AtomicU64::new(0);
        std::thread::spawn(|| {
            for _ in 0..5 {
                add(&C, 3);
            }
        })
        .join()
        .unwrap();
        assert_eq!(C.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn vk_cpu_tally_slot_collisions_lose_nothing() {
        static MANY: [AtomicU64; 200] = [const { AtomicU64::new(0) }; 200];
        for round in 0..3 {
            for (i, c) in MANY.iter().enumerate() {
                add(c, i as u64 + round);
            }
        }
        flush();
        for (i, c) in MANY.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 3 * i as u64 + 3);
        }
    }
}
