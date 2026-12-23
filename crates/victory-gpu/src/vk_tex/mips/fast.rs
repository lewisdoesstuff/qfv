//! Faster promotion (12-16, `city-drive` 4K: "high-resolution mips load in
//! slowly").
//!
//! The worker's round used to be one serial walk: images made, one card item
//! begun (staging copies, recording), then the thread **waited for the item's
//! epoch** (and the views' gate) before it showed anything or took the next
//! round. Run 2418 (4K `city-drive`), a 10 s window: `worker_wait` 4.0 s,
//! `worker_begin` 2.0 s, `worker_images` 0.36 s, `worker_finish` 0.12 s of one
//! thread, ~400 rounds, 6 s of the 10 blocked on the card or the staging.
//! Anything that completed during a round (bursts of 200-500 handles when the
//! streamer moves) waited the whole round, and the next ones after it, in the
//! queue (`complete_to_shown` 50-85 ms, `left_max` 275-572 handles).
//!
//! The round is now two stages: this thread makes the images and begins the
//! item, then hands the round to the **finisher** (one more thread,
//! `vk-mips-fin`), which waits for the epoch and gate, makes the shows and
//! re-points the slots, and goes on to the next round as soon as this
//! thread has it ready. The card's wait of round N is spent beginning round
//! N+1. One round may wait for the finisher beside the one it works on (the
//! bound keeps the images made and the staging held to three rounds' worth).
//!
//! What stays as it was, and why it is sound:
//!
//! - **A handle has one job at a time.** `Record::busy` is set when the job
//!   is taken and cleared by [`super::finish`], so a handle's next change
//!   waits in its `ready` queue until its show is made; two rounds never hold
//!   the same handle, and a handle's shows are in the order of its changes.
//! - **The wait, gate and show of a round are the code they were**
//!   ([`super::finish_round`]), run in the order rounds went out: every
//!   later round's epoch is at or after the earlier one's, the gate of a
//!   round is read after its own views were made, and a gate read later only
//!   waits longer.
//! - **Old images stay held** (the job's `old` Arc) until its show, as when
//!   the same thread waited.
//! - **A finisher that cannot be used** (it ended, or the switch is off): the
//!   thread finishes the round itself, as before.
//!
//! `VICTORY_VK_MIPS_FAST_PROMOTE=0` is the old serial round. Figures: the
//! latency line's `piped` (rounds handed over while the one before still
//! waited) and `flight_max` (rounds under way at once).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, OnceLock};

/// `VICTORY_VK_MIPS_FAST_PROMOTE` (on; `=0`: each round waits and shows on
/// the worker's thread).
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_FAST_PROMOTE", on)
}

/// `VICTORY_VK_MIPS_EARLY_GATE` (on; `=0`: H35's late read). H36 (run
/// 2420, 4K `city-drive`: `complete_to_shown` 41-58 ms mean, `coalesce_full`
/// 1.0-1.5 s a 10 s): the finisher read a round's views' gate
/// (`card.submitted()`, vk-w16b) when it came to the round, i.e. once the
/// round before was shown, so every round waited a whole card drain
/// (~19 ms at 95% busy: `worker_wait`) after the one before, never beside
/// it: the finisher, not the card, set the pace (~1 round per drain:
/// `rounds` 405-555 a 10 s), its channel stayed full, and the worker slept
/// in `coalesce` for room. The gate only has to follow the views (every
/// list submitted before they were made is done once it is reached), so it
/// is read on the worker right after them: round N+1's drain runs while N
/// waits. A later read only waits longer, so this one is as sound. The
/// found images whose views a round made wait for the same gate on the
/// finisher instead of blocking the worker (`gate_wait` there).
pub(super) fn early_gate_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_EARLY_GATE", on)
}

/// Default rounds that may wait for the finisher besides the one it works on.
pub(super) const DEPTH: usize = 3;

/// `VICTORY_VK_MIPS_PIPE_DEPTH` (1..=8, default [`DEPTH`] = 3): rounds that
/// may wait for the finisher besides the one it works on. Depth 1 stalled
/// `vk-mips` for ~1.5 s / 10 s in `coalesce_full` during fast driving bursts
/// when `vk-mips-fin` waited on 35-48 ms GPU frames.
pub(super) fn pipe_depth() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_PIPE_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (1..=8).contains(n))
            .unwrap_or(DEPTH)
    })
}

/// Rounds handed over while another was still being finished.
static PIPED: AtomicU64 = AtomicU64::new(0);
/// The most rounds under way (handed over, not yet finished) at once.
static FLIGHT_MAX: AtomicU64 = AtomicU64::new(0);

/// The finisher's and figures' text for the latency line, and the figures
/// start again.
pub(super) fn line() -> String {
    format!(
        "piped={} flight_max={}",
        PIPED.swap(0, Relaxed),
        FLIGHT_MAX.swap(0, Relaxed)
    )
}

/// A thread that runs what it is sent, one at a time and in order, with at
/// most [`DEPTH`] waiting beside the one it runs.
pub(super) struct Pipe<T: Send + 'static> {
    tx: SyncSender<T>,
    flight: Arc<AtomicUsize>,
}

impl<T: Send + 'static> Pipe<T> {
    /// Starts the thread `name` running `work` on every item sent. `None` if
    /// the thread could not be made.
    pub(super) fn spawn(
        name: &str,
        depth: usize,
        work: impl FnMut(T) + Send + 'static,
    ) -> Option<Pipe<T>> {
        Self::spawn_then(name, depth, work, || {})
    }

    /// [`Pipe::spawn`], calling `after` once each item is finished and no
    /// longer counted in flight (H34: the worker waiting on room).
    pub(super) fn spawn_then(
        name: &str,
        depth: usize,
        mut work: impl FnMut(T) + Send + 'static,
        after: impl Fn() + Send + 'static,
    ) -> Option<Pipe<T>> {
        let (tx, rx) = sync_channel::<T>(depth);
        let flight = Arc::new(AtomicUsize::new(0));
        let theirs = flight.clone();
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok(item) = rx.recv() {
                    // It shows textures under the locks the recorders want.
                    victory_mem::ceiling::helper(0);
                    work(item);
                    theirs.fetch_sub(1, Relaxed);
                    after();
                }
            })
            .ok()?;
        Some(Pipe { tx, flight })
    }

    /// Hands `item` over; blocks while the pipe is full. The item comes back
    /// if the thread is gone (the caller does its work).
    pub(super) fn send(&self, item: T) -> Option<T> {
        let n = self.flight.fetch_add(1, Relaxed) + 1;
        if n > 1 {
            PIPED.fetch_add(1, Relaxed);
        }
        FLIGHT_MAX.fetch_max(n as u64, Relaxed);
        match self.tx.send(item) {
            Ok(()) => None,
            Err(e) => {
                self.flight.fetch_sub(1, Relaxed);
                Some(e.0)
            }
        }
    }

    /// Items handed over and not yet finished.
    pub(super) fn in_flight(&self) -> usize {
        self.flight.load(Relaxed)
    }
}

/// The finisher of the worker's rounds; none with the switch off.
pub(super) fn finisher() -> Option<&'static Pipe<super::InFlight>> {
    static PIPE: OnceLock<Option<Pipe<super::InFlight>>> = OnceLock::new();
    if !on() {
        return None;
    }
    // H34: the worker may be waiting for room or a fuller round.
    PIPE.get_or_init(|| {
        Pipe::spawn_then(
            "vk-mips-fin",
            pipe_depth(),
            super::finish_round,
            super::finisher_done,
        )
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn items_run_in_the_order_they_were_sent() {
        let _figures = super::super::figures();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        let p = Pipe::spawn("test-order", 1, move |n: u32| s.lock().unwrap().push(n)).unwrap();
        for n in 0..50 {
            assert!(p.send(n).is_none());
        }
        let t0 = Instant::now();
        while p.in_flight() > 0 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*seen.lock().unwrap(), (0..50).collect::<Vec<_>>());
    }

    /// The point of it: the sender begins the next item while the finisher
    /// still waits on the one before (the card's epoch).
    #[test]
    fn serial_the_next_item_begins_while_the_last_one_waits() {
        let _figures = super::super::figures();
        const WAIT: Duration = Duration::from_millis(30);
        const BEGIN: Duration = Duration::from_millis(30);
        const ROUNDS: u32 = 10;
        let p = Pipe::spawn("test-overlap", 1, |_: u32| std::thread::sleep(WAIT)).unwrap();
        let t0 = Instant::now();
        for n in 0..ROUNDS {
            std::thread::sleep(BEGIN); // the begin half
            assert!(p.send(n).is_none());
        }
        while p.in_flight() > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let took = t0.elapsed();
        // Serial: ROUNDS * (BEGIN + WAIT) = 600 ms. Overlapped: about
        // ROUNDS * max(BEGIN, WAIT) + one wait = 330 ms.
        let serial = (BEGIN + WAIT) * ROUNDS;
        assert!(took < serial * 8 / 10, "{took:?} vs serial {serial:?}");
    }

    #[test]
    fn serial_at_most_depth_items_wait_beside_the_one_running() {
        let _figures = super::super::figures();
        let gate = Arc::new(AtomicBool::new(false));
        let g = gate.clone();
        let p = Pipe::spawn("test-bound", 1, move |_: u32| {
            while !g.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
        })
        .unwrap();
        let p = Arc::new(p);
        // One runs (blocked on the gate), one waits in the channel; the third
        // send blocks until the gate opens.
        assert!(p.send(0).is_none());
        std::thread::sleep(Duration::from_millis(20));
        assert!(p.send(1).is_none());
        let sent = Arc::new(AtomicBool::new(false));
        let (p2, sent2) = (p.clone(), sent.clone());
        let t = std::thread::spawn(move || {
            assert!(p2.send(2).is_none());
            sent2.store(true, Relaxed);
        });
        std::thread::sleep(Duration::from_millis(100));
        assert!(!sent.load(Relaxed), "a third item did not wait");
        assert!(p.in_flight() <= 3);
        gate.store(true, Relaxed);
        t.join().unwrap();
        assert!(sent.load(Relaxed));
    }

    #[test]
    fn a_gone_thread_gives_the_item_back() {
        let _figures = super::super::figures();
        // The thread ends through a panic in `work`.
        let q = Pipe::spawn("test-panic", 1, |_: u32| panic!("ended")).unwrap();
        assert!(q.send(1).is_none());
        let t0 = Instant::now();
        let mut back = None;
        while back.is_none() && t0.elapsed() < Duration::from_secs(10) {
            back = q.send(2);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(back, Some(2));
    }

    #[test]
    fn serial_the_line_counts_overlap_and_starts_again() {
        let _figures = super::super::figures();
        let _ = line();
        let gate = Arc::new(AtomicBool::new(false));
        let g = gate.clone();
        let p = Pipe::spawn("test-line", 2, move |_: u32| {
            while !g.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
        })
        .unwrap();
        assert!(p.send(0).is_none());
        assert!(p.send(1).is_none());
        let l = line();
        assert!(l.contains("piped=1 flight_max=2"), "{l}");
        gate.store(true, Relaxed);
        assert_eq!(line(), "piped=0 flight_max=0");
    }
}
