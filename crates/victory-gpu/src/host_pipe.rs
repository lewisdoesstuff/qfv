//! `VICTORY_SUBMIT_PIPE` (toggled!, off; needs the relay): a submission sent
//! ahead in two stages, both in send order (cpath, main 12-01; run 961's
//! trace, cpath/chain6-961-2026-12-01.md; the ordering note, reviewed by
//! inplace, cpath/submit-pipe-ordering-2026-12-01.md).
//!
//! - **A**, the submitting thread under the submission lock, as before: the
//!   steps bound to the submission's place (title copies, refreshes,
//!   textures, the journal's asking, the card copies' sends), the fence
//!   value, and the flight in the line ([`Line`]) before the lock goes.
//! - **B**, `victory-send`: the lists to the queue (with the C4 table's
//!   flush ahead of them), the fence's signal behind them, the card clock's,
//!   then the landed lists recycled ([`land`]).
//!
//! A of the next submission runs while B sends this one. B takes no lock A
//! holds and waits for nothing A does; A waits on B only for room
//! ([`MOST`] jobs) and where it is about to use the queue itself
//! ([`drain`]): a submission waited for, the swapchain's present, the
//! relay's fetches (under `QUEUE_ORDER`). Without the switch nothing here
//! runs.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use super::{Host, host, land, relay};

/// Whether submissions sent ahead go in two stages (needs the relay: without
/// it a settle sends fetches with the host fence under the submission lock).
pub(super) fn on() -> bool {
    relay() && (crate::toggled!("VICTORY_SUBMIT_PIPE") || FORCE.load(Ordering::Relaxed))
}

/// Tests: the pipe on whatever the environment says.
pub(super) static FORCE: AtomicBool = AtomicBool::new(false);

/// Jobs B may hold before A waits for room (inplace's review: a lagging B
/// would let A run ahead without bound, every read window with it).
const MOST: usize = 3;

/// One submission for B: its lists, in order, and the fence value A gave.
pub(super) struct Job {
    pub(super) lists: Vec<Option<ID3D12CommandList>>,
    pub(super) value: u64,
}

// SAFETY: D3D12 command lists are free-threaded; a closed list is only
// handed to the queue.
unsafe impl Send for Job {}

struct Fifo {
    jobs: VecDeque<Job>,
    /// B is sending one (taken off `jobs`).
    busy: bool,
    /// Tests: B takes nothing while set.
    held: bool,
    started: bool,
}

static FIFO: Mutex<Fifo> = Mutex::new(Fifo {
    jobs: VecDeque::new(),
    busy: false,
    held: false,
    started: false,
});
static MOVED: Condvar = Condvar::new();

/// Since the start: [jobs sent by B, A waited for room, µs of it, drains
/// that waited, µs of them].
pub(super) static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn fifo() -> std::sync::MutexGuard<'static, Fifo> {
    FIFO.lock().unwrap_or_else(|e| e.into_inner())
}

/// A: hands `job` to B, in order; waits while B holds [`MOST`].
pub(super) fn send(job: Job) {
    let mut f = fifo();
    if !f.started {
        f.started = true;
        if let Err(e) = std::thread::Builder::new()
            .name("victory-send".into())
            .spawn(worker)
        {
            super::fail(format_args!(
                "no thread to send submissions (VICTORY_SUBMIT_PIPE=1): {e}"
            ));
        }
    }
    if f.jobs.len() >= MOST {
        let waiting = std::time::Instant::now();
        while f.jobs.len() >= MOST {
            f = MOVED.wait(f).unwrap_or_else(|e| e.into_inner());
        }
        STATS[1].fetch_add(1, Ordering::Relaxed);
        STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    f.jobs.push_back(job);
    drop(f);
    MOVED.notify_all();
}

/// Waits until B has sent every job given so far (nothing if B never ran):
/// before anything else goes to the queue.
pub(super) fn drain() {
    let mut f = fifo();
    if f.jobs.is_empty() && !f.busy {
        return;
    }
    let waiting = std::time::Instant::now();
    while !f.jobs.is_empty() || f.busy {
        f = MOVED.wait(f).unwrap_or_else(|e| e.into_inner());
    }
    STATS[3].fetch_add(1, Ordering::Relaxed);
    STATS[4].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Tests: B takes nothing until released.
#[cfg(test)]
pub(super) fn hold(held: bool) {
    fifo().held = held;
    MOVED.notify_all();
}

/// Jobs B holds now (tests).
#[cfg(test)]
pub(super) fn queued() -> usize {
    let f = fifo();
    f.jobs.len() + usize::from(f.busy)
}

fn worker() {
    let Some(host) = host() else {
        return;
    };
    loop {
        let job = {
            let mut f = fifo();
            while f.jobs.is_empty() || f.held {
                f = MOVED.wait(f).unwrap_or_else(|e| e.into_inner());
            }
            f.busy = true;
            f.jobs.pop_front()
        };
        if let Some(job) = job {
            host.pipe_send(job);
            STATS[0].fetch_add(1, Ordering::Relaxed);
        }
        fifo().busy = false;
        MOVED.notify_all();
        // What landed meanwhile, recycled here, off the submitting thread.
        land();
    }
}

impl Host {
    /// B: `job`'s lists to the queue, behind the C4 table's flush, and the
    /// fence's value behind them; the card clock's signal after.
    fn pipe_send(&self, job: Job) {
        crate::c4table::flush(&self.device, &self.queue);
        // SAFETY: closed lists; the fence is ours; values come in A's order.
        let signalled = unsafe {
            self.queue.ExecuteCommandLists(&job.lists);
            self.queue.Signal(&self.fence, job.value)
        };
        self.card_sent();
        if let Err(e) = signalled {
            super::fail(format_args!(
                "a submission sent ahead could not be followed by a signal ({e}, VICTORY_SUBMIT_PIPE=1)"
            ));
        }
    }
}

/// The pipe's line with the frame lines, per frame over `frames` (since the
/// start; nothing without the switch).
pub(super) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s = STATS
        .each_ref()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "submissions in two stages per frame (VICTORY_SUBMIT_PIPE): {:.1} sent by victory-send; the submitting thread waited for room {:.2} times, {:.2} ms, and for the sends to drain {:.2} times, {:.2} ms",
        s[0],
        s[1],
        s[2] / 1000.0,
        s[3],
        s[4] / 1000.0
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces that need no card: B holds at most `MOST`, a drain waits
    /// for what B holds, and B keeps A's order (checked by the fence values
    /// on the software adapter in `host_card_tests`).
    #[test]
    fn a_drain_with_nothing_given_returns_at_once() {
        drain();
    }
}
