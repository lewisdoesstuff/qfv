//! Storage workers for reads that have waited too long
//! (`VICTORY_DSTORAGE_LATE`, on unless `0`; flips in-run by A/B lap).
//!
//! **Why.** The title streams in bursts of 2,000 to 4,000 reads, and to
//! inflate one takes about 0.3 s of a processor. The workers run below the
//! title's job threads (`super::below_normal`), which keep every processor
//! of a 6-core PC busy, so most of a burst waited for the moments in which
//! they leave one (12-23, 5600X, 1080p drive: 160-200 ms from Submit to the
//! start in the mean and 1-2 s for the last ones; 0.2-1 s in the mean and up
//! to 4.6 s after a jump of the camera), and cars, signs and lamps stood
//! there unfinished meanwhile. With all the workers at the title's level
//! (`VICTORY_DSTORAGE_PRIORITY=2`) the mean was 60 ms, but each burst took
//! four processors from the title at once, and p90 of the frames rose by
//! 2 ms.
//!
//! **What.** These workers run at the level of the title's job threads and
//! sleep until a read has waited for a while, each one longer than the one
//! before ([`LATE_MS`]). Then they run reads, in the scheduler's order like
//! the others, until none waits that long. So a burst always gets a
//! processor, a second one if that is not enough, and only a long queue
//! takes as many from the title as the workers may use; a read that comes
//! alone never meets them. They count against the bound on decodes
//! (`super::active_max`) but do not wait for it: the workers that fill the
//! bound may be the ones without a processor.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::{Lanes, Scheduler, prof, run};

/// How long after the title's Submit a read is late, for each worker. The
/// first one comes after about two frames, the second for the usual burst,
/// the others for a jump of the camera.
const LATE_MS: [u64; MOST] = [50, 200, 400, 800];
/// Workers at most.
const MOST: usize = 4;
/// The shortest sleep between two looks: also when a late read finds no room
/// in the staging buffer.
const AGAIN: Duration = Duration::from_millis(2);

/// Reads each worker ran since the 10 s line.
static TAKEN: [AtomicU64; MOST] = [const { AtomicU64::new(0) }; MOST];

/// How many reads each worker ran since the last call, as `a/b/c/d`.
pub(super) fn taken() -> String {
    TAKEN
        .each_ref()
        .map(|t| t.swap(0, Relaxed).to_string())
        .join("/")
}

/// Starts them: as many as may decode at once.
pub(super) fn start(scheduler: &'static Scheduler) {
    use victory_mem::cpu::{Pool, threads};
    let n = match threads(Pool::DstorageActiveMax) {
        0 => MOST,
        n => n.min(MOST),
    };
    for i in 0..n {
        if let Err(e) = std::thread::Builder::new()
            .name(format!("dstorage late {i}"))
            .spawn(move || work(scheduler, i))
        {
            tracing::warn!("dstorage: no worker {i} for late reads: {e}");
        }
    }
}

/// How long until a read submitted at `oldest` is `late`, at `now`: zero if
/// it is, and half of `late` if none waits (no Submit has to wake these
/// workers).
fn left(oldest: Option<Instant>, now: Instant, late: Duration) -> Duration {
    oldest.map_or(late / 2, |at| {
        late.saturating_sub(now.saturating_duration_since(at))
    })
}

impl Lanes {
    /// When the read that waits longest was submitted.
    fn oldest(&self) -> Option<Instant> {
        self.lanes
            .values()
            .filter_map(|l| l.read_at.front().copied())
            .min()
    }
}

/// Worker `i`.
fn work(scheduler: &'static Scheduler, i: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        // SAFETY: a plain call on our own thread's pseudo-handle.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    }
    prof::worker();
    let late = Duration::from_millis(LATE_MS[i]);
    loop {
        let mut lanes = scheduler.lock();
        let mut wait = late / 2;
        while victory_gpu::dstorage_late() {
            wait = left(lanes.oldest(), Instant::now(), late);
            if !wait.is_zero() {
                break;
            }
            let Some(job) = lanes.start() else {
                break;
            };
            TAKEN[i].fetch_add(1, Relaxed);
            lanes = run(scheduler, lanes, job);
        }
        drop(lanes);
        std::thread::sleep(wait.clamp(AGAIN, late / 2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_is_late_after_its_workers_time() {
        let now = Instant::now();
        let ms = Duration::from_millis;
        let ago = |t| Some(now - ms(t));
        assert_eq!(left(None, now, ms(50)), ms(25));
        assert_eq!(left(ago(0), now, ms(50)), ms(50));
        assert_eq!(left(ago(20), now, ms(50)), ms(30));
        assert_eq!(left(ago(50), now, ms(50)), Duration::ZERO);
        assert_eq!(left(ago(50), now, ms(200)), ms(150));
        assert_eq!(left(ago(5000), now, ms(800)), Duration::ZERO);
    }
}
