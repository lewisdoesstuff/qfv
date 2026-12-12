//! Wave 28B (`victory_mem::w28b`): the release's fork-join (the hash of the
//! pushed runs, the fills and the changed runs' copies) without waiting for
//! helpers that have not started.
//!
//! [`run_parallel`](super::release::run_parallel) hands share `tid` of
//! `nthreads` to worker `tid` and then waits until **every** worker has
//! woken and checked in, even one with no share: on a machine whose cores
//! the title keeps busy, a worker parked a moment ago may wait hundreds of
//! microseconds for a core, and the release waits with it (run 2136: the
//! hash's wall 494 ms a 10 s for ~600 ms of hashing CPU in all, ~1.2 threads'
//! worth). Here the shares are claimed: the caller and the helpers that are
//! running take the next unclaimed share from a counter until none is left,
//! and the caller then waits only for shares under way. A helper that wakes
//! after the job is closed leaves it alone (it never touches the caller's
//! closure).
//!
//! Same answer: `f(share, shares)` is called exactly once for every share
//! of `0..shares`, as `run_parallel` calls `f(tid, nthreads)`; the callers'
//! closures cut their work by `(share, shares)` alone.
//!
//! **Safety of the closure.** A helper may call `f` only between a
//! successful *enter* (an increment of `entered` while the job's `CLOSED`
//! bit is clear, one compare-and-swap) and its *exit*; the caller sets
//! `CLOSED` once every share is claimed and then waits until the exits
//! match the entries it saw at the close. So `f` (on the caller's stack) is
//! never called after [`run`] returns.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// `Job::state`: set once the caller closed the job.
const CLOSED: u64 = 1 << 63;

struct Job {
    /// `CLOSED` and the number of helpers that entered.
    state: AtomicU64,
    /// Helpers that left (after their last share).
    exited: AtomicU64,
    /// The next unclaimed share.
    next: AtomicUsize,
    shares: usize,
    /// The caller's `&(dyn Fn(usize, usize) + Sync)`, as its two words;
    /// read only between an enter and its exit.
    f: [usize; 2],
    /// A helper's share panicked (the caller panics too).
    panicked: AtomicBool,
    /// Shares the helpers ran.
    by_helpers: AtomicU64,
    /// The caller is parked waiting for exits.
    caller_parked: AtomicBool,
    park: Mutex<()>,
    exits: Condvar,
}

impl Job {
    /// Runs shares until none is left; returns how many.
    fn work(&self, f: &(dyn Fn(usize, usize) + Sync)) -> u64 {
        let mut n = 0;
        loop {
            let s = self.next.fetch_add(1, Ordering::Relaxed);
            if s >= self.shares {
                return n;
            }
            f(s, self.shares);
            n += 1;
        }
    }
}

struct Pool {
    /// The current job (`None` between jobs).
    job: Mutex<Option<Arc<Job>>>,
    /// Bumped for each job.
    epoch: AtomicU64,
    parked: AtomicUsize,
    park: Mutex<()>,
    wake: Condvar,
    /// One caller at a time (another runs its job inline).
    busy: Mutex<()>,
    helpers: usize,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Helpers in the pool (`VICTORY_VK_W28B_HELPERS`, default 5: with the
/// caller, the release's 6 push threads).
fn helpers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_W28B_HELPERS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(5)
            .clamp(1, 15)
    })
}

fn pool() -> &'static Pool {
    static P: OnceLock<&'static Pool> = OnceLock::new();
    P.get_or_init(|| {
        let p: &'static Pool = Box::leak(Box::new(Pool {
            job: Mutex::new(None),
            epoch: AtomicU64::new(0),
            parked: AtomicUsize::new(0),
            park: Mutex::new(()),
            wake: Condvar::new(),
            busy: Mutex::new(()),
            helpers: helpers(),
        }));
        for i in 1..=p.helpers {
            let _ = std::thread::Builder::new()
                .name(format!("vk-rel-{i}"))
                .spawn(move || helper(p));
        }
        p
    })
}

fn helper(p: &'static Pool) {
    // As the vk-par workers: the title's own priority.
    crate::set_current_thread_priority(2);
    let mut seen = 0u64;
    loop {
        // A short spin (back-to-back jobs), then park.
        let mut spins = 0u32;
        let mut now = p.epoch.load(Ordering::Acquire);
        while now == seen {
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
                now = p.epoch.load(Ordering::Acquire);
                continue;
            }
            let mut g = lock(&p.park);
            p.parked.fetch_add(1, Ordering::SeqCst);
            loop {
                now = p.epoch.load(Ordering::SeqCst);
                if now != seen {
                    break;
                }
                g = p.wake.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            p.parked.fetch_sub(1, Ordering::SeqCst);
            break;
        }
        seen = now;
        let Some(job) = lock(&p.job).clone() else {
            continue;
        };
        // Enter, unless closed.
        let mut s = job.state.load(Ordering::Acquire);
        let entered = loop {
            if s & CLOSED != 0 {
                break false;
            }
            match job
                .state
                .compare_exchange_weak(s, s + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break true,
                Err(now) => s = now,
            }
        };
        if !entered {
            continue;
        }
        // SAFETY: entered while open: the caller waits for this exit before
        // it returns, so the closure behind `f` is alive until then.
        let f: &(dyn Fn(usize, usize) + Sync) = unsafe { std::mem::transmute(job.f) };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.work(f)));
        match ran {
            Ok(n) => {
                job.by_helpers.fetch_add(n, Ordering::Relaxed);
            }
            Err(_) => job.panicked.store(true, Ordering::Relaxed),
        }
        job.exited.fetch_add(1, Ordering::SeqCst);
        if job.caller_parked.load(Ordering::SeqCst) {
            let _g = lock(&job.park);
            job.exits.notify_all();
        }
    }
}

/// What a [`run`] did (counters).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Ran {
    /// Shares the helpers ran (the rest ran on the caller).
    pub(crate) by_helpers: u64,
    /// Helpers that entered.
    pub(crate) entered: u64,
    /// The pool was busy: every share ran on the caller.
    pub(crate) inline: bool,
}

/// `f(share, shares)` once for every share of `0..shares`, on the caller and
/// the pool's helpers that are running; returns once every share is done.
/// `shares <= 1`, a busy pool or a nested call: every share on the caller.
pub(crate) fn run<F: Fn(usize, usize) + Sync>(shares: usize, f: F) -> Ran {
    if shares == 0 {
        return Ran::default();
    }
    let inline = |f: &F| {
        for s in 0..shares {
            f(s, shares);
        }
        Ran {
            inline: true,
            ..Ran::default()
        }
    };
    if shares == 1 {
        return inline(&f);
    }
    let p = pool();
    let Ok(_busy) = p.busy.try_lock() else {
        return inline(&f);
    };
    let fr: &(dyn Fn(usize, usize) + Sync) = &f;
    // SAFETY: a fat reference is two words; see the module doc for its life.
    let words: [usize; 2] = unsafe { std::mem::transmute(fr) };
    let job = Arc::new(Job {
        state: AtomicU64::new(0),
        exited: AtomicU64::new(0),
        next: AtomicUsize::new(0),
        shares,
        f: words,
        panicked: AtomicBool::new(false),
        by_helpers: AtomicU64::new(0),
        caller_parked: AtomicBool::new(false),
        park: Mutex::new(()),
        exits: Condvar::new(),
    });
    *lock(&p.job) = Some(job.clone());
    p.epoch.fetch_add(1, Ordering::SeqCst);
    if p.parked.load(Ordering::SeqCst) != 0 {
        let _g = lock(&p.park);
        p.wake.notify_all();
    }
    // The caller's own shares; a panic here still closes the job and waits
    // (the guard), so no helper is left with the closure.
    struct Close<'a>(&'a Job, &'a Pool);
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            let job = self.0;
            let entered = job.state.fetch_or(CLOSED, Ordering::AcqRel) & !CLOSED;
            let mut spins = 0u32;
            while job.exited.load(Ordering::Acquire) < entered {
                if spins < 1024 {
                    std::hint::spin_loop();
                    spins += 1;
                    continue;
                }
                let mut g = lock(&job.park);
                job.caller_parked.store(true, Ordering::SeqCst);
                while job.exited.load(Ordering::SeqCst) < entered {
                    g = job.exits.wait(g).unwrap_or_else(PoisonError::into_inner);
                }
                job.caller_parked.store(false, Ordering::SeqCst);
                break;
            }
            *lock(&self.1.job) = None;
        }
    }
    let entered = {
        let _close = Close(&job, p);
        job.work(fr);
        job.state.load(Ordering::Acquire) & !CLOSED
    };
    assert!(
        !job.panicked.load(Ordering::Relaxed),
        "vk-rel: a release share panicked on a helper"
    );
    Ran {
        by_helpers: job.by_helpers.load(Ordering::Relaxed),
        entered: job.exited.load(Ordering::Relaxed).max(entered),
        inline: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_w28b_every_share_runs_once_whoever_runs_it() {
        for shares in [1usize, 2, 3, 7, 24, 100, 1000] {
            for _ in 0..50 {
                let hits: Vec<AtomicUsize> = (0..shares).map(|_| AtomicUsize::new(0)).collect();
                run(shares, |s, n| {
                    assert_eq!(n, shares);
                    hits[s].fetch_add(1, Ordering::Relaxed);
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "every share once ({shares})"
                );
            }
        }
    }

    #[test]
    fn vk_cpu_w28b_results_match_a_serial_pass() {
        // A byte-cut job, as the release's hash: per share, a sum of its
        // slice into its own slot; the result equals the serial one.
        let data: Vec<u64> = (0..100_000u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9))
            .collect();
        let want: u64 = data.iter().fold(0u64, |a, &x| a.wrapping_add(x));
        for shares in [2usize, 6, 24] {
            let out: Vec<AtomicU64> = (0..shares).map(|_| AtomicU64::new(0)).collect();
            run(shares, |s, n| {
                let step = data.len().div_ceil(n);
                let (lo, hi) = ((s * step).min(data.len()), ((s + 1) * step).min(data.len()));
                let sum = data[lo..hi].iter().fold(0u64, |a, &x| a.wrapping_add(x));
                out[s].store(sum, Ordering::Relaxed);
            });
            let got = out
                .iter()
                .fold(0u64, |a, x| a.wrapping_add(x.load(Ordering::Relaxed)));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn vk_cpu_w28b_a_slow_share_is_waited_for_and_the_closure_outlives_it() {
        // Shares that sleep: the call returns only after all of them ran,
        // and from many threads at once (busy pool: inline) the same holds.
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..20 {
                        let done = AtomicUsize::new(0);
                        run(8, |_, _| {
                            std::thread::sleep(std::time::Duration::from_micros(200));
                            done.fetch_add(1, Ordering::Relaxed);
                        });
                        assert_eq!(done.load(Ordering::Relaxed), 8);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }
}
