//! H31 (`VICTORY_VK_TEX_POOL` in victory-gpu's walk, on; `=0` off): the
//! release hook's texture walk on a claim pool of its own.
//!
//! The walk's batches ran on the shared `vk-par` pool
//! ([`run_parallel`](crate::mem::release::run_parallel)), which hands share
//! `tid` to worker `tid` and then waits until **every** worker (7 on a
//! 12-thread CPU) has woken and checked in, even those with no share. The
//! walk runs one batch of ~4 textures per release (run 2418, 4K drive:
//! 1,400-1,700 batches a 10 s), its workers park between releases, and on a
//! machine whose cores the title keeps busy a parked worker may wait a while
//! for a core: `vk-pipe-submit` waits with it (2418: the batches' wall
//! 716-1,286 ms a 10 s for ~3.3 s of CPU on 6 threads). Wave 28B found and
//! fixed the same for the release's hash (`mem/claim_pool.rs`; this module
//! is its design, kept apart so the walk never shares a pool with the
//! release or the title side's `sync_heaps`).
//!
//! Here the shares are claimed: the caller and the helpers that are running
//! take the next unclaimed share from a counter until none is left, and the
//! caller then waits only for shares under way. A helper that wakes after
//! the job is closed leaves it alone (it never touches the caller's
//! closure). The caller first runs its `lead` (the walk records the previous
//! batch's card halves there, on its own thread, as `run_parallel`'s share 0
//! did) while the helpers already take shares.
//!
//! **Safety of the closure.** A helper may call `f` only between a
//! successful *enter* (an increment of `entered` while the job's `CLOSED`
//! bit is clear, one compare-and-swap) and its *exit*; the caller sets
//! `CLOSED` once it has run out of shares and then waits until the exits
//! match the entries it saw at the close. So `f` (on the caller's stack) is
//! never called after [`run_lead`] returns.
//!
//! **Nesting.** The helpers, and the caller while it runs a job, are "in
//! the pool" ([`in_pool`]): the texture code's own fork-joins (a big
//! subresource's stripe hash, an uncached read) run inline there, as they
//! did inside a `vk-par` share.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// `Job::state`: set once the caller closed the job.
const CLOSED: u64 = 1 << 63;

thread_local! {
    /// A helper, or a caller inside [`run_lead`].
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread runs a share of the texture pool now (a helper, or a
/// caller inside [`run_lead`]): fork-joins from here run inline.
pub fn in_pool() -> bool {
    IN_POOL.with(Cell::get)
}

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
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Helpers: one fewer than the walk's threads
/// (`VICTORY_VK_TEX_PAR_THREADS` / the host's topology: 6 on a 12-thread
/// CPU, so 5 beside the caller), at least one.
fn helpers() -> usize {
    victory_mem::cpu::threads(victory_mem::cpu::Pool::TexPar)
        .saturating_sub(1)
        .max(1)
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
        }));
        for i in 1..=helpers() {
            let _ = std::thread::Builder::new()
                .name(format!("vk-texp-{i}"))
                .spawn(move || helper(p));
        }
        p
    })
}

fn helper(p: &'static Pool) {
    // As the vk-par workers: the title's own priority.
    crate::set_current_thread_priority(2);
    IN_POOL.with(|c| c.set(true));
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

/// What a [`run_lead`] did (counters).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Ran {
    /// Shares the helpers ran (the rest ran on the caller).
    pub by_helpers: u64,
    /// Helpers that entered.
    pub entered: u64,
    /// The pool was busy (or nested, or one share): every share ran on the
    /// caller.
    pub inline: bool,
    /// ns the caller waited, after its last share, for helpers' shares
    /// under way (the fork-join's own cost).
    pub join_wait_ns: u64,
}

/// Counters since the start: calls, shares, shares the helpers ran, calls
/// run inline, ns the callers waited for helpers.
static TOTALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `[calls, shares, by_helpers, inline, join_wait_ns]` since the start
/// (monotonic; a reader keeps its own last values).
pub fn totals() -> [u64; 5] {
    std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed))
}

fn count(shares: usize, ran: &Ran) {
    TOTALS[0].fetch_add(1, Ordering::Relaxed);
    TOTALS[1].fetch_add(shares as u64, Ordering::Relaxed);
    TOTALS[2].fetch_add(ran.by_helpers, Ordering::Relaxed);
    TOTALS[3].fetch_add(u64::from(ran.inline), Ordering::Relaxed);
    TOTALS[4].fetch_add(ran.join_wait_ns, Ordering::Relaxed);
}

/// Marks the calling thread as in the pool until dropped (restoring what it
/// was: a nested call stays marked).
struct InPool(bool);

impl InPool {
    fn take() -> InPool {
        InPool(IN_POOL.with(|c| c.replace(true)))
    }
}

impl Drop for InPool {
    fn drop(&mut self) {
        IN_POOL.with(|c| c.set(self.0));
    }
}

/// `lead()` on the caller, and `f(share, shares)` once for every share of
/// `0..shares` on the caller and the pool's helpers that are running;
/// returns once `lead` and every share are done. `shares <= 1`, a busy
/// pool or a call from inside the pool: `lead` and every share on the
/// caller, in turn. `lead` runs before the caller takes a share, while the
/// helpers (woken first) already take theirs.
pub fn run_lead<L: FnOnce(), F: Fn(usize, usize) + Sync>(shares: usize, lead: L, f: F) -> Ran {
    let inline = |lead: L, f: &F| {
        let _in = InPool::take();
        lead();
        for s in 0..shares {
            f(s, shares);
        }
        Ran {
            inline: true,
            ..Ran::default()
        }
    };
    if shares <= 1 || in_pool() {
        let ran = inline(lead, &f);
        count(shares, &ran);
        return ran;
    }
    let p = pool();
    let Ok(_busy) = p.busy.try_lock() else {
        let ran = inline(lead, &f);
        count(shares, &ran);
        return ran;
    };
    let _in = InPool::take();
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
    // The caller's lead and shares; a panic in either still closes the job
    // and waits (the guard), so no helper is left with the closure.
    struct Close<'a> {
        job: &'a Job,
        pool: &'a Pool,
        wait_ns: &'a mut u64,
    }
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            let job = self.job;
            let entered = job.state.fetch_or(CLOSED, Ordering::AcqRel) & !CLOSED;
            let t0 = std::time::Instant::now();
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
            *self.wait_ns = t0.elapsed().as_nanos() as u64;
            *lock(&self.pool.job) = None;
        }
    }
    let mut join_wait_ns = 0u64;
    let entered = {
        let _close = Close {
            job: &job,
            pool: p,
            wait_ns: &mut join_wait_ns,
        };
        lead();
        job.work(fr);
        job.state.load(Ordering::Acquire) & !CLOSED
    };
    assert!(
        !job.panicked.load(Ordering::Relaxed),
        "vk-texp: a texture turn panicked on a helper"
    );
    let ran = Ran {
        by_helpers: job.by_helpers.load(Ordering::Relaxed),
        entered: job.exited.load(Ordering::Relaxed).max(entered),
        inline: false,
        join_wait_ns,
    };
    count(shares, &ran);
    ran
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_h31_every_share_runs_once_and_the_lead_once() {
        for shares in [0usize, 1, 2, 3, 7, 24, 100, 1000] {
            for _ in 0..50 {
                let hits: Vec<AtomicUsize> = (0..shares).map(|_| AtomicUsize::new(0)).collect();
                let lead = AtomicUsize::new(0);
                let caller = std::thread::current().id();
                run_lead(
                    shares,
                    || {
                        // The lead runs on the caller, inside the pool.
                        assert_eq!(std::thread::current().id(), caller);
                        assert!(in_pool());
                        lead.fetch_add(1, Ordering::Relaxed);
                    },
                    |s, n| {
                        assert_eq!(n, shares);
                        assert!(in_pool(), "a share runs in the pool");
                        hits[s].fetch_add(1, Ordering::Relaxed);
                    },
                );
                assert_eq!(lead.load(Ordering::Relaxed), 1, "the lead once ({shares})");
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "every share once ({shares})"
                );
                assert!(!in_pool(), "the caller leaves the pool");
            }
        }
    }

    #[test]
    fn vk_cpu_h31_results_match_a_serial_pass() {
        let data: Vec<u64> = (0..100_000u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9))
            .collect();
        let want: u64 = data.iter().fold(0u64, |a, &x| a.wrapping_add(x));
        for shares in [2usize, 6, 24] {
            let out: Vec<AtomicU64> = (0..shares).map(|_| AtomicU64::new(0)).collect();
            run_lead(
                shares,
                || {},
                |s, n| {
                    let step = data.len().div_ceil(n);
                    let (lo, hi) = ((s * step).min(data.len()), ((s + 1) * step).min(data.len()));
                    let sum = data[lo..hi].iter().fold(0u64, |a, &x| a.wrapping_add(x));
                    out[s].store(sum, Ordering::Relaxed);
                },
            );
            let got = out
                .iter()
                .fold(0u64, |a, x| a.wrapping_add(x.load(Ordering::Relaxed)));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn vk_cpu_h31_slow_shares_are_waited_for_from_many_callers() {
        // Shares that sleep: the call returns only after all of them ran,
        // and from many threads at once (busy pool: inline) the same holds.
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..20 {
                        let done = AtomicUsize::new(0);
                        let led = AtomicBool::new(false);
                        run_lead(
                            8,
                            || {
                                std::thread::sleep(std::time::Duration::from_micros(300));
                                led.store(true, Ordering::Relaxed);
                            },
                            |_, _| {
                                std::thread::sleep(std::time::Duration::from_micros(200));
                                done.fetch_add(1, Ordering::Relaxed);
                            },
                        );
                        assert!(led.load(Ordering::Relaxed));
                        assert_eq!(done.load(Ordering::Relaxed), 8);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn vk_cpu_h31_a_nested_call_runs_inline() {
        let inner_inline = AtomicUsize::new(0);
        let inner_runs = AtomicUsize::new(0);
        run_lead(
            4,
            || {},
            |_, _| {
                let r = run_lead(
                    3,
                    || {},
                    |_, _| {
                        inner_runs.fetch_add(1, Ordering::Relaxed);
                    },
                );
                if r.inline {
                    inner_inline.fetch_add(1, Ordering::Relaxed);
                }
            },
        );
        assert_eq!(inner_runs.load(Ordering::Relaxed), 12);
        assert_eq!(inner_inline.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn vk_cpu_h31_shares_that_see_a_stop_do_nothing() {
        // The walk's use: shares that see a stop flag return at once; the
        // ones before the stop ran, the call still returns after all.
        let stop = AtomicBool::new(false);
        let ran = AtomicUsize::new(0);
        run_lead(
            64,
            || {},
            |s, _| {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                if s >= 10 {
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
                ran.fetch_add(1, Ordering::Relaxed);
            },
        );
        // A share claimed before the stop may still see it (it checks after
        // its claim), so fewer than 10 can run; never more.
        let n = ran.load(Ordering::Relaxed);
        assert!(n <= 10, "{n}");
    }
}
