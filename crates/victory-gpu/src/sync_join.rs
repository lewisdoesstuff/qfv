//! vk-sync-page-fast: the descriptor sync's fork-join, for jobs that share
//! their work through a cursor of their own (`sync_own_pages`, the submit
//! thread's help with a bg batch).
//!
//! `victory_vk::mem::release::run_parallel` runs its job once per worker
//! index and its caller waits until every pool worker has woken and checked
//! in, even when the caller took all the pages itself meanwhile. Under load
//! (the title keeps ~9 of 12 threads busy) a parked worker's wake can take
//! longer than the pages: run 1893's own pages took ~7 µs of wall a page
//! across 6 threads for ~8 µs of work a page.
//!
//! Here a worker joins a job only while it is open: the caller runs the job
//! itself at once, closes it when its own call returns (the cursor is spent,
//! so a later joiner would find nothing), and waits only for the workers that
//! joined. A worker that wakes after the close goes back to sleep.
//! `VICTORY_VK_SYNC_JOIN` (default on; `0`: `run_parallel` as before; in-run
//! A/B-able).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

/// The job word's closed bit; the low bits count the workers that joined.
const CLOSED: u64 = 1 << 31;
const JOINED: u64 = CLOSED - 1;

struct Pool {
    /// One caller at a time; a caller that finds the pool busy runs its job
    /// alone (the job shares its work through its own cursor).
    run_lock: Mutex<()>,
    /// `seq << 32 | CLOSED | joined`.
    state: AtomicU64,
    /// Workers that joined the current job and returned from it.
    left: AtomicU32,
    /// At most this many workers join the current job.
    limit: AtomicU32,
    fn_data: AtomicUsize,
    fn_vtable: AtomicUsize,
    parked: AtomicU32,
    caller_parked: AtomicBool,
    park: Mutex<()>,
    wake: Condvar,
    finished: Condvar,
    workers: usize,
}

static POOL: OnceLock<Pool> = OnceLock::new();

thread_local! {
    /// Set on the pool's own threads: a nested call runs inline.
    static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `[jobs, workers joined, ns the callers waited for joined workers]` since
/// the last [`counts`] (the sync's 10 s line).
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`COUNTS`], taken.
pub(crate) fn counts() -> [u64; 3] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

/// Whether the sync's parallel pages use this pool.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_SYNC_JOIN", on)
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        // One fewer than the sync's threads (the caller joins in), from the
        // host's topology, not from whichever caller came first: 5 on a
        // 12-thread CPU (`victory_mem::cpu`).
        let workers = crate::cores::threads(victory_mem::cpu::Pool::SyncJoin);
        for idx in 1..=workers {
            let _ = std::thread::Builder::new()
                .name(format!("vk-sync-join-{idx}"))
                .spawn(worker);
        }
        Pool {
            run_lock: Mutex::new(()),
            state: AtomicU64::new(CLOSED),
            left: AtomicU32::new(0),
            limit: AtomicU32::new(0),
            fn_data: AtomicUsize::new(0),
            fn_vtable: AtomicUsize::new(0),
            parked: AtomicU32::new(0),
            caller_parked: AtomicBool::new(false),
            park: Mutex::new(()),
            wake: Condvar::new(),
            finished: Condvar::new(),
            workers,
        }
    })
}

/// The memory engine's parallel runner (its CPU watch's hot-unit hashes,
/// `victory_mem::Engine::set_par_runner`): this pool, while
/// `VICTORY_VK_WATCH_PAR_HASH` is on (default; in-run A/B-able).
fn mem_runner(job: &(dyn Fn() + Sync)) {
    if crate::toggled!("VICTORY_VK_WATCH_PAR_HASH", on) {
        run(crate::descriptor::sync_threads(), job);
    } else {
        job();
    }
}

/// Registers [`mem_runner`] with the memory engine (once).
pub(crate) fn register_mem_runner() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| victory_mem::Engine::set_par_runner(mem_runner));
}

/// This thread's executed cycles (user and kernel, not the time it waited
/// or was preempted): `QueryThreadCycleTime`.
pub(crate) fn thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut c = 0u64;
    // SAFETY: the pseudo-handle of the current thread; `c` is written.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// Raise this thread to the title's priority, as the `vk-par` pool's.
fn raise_priority() {
    if std::env::var("VICTORY_VK_THREAD_PRIORITY").as_deref() == Ok("0") {
        return;
    }
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo-handle of the current thread is always valid.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), 2) };
}

fn worker() {
    raise_priority();
    IN_POOL.with(|c| c.set(true));
    // The pool is made by the first caller, which spawns this thread from
    // inside `get_or_init`: wait for it.
    let p = loop {
        if let Some(p) = POOL.get() {
            break p;
        }
        std::thread::yield_now();
    };
    let mut seen = p.state.load(Ordering::Acquire) >> 32;
    loop {
        // A new job: a short spin (back-to-back calls), then park.
        let mut s = p.state.load(Ordering::Acquire);
        let mut spins = 0u32;
        while s >> 32 == seen {
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
                s = p.state.load(Ordering::Acquire);
                continue;
            }
            let mut g = p.park.lock().unwrap_or_else(PoisonError::into_inner);
            p.parked.fetch_add(1, Ordering::SeqCst);
            loop {
                s = p.state.load(Ordering::SeqCst);
                if s >> 32 != seen {
                    break;
                }
                g = p.wake.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            p.parked.fetch_sub(1, Ordering::SeqCst);
            break;
        }
        seen = s >> 32;
        // Join while the job is open and has room.
        let limit = u64::from(p.limit.load(Ordering::Acquire));
        let mut cur = s;
        let joined = loop {
            if cur >> 32 != seen || cur & CLOSED != 0 || cur & JOINED >= limit {
                break false;
            }
            match p
                .state
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break true,
                Err(now) => cur = now,
            }
        };
        if !joined {
            continue;
        }
        let (data, vtable) = (
            p.fn_data.load(Ordering::Acquire),
            p.fn_vtable.load(Ordering::Acquire),
        );
        // SAFETY: a worker that joined the job (counted before the caller
        // closed it) runs while the caller waits for it, so the closure on
        // the caller's stack is live; the pointers were stored before the
        // job's state was published (Release) and read after the join
        // (AcqRel).
        let f: &(dyn Fn() + Sync) = unsafe { std::mem::transmute([data, vtable]) };
        f();
        p.left.fetch_add(1, Ordering::SeqCst);
        if p.caller_parked.load(Ordering::SeqCst) {
            let _g = p.park.lock().unwrap_or_else(PoisonError::into_inner);
            p.finished.notify_one();
        }
    }
}

/// Runs `f` on this thread and on up to `threads - 1` pool workers that wake
/// while this thread is still in it. `f` must share its work through a
/// cursor of its own (every call may find nothing left), so a worker that
/// joins late or never costs nothing.
pub(crate) fn run<F: Fn() + Sync>(threads: usize, f: F) {
    if threads <= 1 || IN_POOL.with(std::cell::Cell::get) {
        f();
        return;
    }
    let p = pool();
    let Ok(_guard) = p.run_lock.try_lock() else {
        f();
        return;
    };
    let job: &(dyn Fn() + Sync) = &f;
    // SAFETY: a `&dyn` is two words (data, vtable).
    let [data, vtable]: [usize; 2] = unsafe { std::mem::transmute(job) };
    p.fn_data.store(data, Ordering::Relaxed);
    p.fn_vtable.store(vtable, Ordering::Relaxed);
    p.limit
        .store((threads - 1).min(p.workers) as u32, Ordering::Relaxed);
    p.left.store(0, Ordering::Relaxed);
    let seq = (p.state.load(Ordering::Relaxed) >> 32).wrapping_add(1) & 0xFFFF_FFFF;
    p.state.store(seq << 32, Ordering::SeqCst);
    if p.parked.load(Ordering::SeqCst) != 0 {
        let _g = p.park.lock().unwrap_or_else(PoisonError::into_inner);
        p.wake.notify_all();
    }
    f();
    let joined = (p.state.fetch_or(CLOSED, Ordering::AcqRel) & JOINED) as u32;
    let t_wait = std::time::Instant::now();
    let mut spins = 0u32;
    while p.left.load(Ordering::Acquire) < joined {
        if spins < 2048 {
            std::hint::spin_loop();
            spins += 1;
            continue;
        }
        let mut g = p.park.lock().unwrap_or_else(PoisonError::into_inner);
        p.caller_parked.store(true, Ordering::SeqCst);
        while p.left.load(Ordering::SeqCst) < joined {
            g = p.finished.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        p.caller_parked.store(false, Ordering::SeqCst);
        break;
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(u64::from(joined), Ordering::Relaxed);
    COUNTS[2].fetch_add(t_wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every item of a shared cursor is taken once, over many jobs, whoever
    /// joins.
    #[test]
    fn join_takes_every_item_once() {
        for round in 0..200 {
            let n = 1 + round % 97;
            let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
            let cursor = AtomicUsize::new(0);
            run(6, || {
                loop {
                    let i = cursor.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    if i % 7 == 0 {
                        std::thread::yield_now();
                    }
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    /// The caller returns only after every worker that joined has left its
    /// call (the closure's borrows end with `run`).
    #[test]
    fn caller_waits_for_joined_workers() {
        for _ in 0..100 {
            let inside = AtomicU32::new(0);
            let max_after = AtomicU32::new(0);
            run(4, || {
                inside.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_micros(200));
                inside.fetch_sub(1, Ordering::SeqCst);
            });
            max_after.fetch_max(inside.load(Ordering::SeqCst), Ordering::SeqCst);
            assert_eq!(max_after.load(Ordering::SeqCst), 0);
        }
    }
}
