//! T2.3 v2: lock ranks for the pipelined submit
//! (`vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §3.3, invariants I2 and I3).
//!
//! - **I2.** No thread waits on the pipe queue (room for a flush, a drain,
//!   `wait_done`) while it holds a lock the `vk-pipe-submit` worker can take:
//!   anything ranked above [`Rank::Co`]. [`may_wait_on_pipe`] checks it;
//!   `pipe::PipeQueue` calls it before each of those waits.
//! - **I3.** Ranked locks are taken in increasing rank. [`Ranked::lock`]
//!   checks it before it blocks (a `try_lock` never waits, so it is not
//!   checked, only noted).
//!
//! [`Ranked`] is a poison-tolerant mutex with a rank. It always notes the OS
//! thread id of its holder per rank ([`owner`]: two atomic stores a lock;
//! the pipe's hang dump names the holders of `st`, `CO` and the ring hub).
//! The checker itself is off unless `VICTORY_LOCK_RANK=1` (`=panic`: panic
//! on a violation; `=0`: off), the glue's default ([`set_default`]: on in
//! diagnostics builds with the pipe on), or [`check_here`] on a thread.
//! With it on, each thread keeps the ranks it holds (a thread-local array)
//! and a violation is logged (16 times) and counted ([`violations`]). In
//! this crate's own tests a violation panics.
//!
//! The ranks are the plan's proposal, except that `gfx_queue` is last: it is
//! a leaf (nothing is taken under it; `submit.rs` "Lock order: `st` ->
//! `gfx_queue`"). Ranks with no lock wired yet (the engine's protect shards,
//! the guard table, the vk_tex locks, `VIEWS`, the reverse-map shards,
//! `addr`) are named here so their owners can wrap them with the same type.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, TryLockError, WaitTimeoutResult};
use std::time::Duration;

/// A lock's place in the order (lower first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Rank {
    /// The glue's ECL coalescing state (`vkq::coalesce::CO`): title threads
    /// only; the worker never takes it (I0).
    Co = 0,
    /// The submitter's state (`submit::Shared::st`).
    St,
    /// victory-mem's protect shards (`lock_protect_*`).
    ProtectShard,
    /// The engine's guard table.
    GuardTable,
    /// vk_tex residency.
    TexResid,
    /// vk_tex's texture table.
    TexTable,
    /// The descriptor views (`descriptor/view_table.rs` `VIEWS`).
    Views,
    /// The reverse-map shards (`vkdesc/rev_shards.rs` `rev_masked`).
    RevShard,
    /// The ring's write-watch hub (`vram_home.rs` `VK_RING_DIRTY_HUB`).
    Hub,
    /// The backend's address map.
    Addr,
    /// H26: the swapchain's external synchronisation
    /// (`submit::Shared::swapchain`): the flip's acquire and the
    /// `vk-present` thread's `vkQueuePresentKHR`; only `gfx_queue` is taken
    /// under it.
    Swapchain,
    /// The graphics queue's leaf lock (`submit::Shared::gfx_queue`).
    GfxQueue,
}

/// Ranks there are.
pub const RANKS: usize = 12;

impl Rank {
    pub const ALL: [Rank; RANKS] = [
        Rank::Co,
        Rank::St,
        Rank::ProtectShard,
        Rank::GuardTable,
        Rank::TexResid,
        Rank::TexTable,
        Rank::Views,
        Rank::RevShard,
        Rank::Hub,
        Rank::Addr,
        Rank::Swapchain,
        Rank::GfxQueue,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Rank::Co => "co",
            Rank::St => "st",
            Rank::ProtectShard => "protect",
            Rank::GuardTable => "guard",
            Rank::TexResid => "tex_resid",
            Rank::TexTable => "tex_table",
            Rank::Views => "views",
            Rank::RevShard => "rev",
            Rank::Hub => "hub",
            Rank::Addr => "addr",
            Rank::Swapchain => "swapchain",
            Rank::GfxQueue => "gfx_queue",
        }
    }
}

/// The checker's mode: not read yet, off, on (log and count), on (panic).
const UNSET: u8 = 0;
const OFF: u8 = 1;
const LOG: u8 = 2;
const PANIC: u8 = 3;

static MODE: AtomicU8 = AtomicU8::new(UNSET);
static VIOLATIONS: AtomicU64 = AtomicU64::new(0);
/// Per rank: the OS thread id holding a lock of that rank (0: none). One
/// lock per rank in a process (st, CO, the hub); with several, the last
/// taker.
static OWNERS: [AtomicU32; RANKS] = [const { AtomicU32::new(0) }; RANKS];

thread_local! {
    /// Locks of each rank this thread holds (only kept while checking).
    static HELD: Cell<[u8; RANKS]> = const { Cell::new([0; RANKS]) };
    /// [`check_here`]: this thread checks whatever the process mode.
    static HERE: Cell<bool> = const { Cell::new(false) };
    /// This thread's OS id, once asked.
    static TID: Cell<u32> = const { Cell::new(0) };
}

fn mode_from_env() -> u8 {
    match std::env::var("VICTORY_LOCK_RANK").as_deref().map(str::trim) {
        Ok("1") | Ok("on") => LOG,
        Ok("panic") => PANIC,
        Ok(_) => OFF,
        Err(_) => UNSET,
    }
}

fn mode() -> u8 {
    let m = MODE.load(Ordering::Relaxed);
    if m != UNSET {
        return m;
    }
    let m = match mode_from_env() {
        UNSET => OFF,
        m => m,
    };
    // A `set_default` that raced this keeps its value.
    let _ = MODE.compare_exchange(UNSET, m, Ordering::Relaxed, Ordering::Relaxed);
    MODE.load(Ordering::Relaxed)
}

/// The glue's default with `VICTORY_LOCK_RANK` unset (on in diagnostics
/// builds once the pipe is on). The variable, when set, wins. Safe at any
/// time: a lock taken before notes nothing and undoes nothing.
pub fn set_default(on: bool) {
    if mode_from_env() == UNSET {
        MODE.store(if on { LOG } else { OFF }, Ordering::Relaxed);
    }
}

/// Whether the checker runs (process mode, or this thread's [`check_here`]).
pub fn checking() -> bool {
    HERE.with(Cell::get) || mode() >= LOG
}

/// This thread checks (and panics on a violation in this crate's tests),
/// whatever the process mode. For tests.
pub fn check_here(on: bool) {
    HERE.with(|h| h.set(on));
}

/// Violations seen so far (the pipe's 10 s line).
pub fn violations() -> u64 {
    VIOLATIONS.load(Ordering::Relaxed)
}

/// The OS id of the thread holding a lock of `rank` now (0: none).
pub fn owner(rank: Rank) -> u32 {
    OWNERS[rank as usize].load(Ordering::Relaxed)
}

/// The calling thread's OS id (Windows: what a debugger and a minidump
/// show; elsewhere a process-unique number).
pub fn os_tid() -> u32 {
    TID.with(|t| {
        let mut id = t.get();
        if id == 0 {
            id = raw_tid();
            t.set(id);
        }
        id
    })
}

#[cfg(windows)]
fn raw_tid() -> u32 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }
    // SAFETY: no arguments; the calling thread's id.
    unsafe { GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn raw_tid() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The ranks this thread holds (only while checking; else empty).
pub fn held() -> Vec<Rank> {
    let h = HELD.with(Cell::get);
    Rank::ALL
        .iter()
        .copied()
        .filter(|&r| h[r as usize] > 0)
        .collect()
}

fn violation(what: std::fmt::Arguments<'_>) {
    let n = VIOLATIONS.fetch_add(1, Ordering::Relaxed);
    let panic = cfg!(test) || mode() == PANIC;
    if n < 16 {
        tracing::error!(
            held = ?held(),
            tid = os_tid(),
            "vk lockrank: {what} (said 16 times)"
        );
    }
    if panic {
        panic!("vk lockrank: {what}");
    }
}

/// I2: the caller is about to wait on the pipe queue (`what`). Every lock it
/// holds must be `CO` (or none).
pub fn may_wait_on_pipe(what: &str) {
    if !checking() {
        return;
    }
    let h = HELD.with(Cell::get);
    if let Some(r) = Rank::ALL[1..].iter().find(|&&r| h[r as usize] > 0) {
        violation(format_args!(
            "I2: waiting on the pipe queue ({what}) while holding {}",
            r.name()
        ));
    }
}

/// Before taking `rank` (`blocking`: a wait is possible): checks I3, then
/// notes it. Whether it was noted (the guard undoes exactly that).
fn enter(rank: Rank, blocking: bool) -> bool {
    if !checking() {
        return false;
    }
    let mut h = HELD.with(Cell::get);
    if blocking
        && let Some(top) = Rank::ALL[rank as usize + 1..]
            .iter()
            .rev()
            .find(|&&r| h[r as usize] > 0)
    {
        violation(format_args!(
            "I3: taking {} while holding {} (a higher rank)",
            rank.name(),
            top.name()
        ));
    }
    h[rank as usize] = h[rank as usize].saturating_add(1);
    HELD.with(|c| c.set(h));
    true
}

fn exit(rank: Rank) {
    HELD.with(|c| {
        let mut h = c.get();
        h[rank as usize] = h[rank as usize].saturating_sub(1);
        c.set(h);
    });
}

fn own(rank: Rank) {
    OWNERS[rank as usize].store(os_tid(), Ordering::Relaxed);
}

fn disown(rank: Rank) {
    let _ =
        OWNERS[rank as usize].compare_exchange(os_tid(), 0, Ordering::Relaxed, Ordering::Relaxed);
}

/// `try_lock` found the lock taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WouldBlock;

/// A mutex with a rank (see the module notes). A panicked holder does not
/// poison it.
pub struct Ranked<T> {
    rank: Rank,
    m: Mutex<T>,
}

impl<T> Ranked<T> {
    pub const fn new(rank: Rank, v: T) -> Ranked<T> {
        Ranked {
            rank,
            m: Mutex::new(v),
        }
    }

    pub fn rank(&self) -> Rank {
        self.rank
    }

    /// Takes the lock (I3 is checked before it may block).
    pub fn lock(&self) -> RankedGuard<'_, T> {
        let noted = enter(self.rank, true);
        let g = self.m.lock().unwrap_or_else(|e| e.into_inner());
        own(self.rank);
        RankedGuard {
            g: Some(g),
            rank: self.rank,
            noted,
        }
    }

    /// Takes the lock if it is free (never waits, so I3 is not checked).
    pub fn try_lock(&self) -> Result<RankedGuard<'_, T>, WouldBlock> {
        let g = match self.m.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(WouldBlock),
        };
        let noted = enter(self.rank, false);
        own(self.rank);
        Ok(RankedGuard {
            g: Some(g),
            rank: self.rank,
            noted,
        })
    }
}

/// A held [`Ranked`] lock.
pub struct RankedGuard<'a, T> {
    g: Option<MutexGuard<'a, T>>,
    rank: Rank,
    noted: bool,
}

impl<T> RankedGuard<'_, T> {
    /// `Condvar::wait_timeout` on the held lock: it is given up (and its
    /// owner and rank with it) while waiting.
    pub fn wait_timeout(mut self, cv: &Condvar, dur: Duration) -> (Self, WaitTimeoutResult) {
        let g = self.g.take().expect("a held guard");
        disown(self.rank);
        if self.noted {
            exit(self.rank);
        }
        let (g, r) = cv.wait_timeout(g, dur).unwrap_or_else(|e| e.into_inner());
        if self.noted {
            // Taken again where it was taken first: no new order to check.
            HELD.with(|c| {
                let mut h = c.get();
                h[self.rank as usize] = h[self.rank as usize].saturating_add(1);
                c.set(h);
            });
        }
        own(self.rank);
        self.g = Some(g);
        (self, r)
    }
}

impl<T> std::ops::Deref for RankedGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.g.as_deref().expect("a held guard")
    }
}

impl<T> std::ops::DerefMut for RankedGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.g.as_deref_mut().expect("a held guard")
    }
}

impl<T> Drop for RankedGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(g) = self.g.take() {
            disown(self.rank);
            drop(g);
            if self.noted {
                exit(self.rank);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    /// Runs `f` on a new thread that checks; its panic message if it panicked.
    fn checked<F: FnOnce() + Send + 'static>(f: F) -> Option<String> {
        std::thread::spawn(move || {
            check_here(true);
            f();
        })
        .join()
        .err()
        .map(|p| {
            p.downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default()
        })
    }

    #[test]
    fn vk_cpu_lockrank_increasing_order_is_clean() {
        let a = Arc::new(Ranked::new(Rank::Co, 0u32));
        let b = Arc::new(Ranked::new(Rank::St, 0u32));
        let c = Arc::new(Ranked::new(Rank::Hub, 0u32));
        let d = Arc::new(Ranked::new(Rank::GfxQueue, ()));
        let r = checked(move || {
            let _a = a.lock();
            let mut b = b.lock();
            *b += 1;
            let _c = c.lock();
            let _d = d.lock();
            assert_eq!(held(), vec![Rank::Co, Rank::St, Rank::Hub, Rank::GfxQueue]);
            drop(_d);
            drop(_c);
            drop(b);
            assert_eq!(held(), vec![Rank::Co]);
            // I2 with only CO held is fine.
            may_wait_on_pipe("test");
        });
        assert_eq!(r, None);
    }

    #[test]
    fn vk_cpu_lockrank_an_inversion_is_reported() {
        let hub = Arc::new(Ranked::new(Rank::Hub, ()));
        let st = Arc::new(Ranked::new(Rank::St, ()));
        let before = violations();
        let r = checked(move || {
            let _h = hub.lock();
            // The C1 shape: the hub's callback taking the submitter.
            let _s = st.lock();
        });
        let e = r.expect("the inversion panics in tests");
        assert!(
            e.contains("I3") && e.contains("st") && e.contains("hub"),
            "{e}"
        );
        assert!(violations() > before);
    }

    #[test]
    fn vk_cpu_lockrank_a_pipe_wait_under_st_is_reported() {
        let st = Arc::new(Ranked::new(Rank::St, ()));
        let r = checked(move || {
            let _s = st.lock();
            may_wait_on_pipe("drain");
        });
        let e = r.expect("I2 panics in tests");
        assert!(
            e.contains("I2") && e.contains("drain") && e.contains("st"),
            "{e}"
        );
    }

    #[test]
    fn vk_cpu_lockrank_try_lock_is_noted_but_not_checked() {
        let st = Arc::new(Ranked::new(Rank::St, ()));
        let co = Arc::new(Ranked::new(Rank::Co, ()));
        let r = checked(move || {
            let _s = st.lock();
            // Lower rank under a higher one, but a try never waits.
            let g = co.try_lock().expect("free");
            assert_eq!(held(), vec![Rank::Co, Rank::St]);
            drop(g);
            assert_eq!(held(), vec![Rank::St]);
        });
        assert_eq!(r, None);
    }

    #[test]
    fn vk_cpu_lockrank_owner_is_the_holder_and_cleared_after() {
        let l = Arc::new(Ranked::new(Rank::Addr, 5u32));
        let (tx, rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let l2 = l.clone();
        let t = std::thread::spawn(move || {
            let g = l2.lock();
            tx.send(os_tid()).unwrap();
            let _ = go_rx.recv();
            drop(g);
        });
        let tid = rx.recv().unwrap();
        assert_ne!(tid, 0);
        assert_eq!(owner(Rank::Addr), tid);
        assert_eq!(l.try_lock().err(), Some(WouldBlock));
        go_tx.send(()).unwrap();
        t.join().unwrap();
        assert_eq!(owner(Rank::Addr), 0);
        assert_eq!(*l.lock(), 5);
    }

    #[test]
    fn vk_cpu_lockrank_wait_timeout_gives_the_lock_up_and_takes_it_back() {
        let l = Arc::new((Ranked::new(Rank::GuardTable, 0u32), Condvar::new()));
        let r = checked(move || {
            let g = l.0.lock();
            let (mut g, to) = g.wait_timeout(&l.1, Duration::from_millis(5));
            assert!(to.timed_out());
            *g += 1;
            assert_eq!(held(), vec![Rank::GuardTable]);
            assert_eq!(owner(Rank::GuardTable), os_tid());
            drop(g);
            assert!(held().is_empty());
        });
        assert_eq!(r, None);
    }

    #[test]
    fn vk_cpu_lockrank_off_threads_note_nothing() {
        // This test's own thread does not check (the process mode is off
        // in tests unless VICTORY_LOCK_RANK is set).
        if mode_from_env() != UNSET {
            return;
        }
        let hub = Ranked::new(Rank::Hub, ());
        let st = Ranked::new(Rank::St, ());
        let _h = hub.lock();
        let _s = st.lock();
        assert!(held().is_empty());
        may_wait_on_pipe("unchecked");
    }
}
