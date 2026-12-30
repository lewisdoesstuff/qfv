//! A priority ceiling for the locks the frame's threads share with
//! background threads (`VICTORY_LOCK_CEILING`, on by default; `=0` off;
//! flips in-run by A/B lap).
//!
//! **Why.** The title runs a dozen job threads at `THREAD_PRIORITY_HIGHEST`,
//! as many as a 6-core PC has logical processors, and its texture streaming
//! thread below normal; our own helpers are at normal or below. A thread
//! below `HIGHEST` therefore loses its processor whenever a job thread wakes,
//! also in the middle of a lock (ours, or one inside the driver) that the
//! recording threads or `vk-pipe-submit` want next, and gets it back
//! milliseconds later. Windows does not lend the waiter's priority to the
//! holder of a `Mutex` or an `RwLock`. Kernel traces with readying threads
//! (12-23, 5600X, 1080p; `vk/CPU-SCALING-CLEAN-SLATE-PLAN-2026-12-23.md` in
//! the notes): of the chain of threads that ends in each present, 5.4 ms of
//! a 27.7 ms frame in the house and 5.0 of 25.5 ms in a drive were spent on
//! such a holder, 3 to 10 ms at a time and up to 30, nearly all of it
//! runnable without a processor.
//!
//! **What.** [`raise`] puts the calling thread at
//! `THREAD_PRIORITY_TIME_CRITICAL` until the guard it returns is dropped, if
//! the thread's own priority is below `HIGHEST`; other threads pay one
//! thread-local read. Guards nest (the outermost one sets and restores). It
//! is for short stretches that hold a shared lock or call the driver: the
//! three system calls cost about a microsecond. A helper that does little
//! else is raised for good instead ([`helper`]; the submit path's threads:
//! `victory_vk::feed_prio`).
//!
//! **What it costs a low thread.** Windows boosts a thread for a moment when
//! it wakes from a wait, which can bring one below normal level with the job
//! threads. Putting a priority back ends the boost (12-23: 141 of 141 were
//! gone). So a low thread that passes a guard right after a wait has to wait
//! for a free processor again, as if it had not been boosted.
//!
//! The title sets its threads' priorities itself: a low thread's own is read
//! at every outermost guard, a high one's at every [`LOOK_EVERY`]th, and one
//! set while a guard is held stays.

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// `THREAD_PRIORITY_HIGHEST`: what the title's job and recording threads run
/// at. A thread at or above it is left alone.
pub const FLOOR: i32 = 2;
/// `THREAD_PRIORITY_TIME_CRITICAL`: the ceiling.
pub const TOP: i32 = 15;
/// Guards of a thread at or above [`FLOOR`] between two looks at its priority.
pub const LOOK_EVERY: u32 = 256;

/// 0: nobody asked yet, the environment decides; 1: off; 2: on.
static SET: AtomicU8 = AtomicU8::new(0);
/// Outermost guards that raised a thread (the 10 s line takes them).
static RAISES: AtomicU64 = AtomicU64::new(0);

/// Whether [`raise`] raises now.
#[inline]
pub fn on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => ask_env(),
    }
}

/// Reads the environment once and keeps the answer in [`SET`]; one that
/// [`set`] put there meanwhile stays.
#[cold]
fn ask_env() -> bool {
    let on = std::env::var("VICTORY_LOCK_CEILING").map_or(true, |v| v.trim() != "0");
    match SET.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed) {
        Ok(_) => on,
        Err(now) => now == 2,
    }
}

/// Sets the switch, from the glue's in-run A/B.
pub fn set(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

#[cfg(test)]
thread_local! {
    static MINE: Cell<u64> = const { Cell::new(0) };
}

/// [`take_raises`] of the calling thread alone.
#[cfg(test)]
pub(crate) fn raises_of_this_thread() -> u64 {
    MINE.replace(0)
}

/// The outermost guards that raised a thread since the last call.
pub fn take_raises() -> u64 {
    RAISES.swap(0, Relaxed)
}

/// What this thread knows of itself.
#[derive(Clone, Copy)]
struct Own {
    /// The priority to go back to, while guards are held.
    prio: i32,
    /// Guards until the next look, for a thread that needs none.
    skip: u32,
    /// Guards held now.
    depth: u32,
}

thread_local! {
    static OWN: Cell<Own> = const { Cell::new(Own { prio: 0, skip: 0, depth: 0 }) };
}

/// The calling thread's raised priority, until dropped ([`raise`]). Bind it
/// before the lock it is for, so that the lock is let go first.
#[must_use = "the priority goes back when this is dropped"]
pub struct Ceiling {
    raised: bool,
    /// Of this thread: not `Send`.
    _thread: PhantomData<*const ()>,
}

/// Raises the calling thread until the guard is dropped, if its own priority
/// is below [`FLOOR`] (module docs).
#[inline]
pub fn raise() -> Ceiling {
    Ceiling {
        // A thread being torn down is left as it is.
        raised: OWN.try_with(enter).unwrap_or(false),
        _thread: PhantomData,
    }
}

/// `VICTORY_MEM_PROTECT_CEILING` (default on; needs [`on`]): the holders of
/// the memory engine's locks (the protect shards, the guard table) and of
/// xmem's (the page table, the view list, a section's commits) are raised,
/// whichever thread they are. The descriptor sync's take of the title's writes
/// slept up to 18.8 ms on them (run 2902), and the release waits for the same.
/// Not every caller raised itself: the title's streaming thread took them in
/// `ReadFile`, a DirectStorage worker while it committed a page, the reclaim's
/// thread while it opened guards.
#[inline]
pub fn mem_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_MEM_PROTECT_CEILING").map_or(true, |v| v.trim() != "0")
    })
}

/// [`raise`] with [`mem_on`].
#[inline]
pub fn raise_for_mem() -> Option<Ceiling> {
    // (A model's threads share one of the system's.)
    (!cfg!(loom) && mem_on()).then(raise)
}

/// A lock's guard, its holder raised until the lock is let go (the fields drop
/// in this order).
pub struct AtCeiling<G> {
    guard: G,
    _up: Option<Ceiling>,
}

/// What `lock` returns, taken with the thread raised already
/// ([`raise_for_mem`]).
#[inline]
pub fn at_ceiling<G>(lock: impl FnOnce() -> G) -> AtCeiling<G> {
    let up = raise_for_mem();
    AtCeiling {
        guard: lock(),
        _up: up,
    }
}

impl<G: std::ops::Deref> std::ops::Deref for AtCeiling<G> {
    type Target = G::Target;
    #[inline]
    fn deref(&self) -> &G::Target {
        &self.guard
    }
}

impl<G: std::ops::DerefMut> std::ops::DerefMut for AtCeiling<G> {
    #[inline]
    fn deref_mut(&mut self) -> &mut G::Target {
        &mut self.guard
    }
}

#[inline]
fn enter(own: &Cell<Own>) -> bool {
    let mut o = own.get();
    // `skip` is 0 while guards are held.
    if o.skip != 0 {
        o.skip -= 1;
        own.set(o);
        return false;
    }
    enter_slow(own)
}

#[cold]
fn enter_slow(own: &Cell<Own>) -> bool {
    let mut o = own.get();
    if o.depth > 0 {
        o.depth += 1;
        own.set(o);
        return true;
    }
    if !on() {
        return false;
    }
    // Not known: as if it needed nothing.
    o.prio = os::priority().unwrap_or(FLOOR);
    let raise = o.prio < FLOOR && os::set_priority(TOP);
    if raise {
        o.depth = 1;
        RAISES.fetch_add(1, Relaxed);
        #[cfg(test)]
        MINE.set(MINE.get() + 1);
    } else {
        o.skip = LOOK_EVERY;
    }
    own.set(o);
    raise
}

impl Drop for Ceiling {
    #[inline]
    fn drop(&mut self) {
        if self.raised {
            leave();
        }
    }
}

#[cold]
fn leave() {
    let _ = OWN.try_with(|own| {
        let mut o = own.get();
        o.depth = o.depth.saturating_sub(1);
        own.set(o);
        // One the title set meanwhile stays.
        if o.depth == 0 && os::priority() == Some(TOP) {
            os::set_priority(o.prio);
        }
    });
}

/// At the top of a background helper's loop: the thread at the ceiling while
/// the switch is on, at `base` while it is off. For one that does little but
/// hold the shared locks or call the driver, in short bursts; [`raise`] then
/// costs it nothing.
pub fn helper(base: i32) {
    thread_local! {
        static AT: Cell<i32> = const { Cell::new(i32::MIN) };
    }
    let want = if on() { TOP } else { base };
    if AT.with(Cell::get) != want && os::set_priority(want) {
        AT.with(|at| at.set(want));
    }
}

/// Sets a helper thread's steady base priority (below [`FLOOR`]) so [`raise`]
/// lifts it to [`TOP`] only for the short intervals it holds a shared lock,
/// instead of preempting title recording threads during lock-free work.
pub fn set_base(base: i32) {
    thread_local! {
        static AT: Cell<i32> = const { Cell::new(i32::MIN) };
    }
    if AT.with(Cell::get) != base && os::set_priority(base) {
        AT.with(|at| at.set(base));
    }
}

#[cfg(windows)]
mod os {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority,
    };

    /// `THREAD_PRIORITY_ERROR_RETURN` (`MAXLONG`).
    const ERROR_RETURN: i32 = i32::MAX;

    pub fn priority() -> Option<i32> {
        // SAFETY: the pseudo handle of the calling thread.
        let p = unsafe { GetThreadPriority(GetCurrentThread()) };
        (p != ERROR_RETURN).then_some(p)
    }

    pub fn set_priority(p: i32) -> bool {
        // SAFETY: the pseudo handle of the calling thread.
        unsafe { SetThreadPriority(GetCurrentThread(), p) != 0 }
    }
}

/// Elsewhere (native tests on Linux) a priority is a number per thread.
#[cfg(not(windows))]
mod os {
    use std::cell::Cell;

    thread_local! {
        static PRIO: Cell<i32> = const { Cell::new(0) };
    }

    #[allow(clippy::unnecessary_wraps)]
    pub fn priority() -> Option<i32> {
        Some(PRIO.with(Cell::get))
    }

    pub fn set_priority(p: i32) -> bool {
        PRIO.with(|c| c.set(p));
        true
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Runs `f` on a thread of its own (the state is the thread's) with the
    /// switch as given. One test at a time: the switch is the process's.
    pub(crate) fn on_thread(on: bool, f: impl FnOnce() + Send + 'static) {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        set(on);
        std::thread::spawn(f).join().unwrap();
        SET.store(0, Relaxed);
    }

    fn now() -> i32 {
        os::priority().unwrap()
    }

    #[test]
    fn ceiling_raises_a_low_thread_and_gives_its_priority_back() {
        on_thread(true, || {
            for own in [-2, -1, 0, 1] {
                assert!(os::set_priority(own));
                {
                    let _up = raise();
                    assert_eq!(now(), TOP);
                }
                assert_eq!(now(), own);
            }
        });
    }

    #[test]
    fn ceiling_covers_a_lock_until_it_is_let_go() {
        on_thread(true, || {
            assert!(os::set_priority(-1));
            let m = std::sync::Mutex::new(5);
            let mut g = at_ceiling(|| {
                assert_eq!(now(), TOP, "raised before the lock is asked for");
                m.lock().unwrap()
            });
            *g += 1;
            assert_eq!((*g, now()), (6, TOP));
            // Raised while the guard drops: the lock goes first.
            drop(g);
            assert!(m.try_lock().is_ok());
            assert_eq!(now(), -1);
        });
    }

    /// The environment is asked once; a switch set meanwhile stays.
    #[test]
    fn ceiling_keeps_the_environments_answer() {
        on_thread(true, || {
            SET.store(0, Relaxed);
            let env = on();
            assert_eq!(SET.load(Relaxed), if env { 2 } else { 1 });
            set(!env);
            assert_eq!((on(), ask_env()), (!env, !env));
        });
    }

    #[test]
    fn ceiling_nests() {
        on_thread(true, || {
            assert!(os::set_priority(-1));
            let a = raise();
            let b = raise();
            drop(a);
            assert_eq!(now(), TOP, "the other guard is still held");
            let c = raise();
            drop(b);
            assert_eq!(now(), TOP);
            drop(c);
            assert_eq!(now(), -1);
        });
    }

    #[test]
    fn ceiling_leaves_a_high_thread_alone() {
        on_thread(true, || {
            assert!(os::set_priority(FLOOR));
            for _ in 0..3 {
                let up = raise();
                assert!(!up.raised);
                assert_eq!(now(), FLOOR);
            }
            // A priority set meanwhile is noticed at the next look.
            assert!(os::set_priority(-1));
            assert!((0..=LOOK_EVERY).any(|_| raise().raised), "looked at again");
            assert_eq!(now(), -1);
        });
    }

    #[test]
    fn ceiling_keeps_a_priority_set_while_it_is_held() {
        on_thread(true, || {
            assert!(os::set_priority(-1));
            let up = raise();
            // The title, from another thread.
            assert!(os::set_priority(1));
            drop(up);
            assert_eq!(now(), 1);
            drop(raise());
            assert_eq!(now(), 1, "and it is the one given back next");
        });
    }

    #[test]
    fn ceiling_helper_follows_the_switch() {
        on_thread(true, || {
            helper(0);
            assert_eq!(now(), TOP);
            assert!(!raise().raised, "already there");
            set(false);
            helper(0);
            assert_eq!(now(), 0);
            set(true);
            helper(0);
            assert_eq!(now(), TOP);
        });
    }

    #[test]
    fn ceiling_off_does_nothing_and_a_guard_outlives_the_switch() {
        on_thread(false, || {
            assert!(os::set_priority(-1));
            let up = raise();
            assert!(!up.raised);
            assert_eq!(now(), -1);
            set(true);
            // Made while off: its drop restores nothing.
            drop(up);
            let up = raise();
            assert_eq!(now(), TOP);
            set(false);
            drop(up);
            assert_eq!(now(), -1, "raised while on, given back while off");
        });
    }
}
