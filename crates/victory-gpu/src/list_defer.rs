//! `VICTORY_DEFER_LISTS`: the title's list calls are recorded, not run, on
//! its own threads, and run in order on threads of ours when it closes the
//! list (cpath/DEFERRED-RECORDING.md).
//!
//! Run 610's timeline: the frame is gated by stretches where one or two of
//! the title's recording threads work alone, 80-90% of that time in our
//! list-call code (binding, descriptor tables, the driver's calls), while
//! the others wait for that thread's job. Recorded and run later, that code
//! leaves the title's chain; what stays on its threads is a copy of each
//! call's arguments.
//!
//! - **Latched per list** at its creation and at each reset: a list records
//!   all its calls or none, so a live flip (`crate::toggled!`) takes effect
//!   at list boundaries. Order within a list is what the calls' state
//!   depends on.
//! - **A call recorded** keeps its arguments by value, and what its
//!   pointers point to as owned copies (barrier arrays, constants,
//!   viewports, copy locations and the like); the call then runs as it
//!   would have, on a thread of ours, with pointers to those copies.
//! - **At close** the list's calls go to the pool (`VICTORY_DEFER_WORKERS`,
//!   4 by default), which runs them and the close in order.
//! - **Waited for**: a submission (`crate::queue`'s execute, on the title's
//!   thread) waits for each list it names before taking its host side; a
//!   reset or release of a list waits for its last recording first.
//! - **Not recorded**: calls that return something the title uses
//!   (`allocate_upload`, queries, allocator calls), and the device's
//!   descriptor writes, which are not list calls.
//!
//! What the GPU would read at execution (title memory, descriptor heaps,
//! indirect arguments) is read later than before but still before the
//! submission: no less what it would read than at the call.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::object::This;

/// Whether lists that are reset (or made) from now on record their calls:
/// on by default since run 621 (solo in-run A/B, mission1: wall -5.3 +-3.5
/// ms, t=-3.0, 4/4 cycles; GPU queued -10.2); `VICTORY_DEFER_LISTS=0` off.
/// 627: 8 threads (`VICTORY_DEFER_WIDE`) shortened the wait but not the
/// wall (the processor is saturated), so 4 stayed the default until run 948
/// (house, release, in-run A/B, 4 against 6: wall -5.1 +-0.5 ms, t=-22.4,
/// 6/6 cycles; a submission's wait for its recordings 27.8 -> 17.1 ms;
/// 9.5 of 12 logical processors busy): 6 now.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_DEFER_LISTS", on)
}

/// The pool's threads (`VICTORY_DEFER_WORKERS`, 6 by default since run
/// 948, 1 to 16).
fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_DEFER_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(6usize)
            .clamp(1, 16)
    })
}

/// `VICTORY_DEFER_WIDE` (toggled!, live): as many threads again
/// ([`workers`] more) take recorded lists. Run 621: with 4, a frame's
/// recordings ran 222 ms of calls and the title's submitting thread waited
/// 50 ms a frame for them, with 5 of 12 logical processors idle.
fn wide() -> bool {
    crate::toggled!("VICTORY_DEFER_WIDE")
}

/// The wide half's threads (`VICTORY_DEFER_WIDE_EXTRA`, 0 to 16; as many
/// as [`workers`] by default): with `=2` and 4 workers the live flip is 4
/// against 6 threads (main 11-30: 8.25 of 12 logical processors busy in
/// run 942, not saturated as in 627).
fn extra() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_DEFER_WIDE_EXTRA")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(workers)
            .min(16)
    })
}

/// Pool threads taking recordings now.
fn active() -> usize {
    if wide() {
        workers() + extra()
    } else {
        workers()
    }
}

/// Microseconds since the first stamp (never 0): when a recording was
/// closed, given to the pool, began and ended ([`Job`]'s stamps), for
/// `crate::ecl_async`'s split of a submission's wait.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
        + 1
}

thread_local! {
    /// This thread runs recorded calls (a pool thread, or a test's).
    static RUNNING: Cell<bool> = const { Cell::new(false) };
    /// The title list whose recording this thread runs (0: none).
    static FOR: Cell<usize> = const { Cell::new(0) };
}

/// The title list whose recording this thread runs now (0: none, or not
/// a pool thread).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn recording_for() -> usize {
    FOR.get()
}

/// Recorded calls (`crate::call_arena`).
use crate::call_arena::Recs;

/// Arguments that hold raw pointers, moved into a recorded call. Sound
/// because what they point to is either an owned copy moved along with
/// them, or an object of ours or the host's that the title keeps alive
/// until the list has run (as D3D12 requires of it).
pub(crate) struct Own<T>(T);

// SAFETY: see above.
unsafe impl<T> Send for Own<T> {}

impl<T> Own<T> {
    pub(crate) fn new(value: T) -> Self {
        Own(value)
    }
    /// The value (a method, so a closure moves the whole wrapper).
    pub(crate) fn take(self) -> T {
        self.0
    }
}

/// `count` values at `ptr` as a copy the recorded call holds
/// (`crate::call_arena::copy`).
pub(crate) fn copy<T: Copy>(ptr: *const T, count: usize) -> crate::call_arena::Args<T> {
    crate::call_arena::copy(ptr, count)
}

/// The pointer a recorded call passes for a copy made by [`copy`].
pub(crate) fn ptr<T: Copy>(copied: &crate::call_arena::Args<T>) -> *const T {
    crate::call_arena::ptr(copied)
}

/// A list's recorded calls once closed: done when they have run.
struct Job {
    done: Mutex<bool>,
    ran: Condvar,
    /// The title list recorded (0: none).
    list: usize,
    /// [`now_us`] when it was closed, given to the pool (past its gate),
    /// began and ended; 0 not yet.
    stamps: [AtomicU64; 4],
}

impl Job {
    fn stamp(&self, i: usize) {
        self.stamps[i].store(now_us(), Relaxed);
    }
    fn finish(&self) {
        self.stamp(3);
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.ran.notify_all();
    }
    fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.ran.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// A list's side of it: the calls recorded since its reset (`None` while
/// it runs them as they come), and its last closed recording's job.
#[derive(Default)]
pub(crate) struct Deferred {
    inner: Mutex<(Option<Recs>, Option<Arc<Job>>)>,
    /// `VICTORY_RESET_DEFER`: the open recording begins with a reset that
    /// runs only once this is met ([`Gate`]); its job is held until then.
    gate: Mutex<Option<Gate>>,
}

/// When a recording whose reset was deferred may run (`VICTORY_RESET_DEFER`):
/// the list's previous recording has run, and every submission naming the
/// list made before the reset (`crate::ecl_async`, numbers below `upto`)
/// has been taken apart, so that its parts were taken from the list before
/// the reset. Only this list's: run 723 held each recording for every
/// earlier submission, a barrier of a frame in the pool (~42 ms a
/// recording, the pool idle 10.5 -> 15.4 ms a frame).
pub(crate) struct Gate {
    prev: Option<Arc<Job>>,
    list: usize,
    upto: u64,
}

impl Gate {
    fn ready(&self) -> bool {
        self.prev
            .as_ref()
            .is_none_or(|j| *j.done.lock().unwrap_or_else(|e| e.into_inner()))
            && crate::ecl_async::list_clear_below(self.list as This, self.upto)
    }
    /// Waits for it on this thread (a title's thread: a release, or a
    /// reset run at once).
    fn wait(&self) {
        if let Some(j) = &self.prev {
            j.wait();
        }
        crate::ecl_async::wait_list_clear_below(self.list as This, self.upto);
    }
}

/// `VICTORY_RESET_DEFER` (toggled!, on by default, with and only with
/// `VICTORY_ECL_ASYNC`, see `crate::ecl_async`): a title's reset of a list whose last recording has
/// not run yet, or whose submission is not taken apart yet, does not wait
/// for them. It is recorded as the first call of the list's next recording,
/// and that recording's job is held by the pool ([`Gate`]) until the list
/// is free. Run 716: with `VICTORY_ECL_ASYNC` alone the title's wait inside
/// ExecuteCommandLists (51 ms a frame) moved to its resets (174 ms a frame
/// summed over its threads): it resets each list right after submitting it.
pub(crate) fn reset_defer() -> bool {
    #[cfg(test)]
    match RESET_FORCE.load(Relaxed) {
        1 => return false,
        2 => return on() && crate::ecl_async::on(),
        _ => {}
    }
    on() && crate::ecl_async::on()
}

/// Tests: 0 as the switch says, 1 off, 2 on.
#[cfg(test)]
pub(crate) static RESET_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a reset of `this` now would wait: its last recording is closed
/// and has not run, or a submission naming it is not taken apart.
pub(crate) fn busy(this: This) -> bool {
    let Some(d) = of(this) else {
        return false;
    };
    let inner = d.inner.lock().unwrap_or_else(|e| e.into_inner());
    inner.0.is_none()
        && (inner
            .1
            .as_ref()
            .is_some_and(|j| !*j.done.lock().unwrap_or_else(|e| e.into_inner()))
            || crate::ecl_async::names(this))
}

/// `VICTORY_RESET_DEFER`: the title resets `this` now and records into it at
/// once; `body` (the reset's own work on the list) runs first in its next
/// recording, once the list is free ([`Gate`]); `upto` is
/// `crate::ecl_async::next` at the reset. False if the list is recording
/// already (then the caller resets the usual way).
pub(crate) fn defer_reset(this: This, upto: u64, body: impl FnOnce() + Send + 'static) -> bool {
    if RUNNING.get() {
        return false;
    }
    let Some(d) = of(this) else {
        return false;
    };
    let mut inner = d.inner.lock().unwrap_or_else(|e| e.into_inner());
    if inner.0.is_some() {
        return false;
    }
    let prev = inner.1.take();
    let mut recs = Recs::fresh();
    recs.push(body);
    inner.0 = Some(recs);
    *d.gate.lock().unwrap_or_else(|e| e.into_inner()) = Some(Gate {
        prev,
        list: this as usize,
        upto,
    });
    COUNTS_RESET[0].fetch_add(1, Relaxed);
    true
}

/// Since the last frame line: resets deferred, recordings held at their
/// close, µs from held to let go (summed).
static COUNTS_RESET: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether the open recording of `this` began with a deferred reset.
pub(crate) fn reset_pending(this: This) -> bool {
    of(this).is_some_and(|d| d.gate.lock().unwrap_or_else(|e| e.into_inner()).is_some())
}

impl Deferred {
    /// A list's start: recording if the switch is on.
    pub(crate) fn new() -> Self {
        let d = Deferred::default();
        d.begin();
        d
    }

    fn begin(&self) {
        self.begin_as(on());
    }

    /// Whether calls are being recorded now (after [`Deferred::begin_as`]).
    pub(crate) fn is_recording(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .is_some()
    }

    /// Starts a recording (`recording`) or runs calls as they come.
    pub(crate) fn begin_as(&self, recording: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.0 = recording.then(Recs::fresh);
    }
}

/// The list's [`Deferred`].
fn of<'a>(this: This) -> Option<&'a Deferred> {
    crate::list::deferred_of(this)
}

/// Whether a call on `this` is to be recorded (not run here).
pub(crate) fn recording(this: This) -> bool {
    if RUNNING.get() {
        return false;
    }
    of(this).is_some_and(|d| {
        d.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .is_some()
    })
}

/// Records `call` on `this` (after [`recording`] said so).
pub(crate) fn push(this: This, call: impl FnOnce() + Send + 'static) {
    let Some(d) = of(this) else {
        return;
    };
    let mut inner = d.inner.lock().unwrap_or_else(|e| e.into_inner());
    match inner.0.as_mut() {
        Some(recs) => {
            recs.push(call);
            crate::hot_count::bump(&COUNTS[1]);
        }
        // Not recording after all (a racing reset): run it now.
        None => {
            drop(inner);
            run_now(call);
        }
    }
}

fn run_now(call: impl FnOnce()) {
    let was = RUNNING.replace(true);
    call();
    RUNNING.set(was);
}

/// At the title's close: if `this` was recording, its calls and `close`
/// go to the pool, and true (the close is done for the title).
pub(crate) fn close(this: This, close: impl FnOnce() + Send + 'static) -> bool {
    if RUNNING.get() {
        return false;
    }
    let Some(d) = of(this) else {
        return false;
    };
    let mut inner = d.inner.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut recs) = inner.0.take() else {
        return false;
    };
    recs.push(close);
    let job = Arc::new(Job {
        done: Mutex::new(false),
        ran: Condvar::new(),
        list: this as usize,
        stamps: Default::default(),
    });
    job.stamp(0);
    inner.1 = Some(job.clone());
    drop(inner);
    COUNTS[0].fetch_add(1, Relaxed);
    let gate = d.gate.lock().unwrap_or_else(|e| e.into_inner()).take();
    pool().give_after(recs, job, gate);
    true
}

/// Waits for `this`'s last closed recording to have run (a submission, a
/// reset, a release); then its host side is as if it had run at the calls.
pub(crate) fn wait(this: This) {
    let Some(d) = of(this) else {
        return;
    };
    let job = d.inner.lock().unwrap_or_else(|e| e.into_inner()).1.take();
    if let Some(job) = job {
        let started = std::time::Instant::now();
        let already = *job.done.lock().unwrap_or_else(|e| e.into_inner());
        job.wait();
        if !already {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

/// A closed recording a submission named, taken to be waited for later,
/// off the title's thread (`crate::ecl_async`).
pub(crate) struct Recorded(Arc<Job>);

impl Recorded {
    /// Whether it has run.
    pub(crate) fn done(&self) -> bool {
        *self.0.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// [`now_us`] when it was closed, given to the pool, began and ended (0:
    /// not yet).
    pub(crate) fn stamps(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.0.stamps[i].load(Relaxed))
    }
}

/// Takes `this`'s last closed recording to be waited for later (as
/// [`wait`] takes it): `None` if there is none or it was taken.
pub(crate) fn take_recorded(this: This) -> Option<Recorded> {
    of(this)?
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .take()
        .map(Recorded)
}

/// Whether this thread runs recorded calls (a pool thread).
pub(crate) fn running_here() -> bool {
    RUNNING.get()
}

/// Before a reset or release: the last recording has run, and one that was
/// left open (never closed) is run now. With `VICTORY_ECL_ASYNC`, a
/// submission that names the list and was not yet taken apart has been
/// first (its host side is taken from the list then).
pub(crate) fn before_reset(this: This) {
    if RUNNING.get() {
        return;
    }
    crate::ecl_async::wait_list(this);
    wait(this);
    let Some(d) = of(this) else {
        return;
    };
    // An open recording that begins with a deferred reset runs here, on
    // this thread: once the list is free.
    let gate = d.gate.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(gate) = gate {
        gate.wait();
    }
    let open = d.inner.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    if let Some(recs) = open {
        run_now(move || {
            let mut recs = recs;
            recs.run_all(|r| r());
            recs.recycle();
        });
    }
}

/// After a reset: recording again if the switch is on.
pub(crate) fn after_reset(this: This) {
    if RUNNING.get() {
        return;
    }
    if let Some(d) = of(this) {
        d.begin();
    }
}

/// The pool: closed recordings in the order given, run by its threads.
struct Pool {
    queue: Mutex<VecDeque<(Recs, Arc<Job>)>>,
    /// `VICTORY_RESET_DEFER`: recordings held until their [`Gate`] is met,
    /// in the order given, with when they were held.
    held: Mutex<Vec<(Gate, Recs, Arc<Job>, std::time::Instant)>>,
    /// Waited on by the first [`workers`] threads, which always take work.
    ready: Condvar,
    /// Waited on (with a timeout) by the wide half, which takes work only
    /// while [`wide`] is on.
    wide_ready: Condvar,
}

impl Pool {
    fn new() -> Pool {
        Pool {
            queue: Mutex::new(VecDeque::new()),
            held: Mutex::new(Vec::new()),
            ready: Condvar::new(),
            wide_ready: Condvar::new(),
        }
    }

    /// [`Pool::give`] once `gate` is met (at once without one).
    fn give_after(&self, recs: Recs, job: Arc<Job>, gate: Option<Gate>) {
        let Some(gate) = gate else {
            return self.give(recs, job);
        };
        {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            held.push((gate, recs, job, std::time::Instant::now()));
            HELD.fetch_add(1, Relaxed);
            COUNTS_RESET[1].fetch_add(1, Relaxed);
        }
        // It may be met already (looked at once it is in the list, so a
        // job ending meanwhile is not missed).
        self.recheck();
    }

    /// Gives the pool the held recordings whose gate is met, in order.
    fn recheck(&self) {
        if HELD.load(Relaxed) == 0 {
            return;
        }
        let free: Vec<(Recs, Arc<Job>)> = {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            let mut free = Vec::new();
            let mut i = 0;
            while i < held.len() {
                if held[i].0.ready() {
                    let (_, recs, job, since) = held.remove(i);
                    HELD.fetch_sub(1, Relaxed);
                    COUNTS_RESET[2].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
                    free.push((recs, job));
                } else {
                    i += 1;
                }
            }
            free
        };
        for (recs, job) in free {
            self.give(recs, job);
        }
    }

    fn give(&self, recs: Recs, job: Arc<Job>) {
        job.stamp(1);
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back((recs, job));
        COUNTS[5].fetch_max(q.len() as u64, Relaxed);
        drop(q);
        // One recording, one thread: one of the first half, which always
        // takes work, and with the wide half on one of it too (whichever
        // comes first takes it; the other finds nothing and sleeps again).
        // No wake is lost: a thread of a half not asleep is running and
        // looks at the queue, under its lock, before it sleeps again. The
        // wide half while shut is not woken at all: it looks every 100 ms
        // for a live flip on. Review3 §8 (run 688): `notify_all` here woke
        // every pool thread ~247 times a frame for nothing, 3.5 thread-ms
        // and the wake calls on the title's threads.
        self.ready.notify_one();
        if wide() {
            self.wide_ready.notify_one();
        }
    }

    fn work(&self, i: usize) {
        RUNNING.set(true);
        loop {
            let mut inverted = false;
            let (recs, job) = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if i < active() && !q.is_empty() {
                        // `VICTORY_DEFER_SUBMITTED_FIRST` (and measured with
                        // `VICTORY_SIGNAL_TIMES`): a recording at the head
                        // whose list no submission names yet, while one
                        // further back is named: the submission waits.
                        let mut at = 0;
                        let first = submitted_first();
                        if (first || crate::signal_times::on()) && q.len() > 1 {
                            let lists: Vec<usize> = q.iter().map(|(_, j)| j.list).collect();
                            if let Some(k) = crate::ecl_async::first_named(&lists)
                                && k > 0
                            {
                                ORDER[1].fetch_add(1, Relaxed);
                                if first {
                                    at = k;
                                } else {
                                    inverted = true;
                                }
                            }
                        }
                        ORDER[0].fetch_add(1, Relaxed);
                        if let Some(next) = q.remove(at) {
                            break next;
                        }
                    }
                    // A shut thread of the wide half looks again now and
                    // then, so a live flip on reaches it.
                    q = if i < workers() {
                        self.ready.wait(q).unwrap_or_else(|e| e.into_inner())
                    } else {
                        self.wide_ready
                            .wait_timeout(q, std::time::Duration::from_millis(100))
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                    };
                    if q.is_empty() {
                        EMPTY_WAKES.fetch_add(1, Relaxed);
                    }
                }
            };
            crate::gating_priority::apply();
            job.stamp(2);
            let started = std::time::Instant::now();
            // A call that panics is left out and the recording runs on, to
            // its close: the job is done, and its host list closed, so
            // nothing waits for it for ever (a submission, a reset,
            // `crate::ecl_async`) and nothing submits a list left open.
            let was_for = FOR.replace(job.list);
            let mut recs = recs;
            recs.run_all(|r| {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(r)).is_err() {
                    FAILED.fetch_add(1, Relaxed);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::error!(
                            "a recorded list call failed; the recording ran on without it"
                        )
                    });
                }
            });
            recs.recycle();
            FOR.set(was_for);
            if inverted {
                ORDER[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            }
            COUNTS[4].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            job.finish();
            self.recheck();
            crate::ecl_async::recording_done();
        }
    }
}

/// `VICTORY_DEFER_SUBMITTED_FIRST` (toggled!, off; flips in-run): the
/// pool takes the first recording whose list a submission names before
/// those no submission names yet (cpath, main 11-30: run 877, a title
/// signal waits ~29 ms for the recordings of the submission ahead of it;
/// the pool runs recordings in the order the lists were closed). A list's
/// own calls stay in order (one recording each); lists are independent.
fn submitted_first() -> bool {
    crate::toggled!("VICTORY_DEFER_SUBMITTED_FIRST")
}

/// Since the last [`order_counts`]: recordings taken, those taken while a
/// recording further back was named by a submission (inversions; with the
/// switch, the named one taken instead), and the microseconds of the
/// recordings run instead of a named one (without the switch).
static ORDER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`ORDER`]'s counts, taken.
pub(crate) fn order_counts() -> [u64; 3] {
    [0, 1, 2].map(|k| ORDER[k].swap(0, Relaxed))
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool::new()));
        for i in 0..workers() + extra() {
            // Normal priority (the do-not list: no starving our own work).
            let spawned = std::thread::Builder::new()
                .name(format!("victory-defer-{i}"))
                .spawn(move || pool.work(i));
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "a list worker thread could not start");
            }
        }
        pool
    })
}

/// Since the last frame line: lists whose recording went to the pool,
/// calls recorded, submissions' waits for a recording still running and
/// their microseconds, the pool's microseconds running calls, and the most
/// recordings waiting for a thread at once.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Recordings held in [`Pool::held`].
static HELD: AtomicU64 = AtomicU64::new(0);
/// Recordings that ended in a panic, since the start.
pub(crate) static FAILED: AtomicU64 = AtomicU64::new(0);

/// `crate::ecl_async` took a submission apart: held recordings may be free.
pub(crate) fn recheck() {
    if HELD.load(Relaxed) != 0 {
        pool().recheck();
    }
}

/// Since the last frame line: pool threads that woke (a wake, a timeout of
/// the wide half, or spuriously) to an empty queue.
static EMPTY_WAKES: AtomicU64 = AtomicU64::new(0);

/// With the frame line: [`COUNTS`] per frame over `frames`. Nothing while
/// no list recorded.
pub(crate) fn line(frames: f64) {
    cpu_line(frames);
    let [lists, calls, waits, wait_us, run_us, most] =
        [0, 1, 2, 3, 4, 5].map(|i| COUNTS[i].swap(0, Relaxed));
    let empty = EMPTY_WAKES.swap(0, Relaxed);
    let [deferred, held, held_us] = [0, 1, 2].map(|i| COUNTS_RESET[i].swap(0, Relaxed));
    if deferred > 0 || held > 0 {
        tracing::info!(
            "resets deferred (VICTORY_RESET_DEFER) per frame: {:.1}, recordings held at their close {:.1}, held {:.2} ms summed; {} held now",
            deferred as f64 / frames,
            held as f64 / frames,
            held_us as f64 / 1000.0 / frames,
            HELD.load(Relaxed),
        );
    }
    if lists == 0 && calls == 0 {
        return;
    }
    tracing::info!(
        "lists recorded and run on our threads (VICTORY_DEFER_LISTS={}, {} threads) per frame: {:.1} lists, {:.0} calls, run in {:.1} ms; submissions waited for {:.1} recordings still running, {:.2} ms (on the title's submitting thread); at most {most} waiting for a thread; {:.1} pool wakes to an empty queue",
        u8::from(on()),
        active(),
        lists as f64 / frames,
        calls as f64 / frames,
        run_us as f64 / 1000.0 / frames,
        waits as f64 / frames,
        wait_us as f64 / 1000.0 / frames,
        empty as f64 / frames,
    );
}

/// victory-submit's thread handle ([`note_submit_thread`]).
static SUBMIT_THREAD: OnceLock<usize> = OnceLock::new();

/// On victory-submit at its start: its handle, for [`cpu_line`].
pub(crate) fn note_submit_thread() {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread};
    let mut handle = std::ptr::null_mut();
    // SAFETY: a real handle to this thread, kept for the process's life.
    let ok = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok != 0 {
        let _ = SUBMIT_THREAD.set(handle as usize);
    }
}

/// Processor microseconds (user + kernel) of a thread, or of the process.
fn spent(thread: Option<usize>) -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessTimes, GetThreadTimes,
    };
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: a handle kept by `note_submit_thread`, or our own process;
    // four valid out pointers.
    let ok = unsafe {
        match thread {
            Some(h) => GetThreadTimes(h as _, &mut created, &mut exited, &mut kernel, &mut user),
            None => GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            ),
        }
    };
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    if ok == 0 { 0 } else { us(user) + us(kernel) }
}

/// With the frame line, whatever the switch (both phases of an A/B):
/// victory-submit's processor ms a frame and the process's cores busy.
fn cpu_line(frames: f64) {
    static LAST: Mutex<Option<(std::time::Instant, u64, u64)>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let submit = SUBMIT_THREAD.get().map_or(0, |&h| spent(Some(h)));
    let process = spent(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, s, p)) = last.replace((now, submit, process)) {
        let wall_us = now.duration_since(at).as_micros().max(1) as f64;
        tracing::info!(
            "the processor per frame: victory-submit busy {:.1} ms (user + kernel), the process {:.1} ms ({:.2} cores busy)",
            submit.saturating_sub(s) as f64 / 1000.0 / frames,
            process.saturating_sub(p) as f64 / 1000.0 / frames,
            process.saturating_sub(p) as f64 / wall_us,
        );
    }
    drop(last);
    #[cfg(windows)]
    crate::cpu_groups::line(frames);
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    /// Every recording given runs, from several giving threads at once,
    /// with each wake going to one thread: none is lost (a fresh pool of
    /// the same threads as the process's).
    #[test]
    fn every_recording_given_runs_with_one_wake_each() {
        let pool: &'static Pool = Box::leak(Box::new(Pool::new()));
        for i in 0..workers() + extra() {
            std::thread::spawn(move || pool.work(i));
        }
        let ran: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let givers: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || {
                    let mut jobs = Vec::new();
                    for n in 0..500u64 {
                        let job = Arc::new(Job {
                            done: Mutex::new(false),
                            ran: Condvar::new(),
                            list: 0,
                            stamps: Default::default(),
                        });
                        let mut recs = Recs::fresh();
                        recs.push(move || {
                            ran.fetch_add(1, Relaxed);
                        });
                        pool.give(recs, job.clone());
                        jobs.push(job);
                        // Now and then all threads asleep before the next.
                        if n % 50 == 0 {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                    }
                    for job in jobs {
                        job.wait();
                    }
                })
            })
            .collect();
        for g in givers {
            g.join().unwrap();
        }
        assert_eq!(ran.load(Relaxed), 2000);
    }
}

/// Tests: what each list call received when it ran (its name, its
/// arguments, and the bytes its pointers pointed to), per list, in order.
#[cfg(test)]
pub(crate) mod journal {
    use super::*;
    use std::collections::HashMap;

    static ON: Mutex<Option<HashMap<usize, Vec<String>>>> = Mutex::new(None);

    pub(crate) fn start() {
        *ON.lock().unwrap() = Some(HashMap::new());
    }

    pub(crate) fn take(this: This) -> Vec<String> {
        ON.lock()
            .unwrap()
            .as_mut()
            .and_then(|m| m.remove(&(this as usize)))
            .unwrap_or_default()
    }

    pub(crate) fn stop() {
        *ON.lock().unwrap() = None;
    }

    pub(crate) fn note(this: This, line: String) {
        if let Some(m) = ON.lock().unwrap().as_mut() {
            m.entry(this as usize).or_default().push(line);
        }
    }
}

/// Bytes of `count` values at `ptr` (for the journal).
#[cfg(test)]
pub(crate) fn bytes<T>(ptr: *const T, count: usize) -> Vec<u8> {
    if ptr.is_null() {
        return Vec::new();
    }
    // SAFETY: tests pass `count` values at `ptr`.
    unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), count * size_of::<T>()) }.to_vec()
}

/// A call as it runs, for the journal: in tests only.
#[macro_export]
#[doc(hidden)]
macro_rules! defer_note {
    ($this:expr, $name:literal, [$($v:expr),*], [$(($p:expr, $n:expr)),*]) => {
        #[cfg(test)]
        {
            let values: Vec<u64> = vec![$(($v) as u64),*];
            let pointed: Vec<Vec<u8>> = vec![$($crate::list_defer::bytes($p, ($n) as usize)),*];
            $crate::list_defer::journal::note($this, format!("{} {:?} {:?}", $name, values, pointed));
        }
    };
}
