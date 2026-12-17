//! T2.3: a bounded pipelined submit queue (`MASTER-60FPS-PLAN-2026-12-08.md`
//! §4 T2.3; v2: `STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §3; the glue is
//! `victory-gpu`'s `vkq::coalesce::pipe`).
//!
//! One worker thread runs jobs in push order. A *flush* job (a coalesced
//! `ExecuteCommandLists` batch: `release`, `vkQueueSubmit2`, `after`) may be
//! in flight at most `depth` at a time (1 in the glue): pushing another
//! waits until the previous one has finished, so the title runs at most one
//! flush ahead and nothing piles up across frames (the old
//! `VICTORY_VK_ASYNC_SUBMIT` FIFO ran unbounded ahead: run 1581, +1.4 GB).
//! A *light* job (a queue `Signal` or `Wait`, a present: [`JobKind`]) never
//! waits for room. [`PipeQueue::try_push_flush`] refuses instead of waiting.
//!
//! Each pushed job gets a sequence number (1, 2, ...; [`Pushed::seq`]);
//! [`PipeQueue::wait_done`] returns once that job has run, and
//! [`PipeQueue::drain`] once every job pushed before the call has run. A job
//! that fails or panics does not stop the worker; its error is kept and
//! handed to the next `push` or wait caller (to log). Called on the worker
//! itself (a job's nested call), `push` runs the job inline and the waits
//! return at once, so the worker never waits for itself. Dropping the
//! queue runs what is queued, then joins the worker.
//!
//! v2 (§3.3): every wait on the queue asks [`crate::lockrank`] first (I2: no
//! lock the worker can take is held), and waits in [`TICK`] slices: once one
//! wait has lasted the hang limit ([`PipeQueue::set_hang`]), the hang hook
//! runs (once per queue) with what the queue and its worker were doing
//! ([`Hang`]; the worker's [`Phase`], which the glue and the submitter set).

use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::{JoinHandle, ThreadId};
use std::time::{Duration, Instant};

/// A job: `Err` is logged by whoever next pushes or waits.
pub type PipeJob = Box<dyn FnOnce() -> Result<(), String> + Send>;

/// What a job is: a flush is bounded by the depth; the others are light
/// (counted by kind in [`PipeStats::light_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum JobKind {
    /// A coalesced `ExecuteCommandLists` batch (heavy).
    Flush = 0,
    /// Queue `Signal`s behind the flushes.
    Signal,
    /// A queue `Wait` behind the flushes (v2 phase A).
    Wait,
    /// A present's flip (v2 phase B).
    Present,
    /// Anything else light.
    Light,
}

impl JobKind {
    pub const COUNT: usize = 5;
    pub const ALL: [JobKind; Self::COUNT] = [
        JobKind::Flush,
        JobKind::Signal,
        JobKind::Wait,
        JobKind::Present,
        JobKind::Light,
    ];

    /// A flush: bounded by the depth, counted in `heavy_out`.
    pub fn heavy(self) -> bool {
        matches!(self, JobKind::Flush)
    }

    pub fn name(self) -> &'static str {
        match self {
            JobKind::Flush => "flush",
            JobKind::Signal => "sig",
            JobKind::Wait => "wait",
            JobKind::Present => "present",
            JobKind::Light => "light",
        }
    }
}

/// Where the worker is (the hang dump's "phase"): set at about a dozen
/// points by the worker loop, the glue's jobs and the submitter. Only the
/// worker of a `PipeQueue` stores it ([`phase`] is a no-op elsewhere).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Phase {
    /// Waiting for a job.
    Idle = 0,
    /// A job was taken.
    JobStart,
    /// The glue's flush job: `vklist::execute_taken` (the alias preludes,
    /// then the submitter).
    ExecTaken,
    /// `Submitter::execute` holds `st`.
    ExecLocked,
    /// The submitter's pump (under `st`).
    Pump,
    /// The release hook runs (under `st`).
    HookBegin,
    /// The release hook returned.
    HookEnd,
    /// `vkQueueSubmit2`: waiting for the queue lock or in the driver.
    QueueSubmit,
    /// `vkQueueSubmit2` returned.
    QueueSubmitted,
    /// The release's `after` (under `st`).
    After,
    /// `vkQueuePresentKHR` of pumped flips (under `gfx_queue`).
    FlipPresents,
    /// The glue's parked signals go to the submitter.
    Signals,
    /// A queue `Wait` goes to the submitter.
    Wait,
    /// A present's flip (`Backend::present`).
    Present,
    /// The job returned.
    JobEnd,
    /// A flush job's pump is held (`submit_hold`; `st` not held).
    Hold,
}

impl Phase {
    const ALL: [Phase; 16] = [
        Phase::Idle,
        Phase::JobStart,
        Phase::ExecTaken,
        Phase::ExecLocked,
        Phase::Pump,
        Phase::HookBegin,
        Phase::HookEnd,
        Phase::QueueSubmit,
        Phase::QueueSubmitted,
        Phase::After,
        Phase::FlipPresents,
        Phase::Signals,
        Phase::Wait,
        Phase::Present,
        Phase::JobEnd,
        Phase::Hold,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Phase::Idle => "idle",
            Phase::JobStart => "job_start",
            Phase::ExecTaken => "execute_taken",
            Phase::ExecLocked => "execute_locked_st",
            Phase::Pump => "pump",
            Phase::HookBegin => "release_hook",
            Phase::HookEnd => "release_hook_done",
            Phase::QueueSubmit => "vkQueueSubmit2",
            Phase::QueueSubmitted => "vkQueueSubmit2_done",
            Phase::After => "after",
            Phase::FlipPresents => "flip_presents",
            Phase::Signals => "signals",
            Phase::Wait => "queue_wait",
            Phase::Present => "present",
            Phase::JobEnd => "job_end",
            Phase::Hold => "pump_hold",
        }
    }

    fn from_raw(v: u32) -> Phase {
        Phase::ALL.get(v as usize).copied().unwrap_or(Phase::Idle)
    }
}

thread_local! {
    /// On a `PipeQueue` worker: its queue's phase (null elsewhere). The
    /// worker's closure holds the queue's `Inner` for as long as the thread
    /// runs jobs, so the pointer outlives every [`phase`] call.
    static WORKER_PHASE: Cell<*const AtomicU32> = const { Cell::new(std::ptr::null()) };
    /// On a `PipeQueue` worker: its queue's `Inner` (null elsewhere), for
    /// [`hold_wait`]; lives as `WORKER_PHASE` does.
    static WORKER_INNER: Cell<*const Inner> = const { Cell::new(std::ptr::null()) };
    /// Jobs run inline on this worker, nested in the running one.
    static INLINE_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// When the running job was pushed (`None` off a worker or inline).
    static JOB_PUSHED_AT: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Notes where the worker is (no-op off a worker: the submitter runs on
/// title threads too). One thread-local read and one relaxed store.
pub fn phase(p: Phase) {
    let at = WORKER_PHASE.with(Cell::get);
    if !at.is_null() {
        // SAFETY: set by `PipeQueue::new`'s worker to its own queue's
        // phase, which lives while the worker runs (see `WORKER_PHASE`).
        unsafe { (*at).store(p as u32, Ordering::Relaxed) };
    }
}

/// How long one slice of a wait on the queue is (the hang check runs
/// between slices).
pub const TICK: Duration = Duration::from_millis(500);

/// Cumulative counters (the glue logs differences every 10 s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    /// Flush jobs pushed.
    pub flushes: u64,
    /// Light jobs pushed.
    pub light: u64,
    /// Light jobs pushed by kind (`JobKind as usize`; `Flush`'s stays 0).
    pub light_by: [u64; JobKind::COUNT],
    /// Flush jobs that had to wait for room (depth reached).
    pub waited: u64,
    /// `try_push_flush` calls refused (depth reached).
    pub refused: u64,
    /// Drains called, and those that found work to wait for.
    pub drains: u64,
    pub drained: u64,
    /// `wait_done` calls, and those that had to wait.
    pub done_waits: u64,
    pub done_waited: u64,
    /// ns pushers waited for room (the depth bound).
    pub wait_ns: u64,
    /// ns drainers waited.
    pub drain_ns: u64,
    /// ns `wait_done` callers waited.
    pub done_wait_ns: u64,
    /// ns the worker spent running jobs.
    pub worker_ns: u64,
    /// Jobs that returned `Err` or panicked.
    pub errors: u64,
    /// Jobs run inline (pushed from the worker itself).
    pub inline: u64,
}

/// What a push gave back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pushed {
    /// The job's sequence number ([`PipeQueue::wait_done`]); 0 for a job
    /// run inline on the worker (it has run).
    pub seq: u64,
    /// An earlier job's failure not yet reported.
    pub failed: Option<String>,
}

/// What the hang hook is told.
#[derive(Clone, Debug)]
pub struct Hang {
    /// The wait that ran long: `push_flush`, `drain` or `wait_done`; or, from
    /// [`PipeQueue::report_hang`], the stall the caller saw.
    pub waiter: &'static str,
    /// The waiting thread's OS id.
    pub waiter_tid: u32,
    pub waited_ms: u64,
    /// Jobs pushed and finished so far; flush jobs queued or running; jobs
    /// queued (not running).
    pub pushed: u64,
    pub done: u64,
    pub heavy_out: usize,
    pub queued: usize,
    /// The running job's kind and how long it has run (ms).
    pub running: Option<(JobKind, u64)>,
    /// The worker's last phase and its OS id.
    pub phase: Phase,
    pub worker_tid: u32,
}

/// Runs once, on the waiting thread (no queue lock held), when a wait on
/// the queue first passes the hang limit.
pub type HangHook = Box<dyn Fn(&Hang) + Send + Sync>;

struct St {
    /// Queued jobs, their kind, a flush's ring write-watch stamp
    /// ([`job_ring_stamp`]; 0 for a light job), and when each was pushed.
    jobs: VecDeque<(PipeJob, JobKind, u64, Instant)>,
    /// Flush jobs queued or running.
    heavy_out: usize,
    /// Jobs pushed and jobs finished (`drain` and `wait_done` wait on these;
    /// a job's sequence number is `pushed` after its push).
    pushed: u64,
    done: u64,
    /// The running job: its kind and when it started.
    running: Option<(JobKind, Instant)>,
    closed: bool,
    /// The first failure not yet handed to a caller.
    failed: Option<String>,
    stats: PipeStats,
    /// Drains and `wait_done`s waiting now (a held pump goes: [`hold_wait`]).
    waiting: u32,
}

struct Inner {
    st: Mutex<St>,
    /// Signalled when a job finishes (room, drains) and when one is pushed.
    cv: Condvar,
    depth: usize,
    /// The hang limit and hook ([`PipeQueue::set_hang`]), and whether it ran.
    hang: OnceLock<(Duration, HangHook)>,
    hung: AtomicBool,
    worker_tid: AtomicU32,
    /// The worker's [`Phase`] (stored through [`phase`]).
    phase: AtomicU32,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The queue and its worker thread.
pub struct PipeQueue {
    inner: Arc<Inner>,
    worker: Option<JoinHandle<()>>,
    worker_id: ThreadId,
}

impl PipeQueue {
    /// A worker thread named `name`; `setup` runs on it first (thread-local
    /// state of the glue). `depth`: flush jobs in flight at most (>= 1).
    pub fn new(
        name: &str,
        depth: usize,
        setup: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<PipeQueue> {
        let inner = Arc::new(Inner {
            st: Mutex::new(St {
                jobs: VecDeque::new(),
                heavy_out: 0,
                pushed: 0,
                done: 0,
                running: None,
                closed: false,
                failed: None,
                stats: PipeStats::default(),
                waiting: 0,
            }),
            cv: Condvar::new(),
            depth: depth.max(1),
            hang: OnceLock::new(),
            hung: AtomicBool::new(false),
            worker_tid: AtomicU32::new(0),
            phase: AtomicU32::new(Phase::Idle as u32),
        });
        let w = inner.clone();
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                WORKER_PHASE.with(|c| c.set(&w.phase));
                WORKER_INNER.with(|c| c.set(Arc::as_ptr(&w)));
                w.worker_tid
                    .store(crate::lockrank::os_tid(), Ordering::Relaxed);
                setup();
                work(&w);
                WORKER_PHASE.with(|c| c.set(std::ptr::null()));
                WORKER_INNER.with(|c| c.set(std::ptr::null()));
            })?;
        let worker_id = worker.thread().id();
        Ok(PipeQueue {
            inner,
            worker: Some(worker),
            worker_id,
        })
    }

    fn on_worker(&self) -> bool {
        std::thread::current().id() == self.worker_id
    }

    /// The hang hook: runs once, on the first wait on this queue that lasts
    /// `after` (once; `false` if already set).
    pub fn set_hang(&self, after: Duration, hook: HangHook) -> bool {
        self.inner.hang.set((after, hook)).is_ok()
    }

    /// Pushes a flush job: waits first while `depth` flush jobs are queued
    /// or running. Returns an earlier job's failure not yet reported.
    pub fn push_flush(&self, job: PipeJob) -> Option<String> {
        self.push(job, JobKind::Flush).failed
    }

    /// Pushes a light job (never waits for room). Returns an earlier job's
    /// failure not yet reported.
    pub fn push_light(&self, job: PipeJob) -> Option<String> {
        self.push(job, JobKind::Light).failed
    }

    /// Pushes a job of `kind` (a flush waits for room first).
    ///
    /// H26 Part 2: a flush is stamped for the ring's write-watch first
    /// (`submit::ring_ww_mark`, which also starts the glue's early drain),
    /// before it waits for room: every ring byte its lists read is written
    /// by now, so the drain overlaps the flush ahead of it on the worker.
    pub fn push(&self, job: PipeJob, kind: JobKind) -> Pushed {
        let stamp = if kind.heavy() {
            crate::submit::ring_ww_mark()
        } else {
            0
        };
        if self.on_worker() {
            return self.inline(job, stamp);
        }
        if kind.heavy() {
            crate::lockrank::may_wait_on_pipe("push_flush");
        }
        let mut st = self.inner.lock();
        if kind.heavy() && st.heavy_out >= self.inner.depth {
            st.stats.waited += 1;
            let t = Instant::now();
            let depth = self.inner.depth;
            st = self.wait_while(st, "push_flush", |s| s.heavy_out >= depth);
            st.stats.wait_ns += t.elapsed().as_nanos() as u64;
        }
        self.enqueue(st, job, kind, stamp)
    }

    /// Pushes a flush job if there is room now; otherwise hands it back
    /// (never waits). `Ok`: an earlier job's failure not yet reported.
    pub fn try_push_flush(&self, job: PipeJob) -> Result<Option<String>, PipeJob> {
        if self.on_worker() {
            return Ok(self.inline(job, crate::submit::ring_ww_mark()).failed);
        }
        let mut st = self.inner.lock();
        if st.heavy_out >= self.inner.depth {
            st.stats.refused += 1;
            return Err(job);
        }
        // H26: stamped only once taken (a refused flush comes back later).
        let stamp = crate::submit::ring_ww_mark();
        Ok(self.enqueue(st, job, JobKind::Flush, stamp).failed)
    }

    fn inline(&self, job: PipeJob, stamp: u64) -> Pushed {
        // A nested call from a running job: it is part of that job.
        INLINE_DEPTH.with(|c| c.set(c.get() + 1));
        let r = with_ring_stamp(stamp, || run_one(job));
        INLINE_DEPTH.with(|c| c.set(c.get() - 1));
        let mut st = self.inner.lock();
        st.stats.inline += 1;
        if let Err(e) = r {
            st.stats.errors += 1;
            st.failed.get_or_insert(e);
        }
        Pushed {
            seq: 0,
            failed: st.failed.take(),
        }
    }

    fn enqueue(
        &self,
        mut st: MutexGuard<'_, St>,
        job: PipeJob,
        kind: JobKind,
        stamp: u64,
    ) -> Pushed {
        if kind.heavy() {
            st.stats.flushes += 1;
            st.heavy_out += 1;
        } else {
            st.stats.light += 1;
            st.stats.light_by[kind as usize] += 1;
        }
        st.pushed += 1;
        let seq = st.pushed;
        st.jobs.push_back((job, kind, stamp, Instant::now()));
        let failed = st.failed.take();
        drop(st);
        self.inner.cv.notify_all();
        // After the job is in: a held pump on the worker sees it.
        wake_holds();
        Pushed { seq, failed }
    }

    /// Waits (in [`TICK`] slices) while `cond`; runs the hang hook once if
    /// the wait passes the hang limit.
    fn wait_while<'a>(
        &'a self,
        mut st: MutexGuard<'a, St>,
        waiter: &'static str,
        mut cond: impl FnMut(&St) -> bool,
    ) -> MutexGuard<'a, St> {
        let t = Instant::now();
        let slice = self.inner.hang.get().map_or(TICK, |(after, _)| {
            (*after / 4).clamp(Duration::from_millis(1), TICK)
        });
        while cond(&st) {
            st = self
                .inner
                .cv
                .wait_timeout(st, slice)
                .unwrap_or_else(|e| e.into_inner())
                .0;
            if let Some((after, hook)) = self.inner.hang.get()
                && cond(&st)
                && t.elapsed() >= *after
                && !self.inner.hung.swap(true, Ordering::AcqRel)
            {
                let info = self.hang_info(&st, waiter, t.elapsed().as_millis() as u64);
                drop(st);
                hook(&info);
                st = self.inner.lock();
            }
        }
        st
    }

    fn hang_info(&self, st: &St, waiter: &'static str, waited_ms: u64) -> Hang {
        Hang {
            waiter,
            waiter_tid: crate::lockrank::os_tid(),
            waited_ms,
            pushed: st.pushed,
            done: st.done,
            heavy_out: st.heavy_out,
            queued: st.jobs.len(),
            running: st
                .running
                .map(|(k, at)| (k, at.elapsed().as_millis() as u64)),
            phase: self.phase(),
            worker_tid: self.inner.worker_tid.load(Ordering::Relaxed),
        }
    }

    /// The running job's kind and how long it has run (ms), if one runs.
    pub fn running(&self) -> Option<(JobKind, u64)> {
        self.inner
            .lock()
            .running
            .map(|(k, at)| (k, at.elapsed().as_millis() as u64))
    }

    /// A stall seen from outside the queue's waits (run 1670: no thread
    /// waited on the queue, so the waits' hang check never ran): runs the
    /// hang hook with `waiter` (what was seen, e.g. `worker_job`) and
    /// `waited_ms`, once per queue, shared with the waits' check. Whether it
    /// ran (`false`: no hook, or it ran already).
    pub fn report_hang(&self, waiter: &'static str, waited_ms: u64) -> bool {
        let Some((_, hook)) = self.inner.hang.get() else {
            return false;
        };
        if self.inner.hung.swap(true, Ordering::AcqRel) {
            return false;
        }
        let info = {
            let st = self.inner.lock();
            self.hang_info(&st, waiter, waited_ms)
        };
        hook(&info);
        true
    }

    /// The hang limit set by [`PipeQueue::set_hang`], if any.
    pub fn hang_after(&self) -> Option<Duration> {
        self.inner.hang.get().map(|(after, _)| *after)
    }

    /// Returns once every job pushed before this call has run (at once on
    /// the worker). Returns an earlier job's failure not yet reported.
    pub fn drain(&self) -> Option<String> {
        if self.on_worker() {
            return None;
        }
        crate::lockrank::may_wait_on_pipe("drain");
        let mut st = self.inner.lock();
        st.stats.drains += 1;
        let target = st.pushed;
        if st.done < target {
            st.stats.drained += 1;
            let t = Instant::now();
            // A held pump on the worker goes now: someone waits for it.
            st.waiting += 1;
            drop(st);
            wake_holds();
            st = self.inner.lock();
            st = self.wait_while(st, "drain", |s| s.done < target);
            st.waiting -= 1;
            st.stats.drain_ns += t.elapsed().as_nanos() as u64;
        }
        st.failed.take()
    }

    /// Returns once job `seq` ([`Pushed::seq`]) has run (at once on the
    /// worker, and for 0). Returns an earlier job's failure not yet
    /// reported.
    pub fn wait_done(&self, seq: u64) -> Option<String> {
        if self.on_worker() {
            return None;
        }
        crate::lockrank::may_wait_on_pipe("wait_done");
        let mut st = self.inner.lock();
        st.stats.done_waits += 1;
        if st.done < seq {
            st.stats.done_waited += 1;
            let t = Instant::now();
            st.waiting += 1;
            drop(st);
            wake_holds();
            st = self.inner.lock();
            st = self.wait_while(st, "wait_done", |s| s.done < seq);
            st.waiting -= 1;
            st.stats.done_wait_ns += t.elapsed().as_nanos() as u64;
        }
        st.failed.take()
    }

    /// Whether job `seq` has run (never waits).
    pub fn is_done(&self, seq: u64) -> bool {
        self.inner.lock().done >= seq
    }

    /// Flush jobs queued or running.
    pub fn heavy_out(&self) -> usize {
        self.inner.lock().heavy_out
    }

    /// Flush jobs in flight at most.
    pub fn depth(&self) -> usize {
        self.inner.depth
    }

    /// Jobs queued or running (lock-free callers use it only as a hint).
    pub fn outstanding(&self) -> u64 {
        let st = self.inner.lock();
        st.pushed - st.done
    }

    /// Whether the calling thread is the worker.
    pub fn is_worker(&self) -> bool {
        self.on_worker()
    }

    /// The worker's OS thread id (0 until it has started).
    pub fn worker_tid(&self) -> u32 {
        self.inner.worker_tid.load(Ordering::Relaxed)
    }

    /// The worker's last [`phase`].
    pub fn phase(&self) -> Phase {
        Phase::from_raw(self.inner.phase.load(Ordering::Relaxed))
    }

    pub fn stats(&self) -> PipeStats {
        self.inner.lock().stats
    }
}

impl Drop for PipeQueue {
    /// Runs what is queued, then joins the worker.
    fn drop(&mut self) {
        self.inner.lock().closed = true;
        self.inner.cv.notify_all();
        if let Some(w) = self.worker.take()
            && !self.on_worker()
        {
            let _ = w.join();
        }
    }
}

thread_local! {
    /// H26 Part 2: the ring write-watch stamp of the job running on this
    /// thread (0: none).
    static JOB_STAMP: Cell<u64> = const { Cell::new(0) };
}

/// H26 Part 2: the ring write-watch stamp of the pipe job running on this
/// thread, taken when its flush was pushed (0: none, or not on the worker):
/// `Submitter::execute_batches_then_signal` stamps its lists with it.
pub fn job_ring_stamp() -> u64 {
    JOB_STAMP.with(Cell::get)
}

/// Runs `f` with [`job_ring_stamp`] at `stamp` (a nested job's own, put
/// back after).
pub(crate) fn with_ring_stamp<R>(stamp: u64, f: impl FnOnce() -> R) -> R {
    let before = JOB_STAMP.with(|c| c.replace(stamp));
    let r = f();
    JOB_STAMP.with(|c| c.set(before));
    r
}

// ---- pump hold (`submit_hold`, `VICTORY_VK_PUMP_HOLD`) ----------------------

/// How a [`hold_wait`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldEnd {
    /// A job that pumps (a flush, a queue `Signal` or `Wait`, a present) is
    /// queued behind the running one: its pump can carry this one's work.
    Follows,
    /// Something else woke it (another job kind, a drain or `wait_done`, a
    /// title thread starting to wait, [`nudge_hold`]), or it can't hold here
    /// (not on a worker, a nested job, the queue closing).
    Nudged,
    /// The deadline passed.
    Timeout,
}

/// Bumped by every [`nudge_hold`].
static HOLD_GEN: AtomicU64 = AtomicU64::new(0);
/// Bumped by every wake (pushes, drains, nudges): a hold that saw it move
/// looks at its queue again before it waits.
static HOLD_WAKES: AtomicU64 = AtomicU64::new(0);
/// [`hold_wait`]s waiting now (so wakes notify).
static HOLDING: AtomicU32 = AtomicU32::new(0);
static HOLD_MX: Mutex<()> = Mutex::new(());
static HOLD_CV: Condvar = Condvar::new();

/// Wakes the [`hold_wait`]s in progress to look at their queues again
/// (cheap when none is: one load).
fn wake_holds() {
    HOLD_WAKES.fetch_add(1, Ordering::SeqCst);
    if HOLDING.load(Ordering::SeqCst) != 0 {
        let _g = HOLD_MX.lock().unwrap_or_else(|e| e.into_inner());
        HOLD_CV.notify_all();
    }
}

/// Ends every [`hold_wait`] in progress: the glue calls it when a title
/// thread starts to wait on a fence or an event (the held work may carry
/// what it waits for). One atomic add and one load when none is held.
pub fn nudge_hold() {
    HOLD_GEN.fetch_add(1, Ordering::SeqCst);
    wake_holds();
}

/// Whether the calling thread is a worker running a job of its own (not a
/// nested one): where a pump may be held.
pub fn may_hold() -> bool {
    !WORKER_INNER.with(Cell::get).is_null() && INLINE_DEPTH.with(Cell::get) == 0
}

/// When the running job was pushed ([`may_hold`] threads only).
pub fn job_pushed_at() -> Option<Instant> {
    JOB_PUSHED_AT.with(Cell::get)
}

/// The [`nudge_hold`] generation: read it before deciding to hold (before
/// looking at what title threads wait for), and pass it to [`hold_wait`],
/// so a nudge after that look ends the hold.
pub fn hold_gen() -> u64 {
    HOLD_GEN.load(Ordering::SeqCst)
}

/// On the worker, within a job: waits until a job is queued behind it, a
/// drain or `wait_done` of its queue starts, a [`nudge_hold`] since `g0`
/// ([`hold_gen`]), or `deadline`, whichever is first. Never waits off a
/// worker or in a nested job.
pub fn hold_wait(deadline: Instant, g0: u64) -> HoldEnd {
    if !may_hold() {
        return HoldEnd::Nudged;
    }
    let inner = WORKER_INNER.with(Cell::get);
    // Counted before anything is looked at: a wake after this notifies (or
    // moves `HOLD_WAKES`); the queue's state before it is seen below.
    HOLDING.fetch_add(1, Ordering::SeqCst);
    let end = loop {
        let w0 = HOLD_WAKES.load(Ordering::SeqCst);
        {
            // SAFETY: set by this worker's closure to its own queue's
            // `Inner`, which it holds while it runs jobs (`WORKER_INNER`).
            let st = unsafe { &*inner }.lock();
            if let Some(j) = st.jobs.front() {
                break if j.1 != JobKind::Light {
                    HoldEnd::Follows
                } else {
                    HoldEnd::Nudged
                };
            }
            if st.closed || st.waiting > 0 {
                break HoldEnd::Nudged;
            }
        }
        if HOLD_GEN.load(Ordering::SeqCst) != g0 {
            break HoldEnd::Nudged;
        }
        let now = Instant::now();
        if now >= deadline {
            break HoldEnd::Timeout;
        }
        // A wake after the look above moved `HOLD_WAKES` (look again), or
        // finds this thread waiting (its notify takes `HOLD_MX` first).
        let g = HOLD_MX.lock().unwrap_or_else(|e| e.into_inner());
        if HOLD_WAKES.load(Ordering::SeqCst) != w0 {
            continue;
        }
        let _ = HOLD_CV
            .wait_timeout(g, deadline - now)
            .unwrap_or_else(|e| e.into_inner());
    };
    HOLDING.fetch_sub(1, Ordering::SeqCst);
    end
}

fn run_one(job: PipeJob) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(job)) {
        Ok(r) => r,
        Err(p) => Err(p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .map_or_else(
                || "a pipelined submit job panicked".to_string(),
                |s| format!("a pipelined submit job panicked: {s}"),
            )),
    }
}

fn work(inner: &Inner) {
    loop {
        let (job, kind, stamp, pushed_at) = {
            let mut st = inner.lock();
            loop {
                if let Some(j) = st.jobs.pop_front() {
                    st.running = Some((j.1, Instant::now()));
                    break j;
                }
                if st.closed {
                    return;
                }
                st = inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        phase(Phase::JobStart);
        let t = Instant::now();
        JOB_PUSHED_AT.with(|c| c.set(Some(pushed_at)));
        let r = with_ring_stamp(stamp, || run_one(job));
        JOB_PUSHED_AT.with(|c| c.set(None));
        let ns = t.elapsed().as_nanos() as u64;
        phase(Phase::JobEnd);
        let mut st = inner.lock();
        st.stats.worker_ns += ns;
        if let Err(e) = r {
            st.stats.errors += 1;
            st.failed.get_or_insert(e);
        }
        if kind.heavy() {
            st.heavy_out -= 1;
        }
        st.running = None;
        st.done += 1;
        drop(st);
        phase(Phase::Idle);
        inner.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    fn q(depth: usize) -> PipeQueue {
        PipeQueue::new("pipe-test", depth, || {}).unwrap()
    }

    /// A job that blocks until `rx` gets a message, noting `n` in `log`.
    fn gated(log: &Arc<Mutex<Vec<u32>>>, n: u32, rx: mpsc::Receiver<()>) -> PipeJob {
        let log = log.clone();
        Box::new(move || {
            let _ = rx.recv_timeout(Duration::from_secs(10));
            log.lock().unwrap().push(n);
            Ok(())
        })
    }

    fn note(log: &Arc<Mutex<Vec<u32>>>, n: u32) -> PipeJob {
        let log = log.clone();
        Box::new(move || {
            log.lock().unwrap().push(n);
            Ok(())
        })
    }

    #[test]
    fn jobs_run_in_push_order() {
        let p = q(1);
        let log = Arc::new(Mutex::new(Vec::new()));
        for i in 0..20 {
            if i % 3 == 0 {
                p.push_light(note(&log, i));
            } else {
                p.push_flush(note(&log, i));
            }
        }
        assert_eq!(p.drain(), None);
        assert_eq!(*log.lock().unwrap(), (0..20).collect::<Vec<_>>());
        let s = p.stats();
        assert_eq!(s.flushes + s.light, 20);
        assert_eq!(p.outstanding(), 0);
    }

    #[test]
    fn a_second_flush_waits_for_the_first() {
        let p = Arc::new(q(1));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx1, rx1) = mpsc::channel();
        p.push_flush(gated(&log, 1, rx1));
        // Light jobs never wait for room.
        p.push_light(note(&log, 2));
        let pushed = Arc::new(AtomicBool::new(false));
        let (p2, l2, f2) = (p.clone(), log.clone(), pushed.clone());
        let t = std::thread::spawn(move || {
            p2.push_flush(note(&l2, 3));
            f2.store(true, Ordering::SeqCst);
        });
        // Once the push is waiting for room (counted before it waits; a
        // loaded test run may start the thread late), it stays blocked.
        let t0 = Instant::now();
        while p.stats().waited == 0 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !pushed.load(Ordering::SeqCst),
            "the second flush got in while the first was in flight"
        );
        tx1.send(()).unwrap();
        t.join().unwrap();
        assert!(pushed.load(Ordering::SeqCst));
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3]);
        let s = p.stats();
        assert_eq!(s.waited, 1);
        assert!(s.wait_ns > 50_000_000, "wait_ns {}", s.wait_ns);
    }

    #[test]
    fn depth_two_lets_two_in() {
        let p = q(2);
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        p.push_flush(gated(&log, 1, rx1));
        p.push_flush(gated(&log, 2, rx2));
        assert_eq!(p.stats().waited, 0);
        tx1.send(()).unwrap();
        tx2.send(()).unwrap();
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
    }

    #[test]
    fn drain_waits_for_everything_pushed_before_it() {
        let p = q(1);
        let ran = Arc::new(AtomicUsize::new(0));
        for _ in 0..5 {
            let r = ran.clone();
            p.push_flush(Box::new(move || {
                std::thread::sleep(Duration::from_millis(5));
                r.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }));
            let r = ran.clone();
            p.push_light(Box::new(move || {
                r.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }));
        }
        p.drain();
        assert_eq!(ran.load(Ordering::SeqCst), 10);
        let s = p.stats();
        assert_eq!((s.drains, s.drained), (1, 1));
        // An idle drain does not count as one that waited.
        p.drain();
        assert_eq!(p.stats().drained, 1);
    }

    #[test]
    fn errors_and_panics_are_reported_once_and_the_worker_lives_on() {
        let p = q(1);
        assert_eq!(p.push_flush(Box::new(|| Err("first".into()))), None);
        // The second push waits for room, so it may be the one that finds
        // the first failure; each failure is reported once, in order.
        let mut said = Vec::new();
        said.extend(p.push_flush(Box::new(|| Err("second".into()))));
        said.extend(p.drain());
        assert_eq!(said, vec!["first".to_string(), "second".to_string()]);
        assert_eq!(p.drain(), None);
        // Two failures before anyone looks: the first is kept.
        let (tx, rx) = mpsc::channel::<()>();
        p.push_light(Box::new(move || {
            let _ = rx.recv_timeout(Duration::from_secs(10));
            Err("third".into())
        }));
        p.push_light(Box::new(|| Err("fourth".into())));
        tx.send(()).unwrap();
        assert_eq!(p.drain().as_deref(), Some("third"));
        assert_eq!(p.drain(), None);
        p.push_flush(Box::new(|| panic!("boom")));
        let e = p.drain().expect("the panic is reported");
        assert!(e.contains("boom"), "{e}");
        let log = Arc::new(Mutex::new(Vec::new()));
        p.push_flush(note(&log, 7));
        assert_eq!(p.drain(), None);
        assert_eq!(*log.lock().unwrap(), vec![7]);
        assert_eq!(p.stats().errors, 5);
    }

    #[test]
    fn a_failure_is_handed_to_the_next_push() {
        let p = q(1);
        p.push_flush(Box::new(|| Err("bad".into())));
        p.drain_quiet();
        // `drain_quiet` left the error for the next caller.
        let log = Arc::new(Mutex::new(Vec::new()));
        assert_eq!(p.push_flush(note(&log, 1)).as_deref(), Some("bad"));
        assert_eq!(p.drain(), None);
    }

    #[test]
    fn nested_calls_on_the_worker_run_inline_and_never_wait() {
        let p = Arc::new(q(1));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (p2, l2) = (p.clone(), log.clone());
        p.push_flush(Box::new(move || {
            l2.lock().unwrap().push(1);
            // A flush from inside a flush (depth is full): inline.
            p2.push_flush(note(&l2, 2));
            assert_eq!(p2.drain(), None);
            // try_push and wait_done on the worker: inline, at once.
            assert!(p2.try_push_flush(note(&l2, 3)).is_ok());
            assert_eq!(p2.wait_done(u64::MAX), None);
            assert!(p2.is_worker());
            l2.lock().unwrap().push(4);
            Ok(())
        }));
        p.push_flush(note(&log, 5));
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4, 5]);
        assert_eq!(p.stats().inline, 2);
        // The job holds a clone of the queue only while it runs.
        drop(p);
    }

    #[test]
    fn drop_runs_what_is_queued_then_joins() {
        let log = Arc::new(Mutex::new(Vec::new()));
        {
            let p = q(4);
            for i in 0..4 {
                let l = log.clone();
                p.push_flush(Box::new(move || {
                    std::thread::sleep(Duration::from_millis(2));
                    l.lock().unwrap().push(i);
                    Ok(())
                }));
            }
        }
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn setup_runs_on_the_worker_before_any_job() {
        thread_local! {
            static MARK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let p = PipeQueue::new("pipe-test", 1, || MARK.with(|m| m.set(true))).unwrap();
        let (tx, rx) = mpsc::channel();
        p.push_flush(Box::new(move || {
            tx.send(MARK.with(|m| m.get())).unwrap();
            Ok(())
        }));
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert!(!MARK.with(|m| m.get()), "the caller's thread is not marked");
    }

    #[test]
    fn many_pushers_keep_depth_one() {
        let p = Arc::new(q(1));
        let live = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let mut ts = Vec::new();
        for _ in 0..4 {
            let (p, live, most) = (p.clone(), live.clone(), most.clone());
            ts.push(std::thread::spawn(move || {
                for _ in 0..25 {
                    let (live, most) = (live.clone(), most.clone());
                    p.push_flush(Box::new(move || {
                        let n = live.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(n, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_micros(200));
                        live.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    }));
                }
            }));
        }
        for t in ts {
            t.join().unwrap();
        }
        p.drain();
        assert_eq!(most.load(Ordering::SeqCst), 1);
        assert_eq!(p.stats().flushes, 100);
        assert_eq!(p.outstanding(), 0);
    }

    // ---- v2 (STRUCTURAL-REWRITES-PLAN-2026-12-08 §3.4 step 4) ----------

    #[test]
    fn vk_cpu_pipe_try_push_flush_refuses_at_depth() {
        let p = q(1);
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel();
        assert_eq!(p.try_push_flush(gated(&log, 1, rx)).ok(), Some(None));
        // Full: handed back, never queued, counted.
        let back = p.try_push_flush(note(&log, 2)).expect_err("refused");
        assert_eq!(p.stats().refused, 1);
        // Light jobs still go in behind the flush.
        p.push(note(&log, 3), JobKind::Signal);
        tx.send(()).unwrap();
        p.drain();
        // The refused job is the caller's: run it now (as a blocking push).
        assert_eq!(p.push_flush(back), None);
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 3, 2]);
        // With room again it goes in.
        assert!(p.try_push_flush(note(&log, 4)).is_ok());
        p.drain();
        assert_eq!(log.lock().unwrap().last(), Some(&4));
        assert_eq!(p.stats().refused, 1);
        assert_eq!(p.stats().waited, 0, "try_push never waits");
    }

    #[test]
    fn vk_cpu_pipe_wait_done_waits_for_that_job_only() {
        let p = Arc::new(q(1));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        let a = p.push(gated(&log, 1, rx1), JobKind::Present);
        let b = p.push(gated(&log, 2, rx2), JobKind::Present);
        assert_eq!((a.seq, b.seq), (1, 2));
        assert!(!p.is_done(a.seq));
        // A waiter for job 1 blocks while job 1 is gated.
        let returned = Arc::new(AtomicBool::new(false));
        let t = std::thread::spawn({
            let (p, returned) = (p.clone(), returned.clone());
            move || {
                let r = p.wait_done(1);
                returned.store(true, Ordering::SeqCst);
                r
            }
        });
        // Once it is waiting (counted before it waits), it stays blocked.
        let t0 = Instant::now();
        while p.stats().done_waited == 0 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(!returned.load(Ordering::SeqCst), "wait_done returned early");
        tx1.send(()).unwrap();
        assert_eq!(t.join().unwrap(), None);
        assert!(p.is_done(a.seq));
        // Job 2 has not run: it is still gated.
        assert!(!p.is_done(b.seq));
        assert_eq!(*log.lock().unwrap(), vec![1]);
        tx2.send(()).unwrap();
        assert_eq!(p.wait_done(b.seq), None);
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
        // Done already, and 0: at once.
        assert_eq!(p.wait_done(a.seq), None);
        assert_eq!(p.wait_done(0), None);
        let s = p.stats();
        assert_eq!(s.done_waits, 4);
        // The first waited for sure; the second may find job 2 done.
        assert!((1..=2).contains(&s.done_waited), "{s:?}");
        assert!(s.done_wait_ns >= 50_000_000, "{s:?}");
        assert_eq!(s.light_by[JobKind::Present as usize], 2);
    }

    #[test]
    fn vk_cpu_pipe_heavy_out_counts_flushes_queued_or_running() {
        let p = q(2);
        let log = Arc::new(Mutex::new(Vec::new()));
        assert_eq!(p.heavy_out(), 0);
        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        p.push_flush(gated(&log, 1, rx1));
        assert_eq!(p.heavy_out(), 1);
        // Light jobs are not counted.
        p.push(note(&log, 2), JobKind::Wait);
        p.push(note(&log, 3), JobKind::Signal);
        assert_eq!(p.heavy_out(), 1);
        p.push_flush(gated(&log, 4, rx2));
        assert_eq!(p.heavy_out(), 2);
        assert_eq!(p.depth(), 2);
        tx1.send(()).unwrap();
        // The first flush and the two light jobs run; the second flush is
        // still gated.
        let t = Instant::now();
        while p.heavy_out() != 1 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(p.heavy_out(), 1);
        tx2.send(()).unwrap();
        p.drain();
        assert_eq!(p.heavy_out(), 0);
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4]);
        let s = p.stats();
        assert_eq!(s.light_by[JobKind::Wait as usize], 1);
        assert_eq!(s.light_by[JobKind::Signal as usize], 1);
        assert_eq!(s.light_by[JobKind::Flush as usize], 0);
        assert_eq!((s.flushes, s.light), (2, 2));
    }

    #[test]
    fn vk_cpu_pipe_hang_hook_fires_once_after_the_timeout() {
        let p = Arc::new(q(1));
        let hangs: Arc<Mutex<Vec<Hang>>> = Arc::new(Mutex::new(Vec::new()));
        let h2 = hangs.clone();
        assert!(p.set_hang(
            Duration::from_millis(50),
            Box::new(move |h| h2.lock().unwrap().push(h.clone()))
        ));
        assert!(!p.set_hang(Duration::from_millis(1), Box::new(|_| {})));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel();
        let (in_tx, in_rx) = mpsc::channel();
        let l2 = log.clone();
        p.push_flush(Box::new(move || {
            phase(Phase::Pump);
            in_tx.send(()).unwrap();
            let _ = rx.recv_timeout(Duration::from_secs(10));
            l2.lock().unwrap().push(1);
            Ok(())
        }));
        in_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        // Two waits that both pass the limit: the hook runs once (the
        // first, the drain: each is counted before it waits).
        let until = |f: &dyn Fn(PipeStats) -> bool| {
            let t0 = Instant::now();
            while !f(p.stats()) && t0.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let p2 = p.clone();
        let t = std::thread::spawn(move || p2.drain());
        until(&|s| s.drained == 1);
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(hangs.lock().unwrap().len(), 1, "the drain's hang was said");
        let p3 = p.clone();
        let t2 = std::thread::spawn(move || p3.wait_done(1));
        until(&|s| s.done_waited == 1);
        std::thread::sleep(Duration::from_millis(200));
        tx.send(()).unwrap();
        assert_eq!(t.join().unwrap(), None);
        assert_eq!(t2.join().unwrap(), None);
        let hs = hangs.lock().unwrap();
        assert_eq!(hs.len(), 1, "{hs:?}");
        let h = &hs[0];
        assert_eq!(h.waiter, "drain");
        assert!(h.waited_ms >= 50, "{h:?}");
        assert_eq!((h.pushed, h.done, h.heavy_out), (1, 0, 1));
        assert_eq!(h.running.map(|r| r.0), Some(JobKind::Flush));
        assert_eq!(h.phase, Phase::Pump);
        assert_eq!(h.worker_tid, p.worker_tid());
        assert_ne!(h.worker_tid, 0);
        assert_ne!(h.waiter_tid, h.worker_tid);
        assert_eq!(*log.lock().unwrap(), vec![1]);
    }

    /// Run 1670: the worker stuck in a job with no thread waiting on the
    /// queue. `running` shows the job and its age; `report_hang` runs the
    /// hook once, and a later long wait does not run it again.
    #[test]
    fn vk_cpu_pipe_report_hang_runs_the_hook_once_for_a_stall_seen_outside() {
        let p = Arc::new(q(1));
        assert!(!p.report_hang("worker_job", 1), "no hook set yet");
        assert_eq!(p.hang_after(), None);
        let hangs: Arc<Mutex<Vec<Hang>>> = Arc::new(Mutex::new(Vec::new()));
        let h2 = hangs.clone();
        assert!(p.set_hang(
            Duration::from_millis(50),
            Box::new(move |h| h2.lock().unwrap().push(h.clone()))
        ));
        assert_eq!(p.hang_after(), Some(Duration::from_millis(50)));
        assert_eq!(p.running(), None);
        let (tx, rx) = mpsc::channel::<()>();
        let (in_tx, in_rx) = mpsc::channel();
        p.push_flush(Box::new(move || {
            phase(Phase::HookBegin);
            in_tx.send(()).unwrap();
            let _ = rx.recv_timeout(Duration::from_secs(10));
            Ok(())
        }));
        in_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let (kind, ms) = p.running().expect("the flush runs");
        assert_eq!(kind, JobKind::Flush);
        assert!(ms >= 10, "{ms}");
        assert!(p.report_hang("worker_job", ms));
        assert!(!p.report_hang("co_held", ms), "once per queue");
        // A wait past the limit now: the hook does not run again.
        let p2 = p.clone();
        let t = std::thread::spawn(move || p2.drain());
        std::thread::sleep(Duration::from_millis(150));
        tx.send(()).unwrap();
        assert_eq!(t.join().unwrap(), None);
        let hs = hangs.lock().unwrap();
        assert_eq!(hs.len(), 1, "{hs:?}");
        let h = &hs[0];
        assert_eq!(h.waiter, "worker_job");
        assert_eq!(h.running.map(|r| r.0), Some(JobKind::Flush));
        assert_eq!(h.phase, Phase::HookBegin);
        assert_eq!((h.pushed, h.done, h.heavy_out, h.queued), (1, 0, 1, 0));
        assert_eq!(h.worker_tid, p.worker_tid());
        assert_eq!(p.running(), None);
    }

    #[test]
    fn vk_cpu_pipe_a_wait_under_a_worker_lock_is_reported() {
        use crate::lockrank::{Rank, Ranked};
        let p = Arc::new(q(1));
        let st = Arc::new(Ranked::new(Rank::St, ()));
        let before = crate::lockrank::violations();
        let r = std::thread::spawn({
            let (p, st) = (p.clone(), st.clone());
            move || {
                crate::lockrank::check_here(true);
                // I2 holds with CO alone.
                let co = Ranked::new(Rank::Co, ());
                let g = co.lock();
                p.push_flush(Box::new(|| Ok(())));
                p.drain();
                drop(g);
                // The C1 shape: a drain while holding the submitter's lock.
                let _s = st.lock();
                p.drain();
            }
        })
        .join();
        let e = r.expect_err("the I2 violation panics in tests");
        let e = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        assert!(
            e.contains("I2") && e.contains("drain") && e.contains("st"),
            "{e}"
        );
        assert!(crate::lockrank::violations() > before);
        // The queue is fine afterwards.
        assert_eq!(p.drain(), None);
    }

    /// 100 passes of a mixed load from 3 threads: each thread's jobs run in
    /// its push order, flushes never overlap, every seq is waited for, and
    /// nothing is left over.
    #[test]
    fn vk_cpu_pipe_repeated_passes_stay_clean() {
        for pass in 0..100 {
            let p = Arc::new(q(1));
            let live = Arc::new(AtomicUsize::new(0));
            let most = Arc::new(AtomicUsize::new(0));
            let logs: Vec<Arc<Mutex<Vec<u32>>>> =
                (0..3).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
            let ts: Vec<_> = (0..3)
                .map(|t| {
                    let (p, live, most, log) =
                        (p.clone(), live.clone(), most.clone(), logs[t].clone());
                    std::thread::spawn(move || {
                        let mut last = 0;
                        for i in 0..12u32 {
                            let (live, most, log) = (live.clone(), most.clone(), log.clone());
                            let kind = JobKind::ALL[(i as usize + t) % JobKind::COUNT];
                            let job: PipeJob = Box::new(move || {
                                if kind.heavy() {
                                    let n = live.fetch_add(1, Ordering::SeqCst) + 1;
                                    most.fetch_max(n, Ordering::SeqCst);
                                    std::thread::yield_now();
                                    live.fetch_sub(1, Ordering::SeqCst);
                                }
                                log.lock().unwrap().push(i);
                                Ok(())
                            });
                            if kind.heavy() && i % 2 == 0 {
                                match p.try_push_flush(job) {
                                    Ok(f) => assert_eq!(f, None),
                                    Err(job) => assert_eq!(p.push_flush(job), None),
                                }
                            } else {
                                let r = p.push(job, kind);
                                assert_eq!(r.failed, None);
                                assert!(r.seq > last);
                                last = r.seq;
                            }
                            if i % 5 == 4 {
                                assert_eq!(p.wait_done(last), None);
                                assert!(p.is_done(last));
                            }
                        }
                    })
                })
                .collect();
            for t in ts {
                t.join().unwrap();
            }
            assert_eq!(p.drain(), None);
            assert_eq!(most.load(Ordering::SeqCst), 1, "pass {pass}");
            for log in &logs {
                assert_eq!(
                    *log.lock().unwrap(),
                    (0..12).collect::<Vec<_>>(),
                    "pass {pass}"
                );
            }
            let s = p.stats();
            assert_eq!(s.flushes + s.light, 36, "pass {pass}");
            assert_eq!(s.errors, 0);
            assert_eq!(p.outstanding(), 0);
            assert_eq!(p.heavy_out(), 0);
        }
    }

    // H26 Part 2: a flush job sees the ring write-watch stamp taken when it
    // was pushed (before its room wait: stamps grow in push order, and the
    // sequence had reached it before the job ran); a light job, or code off
    // the worker, sees none; a nested flush sees its own, then the outer
    // one's again.
    #[test]
    fn vk_cpu_pipe_flush_jobs_carry_their_push_stamp() {
        let p = q(1);
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..6u32 {
            let s = seen.clone();
            let kind = if i % 3 == 2 {
                JobKind::Light
            } else {
                JobKind::Flush
            };
            p.push(
                Box::new(move || {
                    let mine = job_ring_stamp();
                    s.lock()
                        .unwrap()
                        .push((kind, mine, crate::submit::ring_ww_seq()));
                    Ok(())
                }),
                kind,
            );
        }
        assert_eq!(p.drain(), None);
        assert_eq!(job_ring_stamp(), 0, "off the worker");
        let seen = seen.lock().unwrap().clone();
        let mut last = 0;
        for &(kind, stamp, seq) in &seen {
            if kind == JobKind::Light {
                assert_eq!(stamp, 0, "a light job has no stamp");
                continue;
            }
            assert!(stamp > last, "stamps grow in push order: {seen:?}");
            assert!(seq >= stamp, "the sequence reached the stamp");
            last = stamp;
        }
        // Nested: an inline flush on the worker has its own stamp, then the
        // outer job's again.
        let p = Arc::new(p);
        let got = Arc::new(Mutex::new((0, 0, 0)));
        let (pp, g) = (p.clone(), got.clone());
        p.push(
            Box::new(move || {
                let outer = job_ring_stamp();
                let inner = Arc::new(Mutex::new(0));
                let i2 = inner.clone();
                pp.push(
                    Box::new(move || {
                        *i2.lock().unwrap() = job_ring_stamp();
                        Ok(())
                    }),
                    JobKind::Flush,
                );
                let inner = *inner.lock().unwrap();
                *g.lock().unwrap() = (outer, inner, job_ring_stamp());
                Ok(())
            }),
            JobKind::Flush,
        );
        assert_eq!(p.drain(), None);
        let (outer, inner, after) = *got.lock().unwrap();
        assert!(outer != 0 && inner > outer, "{outer} {inner}");
        assert_eq!(after, outer, "the outer stamp is back after the nested job");
    }

    impl PipeQueue {
        /// Test helper: waits like `drain` but leaves a failure in place.
        fn drain_quiet(&self) {
            let mut st = self.inner.lock();
            let target = st.pushed;
            while st.done < target {
                st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

#[cfg(test)]
mod hold_tests {
    //! Pump hold (`submit_hold`): [`hold_wait`] on the worker.
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::*;

    /// One hold test at a time (nudges are process-wide).
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static M: Mutex<()> = Mutex::new(());
        M.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `f` as a job on a fresh queue's worker; its result.
    fn on_worker<R: Send + 'static>(
        q: &PipeQueue,
        f: impl FnOnce() -> R + Send + 'static,
    ) -> mpsc::Receiver<R> {
        let (tx, rx) = mpsc::channel();
        q.push_flush(Box::new(move || {
            let _ = tx.send(f());
            Ok(())
        }));
        rx
    }

    #[test]
    fn vk_cpu_hold_wait_is_off_the_worker_a_no_op() {
        let _s = serial();
        assert!(!may_hold());
        let t = Instant::now();
        assert_eq!(
            hold_wait(t + Duration::from_secs(5), hold_gen()),
            HoldEnd::Nudged
        );
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn vk_cpu_hold_wait_times_out_then_ends_on_a_queued_flush() {
        let _s = serial();
        let q = PipeQueue::new("hold-test", 4, || {}).unwrap();
        // Nothing comes: the deadline ends it, bounded.
        let rx = on_worker(&q, || {
            let t = Instant::now();
            let end = hold_wait(t + Duration::from_millis(20), hold_gen());
            (end, t.elapsed(), may_hold(), job_pushed_at().is_some())
        });
        let (end, took, may, pushed) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(end, HoldEnd::Timeout);
        assert!(took >= Duration::from_millis(19) && took < Duration::from_secs(2));
        assert!(may && pushed);
        // A flush pushed behind the holding job ends it with `Follows`.
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let rx = on_worker(&q, move || {
            let _ = go_tx.send(());
            let t = Instant::now();
            (
                hold_wait(t + Duration::from_secs(5), hold_gen()),
                t.elapsed(),
            )
        });
        go_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        q.push_flush(Box::new(|| Ok(())));
        let (end, took) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(end, HoldEnd::Follows);
        assert!(took < Duration::from_secs(2));
        q.drain();
    }

    #[test]
    fn vk_cpu_hold_wait_ends_on_a_nudge_and_never_nested() {
        let _s = serial();
        let q = PipeQueue::new("hold-nudge", 4, || {}).unwrap();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let rx = on_worker(&q, move || {
            let _ = go_tx.send(());
            let t = Instant::now();
            (
                hold_wait(t + Duration::from_secs(5), hold_gen()),
                t.elapsed(),
            )
        });
        go_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        nudge_hold();
        let (end, took) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(end, HoldEnd::Nudged);
        assert!(took < Duration::from_secs(2));
        // A job pushed from the worker runs inline: no hold there.
        let qa = std::sync::Arc::new(q);
        let q2 = qa.clone();
        let rx = on_worker(&qa, move || {
            let (tx, rx) = mpsc::channel();
            q2.push_flush(Box::new(move || {
                let _ = tx.send((
                    may_hold(),
                    hold_wait(Instant::now() + Duration::from_secs(5), hold_gen()),
                ));
                Ok(())
            }));
            rx.recv_timeout(Duration::from_secs(5)).unwrap()
        });
        let (may, end) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(!may);
        assert_eq!(end, HoldEnd::Nudged);
        qa.drain();
    }
}
