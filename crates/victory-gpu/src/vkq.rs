//! The vk side of the title's fences and queues (`VICTORY_BACKEND=vk`, work
//! package P1; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.3, §3.4).
//!
//! `fence.rs` and `queue.rs` call in here at the start of each entry point,
//! before any D3D12 line, when the object they were called on is a vk one:
//! a fence made while the vk backend existed holds a [`FenceVk`] (a slot of
//! the backend's title-fence slab), a queue a [`QueueVk`] (its
//! `submit::QueueKind`). Both are made once, at creation, so the calls
//! after that never look for the backend again (the title spins on
//! `GetCompletedValue`).
//!
//! `ExecuteCommandLists` hands the lists' recordings to the submitter
//! (`crate::vklist`, P5). What is not here: timestamps (P7), page mappings
//! (P2), present (P8).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use victory_vk::backend::Backend;
use victory_vk::submit::{FenceSlot, GpuEpoch, QueueKind};

use crate::object::{E_OUTOFMEMORY, HRESULT, S_OK, This};

/// `E_FAIL`: a fence or queue the vk backend does not know.
pub(crate) const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

/// How often a blocking `SetEventOnCompletion` says it is still waiting.
const WAIT_SAYS: Duration = Duration::from_secs(2);

/// The vk backend, when this process runs on it and it was made.
/// In unit tests, only uses an already-created backend so CPU-only tests
/// (like COM interface queries on a fence) never open the card; `gpu_vk_*`
/// tests initialize the backend explicitly first.
fn active() -> Option<&'static Backend> {
    if crate::backend::selected() != crate::backend::Backend::Vk {
        return None;
    }
    if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    }
}

/// A title fence under vk: a slot of the backend's slab and the epoch of the
/// fence's last queue signal.
pub(crate) struct FenceVk {
    b: &'static Backend,
    slot: FenceSlot,
    /// r1m: `GetCompletedValue` calls in a row that found the same value,
    /// and that value.
    polls: AtomicU64,
    seen: AtomicU64,
    /// The latest epoch a queue `Signal` of this fence was given: the slot
    /// is reused only once every queue has passed it.
    last: Mutex<GpuEpoch>,
    /// B1.2: queue `Signal`s of this fence parked behind coalesced lists
    /// (a poll that spins on it flushes them; see `coalesce::poll`).
    parked: AtomicU32,
}

/// A slot for a new fence at `initial`: `Ok(None)` when the title's calls do
/// not go to the vk backend (this process is on D3D12, or the backend was
/// not made), `Err` when the slab is empty.
pub(crate) fn new_fence(initial: u64) -> Result<Option<FenceVk>, HRESULT> {
    let Some(b) = active() else {
        return Ok(None);
    };
    match b.fences.take(initial) {
        Ok(slot) => Ok(Some(FenceVk {
            b,
            slot,
            polls: AtomicU64::new(0),
            seen: AtomicU64::new(u64::MAX),
            last: Mutex::new(GpuEpoch::default()),
            parked: AtomicU32::new(0),
        })),
        Err(e) => {
            tracing::error!(error = %e, "vk: no slot for a new fence");
            Err(E_OUTOFMEMORY)
        }
    }
}

impl FenceVk {
    /// `GetCompletedValue`.
    pub(crate) fn value(&self) -> u64 {
        // B1: a title polling a fence while lists are parked: they go once
        // they pass the age limit (never blocks; one atomic load otherwise).
        // B1.2: a fence with a parked signal, polled again without its value
        // having moved since the last poll (a spin on it), flushes at once
        // (after `VICTORY_VK_ECL_COALESCE_SIG_POLL_US`); a one-off check of
        // it does not break the batch.
        // F3 (T3.3 §6): only a spin on a parked signal flushes here; the age
        // flush of a plain poll goes to the stall breaker (`coalesce::kick`).
        #[cfg(windows)]
        {
            let spin = self.parked.load(Ordering::Acquire) > 0
                && self.seen.load(Ordering::Relaxed) == self.slot.value();
            if spin || !coalesce::kick() {
                coalesce::poll(spin);
            }
        }
        let v = self.slot.value();
        // r1m (run 1127: the title sat at the logo): a fence the title polls
        // over and over without its value moving is said at 4096 polls in a
        // row and at each power of two after.
        if self.seen.swap(v, Ordering::Relaxed) == v {
            let n = self.polls.fetch_add(1, Ordering::Relaxed) + 1;
            if n >= 4096 && n.is_power_of_two() {
                tracing::warn!(
                    fence = format_args!("{:#x}", self.slot.cpu as usize),
                    value = v,
                    polls = n,
                    "vk: a fence polled without its value moving (r1m)"
                );
            }
        } else {
            self.polls.store(0, Ordering::Relaxed);
        }
        v
    }

    /// `GetGPUVirtualAddress`: where the title reads the 8-byte value (the
    /// slot's host mapping; the card writes it through `slot.gpu`).
    pub(crate) fn address(&self) -> u64 {
        self.slot.cpu as usize as u64
    }

    /// The CPU `Signal`: stores the value, lets held queue work go and wakes
    /// waiters.
    pub(crate) fn cpu_signal(&self, value: u64) -> HRESULT {
        self.b.submit.cpu_signal(&self.slot, value);
        // The title's wait sleeping on the slot (`VICTORY_OPT_FENCE_WAIT`);
        // the card's stores wake it through the watcher instead
        // (`crate::fence_wait::wake_sleepers`).
        #[cfg(windows)]
        crate::fence_wait::wake(self.slot.cpu);
        S_OK
    }

    /// A queue signal of this fence was given `epoch`.
    fn signalled_at(&self, epoch: GpuEpoch) {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        *last = last.max(&epoch);
    }

    /// `SetEventOnCompletion`. With an event: it is set once the value is
    /// reached (at once if it is). With a null event the call blocks until
    /// it is reached (D3D12's contract), saying so every 2 s.
    pub(crate) fn set_event_on_completion(
        &self,
        value: u64,
        event: *mut std::ffi::c_void,
    ) -> HRESULT {
        // B1: the CPU is about to wait: nothing it waits for stays parked.
        // T2.3 v2: with the pipe on, without a drain: the waiter is
        // registered now and fires once the signal `vk-pipe-submit` submits
        // passes (`on_completion` works before or after that signal).
        coalesce_flush(victory_vk::submit::FlushReason::CpuWait);
        if !event.is_null() {
            self.b
                .submit
                .on_completion(&self.slot, value, event as usize);
            return S_OK;
        }
        #[cfg(windows)]
        let _trace = crate::frame_trace::Timer::new(crate::frame_trace::G::TitleFenceBlockNs);
        let (tx, rx) = mpsc::channel();
        self.b.submit.on_completion_fn(
            &self.slot,
            value,
            Box::new(move || {
                let _ = tx.send(());
            }),
        );
        let started = Instant::now();
        loop {
            match rx.recv_timeout(WAIT_SAYS) {
                Ok(()) => return S_OK,
                Err(RecvTimeoutError::Timeout) => tracing::warn!(
                    value,
                    now = self.slot.value(),
                    waited_s = started.elapsed().as_secs(),
                    "vk: a fence wait without an event is still blocked"
                ),
                Err(RecvTimeoutError::Disconnected) => {
                    tracing::error!(value, "vk: the fence wait was dropped");
                    return E_FAIL;
                }
            }
        }
    }
}

impl Drop for FenceVk {
    /// The title's last reference: the slot is reused once the fence's last
    /// signal has passed on every queue.
    fn drop(&mut self) {
        let last = *self.last.lock().unwrap_or_else(|e| e.into_inner());
        self.b
            .fences
            .give_back(self.slot, last, self.b.submit.retire());
    }
}

/// A title queue under vk.
pub(crate) struct QueueVk {
    b: &'static Backend,
    kind: QueueKind,
}

/// The vk queue of a title queue of D3D12 list type `kind`: `None` when the
/// title's calls do not go to the vk backend.
pub(crate) fn new_queue(kind: u32) -> Option<QueueVk> {
    let b = active()?;
    Some(QueueVk {
        b,
        kind: map_kind(kind),
    })
}

/// 0 (direct) is the graphics queue, 2 compute; the copy queue (1 as the
/// surface note has it, 3 as D3D12 numbers it) goes to the transfer queue.
/// The title is not seen to make one, so it is said once.
pub(crate) fn map_kind(kind: u32) -> QueueKind {
    static SAID: AtomicBool = AtomicBool::new(false);
    // Neon 12-03 (vk/REVIEW-neon-corruption-1203.md, the user's video of run
    // 1242): screen-space tile corruption in single frames, a cross-queue
    // race candidate. `VICTORY_VK_SINGLE_QUEUE=1`: every title queue is the
    // graphics queue (the A/B).
    static SINGLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SINGLE.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_SINGLE_QUEUE").as_deref() == Ok("1");
        if on {
            tracing::info!(
                "vk: every title queue is the graphics queue (VICTORY_VK_SINGLE_QUEUE=1)"
            );
        }
        on
    }) {
        return QueueKind::Graphics;
    }
    match kind {
        0 => QueueKind::Graphics,
        2 => QueueKind::Compute,
        other => {
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::info!(kind = other, "vk: a queue that is not direct or compute");
            }
            // Neon 12-03 bug C: the title's copy queue (kind 3, used at the
            // house) on our transfer queue shared its timeline with the
            // sparse pool's flushes, which take values at once while title
            // items wait held with lower ones: a later release signalled a
            // value below one signalled already, and waits on transfer met
            // early. The submitter assumes transfer never holds title work.
            // Copies go on the compute queue. `VICTORY_VK_COPY_QUEUE=transfer`:
            // as before.
            static ON_TRANSFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let on_transfer = *ON_TRANSFER.get_or_init(|| {
                std::env::var("VICTORY_VK_COPY_QUEUE").as_deref() == Ok("transfer")
            });
            if other == 1 || other == 3 {
                if on_transfer {
                    QueueKind::Transfer
                } else {
                    QueueKind::Compute
                }
            } else {
                QueueKind::Graphics
            }
        }
    }
}

/// The fence's vk side, or the failure to hand back: a fence made before the
/// backend existed is not one the backend can signal or wait for.
fn fence_of<'a>(fence: This, what: &str) -> Result<&'a FenceVk, HRESULT> {
    crate::fence::vk_of(fence).ok_or_else(|| {
        tracing::error!(what, "vk: a fence that is not a vk fence");
        E_FAIL
    })
}

/// Queue `Signal` / `SignalX`: after what the queue holds before it, the
/// card stores the value in the fence's slot.
pub(crate) fn signal(q: &QueueVk, fence: This, value: u64) -> HRESULT {
    let f = match fence_of(fence, "Signal") {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    // B1: the signal comes after every list the title gave before it, on
    // any queue. B1.2: on the queue with parked lists it parks behind them
    // (it goes with their flush, after them, never before); on another
    // queue the parked lists go first. Anything that could wait on it
    // (a queue `Wait`, a CPU wait, a spinning poll of this fence) flushes.
    #[cfg(windows)]
    if coalesce::signal(q.b, q.kind, fence, f, value) {
        return S_OK;
    }
    // T2.3: behind flushes `vk-pipe-submit` has not submitted yet.
    #[cfg(windows)]
    if coalesce::signal_behind_pipe(q.b, q.kind, fence, f, value) {
        return S_OK;
    }
    match q
        .b
        .submit
        .signal_title_fence(&q.b.dev, q.kind, &f.slot, value)
    {
        Ok(epoch) => {
            f.signalled_at(epoch);
            S_OK
        }
        Err(e) => {
            tracing::error!(error = %e, value, "vk: queue Signal failed");
            E_FAIL
        }
    }
}

/// Queue `Wait`: the queue holds what it is given next until the fence
/// reaches the value.
pub(crate) fn wait(q: &QueueVk, fence: This, value: u64) -> HRESULT {
    let f = match fence_of(fence, "Wait") {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    // B1: the wait holds what the queue is given after it, never parked
    // lists given before it (or another queue's). T2.3 v2: with the pipe on
    // they go to the pipe without a drain, and the wait goes behind them
    // (a light job).
    coalesce_flush(victory_vk::submit::FlushReason::Wait);
    #[cfg(windows)]
    if coalesce::wait_behind_pipe(q.b, q.kind, fence, f, value) {
        return S_OK;
    }
    match q.b.submit.wait_title_fence(q.kind, &f.slot, value) {
        Ok(()) => S_OK,
        Err(e) => {
            tracing::error!(error = %e, value, "vk: queue Wait failed");
            E_FAIL
        }
    }
}

#[cfg(windows)]
fn com_release(this: This) {
    // SAFETY: `this` is a COM object with a valid vtable (`IUnknown::Release` at +0x10).
    unsafe {
        let vtable = *(this as *const *const u8);
        let release: extern "system" fn(This) -> u32 = std::ptr::read(vtable.add(0x10).cast());
        release(this);
    }
}

/// `CopyPageMappingsBatchX` on this queue (P2c): counted, and counted as
/// held when the queue holds title work now (lock-free, may be one push or
/// pump stale). The map itself is the caller's, as on D3D12.
pub(crate) fn note_page_call(q: &QueueVk, pages: crate::vk_pages::Pages) {
    // B1: the page table changes at the call; lists given before it go
    // first, so they are no more exposed to it than without coalescing.
    // F1 (`VICTORY_VK_PAGES_NODRAIN`): onto the pipe in order, not waited
    // for (`coalesce::drains`).
    coalesce_flush(victory_vk::submit::FlushReason::Pages);
    let held = q.b.submit.handle().held(q.kind);
    crate::vk_pages::note_page_call(q.kind, held, pages);
}

/// Lists named by `ExecuteCommandLists[X]` under vk (null entries too).
static LISTS: AtomicU64 = AtomicU64::new(0);

/// `ExecuteCommandLists[X]`: whether the vk backend took the call; the lists
/// named are counted (null entries too). The recordings go to the submitter
/// in [`execute_on`].
pub(crate) fn execute(count: u32, lists: *const This) -> bool {
    if active().is_none() {
        return false;
    }
    if !lists.is_null() {
        LISTS.fetch_add(u64::from(count), Ordering::Relaxed);
    }
    true
}

/// `ExecuteCommandLists[X]` on queue `q`: the lists' recordings go to the
/// submitter in the title's order (`vklist::execute`, P5).
pub(crate) fn execute_on(q: &QueueVk, count: u32, lists: *const This) {
    if !execute(count, lists) || lists.is_null() {
        return;
    }
    // SAFETY: the title passes `count` lists.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    #[cfg(windows)]
    crate::vklist::execute(q.b, q.kind, lists);
    #[cfg(not(windows))]
    let _ = (q, lists);
}

// ---- B1: ECL coalescing (`VICTORY_VK_ECL_COALESCE=1`, default off) -------
//
// research-streaming-split-2026-12-07 §2b, roadmap-30fps B1. The title makes
// ~20 `ExecuteCommandLists` calls a frame and each one ran the whole
// pipeline (title entry, `sync_heaps`, the submitter's `execute` with its
// `MemRelease::before` / ring sync / `vkQueueSubmit2` / `after`). With
// coalescing a call takes its recordings at once (title thread, as the
// async path does) and parks them; parked calls run the pipeline once,
// together, in title order, on the first trigger of
// `victory_vk::submit::EclCoalesce` (another queue's call or `Signal`,
// `Wait`, `Present`, a page-mapping call, a blocking fence wait, the cap,
// the age at the next call or fence poll, a queue's last release; in-list
// value writes per `VICTORY_VK_ECL_COALESCE_WRITES`).
//
// B1.2 (1599: `signal=` 60% and `cap=` 36% of flushes, ratio 1.00x):
// - the cap counts calls, `VICTORY_VK_ECL_COALESCE_MAX` (default 8), with
//   a list backstop `VICTORY_VK_ECL_COALESCE_MAX_LISTS` (default 64, 0 =
//   none); the title gives ~10 lists a call;
// - a queue `Signal` on the queue with parked lists parks behind them
//   (`VICTORY_VK_ECL_COALESCE_SIGNALS=0`: off, every `Signal` flushes).
//   The title's fence object is kept (a reference) until the flush, which
//   gives the lists to the submitter and then the signals, in title order,
//   on that queue. A poll that spins on a fence with a parked signal
//   flushes (`VICTORY_VK_ECL_COALESCE_SIG_POLL_US`, default 0: at its
//   second poll without the value moving). `sig_parked=` / `sig_polls=` in
//   the 10 s line.
//
// T1.5 (`VICTORY_VK_ECL_COALESCE_PERQ=1`, default off; `diff_q` was 55-60%
// of flushes): one batch per queue in the core; another queue's call never
// flushes. Every `flush` (`Wait` on any queue, `Present`, CPU wait, pages,
// release) runs all queues' batches, oldest first; polls and the stall
// breaker each queue past its limit. `perq_parallel_parks=` in the 10 s
// line. M10: `ecl_tids=` / `flush_tids=` there count the OS threads that
// made coalesced ECL calls and ran flushes (16 threads, then `other`).
//
// Not ASYNC_SUBMIT (1581): nothing runs ahead on another thread and nothing
// crosses a frame (`Present` flushes). The one extra thread is the stall
// breaker (`VICTORY_VK_ECL_COALESCE_STALL_MS`, default 20, 0 = none): it
// sleeps, and runs a flush only when parked lists are that old with no
// title call having flushed them, so a title thread spinning on memory a
// parked list would write (no API call to see) waits at most that long.
// Its count is `stall=` in the 10 s line; it should stay 0.
//
// T2.3 (`VICTORY_VK_PIPE_SUBMIT=1`, default off; `coalesce::pipe`): the
// submit side of a flush runs on `vk-pipe-submit`, one flush in flight at
// most.
//
// T2.3 v2 (`vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §3, under the same
// switch; run 1665 hung with v1):
// - a queue `Wait` goes behind the pipe as a light job and a CPU wait
//   registers at once: neither drains (v1 drained at every flush reason);
//   pages and a queue's release still drain;
// - the title entry's mutating steps run only while no flush job is queued
//   or running (I1; after 8 deferrals in a row, one drain; with
//   `VICTORY_VK_ENTRY_ON_PIPE`, on, that bound pushes them as a light job
//   on `vk-pipe-submit` instead, between flush jobs, with no drain);
// - a fence poll and the stall breaker never wait for room while holding
//   `CO`: with the pipe full the work stays parked;
// - `CO`, the submitter's `st` and the ring hub are ranked locks
//   (`victory_vk::lockrank`; `VICTORY_LOCK_RANK=1` checks I2/I3, on by
//   default in diagnostics builds with the pipe on);
// - a wait on the pipe that lasts `VICTORY_VK_PIPE_HANG_MS` (3000; 0 =
//   never) logs the worker's phase and the lock holders once and writes a
//   minidump (`VICTORY_VK_PIPE_HANG_DUMP`: a directory, default
//   `D:/victory-data/dumps`; `0` = none);
// - run 1670 (a hang with no thread waiting on the pipe): the title side's
//   `sync_heaps` held the vk-par pool while one of its jobs waited for the
//   submitter's `st` (a texture's first use: `get_or_create` -> `drain_dead`
//   -> `submitted()`), and `vk-pipe-submit`, holding `st` in a release,
//   waited for the pool. `run_parallel` now never waits for the pool past
//   `VICTORY_VK_POOL_WAIT_US` (default 1000): it runs the job inline. And a
//   watchdog (`vk-pipe-watch`) reports a stall no pipe wait sees: the
//   worker in one job, `CO` taken, or a CPU fence wait with the card idle,
//   past the hang limit;
// - phase B (`VICTORY_VK_PIPE_PRESENT=1`, default off): a present's flip is
//   a light job too, one present in flight at most.
//
// Lock order: `CO` before anything the pipeline takes (the submitter's
// lock, the descriptor and texture locks). Nothing under those calls back
// into this module; a nested call on the flushing thread (`IN_FLUSH`)
// bypasses the parking and never takes `CO` again. Fence polls only
// `try_lock`.

/// H35a: the coalesced flush's title-side work (ns since the start, never
/// reset): the title entry with the texture harvest, `sync_heaps`, and the
/// longest single `sync_heaps` since the slow-frame line last took it.
pub(crate) static TITLE_SIDE_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) const TS_ENTRY: usize = 0;
pub(crate) const TS_SYNC: usize = 1;
pub(crate) const TS_SYNC_MAX: usize = 2;

/// H35a: `try_push_refused` split (since the start): a poll or the stall
/// breaker found the pipe full and left the lists parked (the title thread
/// went on: no wait), and a `Try` push that was refused and then waited for
/// room (the title thread stood).
pub(crate) static REFUSED_SPLIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) const RS_SKIPPED: usize = 0;
pub(crate) const RS_WAITED: usize = 1;

#[cfg(windows)]
mod coalesce {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::time::{Duration, Instant};

    use victory_vk::backend::Backend;
    use victory_vk::lockrank::{Rank, Ranked, RankedGuard};
    use victory_vk::pipe::{JobKind, Phase};
    use victory_vk::submit::{
        CoalesceConfig, CoalesceFlush, CoalesceStats, EclCoalesce, Executable, FlushReason,
        QueueKind, SignalPark,
    };

    use crate::object::This;

    /// One parked call.
    pub(super) struct Pend {
        b: &'static Backend,
        recs: Vec<Executable>,
        holds: Vec<Arc<crate::vklist::ListKeep>>,
        frame: u32,
        ecl_id: u64,
    }

    /// One parked queue `Signal`: the title's fence object (a reference
    /// taken when it parked, given back after the signal) and the value.
    pub(super) struct SigPend {
        b: &'static Backend,
        kind: QueueKind,
        fence: usize,
        value: u64,
    }

    impl SigPend {
        fn kind(&self) -> QueueKind {
            self.kind
        }
    }

    /// M10: calls per OS thread id, for the 16 first threads seen (the rest
    /// counted together), since the last 10 s line.
    #[derive(Default)]
    struct TidHist {
        slots: [(u32, u64); 16],
        other: u64,
    }

    impl TidHist {
        fn note(&mut self) {
            // SAFETY: no arguments; the calling thread's id.
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            // Thread ids are never 0: 0 marks a free slot.
            for s in &mut self.slots {
                if s.0 == tid || s.0 == 0 {
                    *s = (tid, s.1 + 1);
                    return;
                }
            }
            self.other += 1;
        }

        /// `[tid:n ...]`, most calls first, then `other=n` when any; and
        /// empties it for the next line.
        fn take_line(&mut self) -> String {
            let mut v: Vec<(u32, u64)> = self.slots.iter().copied().filter(|s| s.0 != 0).collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut out: Vec<String> = v.iter().map(|(t, n)| format!("{t}:{n}")).collect();
            if self.other > 0 {
                out.push(format!("other={}", self.other));
            }
            *self = TidHist::default();
            format!("[{}]", out.join(" "))
        }
    }

    struct Co {
        core: EclCoalesce<Pend, SigPend>,
        /// M10: the threads that made coalesced ECL calls, and those that
        /// ran flushes (a flush runs on whichever thread triggers it).
        ecl_tids: TidHist,
        flush_tids: TidHist,
        /// ns spent parking calls (take + decide), since the start.
        park_ns: u64,
        /// The last 10 s line: when, at which frame, the stats, park ns and
        /// signal polls then.
        line: Option<(Instant, u64, CoalesceStats, u64, u64)>,
    }

    /// Ranked `Co` (T2.3 v2): the lowest rank; the pipe's worker never
    /// takes it (`IN_FLUSH`).
    static CO: Ranked<Option<Co>> = Ranked::new(Rank::Co, None);
    /// Lists parked now, and when the oldest came (ns on `clock`): read
    /// lock-free by the fence poll and the stall breaker.
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static SINCE_NS: AtomicU64 = AtomicU64::new(0);
    static BREAKER: AtomicBool = AtomicBool::new(false);
    /// Polls that spun on a fence with a parked signal (cumulative).
    static SIG_POLLS: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        /// This thread runs a flush (holds `CO`).
        static IN_FLUSH: Cell<bool> = const { Cell::new(false) };
    }

    struct Env {
        cfg: CoalesceConfig,
        stall_ns: u64,
        idle: bool,
        /// The age of the oldest parked call past which a spinning poll of
        /// a fence with a parked signal flushes.
        sig_poll_ns: u64,
    }

    fn env_u64(name: &str, default: u64) -> u64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
    }

    fn env() -> &'static Env {
        static ENV: OnceLock<Env> = OnceLock::new();
        ENV.get_or_init(|| {
            let stall_ms = env_u64("VICTORY_VK_ECL_COALESCE_STALL_MS", 20);
            // Without the stall breaker nothing bounds a spin on a parked
            // write: writes flush at their call then, whatever was asked.
            let hold_writes = stall_ms > 0
                && std::env::var("VICTORY_VK_ECL_COALESCE_WRITES").as_deref() != Ok("flush");
            // B1.2: the cap counts calls (1599: ~10 lists a call tripped a
            // cap of 6 lists at every call); lists are a backstop.
            let cfg = CoalesceConfig {
                max_calls: env_u64("VICTORY_VK_ECL_COALESCE_MAX", 8) as usize,
                max_lists: env_u64("VICTORY_VK_ECL_COALESCE_MAX_LISTS", 128) as usize,
                max_age_ns: env_u64("VICTORY_VK_ECL_COALESCE_AGE_US", 2000) * 1000,
                hold_writes,
                park_signals: std::env::var("VICTORY_VK_ECL_COALESCE_SIGNALS").as_deref()
                    != Ok("0"),
                // T1.5: one batch per queue (no `diff_q` flushes).
                per_queue: true,
            };
            let idle = std::env::var("VICTORY_VK_ECL_COALESCE_IDLE").as_deref() == Ok("1");
            let sig_poll_ns = env_u64("VICTORY_VK_ECL_COALESCE_SIG_POLL_US", 0) * 1000;
            tracing::info!(
                max_calls = cfg.max_calls,
                max_lists = cfg.max_lists,
                max_age_us = cfg.max_age_ns / 1000,
                hold_writes,
                park_signals = cfg.park_signals,
                per_queue = cfg.per_queue,
                sig_poll_us = sig_poll_ns / 1000,
                stall_ms,
                idle,
                "vk: ExecuteCommandLists coalescing on"
            );
            Env {
                cfg,
                stall_ns: stall_ms * 1_000_000,
                idle,
                sig_poll_ns,
            }
        })
    }

    pub(super) fn on() -> bool {
        true
    }

    /// T2.3 v2 phase B is on (see `pipe::present_on`).
    pub(super) fn pipe_present_on() -> bool {
        pipe::present_on()
    }

    /// The pipe's running totals (`None` with it off).
    pub(super) fn pipe_stats() -> Option<victory_vk::pipe::PipeStats> {
        pipe::stats()
    }

    fn clock() -> u64 {
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }

    fn lock() -> RankedGuard<'static, Option<Co>> {
        CO.lock()
    }

    fn co(g: &mut Option<Co>) -> &mut Co {
        g.get_or_insert_with(|| Co {
            core: EclCoalesce::new(env().cfg),
            ecl_tids: TidHist::default(),
            flush_tids: TidHist::default(),
            park_ns: 0,
            line: None,
        })
    }

    fn kind_of(qi: usize) -> QueueKind {
        match qi {
            0 => QueueKind::Graphics,
            1 => QueueKind::Compute,
            _ => QueueKind::Transfer,
        }
    }

    /// How [`run`] may push a flush job to the pipe.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Push {
        /// Wait for room (a title API call, the stall breaker).
        Block,
        /// A fence poll (T2.3 v2, C2): the caller saw room under `CO`, so
        /// the first push cannot be refused; a later one of the same poll
        /// that is (per-queue batches) is counted and waits after all.
        Try,
    }

    /// The title entry of a flush (under `CO`). Without the pipe: all of
    /// it. With it (T2.3 v2, I1): the light steps always, the mutating ones
    /// only while no flush job is queued or running and no present is in
    /// flight (flush jobs are pushed only under `CO`, which this thread
    /// holds, so none starts before this one's). After
    /// [`ENTRY_DEFER_MOST`] deferrals in a row a blocking caller drains the
    /// pipe once and runs them (`entry_drains=`).
    ///
    /// vk-pipe-entry-opt (`VICTORY_VK_ENTRY_ON_PIPE`, on; `=0`: the drain
    /// above): at the same bound, the entry pushes one light job that runs
    /// them on `vk-pipe-submit` ([`crate::vk_tex::title_entry_mutate_on_pipe`])
    /// instead of draining, at most one queued at a time (`entry_piped=`,
    /// `entry_coalesced=`). The worker runs jobs one at a time and holds no
    /// lock between them, so the job overlaps no release (I1), and it runs
    /// before this flush's job, as the drain's inline run did. The mutators
    /// run as often as before (run 1800 pushed one at every deferral: twice
    /// the residency steps, and lap 1 lost 11 ms on `canal-pan-r`). In run
    /// 1797 the drains cost `canal-pan-r` 1.77 ms a frame (33 a 10 s, ~14 ms
    /// each). A pending decoration bake keeps the drain at the bound, as
    /// before: the pipe's job never runs [`crate::vk_tex::bake_pending`]'s
    /// flush (it may wait for grows for up to `VICTORY_BAKE_TEXTURES_MS`).
    /// `VICTORY_VK_ENTRY_ON_PIPE_ALWAYS=1` (off) pushes the job at every
    /// entry with the pipe idle too, so the title thread never runs them.
    fn title_entry(how: Push) {
        let Some(p) = pipe::q() else {
            crate::vk_tex::title_entry();
            return;
        };
        crate::vk_tex::title_entry_light();
        let idle = p.heavy_out() == 0 && !pipe::present_in_flight(p);
        let bake = crate::vk_tex::bake_pending();
        if idle && (bake || !entry_always_on_pipe()) {
            ENTRY_SKIPS.store(0, Ordering::Relaxed);
            crate::vk_tex::title_entry_mutate();
            return;
        }
        let bound = ENTRY_SKIPS.load(Ordering::Relaxed) + 1 >= ENTRY_DEFER_MOST;
        if !bake && entry_on_pipe() && (bound || idle) {
            ENTRY_SKIPS.store(0, Ordering::Relaxed);
            // Cleared by the job as it starts, so an entry while one runs
            // queues the next (it sees this entry's state).
            if ENTRY_JOB_QUEUED.swap(true, Ordering::AcqRel) {
                ENTRY_COALESCED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            ENTRY_PIPED.fetch_add(1, Ordering::Relaxed);
            pipe::push(p, JobKind::Light, how, || {
                ENTRY_JOB_QUEUED.store(false, Ordering::Release);
                crate::vk_tex::title_entry_mutate_on_pipe();
            });
            return;
        }
        if how == Push::Block && bound {
            pipe::drain(pipe::DrainWhy::Entry);
            ENTRY_DRAINS.fetch_add(1, Ordering::Relaxed);
            ENTRY_SKIPS.store(0, Ordering::Relaxed);
            crate::vk_tex::title_entry_mutate();
            return;
        }
        ENTRY_SKIPS.fetch_add(1, Ordering::Relaxed);
        ENTRY_DEFERRED.fetch_add(1, Ordering::Relaxed);
    }

    /// Title entries whose mutating steps waited, in a row at most.
    const ENTRY_DEFER_MOST: u32 = 8;
    /// Deferrals in a row now (under `CO`); deferrals and starvation drains
    /// since the start.
    static ENTRY_SKIPS: AtomicU32 = AtomicU32::new(0);
    static ENTRY_DEFERRED: AtomicU64 = AtomicU64::new(0);
    static ENTRY_DRAINS: AtomicU64 = AtomicU64::new(0);
    /// vk-pipe-entry-opt: a mutate job is queued on the pipe and has not
    /// started; entry jobs pushed, and entries the queued one covered.
    static ENTRY_JOB_QUEUED: AtomicBool = AtomicBool::new(false);
    static ENTRY_PIPED: AtomicU64 = AtomicU64::new(0);
    static ENTRY_COALESCED: AtomicU64 = AtomicU64::new(0);

    /// `VICTORY_VK_ENTRY_ON_PIPE` (on): deferred title-entry mutators run as
    /// a job on the pipe instead of behind an entry drain.
    fn entry_on_pipe() -> bool {
        crate::toggled!("VICTORY_VK_ENTRY_ON_PIPE", on)
    }

    /// `VICTORY_VK_ENTRY_ON_PIPE_ALWAYS` (off; needs the above): the job
    /// with the pipe idle too.
    fn entry_always_on_pipe() -> bool {
        entry_on_pipe() && crate::toggled!("VICTORY_VK_ENTRY_ON_PIPE_ALWAYS")
    }

    /// The pipeline the uncoalesced `ExecuteCommandLists` runs per call,
    /// once for `f`'s calls, then `f`'s parked signals in title order on
    /// the same queue (under `CO`; `tids`: the flush thread histogram).
    fn run(tids: &mut TidHist, f: CoalesceFlush<Pend, SigPend>, how: Push) {
        tids.note();
        let kind = kind_of(f.qi);
        IN_FLUSH.with(|c| c.set(true));
        // The title side: the dirty snapshot of title memory (texture
        // harvest) and the descriptor sync for the records the lists name
        // stay on the calling thread (T2.3: they read memory the title goes
        // on writing once the call returns).
        let mut it = f.items.into_iter();
        let taken = it.next().map(|first| {
            let Pend {
                b,
                recs,
                mut holds,
                frame,
                ecl_id,
            } = first;
            let mut paired: Vec<(Executable, u64)> =
                recs.into_iter().map(|e| (e, ecl_id)).collect();
            for p in it {
                let id = p.ecl_id;
                paired.extend(p.recs.into_iter().map(|e| (e, id)));
                holds.extend(p.holds);
            }
            let t_entry = Instant::now();
            title_entry(how);
            if crate::vk_tex::active() {
                crate::vk_heap::harvest_writes();
            }
            let entry_ns = t_entry.elapsed().as_nanos() as u64;
            let t_sync = Instant::now();
            crate::descriptor::sync_heaps();
            let sync_ns = t_sync.elapsed().as_nanos() as u64;
            // H35a: the slow-frame line's title-side totals (since start).
            super::TITLE_SIDE_NS[super::TS_ENTRY].fetch_add(entry_ns, Ordering::Relaxed);
            super::TITLE_SIDE_NS[super::TS_SYNC].fetch_add(sync_ns, Ordering::Relaxed);
            super::TITLE_SIDE_NS[super::TS_SYNC_MAX].fetch_max(sync_ns, Ordering::Relaxed);
            (b, paired, holds, frame, entry_ns, sync_ns)
        });
        let heavy = taken.is_some();
        let signals = f.signals;
        // The submit side: `release` (ring take, hash, copy, binds,
        // uploads, `vkQueueSubmit2`, `after`), then the parked signals.
        let work = move || {
            // H18b-B (`victory_vk::submit::flush_single_pump`): the lists and
            // every parked signal (all on this queue, of one backend) in one
            // submitter call, one pump. The values, the order on the queue
            // and each signal's own submit info are those of the calls
            // below (`Submitter::execute_batches_then_signal`).
            let one_b = match (&taken, signals.first()) {
                (Some(t), _) => Some(t.0),
                (None, Some(s)) => Some(s.b),
                (None, None) => None,
            };
            if !signals.is_empty()
                && victory_vk::submit::flush_single_pump()
                && let Some(one_b) = one_b
                && signals
                    .iter()
                    .all(|s| s.kind == kind && std::ptr::eq(s.b, one_b))
            {
                single_pump(one_b, kind, taken, &signals);
                return;
            }
            if let Some((b, recs, holds, frame, entry_ns, sync_ns)) = taken {
                victory_vk::pipe::phase(Phase::ExecTaken);
                let t_submit = Instant::now();
                crate::vklist::execute_taken(b, kind, recs, holds, frame);
                crate::vram_home::clear_vk_ring_ww_cache();
                let submit_ns = t_submit.elapsed().as_nanos() as u64;
                crate::queue::record_vk_ecl(entry_ns, sync_ns, submit_ns);
            }
            // B1.2: every list given before these signals on `kind` is in
            // the submitter's line now (`execute_taken` above, or an
            // earlier flush): each signal goes behind them, as
            // `vkq::signal` does.
            victory_vk::pipe::phase(Phase::Signals);
            for s in signals {
                signal_now(&s);
            }
        };
        match pipe::q() {
            // T2.3: on `vk-pipe-submit`, behind the previous flush (which
            // this waits for: one in flight at most). Signals alone go
            // behind what is in flight, or at once when nothing is.
            Some(p) if heavy => {
                pipe::push(p, JobKind::Flush, how, work);
            }
            Some(p) if p.outstanding() > 0 => {
                pipe::push(p, JobKind::Signal, how, work);
            }
            _ => work(),
        }
        IN_FLUSH.with(|c| c.set(false));
    }

    /// What [`run`]'s submit side takes from the title side: the backend,
    /// the paired recordings, their holds, the frame, and the entry and
    /// sync ns.
    type Taken = (
        &'static Backend,
        Vec<(Executable, u64)>,
        Vec<Arc<crate::vklist::ListKeep>>,
        u32,
        u64,
        u64,
    );

    /// H18b-B: [`run`]'s submit side in one submitter call: `taken`'s lists
    /// (if any), then `signals` in title order on `kind` behind them, one
    /// pump. Each fence gets its signal's epoch and its parked reference
    /// back, as [`signal_now`] does for one.
    fn single_pump(
        b: &'static Backend,
        kind: QueueKind,
        taken: Option<Taken>,
        signals: &[SigPend],
    ) {
        let fences: Vec<Option<&super::FenceVk>> = signals
            .iter()
            .map(|s| super::fence_of(s.fence as This, "Signal (coalesced)").ok())
            .collect();
        let slots: Vec<(victory_vk::submit::FenceSlot, u64)> = signals
            .iter()
            .zip(&fences)
            .filter_map(|(s, f)| f.map(|f| (f.slot, s.value)))
            .collect();
        let r = match taken {
            Some((b, recs, holds, frame, entry_ns, sync_ns)) => {
                victory_vk::pipe::phase(Phase::ExecTaken);
                let t_submit = Instant::now();
                let r =
                    crate::vklist::execute_taken_then_signal(b, kind, recs, holds, frame, &slots);
                crate::vram_home::clear_vk_ring_ww_cache();
                let submit_ns = t_submit.elapsed().as_nanos() as u64;
                crate::queue::record_vk_ecl(entry_ns, sync_ns, submit_ns);
                r
            }
            None => {
                victory_vk::pipe::phase(Phase::Signals);
                crate::vklist::execute_taken_then_signal(b, kind, Vec::new(), Vec::new(), 0, &slots)
            }
        };
        // One epoch per resolved fence, in order (none: refused, said).
        let mut epochs = r.ok().map(Vec::into_iter);
        for (s, f) in signals.iter().zip(fences) {
            if let Some(f) = f {
                if let Some(e) = epochs.as_mut().and_then(Iterator::next) {
                    f.signalled_at(e);
                }
                f.parked.fetch_sub(1, Ordering::AcqRel);
            }
            super::com_release(s.fence as This);
        }
    }

    /// A parked signal goes to the submitter; the fence reference taken
    /// when it parked is given back.
    fn signal_now(s: &SigPend) {
        let ptr = s.fence as This;
        if let Ok(f) = super::fence_of(ptr, "Signal (coalesced)") {
            match s
                .b
                .submit
                .signal_title_fence(&s.b.dev, s.kind(), &f.slot, s.value)
            {
                Ok(epoch) => f.signalled_at(epoch),
                Err(e) => {
                    tracing::error!(error = %e, value = s.value, "vk: coalesced queue Signal failed");
                }
            }
            f.parked.fetch_sub(1, Ordering::AcqRel);
        }
        super::com_release(ptr);
    }

    /// After any change under `CO`: the lock-free mirror and the 10 s line.
    fn publish(c: &mut Co) {
        PENDING.store(c.core.pending_lists(), Ordering::Release);
        SINCE_NS.store(c.core.since_ns().unwrap_or(0), Ordering::Release);
        let frame = crate::frame::current();
        let sig_polls = SIG_POLLS.load(Ordering::Relaxed);
        let Some((t0, f0, s0, p0, q0)) = c.line else {
            c.line = Some((Instant::now(), frame, c.core.stats, c.park_ns, sig_polls));
            return;
        };
        if t0.elapsed() < Duration::from_secs(10) {
            return;
        }
        let s = c.core.stats;
        let frames = frame.saturating_sub(f0).max(1) as f64;
        let calls = s.calls - s0.calls;
        let flushes = s.flushes - s0.flushes;
        let reasons: Vec<String> = FlushReason::ALL
            .iter()
            .map(|&r| {
                format!(
                    "{}={}",
                    r.name(),
                    s.reasons[r as usize] - s0.reasons[r as usize]
                )
            })
            .collect();
        // M10: taken here (not in the macro), so they reset every line.
        let ecl_tids = c.ecl_tids.take_line();
        let flush_tids = c.flush_tids.take_line();
        tracing::info!(
            frames = frames as u64,
            queued = s.parked - s0.parked,
            calls,
            flushes,
            ratio = format!("{:.2}x", calls as f64 / flushes.max(1) as f64),
            calls_per_frame = format!("{:.1}", calls as f64 / frames),
            flushes_per_frame = format!("{:.1}", flushes as f64 / frames),
            lists_per_flush = format!(
                "{:.2}",
                (s.flushed_lists - s0.flushed_lists) as f64 / flushes.max(1) as f64
            ),
            park_ms = format!("{:.2}", (c.park_ns - p0) as f64 / 1e6 / frames),
            sig_parked = s.sig_parked - s0.sig_parked,
            sig_polls = sig_polls - q0,
            perq_parallel_parks = s.perq_parallel_parks - s0.perq_parallel_parks,
            reasons = format!("[{}]", reasons.join(" ")),
            // F3: fence polls that handed their age flush to the breaker,
            // and the flushes it ran for them (since the start).
            poll_kicks = KICKS.load(Ordering::Relaxed),
            kick_flushes = KICK_FLUSHES.load(Ordering::Relaxed),
            // F1: page calls that left flushes on the pipe (since the start).
            pages_behind_pipe = PAGES_BEHIND.load(Ordering::Relaxed),
            // Wave 18B: dry-card flushes at the park and by the breaker
            // (since the start; `w18b` = the switch now).
            w18b = crate::w18b_opt(),
            w18b_dry_park = W18B_DRY_PARK.load(Ordering::Relaxed),
            w18b_dry_tick = W18B_DRY_TICK.load(Ordering::Relaxed),
            // W39-3: wakes by a queue going dry, and breaker passes after
            // one that flushed (since the start; `w39_dry` = the switch).
            w39_dry = dry_flush_on(),
            w39_dry_wake = W39_DRY_WAKE.load(Ordering::Relaxed),
            w39_dry_wake_flush = W39_DRY_WAKE_FLUSH.load(Ordering::Relaxed),
            ecl_tids,
            flush_tids,
            "ecl_coalesce: ExecuteCommandLists calls parked and flushed (10 s; park_ms per frame)"
        );
        c.line = Some((Instant::now(), frame, s, c.park_ns, sig_polls));
    }

    /// The stall breaker: started with the first parked call. F3 (T3.3 §6,
    /// `VICTORY_VK_POLL_KICK`): it also runs the flushes a fence poll asks
    /// for ([`kick`]), so they leave the polling title thread.
    fn start_breaker() {
        let stall = env().stall_ns;
        if stall == 0 || BREAKER.swap(true, Ordering::AcqRel) {
            return;
        }
        let tick = Duration::from_nanos((stall / 4).clamp(1_000_000, 10_000_000));
        let spawned = std::thread::Builder::new()
            .name("vk-ecl-stall".into())
            .spawn(move || {
                loop {
                    // Wave 18B: with lists parked, a short poll for a dry
                    // card (the first park wakes this one from its tick).
                    let dry_poll = crate::w18b_opt();
                    let wait = if dry_poll && PENDING.load(Ordering::Acquire) > 0 {
                        W18B_DRY_POLL.min(tick)
                    } else {
                        tick
                    };
                    // Woken early by a kick (`unpark`; a kick that comes
                    // before this park makes it return at once).
                    // vk-record-idle: the breaker flushes parked lists to a
                    // dry card; at normal priority it waited ready a median
                    // 42 us, p90 1.6 ms, p99 9.9 ms after each wake
                    // (`VICTORY_VK_FEED_PRIO`).
                    victory_vk::feed_prio::apply(victory_vk::feed_prio::NORMAL);
                    std::thread::park_timeout(wait);
                    let kicked = KICKED.swap(false, Ordering::AcqRel);
                    let dry_woken = DRY_WOKEN.swap(false, Ordering::AcqRel);
                    let n = PENDING.load(Ordering::Acquire);
                    let (reason, limit) = if kicked {
                        (FlushReason::Poll, env().cfg.max_age_ns)
                    } else {
                        (FlushReason::Stall, stall)
                    };
                    if n == 0 {
                        continue;
                    }
                    let aged = clock().saturating_sub(SINCE_NS.load(Ordering::Acquire)) >= limit;
                    // Wave 18B: a lock-free look first (graphics or compute
                    // dry, the pipe empty); the batches' own queues are
                    // looked at again under `CO`.
                    let dry = !aged
                        && dry_poll
                        && backend().is_some_and(|b| {
                            starving(b, QueueKind::Graphics) || starving(b, QueueKind::Compute)
                        });
                    if !aged && !dry {
                        continue;
                    }
                    // A title thread holding `CO` is flushing or parking:
                    // it publishes; look again next tick (or next kick).
                    let Ok(mut g) = CO.try_lock() else {
                        continue;
                    };
                    // T2.3 v2 (C2): with the pipe full, nothing is taken
                    // (no wait for room while holding `CO`); next tick.
                    if !pipe::room() {
                        pipe::refused(false);
                        continue;
                    }
                    let c = co(&mut g);
                    let flushes = if aged {
                        c.core.flush_if_older(reason, limit, clock())
                    } else if backend().is_some_and(|b| {
                        (0..3).any(|qi| {
                            c.core.pending_calls_on(qi) > 0 && starving(b, kind_of(qi))
                        })
                    }) {
                        W18B_DRY_TICK.fetch_add(1, Ordering::Relaxed);
                        if dry_woken {
                            W39_DRY_WAKE_FLUSH.fetch_add(1, Ordering::Relaxed);
                        }
                        c.core.flush(FlushReason::Idle)
                    } else {
                        Vec::new()
                    };
                    for f in flushes {
                        static SAID: AtomicU64 = AtomicU64::new(0);
                        if aged && !kicked && SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                lists = f.lists,
                                queue = f.qi,
                                stall_ms = stall / 1_000_000,
                                "vk: parked ExecuteCommandLists flushed by the stall breaker                                  (no title call flushed them; said 8 times)"
                            );
                        }
                        if aged && kicked {
                            KICK_FLUSHES.fetch_add(1, Ordering::Relaxed);
                        }
                        run(&mut c.flush_tids, f, Push::Block);
                    }
                    publish(c);
                }
            });
        if let Ok(h) = spawned {
            let _ = BREAKER_THREAD.set(h.thread().clone());
            // W39-3: the watcher wakes it when a queue runs dry.
            victory_vk::submit::set_queue_dry_hook(on_queue_dry);
        }
    }

    /// The breaker's thread, once it runs.
    static BREAKER_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();

    // ---- W39-3 (12-13): a queue that runs dry wakes the breaker ----------
    //
    // Run 2339 (m1 intro cutscene), checked against the code: Wave 18B
    // already flushes a call at its park when its queue is starving
    // (`w18b_dry_park`), and the breaker polls every [`W18B_DRY_POLL`] (1 ms)
    // while anything is parked and flushes on a dry card (`w18b_dry_tick`).
    // Both are counted as `idle=` in the 10 s line: `idle=209/259` were those
    // flushes working (+68 park and +100 tick in the 23:21:04 split; one tick
    // can flush several queues' batches). The `stall=` flushes (8 warnings,
    // 7 a split at most) came with the card 95-100% busy (the `host` line:
    // "nothing of ours queued 0.1-1.9 ms") at cuts where the title made no
    // call for 20 ms (first binds, a budget reclaim at 23:19:08 and
    // 23:19:32): not dry, so neither 18B check could fire, and an earlier
    // flush would only have queued behind busy work. No fence poll was
    // waiting on them either (a poll past the age kicks the breaker:
    // `poll=`). Those flushes cost nothing and stay.
    //
    // The gap left: a batch parked while its queue was busy waits up to the
    // 1 ms poll after the queue drains (`w18b_dry_tick` grew 100-1200 a
    // split). With `VICTORY_VK_COALESCE_DRY_FLUSH` (toggled!, on; `=0`: the
    // poll alone), the submitter's watcher, which wakes on every
    // completion, reports a graphics or compute queue the moment it has
    // completed everything handed to Vulkan
    // (`victory_vk::submit::set_queue_dry_hook`), and with lists parked
    // that unparks the breaker, whose 18B check then flushes at once.
    // `w39_dry_wake=` / `w39_dry_wake_flush=` in the 10 s line (since the
    // start): the wakes, and the breaker passes after one that flushed.

    /// `VICTORY_VK_COALESCE_DRY_FLUSH` (on; `=0` off).
    pub(super) fn dry_flush_on() -> bool {
        crate::toggled!("VICTORY_VK_COALESCE_DRY_FLUSH", on)
    }

    /// The breaker was unparked by a queue going dry ([`on_queue_dry`]).
    static DRY_WOKEN: AtomicBool = AtomicBool::new(false);
    pub(super) static W39_DRY_WAKE: AtomicU64 = AtomicU64::new(0);
    pub(super) static W39_DRY_WAKE_FLUSH: AtomicU64 = AtomicU64::new(0);

    /// Whether queue `qi` going dry wakes the breaker: the switch and 18B
    /// on, lists parked, and graphics or compute (nothing parks on
    /// transfer).
    pub(super) fn dry_wake_wanted(on: bool, w18b: bool, pending: usize, qi: usize) -> bool {
        on && w18b && pending > 0 && qi < 2
    }

    /// The watcher's hook (on its thread: no lock, no wait).
    fn on_queue_dry(qi: usize) {
        if !dry_wake_wanted(
            dry_flush_on(),
            crate::w18b_opt(),
            PENDING.load(Ordering::Acquire),
            qi,
        ) {
            return;
        }
        let Some(t) = BREAKER_THREAD.get() else {
            return;
        };
        DRY_WOKEN.store(true, Ordering::Release);
        W39_DRY_WAKE.fetch_add(1, Ordering::Relaxed);
        t.unpark();
    }

    #[cfg(test)]
    mod w39_tests {
        use super::dry_wake_wanted;

        #[test]
        fn coalesce_dry_wake_only_with_parked_lists_on_graphics_or_compute() {
            assert!(dry_wake_wanted(true, true, 1, 0), "graphics");
            assert!(dry_wake_wanted(true, true, 3, 1), "compute");
            assert!(!dry_wake_wanted(true, true, 1, 2), "transfer never parks");
            assert!(!dry_wake_wanted(true, true, 0, 0), "nothing parked");
            assert!(!dry_wake_wanted(false, true, 1, 0), "=0");
            assert!(!dry_wake_wanted(true, false, 1, 0), "18B off: no dry flush");
        }
    }

    // ---- Wave 18B: flush when the card has run dry ----------------------
    //
    // Run 2072 (house-fast, async compute): the card had nothing of ours
    // queued 6-8 ms a frame while the pure card time was ~30 ms. A parked
    // batch goes at the next ECL past the age limit, a fence poll past it
    // (kick), a present or wait, or the 20 ms stall breaker; nothing looked
    // at the card. With `crate::w18b_opt` (lap-flippable; off: the code
    // above as it was), a batch also goes when nothing feeds its queue:
    // the queue's timeline has reached all that was handed to Vulkan and no
    // flush job is queued or running on `vk-pipe-submit`. Checked at the
    // park (the call's own batch flushes at once, `Idle`) and by the
    // breaker every [`W18B_DRY_POLL`] while anything is parked (all
    // batches go, oldest first, `Idle`). Coalescing is unchanged while the
    // card has work: a dry card gains nothing from a fuller batch.

    /// The backend the parked calls were made against (set at the first).
    static BACKEND: std::sync::atomic::AtomicPtr<Backend> =
        std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
    /// The breaker's poll for a dry card while lists are parked.
    const W18B_DRY_POLL: Duration = Duration::from_millis(1);
    /// Calls whose batch flushed at the park on a dry card, and breaker
    /// polls that flushed for one (since the start).
    pub(super) static W18B_DRY_PARK: AtomicU64 = AtomicU64::new(0);
    pub(super) static W18B_DRY_TICK: AtomicU64 = AtomicU64::new(0);

    fn backend() -> Option<&'static Backend> {
        let p = BACKEND.load(Ordering::Acquire);
        // SAFETY: only ever a `&'static Backend` ([`execute`]).
        (!p.is_null()).then(|| unsafe { &*p })
    }

    /// Nothing feeds `kind`'s queue: no flush job is queued or running on
    /// the pipe (none without it) and the queue has completed everything
    /// handed to Vulkan (nothing held in the submitter's line).
    fn starving(b: &Backend, kind: QueueKind) -> bool {
        pipe::q().is_none_or(|p| p.heavy_out() == 0) && b.submit.handle().queue_idle(kind)
    }
    /// A fence poll asked the breaker for an age flush ([`kick`]).
    static KICKED: AtomicBool = AtomicBool::new(false);
    /// Kicks given and flushes the breaker ran for them (cumulative).
    pub(super) static KICKS: AtomicU64 = AtomicU64::new(0);
    pub(super) static KICK_FLUSHES: AtomicU64 = AtomicU64::new(0);

    /// F3 (T3.3 §6; `VICTORY_VK_POLL_KICK`, toggled!, on; `=0` off): a fence
    /// poll that finds parked lists past the age limit, on a fence with no
    /// parked signal, does not flush them itself: it wakes the breaker,
    /// which does (WPR 1684: `GetCompletedValue` from the title's bump
    /// allocator ran whole flushes, `sync_heaps` included, on the render
    /// workers, 1.8 thread-ms a frame). False when there is no breaker
    /// (`VICTORY_VK_ECL_COALESCE_STALL_MS=0`): the caller polls as before.
    pub(super) fn kick() -> bool {
        if !crate::toggled!("VICTORY_VK_POLL_KICK", on) {
            return false;
        }
        if PENDING.load(Ordering::Acquire) == 0 || IN_FLUSH.with(Cell::get) {
            return true;
        }
        if clock().saturating_sub(SINCE_NS.load(Ordering::Acquire)) < env().cfg.max_age_ns {
            return true;
        }
        let Some(t) = BREAKER_THREAD.get() else {
            return false;
        };
        if !KICKED.swap(true, Ordering::AcqRel) {
            KICKS.fetch_add(1, Ordering::Relaxed);
            t.unpark();
        }
        true
    }

    /// `ExecuteCommandLists` on `q` with coalescing on: the recordings are
    /// taken now and parked, or flushed with what is parked.
    pub(super) fn execute(b: &'static Backend, kind: QueueKind, lists: &[This]) {
        if IN_FLUSH.with(Cell::get) {
            // A call made by the pipeline itself: as without coalescing.
            crate::vklist::execute(b, kind, lists);
            return;
        }
        let t = Instant::now();
        let mut g = lock();
        let (recs, holds) = crate::vklist::take_for_execute(lists);
        if recs.is_empty() {
            return;
        }
        let writes = recs
            .iter()
            .any(|e| e.rec().segments.iter().any(|s| !s.writes.is_empty()));
        let n = recs.len();
        let w18b = crate::w18b_opt();
        if w18b && BACKEND.load(Ordering::Relaxed).is_null() {
            BACKEND.store(std::ptr::from_ref(b).cast_mut(), Ordering::Release);
        }
        let force = match kind {
            // The transfer queue never holds title work (submit's rule):
            // nothing parks there.
            QueueKind::Transfer => Some(FlushReason::Direct),
            _ if env().idle && b.submit.handle().queue_idle(kind) => Some(FlushReason::Idle),
            // Wave 18B: nothing feeds the queue now; parking would only
            // leave the card idle longer.
            _ if w18b && starving(b, kind) => {
                W18B_DRY_PARK.fetch_add(1, Ordering::Relaxed);
                Some(FlushReason::Idle)
            }
            _ => None,
        };
        let was_empty = PENDING.load(Ordering::Acquire) == 0;
        let pend = Pend {
            b,
            recs,
            holds,
            frame: crate::frame::current() as u32,
            ecl_id: crate::vklist::next_ecl_id(),
        };
        let c = co(&mut g);
        c.ecl_tids.note();
        let flushes = c
            .core
            .execute(kind as usize, pend, n, writes, force, clock());
        c.park_ns += t.elapsed().as_nanos() as u64;
        for f in flushes {
            run(&mut c.flush_tids, f, Push::Block);
        }
        publish(c);
        drop(g);
        start_breaker();
        // Wave 18B: the first parked batch moves the breaker from its tick
        // to the dry-card poll.
        if w18b
            && was_empty
            && PENDING.load(Ordering::Acquire) > 0
            && let Some(t) = BREAKER_THREAD.get()
        {
            t.unpark();
        }
    }

    /// A queue `Signal` of `fence` (`f`) on `kind`: whether it parked
    /// behind the parked lists of `kind` (the caller returns). Not parked:
    /// any other queue's parked lists went first; the caller signals now.
    pub(super) fn signal(
        b: &'static Backend,
        kind: QueueKind,
        fence: This,
        f: &super::FenceVk,
        value: u64,
    ) -> bool {
        // Nothing parked (one atomic load), or a call made by the pipeline
        // itself: as without coalescing.
        if !on() || PENDING.load(Ordering::Acquire) == 0 || IN_FLUSH.with(Cell::get) {
            return false;
        }
        let mut g = lock();
        let c = co(&mut g);
        let sig = SigPend {
            b,
            kind,
            fence: fence as usize,
            value,
        };
        let parked = match c.core.signal(kind as usize, sig) {
            SignalPark::Parked => {
                // Kept until the flush signals it (`signal_now`).
                crate::object::add_ref(fence);
                f.parked.fetch_add(1, Ordering::AcqRel);
                true
            }
            SignalPark::Now(flush, _) => {
                if let Some(fl) = flush {
                    run(&mut c.flush_tids, fl, Push::Block);
                }
                false
            }
        };
        publish(c);
        parked
    }

    /// Everything parked goes now (`Wait`, `Present`, ...). With T2.3 on it
    /// has also been given to the submitter when this returns if `reason`
    /// is a barrier ([`drains`]: a page mapping change, a queue's last
    /// release, a present without phase B). v2: a queue `Wait` and a CPU
    /// wait are not (the wait goes behind the pipe; the CPU waiter fires
    /// when the signal the worker submits passes).
    pub(super) fn flush(reason: FlushReason) {
        if IN_FLUSH.with(Cell::get) {
            return;
        }
        if PENDING.load(Ordering::Acquire) != 0 {
            let mut g = lock();
            let c = co(&mut g);
            // T1.5: one flush per queue with parked lists, oldest first.
            for f in c.core.flush(reason) {
                run(&mut c.flush_tids, f, Push::Block);
            }
            publish(c);
        }
        // Outside `CO`: other title threads may park meanwhile; the drain
        // waits only for what was pushed before it.
        if drains(reason) {
            pipe::drain(pipe::DrainWhy::of(reason));
        }
    }

    /// T2.3 v2: whether a flush for `reason` also drains the pipe.
    fn drains(reason: FlushReason) -> bool {
        match reason {
            FlushReason::Wait | FlushReason::CpuWait => false,
            FlushReason::Present => !pipe::present_on(),
            FlushReason::Pages => {
                if pages_no_drain() {
                    if pipe::q().is_some_and(|p| p.outstanding() > 0) {
                        PAGES_BEHIND.fetch_add(1, Ordering::Relaxed);
                    }
                    false
                } else {
                    true
                }
            }
            _ => true,
        }
    }

    /// F1 (T3.3 §6; `VICTORY_VK_PAGES_NODRAIN`, toggled!, on; `=0` off): a
    /// page-mapping call puts the parked `ExecuteCommandLists` on the pipe
    /// in order and returns; it no longer waits for the pipe to run them
    /// (WPR 1684: the title's render coordinator waited 2.4 ms a frame in
    /// that drain, its mapping thread 1.8). Their releases may then see the
    /// new mapping: the same as work the submitter holds behind a wait,
    /// which every page call has met since P2c (`vk_pages`' "while the
    /// queue holds work", counted, Q09 option B), never ordered apart. The
    /// card reads class B memory by virtual offset (stable across maps);
    /// what moves is which pages back it, as for held work.
    fn pages_no_drain() -> bool {
        crate::toggled!("VICTORY_VK_PAGES_NODRAIN", on)
    }

    /// F1: page-mapping calls that returned while the pipe held flushes
    /// (cumulative).
    static PAGES_BEHIND: AtomicU64 = AtomicU64::new(0);

    /// T2.3 v2 (§3.2 A1): a queue `Wait` while `vk-pipe-submit` holds jobs
    /// not run yet: it goes behind them (a light job; `wait_title_fence`
    /// only pushes a held item under `st`, never waits), so the queue holds
    /// what it is given after the wait and nothing given before. The fence
    /// object is kept until the job has run. Whether it went (the caller
    /// returns).
    pub(super) fn wait_behind_pipe(
        b: &'static Backend,
        kind: QueueKind,
        fence: This,
        f: &super::FenceVk,
        value: u64,
    ) -> bool {
        if IN_FLUSH.with(Cell::get) {
            return false;
        }
        let Some(p) = pipe::q().filter(|p| p.outstanding() > 0) else {
            return false;
        };
        crate::object::add_ref(fence);
        let (slot, at) = (f.slot, fence as usize);
        pipe::push(p, JobKind::Wait, Push::Block, move || {
            victory_vk::pipe::phase(Phase::Wait);
            if let Err(e) = b.submit.wait_title_fence(kind, &slot, value) {
                tracing::error!(error = %e, value, "vk: pipelined queue Wait failed");
            }
            super::com_release(at as This);
        });
        true
    }

    /// T2.3 v2 phase B (`VICTORY_VK_PIPE_PRESENT=1`): `PresentX`'s flip as a
    /// light job behind the frame's flushes (the present's flush did not
    /// drain). The title keeps the frame accounting and the texture lookup
    /// (`flip::present_split`); the job does the swapchain and the
    /// submitter (`Backend::present`: pacing, acquire, a remake, the blit
    /// and present item). One present in flight at most: before pushing
    /// this one the title waits for the last one's job (`wait_done`). A
    /// captured frame, or one before the window is attached, runs inline
    /// after a drain.
    pub(super) fn present(
        graphics: bool,
        frame: u64,
        scene: crate::vklist::flip::Scene,
        ui: Option<crate::queue::UiPlane>,
    ) {
        let Some(p) = pipe::q() else {
            crate::vklist::flip::present(graphics, frame, scene, ui);
            return;
        };
        match crate::vklist::flip::present_split(graphics, frame, scene, ui) {
            crate::vklist::flip::PresentSplit::Done => {}
            crate::vklist::flip::PresentSplit::Inline => {
                pipe::drain(pipe::DrainWhy::Present);
                crate::vklist::flip::present(graphics, frame, scene, ui);
            }
            crate::vklist::flip::PresentSplit::Job(job) => {
                pipe::wait_present(p);
                // The job holds the title's objects of both planes.
                let held: Vec<usize> = scene
                    .resource
                    .into_iter()
                    .chain(ui.map(|u| u.resource))
                    .map(|r| {
                        crate::object::add_ref(r);
                        r as usize
                    })
                    .collect();
                let seq = pipe::push(p, JobKind::Present, Push::Block, move || {
                    victory_vk::pipe::phase(Phase::Present);
                    job();
                    for r in held {
                        super::com_release(r as This);
                    }
                });
                pipe::presented(seq);
            }
        }
    }

    /// T2.3: a queue `Signal` that did not park, while `vk-pipe-submit`
    /// holds flushes not yet given to the submitter: it goes behind them
    /// (a light job), so the title never sees the fence pass before the
    /// work given ahead of it is submitted. Whether it went (the caller
    /// returns).
    pub(super) fn signal_behind_pipe(
        b: &'static Backend,
        kind: QueueKind,
        fence: This,
        f: &super::FenceVk,
        value: u64,
    ) -> bool {
        if IN_FLUSH.with(Cell::get) {
            return false;
        }
        let Some(p) = pipe::q().filter(|p| p.outstanding() > 0) else {
            return false;
        };
        // Kept until the worker signals it (`signal_now` gives both back).
        crate::object::add_ref(fence);
        f.parked.fetch_add(1, Ordering::AcqRel);
        let s = SigPend {
            b,
            kind,
            fence: fence as usize,
            value,
        };
        pipe::push(p, JobKind::Signal, Push::Block, move || signal_now(&s));
        true
    }

    /// T2.3 (`VICTORY_VK_PIPE_SUBMIT=1`, default off; only with coalescing
    /// on): the submit side of each coalesced flush runs on one
    /// `vk-pipe-submit` thread, at most one flush in flight
    /// (`victory_vk::pipe`). The worker is marked `IN_FLUSH` for good, so
    /// anything it calls back into here goes straight through and it never
    /// takes `CO` (a title thread may hold `CO` while it waits for room).
    ///
    /// What moved and why it is safe: the ring take inside `release` now
    /// runs after the title has gone on. Under D3D12 rules the title does
    /// not overwrite memory a list it executed reads until a fence says the
    /// card is done, and those fences pass only once the worker has
    /// submitted (their signals queue behind it). Writes it makes for later
    /// lists may be taken into this flush's copy, as they already are when
    /// another title thread writes while one flushes; other queues' batches
    /// wait on that prelude (`VICTORY_VK_PREP_WAIT`, on by default).
    mod pipe {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::sync::{Mutex, OnceLock};
        use std::time::{Duration, Instant};

        use victory_vk::lockrank::Rank;
        use victory_vk::pipe::{Hang, JobKind, PipeJob, PipeQueue, PipeStats};
        use victory_vk::submit::FlushReason;

        use super::Push;

        pub(super) fn q() -> Option<&'static PipeQueue> {
            static Q: OnceLock<Option<PipeQueue>> = OnceLock::new();
            Q.get_or_init(|| {
                // On (Stage 0 cleanup, runs 2072..2089).
                if !super::on() {
                    return None;
                }
                let depth = super::env_u64("VICTORY_VK_PIPE_DEPTH", 8).clamp(1, 32) as usize;
                match PipeQueue::new("vk-pipe-submit", depth, || {
                    super::IN_FLUSH.with(|c| c.set(true));
                    // The gating chain's priority (`VICTORY_VK_SUBMIT_PRIO`,
                    // default HIGHEST), before cores notes it.
                    victory_vk::raise_gating_thread();
                    // Wave 29: its kept core and priority from the start.
                    crate::cores::place_current();
                }) {
                    Ok(q) => {
                        // v2: the rank checker is on by default in
                        // diagnostics builds (`VICTORY_LOCK_RANK` wins).
                        victory_vk::lockrank::set_default(cfg!(feature = "diagnostics"));
                        let hang_ms = super::env_u64("VICTORY_VK_PIPE_HANG_MS", 3000);
                        if hang_ms > 0 {
                            q.set_hang(Duration::from_millis(hang_ms), Box::new(on_hang));
                            start_watch(Duration::from_millis(hang_ms));
                        }
                        tracing::info!(
                            depth,
                            hang_ms,
                            submit_prio = victory_vk::submit_thread_priority(),
                            lock_rank = victory_vk::lockrank::checking(),
                            "vk: pipelined submit v2 on: coalesced \
                             flushes are submitted on vk-pipe-submit; queue and CPU waits do \
                             not drain"
                        );
                        Some(q)
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "vk: no vk-pipe-submit thread; submitting inline");
                        None
                    }
                }
            })
            .as_ref()
        }

        /// Phase B (always on since the Stage 0 cleanup, runs 2072..2089):
        /// needs the pipe.
        pub(super) fn present_on() -> bool {
            if q().is_none() {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!("vk: the pipelined present is ignored without the pipe");
                }
                return false;
            }
            true
        }

        /// Pushes `work` as a job of `kind` (a flush waits for room unless
        /// `how` is `Try`), logs an earlier job's failure. Its sequence
        /// number (0: a `Try` push, or run inline on the worker).
        pub(super) fn push(
            p: &PipeQueue,
            kind: JobKind,
            how: Push,
            work: impl FnOnce() + Send + 'static,
        ) -> u64 {
            let job: PipeJob = Box::new(move || {
                work();
                // vk-pipe-submit's priority for its next wait
                // (`VICTORY_VK_FEED_PRIO`, vk-record-idle).
                victory_vk::feed_prio::apply(victory_vk::submit_thread_priority());
                Ok(())
            });
            let (seq, failed) = if kind.heavy() && how == Push::Try {
                match p.try_push_flush(job) {
                    Ok(failed) => (0, failed),
                    // A second per-queue flush of one poll: it waits after
                    // all (counted; the worker never waits on a title
                    // thread, so this is one job's time at most).
                    Err(job) => {
                        refused(true);
                        let r = p.push(job, kind);
                        (r.seq, r.failed)
                    }
                }
            } else {
                let r = p.push(job, kind);
                (r.seq, r.failed)
            };
            report(failed);
            line(p);
            seq
        }

        /// Why a drain ran (the 10 s line's `drain_by`).
        #[derive(Clone, Copy)]
        pub(super) enum DrainWhy {
            Wait = 0,
            CpuWait,
            Present,
            Pages,
            Release,
            /// The title entry's starvation bound (I1).
            Entry,
            Other,
        }

        impl DrainWhy {
            const COUNT: usize = 7;
            const NAMES: [&'static str; Self::COUNT] = [
                "wait", "cpuwait", "present", "pages", "release", "entry", "other",
            ];

            pub(super) fn of(r: FlushReason) -> DrainWhy {
                match r {
                    FlushReason::Wait => DrainWhy::Wait,
                    FlushReason::CpuWait => DrainWhy::CpuWait,
                    FlushReason::Present => DrainWhy::Present,
                    FlushReason::Pages => DrainWhy::Pages,
                    FlushReason::Release => DrainWhy::Release,
                    _ => DrainWhy::Other,
                }
            }
        }

        /// ns spent in drains, by why (since the start).
        static DRAIN_NS: [AtomicU64; DrainWhy::COUNT] =
            [const { AtomicU64::new(0) }; DrainWhy::COUNT];

        /// The barrier: every job pushed so far has run (nothing when off).
        pub(super) fn drain(why: DrainWhy) {
            if let Some(p) = q() {
                let t = Instant::now();
                report(p.drain());
                DRAIN_NS[why as usize].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        /// Room for a flush now (always without the pipe). Under `CO` a
        /// `true` stays true until this thread pushes: flush jobs are pushed
        /// only under `CO`.
        pub(super) fn room() -> bool {
            q().is_none_or(|p| p.heavy_out() < p.depth())
        }

        /// A poll or the breaker found no room, or a `Try` push was refused.
        static REFUSED: AtomicU64 = AtomicU64::new(0);

        /// `waited`: the push then waited for room (a title thread stood);
        /// else the lists stayed parked and the caller went on (H35a split).
        pub(super) fn refused(waited: bool) {
            REFUSED.fetch_add(1, Ordering::Relaxed);
            let i = if waited {
                super::super::RS_WAITED
            } else {
                super::super::RS_SKIPPED
            };
            super::super::REFUSED_SPLIT[i].fetch_add(1, Ordering::Relaxed);
        }

        /// The pipe's running totals (`None` with the pipe off).
        pub(super) fn stats() -> Option<PipeStats> {
            q().map(PipeQueue::stats)
        }

        /// Phase B: the last present job's sequence number (0: none yet).
        static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);

        /// A present job is queued or running.
        pub(super) fn present_in_flight(p: &PipeQueue) -> bool {
            let s = LAST_PRESENT.load(Ordering::Acquire);
            s != 0 && !p.is_done(s)
        }

        /// Phase B's bound: the last present job has run (one in flight).
        pub(super) fn wait_present(p: &PipeQueue) {
            let s = LAST_PRESENT.load(Ordering::Acquire);
            if s != 0 {
                report(p.wait_done(s));
            }
        }

        pub(super) fn presented(seq: u64) {
            if seq != 0 {
                LAST_PRESENT.store(seq, Ordering::Release);
            }
        }

        fn report(failed: Option<String>) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if let Some(e) = failed
                && SAID.fetch_add(1, Ordering::Relaxed) < 16
            {
                tracing::error!(error = %e, "vk: a pipelined submit job failed (said 16 times)");
            }
        }

        /// Run 1670 fix's watchdog (`vk-pipe-watch`, with the hang limit
        /// on): in 1670 no thread waited on the pipe, so its waits' hang
        /// check never ran. Every tick it looks, without blocking, for
        /// - the worker in one job past the limit (`worker_job`);
        /// - `CO` taken at every look for that long (`co_held`: title
        ///   threads block on it in ECL, `Signal`, `Wait` and `Present`);
        /// - a CPU fence waiter (`SetEventOnCompletion`) unmet for that long
        ///   with the card idle (`fence_waiter`: its signal never reached
        ///   the submitter).
        ///
        /// The first one found runs the queue's hang hook (`on_hang`: the
        /// state and a minidump), once; then the watchdog stops.
        fn start_watch(after: Duration) {
            let tick = (after / 4).clamp(Duration::from_millis(50), Duration::from_millis(500));
            let after_ms = after.as_millis() as u64;
            let _ = std::thread::Builder::new()
                .name("vk-pipe-watch".into())
                .spawn(move || {
                    let mut co_busy: Option<Instant> = None;
                    loop {
                        std::thread::sleep(tick);
                        let Some(p) = q() else {
                            return;
                        };
                        if let Some((_, ms)) = p.running()
                            && ms >= after_ms
                        {
                            p.report_hang("worker_job", ms);
                            return;
                        }
                        match super::CO.try_lock() {
                            Ok(g) => {
                                drop(g);
                                co_busy = None;
                            }
                            Err(_) => {
                                let since = *co_busy.get_or_insert_with(Instant::now);
                                let ms = since.elapsed().as_millis() as u64;
                                if ms >= after_ms {
                                    p.report_hang("co_held", ms);
                                    return;
                                }
                            }
                        }
                        if let Some(b) = crate::backend::vk()
                            && let Some(w) = b.submit.stuck_waiter(after_ms)
                        {
                            tracing::error!(
                                slot = w.slot,
                                generation = w.generation,
                                value = w.value,
                                now = w.now,
                                waited_ms = w.waited_ms,
                                waiters = w.waiters,
                                handed = ?w.handed,
                                "vk pipe_submit: a CPU fence wait has waited past \
                                 VICTORY_VK_PIPE_HANG_MS with the card idle (its signal is \
                                 not in the submitter)"
                            );
                            p.report_hang("fence_waiter", w.waited_ms);
                            return;
                        }
                    }
                });
        }

        /// The hang hook (`VICTORY_VK_PIPE_HANG_MS`): once, on the thread
        /// whose wait ran long (or the watchdog). Reads atomics and
        /// `try_lock`s only.
        fn on_hang(h: &Hang) {
            use victory_vk::lockrank::owner;
            let submitter = crate::backend::vk().map(|b| b.submit.hang_summary());
            let (pool_waited, pool_inline, pool_nested) = victory_vk::mem::release::pool_stats();
            tracing::error!(
                waiter = h.waiter,
                waiter_tid = h.waiter_tid,
                waited_ms = h.waited_ms,
                waiter_holds = ?victory_vk::lockrank::held(),
                pushed = h.pushed,
                done = h.done,
                heavy_out = h.heavy_out,
                queued = h.queued,
                running = ?h.running,
                phase = h.phase.name(),
                worker_tid = h.worker_tid,
                st_owner = owner(Rank::St),
                co_owner = owner(Rank::Co),
                hub_owner = owner(Rank::Hub),
                gfx_queue_owner = owner(Rank::GfxQueue),
                pool_owner = victory_vk::mem::release::pool_owner(),
                pool_waited,
                pool_inline,
                pool_nested,
                submitter = submitter.as_deref().unwrap_or("-"),
                lockrank_violations = victory_vk::lockrank::violations(),
                "vk pipe_submit: HANG: a wait on vk-pipe-submit, or the watchdog, passed \
                 VICTORY_VK_PIPE_HANG_MS (said once; a minidump follows; tids are OS thread \
                 ids; pool = the vk-par pool's caller)"
            );
            if let Some(path) = dump::write() {
                tracing::error!(
                    path = %path.display(),
                    "vk pipe_submit: hang minidump written (cdb -z <dump> -c \"~*k\" with the exe's PDB)"
                );
            }
        }

        /// The hang's minidump.
        mod dump {
            use std::ffi::c_void;
            use std::path::{Path, PathBuf};

            /// AGENTS.md "Disk": D: keeps 20 GB free.
            const MIN_FREE: u64 = 20 << 30;

            /// `VICTORY_VK_PIPE_HANG_DUMP` (a directory, default
            /// `D:/victory-data/dumps`; `0`: none)`/pipe-hang-<pid>.dmp`: the
            /// threads, their stacks and the modules (a few MB), unless the
            /// volume has under 20 GB free.
            pub(super) fn write() -> Option<PathBuf> {
                let dir = match std::env::var("VICTORY_VK_PIPE_HANG_DUMP") {
                    Ok(v) if v.trim() == "0" => return None,
                    Ok(v) if !v.trim().is_empty() => PathBuf::from(v.trim()),
                    _ => PathBuf::from("D:/victory-data/dumps"),
                };
                let free = free_bytes(&dir);
                if free.is_none_or(|f| f < MIN_FREE) {
                    tracing::warn!(
                        dir = %dir.display(),
                        free_gb = ?free.map(|f| f >> 30),
                        "vk pipe_submit: no hang minidump (under 20 GB free there)"
                    );
                    return None;
                }
                if let Err(e) = std::fs::create_dir_all(&dir) {
                    tracing::warn!(error = %e, dir = %dir.display(), "vk pipe_submit: no hang minidump");
                    return None;
                }
                let path = dir.join(format!("pipe-hang-{}.dmp", std::process::id()));
                let file = match std::fs::File::create(&path) {
                    Ok(f) => f,
                    Err(e) => {
                        tracing::warn!(error = %e, path = %path.display(), "vk pipe_submit: no hang minidump");
                        return None;
                    }
                };
                // From a thread of its own, so the waiting thread's stack is
                // in the dump as it stands.
                let ok = std::thread::Builder::new()
                    .name("vk-pipe-dump".into())
                    .spawn(move || minidump(&file))
                    .ok()?
                    .join()
                    .unwrap_or(false);
                if ok {
                    Some(path)
                } else {
                    tracing::warn!(path = %path.display(), "vk pipe_submit: MiniDumpWriteDump failed");
                    None
                }
            }

            fn free_bytes(dir: &Path) -> Option<u64> {
                use std::os::windows::ffi::OsStrExt;
                let at = dir.ancestors().find(|a| a.exists())?;
                let wide: Vec<u16> = at.as_os_str().encode_wide().chain(Some(0)).collect();
                let mut free = 0u64;
                // SAFETY: a NUL-terminated path; the out pointer is ours,
                // the other two are optional.
                let ok = unsafe {
                    windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                        wide.as_ptr(),
                        &mut free,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                (ok != 0).then_some(free)
            }

            /// `MiniDumpWriteDump` of this process into `file`, from the
            /// system's own dbghelp.dll (looked up by name, as
            /// `profile::DbgHelp` does: no import, nothing from beside the
            /// exe).
            fn minidump(file: &std::fs::File) -> bool {
                use std::os::windows::io::AsRawHandle;

                use windows_sys::Win32::System::LibraryLoader::{
                    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
                };
                use windows_sys::Win32::System::Threading::{
                    GetCurrentProcess, GetCurrentProcessId,
                };
                type WriteDump = unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    *mut c_void,
                    i32,
                    *const c_void,
                    *const c_void,
                    *const c_void,
                ) -> i32;
                const WITH_UNLOADED_MODULES: i32 = 0x20;
                const WITH_THREAD_INFO: i32 = 0x1000;
                // SAFETY: loads the system's dbghelp.dll and calls
                // `MiniDumpWriteDump` with its documented signature: our own
                // process, an open file handle that outlives the call, no
                // exception, user stream or callback.
                unsafe {
                    let lib = LoadLibraryExA(
                        c"dbghelp.dll".as_ptr().cast(),
                        std::ptr::null_mut(),
                        LOAD_LIBRARY_SEARCH_SYSTEM32,
                    );
                    if lib.is_null() {
                        return false;
                    }
                    let Some(f) = GetProcAddress(lib, c"MiniDumpWriteDump".as_ptr().cast()) else {
                        return false;
                    };
                    let f: WriteDump = std::mem::transmute(f);
                    f(
                        GetCurrentProcess(),
                        GetCurrentProcessId(),
                        file.as_raw_handle(),
                        WITH_THREAD_INFO | WITH_UNLOADED_MODULES,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                    ) != 0
                }
            }
        }

        /// The glue's counters (since the start) for the 10 s line.
        #[derive(Clone, Copy, Default)]
        struct Glue {
            drain_ns: [u64; DrainWhy::COUNT],
            deferred: u64,
            entry_drains: u64,
            entry_piped: u64,
            entry_coalesced: u64,
            refused: u64,
            /// H35a: [`super::super::REFUSED_SPLIT`].
            refused_split: [u64; 2],
            violations: u64,
            /// The vk-par pool's `(waited, inline, nested)` (run 1670 fix).
            pool: (u64, u64, u64),
        }

        fn glue() -> Glue {
            Glue {
                drain_ns: std::array::from_fn(|i| DRAIN_NS[i].load(Ordering::Relaxed)),
                deferred: super::ENTRY_DEFERRED.load(Ordering::Relaxed),
                entry_drains: super::ENTRY_DRAINS.load(Ordering::Relaxed),
                entry_piped: super::ENTRY_PIPED.load(Ordering::Relaxed),
                entry_coalesced: super::ENTRY_COALESCED.load(Ordering::Relaxed),
                refused: REFUSED.load(Ordering::Relaxed),
                refused_split: std::array::from_fn(|i| {
                    super::super::REFUSED_SPLIT[i].load(Ordering::Relaxed)
                }),
                violations: victory_vk::lockrank::violations(),
                pool: victory_vk::mem::release::pool_stats(),
            }
        }

        /// The 10 s line: ms per frame.
        fn line(p: &PipeQueue) {
            static LINE: Mutex<Option<(Instant, u64, PipeStats, Glue)>> = Mutex::new(None);
            let Ok(mut g) = LINE.try_lock() else {
                return;
            };
            let frame = crate::frame::current();
            let (s, n) = (p.stats(), glue());
            let Some((t0, f0, s0, n0)) = *g else {
                *g = Some((Instant::now(), frame, s, n));
                return;
            };
            static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if t0.elapsed() < Duration::from_secs(10) && !victory_vk::stats_due(&SEEN) {
                return;
            }
            let frames = frame.saturating_sub(f0).max(1) as f64;
            let ms = |ns: u64| ns as f64 / 1e6 / frames;
            let wait = s.wait_ns - s0.wait_ns;
            let drain = s.drain_ns - s0.drain_ns;
            let worker = s.worker_ns - s0.worker_ns;
            let drain_by: Vec<String> = DrainWhy::NAMES
                .iter()
                .enumerate()
                .map(|(i, name)| format!("{name}={:.2}", ms(n.drain_ns[i] - n0.drain_ns[i])))
                .collect();
            let light_by: Vec<String> = [
                JobKind::Signal,
                JobKind::Wait,
                JobKind::Present,
                JobKind::Light,
            ]
            .iter()
            .map(|&k| {
                format!(
                    "{}={}",
                    k.name(),
                    s.light_by[k as usize] - s0.light_by[k as usize]
                )
            })
            .collect();
            tracing::info!(
                frames = frames as u64,
                flushes = s.flushes - s0.flushes,
                queued = s.light - s0.light,
                waited = s.waited - s0.waited,
                drains = s.drains - s0.drains,
                drained = s.drained - s0.drained,
                wait_ms = format!("{:.2}", ms(wait)),
                drain_ms = format!("{:.2}", ms(drain)),
                drain_by = format!("[{}]", drain_by.join(" ")),
                worker_ms = format!("{:.2}", ms(worker)),
                overlap_ms = format!(
                    "{:.2}",
                    ms(worker.saturating_sub(wait).saturating_sub(drain))
                ),
                light_by = format!("[{}]", light_by.join(" ")),
                present_wait_ms = format!("{:.2}", ms(s.done_wait_ns - s0.done_wait_ns)),
                entry_deferred = n.deferred - n0.deferred,
                entry_drains = n.entry_drains - n0.entry_drains,
                entry_piped = n.entry_piped - n0.entry_piped,
                entry_coalesced = n.entry_coalesced - n0.entry_coalesced,
                try_push_refused = n.refused - n0.refused,
                // H35a: of them, polls/breaker ticks that left the lists
                // parked (no wait) and pushes that then waited for room.
                try_push_split = format!(
                    "skipped={} waited={}",
                    n.refused_split[super::super::RS_SKIPPED]
                        - n0.refused_split[super::super::RS_SKIPPED],
                    n.refused_split[super::super::RS_WAITED]
                        - n0.refused_split[super::super::RS_WAITED]
                ),
                lockrank = n.violations - n0.violations,
                errors = s.errors - s0.errors,
                inline = s.inline - s0.inline,
                pool_waited = n.pool.0 - n0.pool.0,
                pool_inline = n.pool.1 - n0.pool.1,
                pool_nested = n.pool.2 - n0.pool.2,
                "vk pipe_submit: flushes on vk-pipe-submit (10 s; *_ms per frame; overlap = \
                 worker - wait - drain; drain_by = time in drains by why; light_by = light \
                 jobs by kind; entry_piped/coalesced = title-entry mutator jobs pushed / \
                 entries a queued one covered (VICTORY_VK_ENTRY_ON_PIPE); pool_* = vk-par \
                 pool calls that waited for it, ran inline \
                 past VICTORY_VK_POOL_WAIT_US, or ran inline nested)"
            );
            *g = Some((Instant::now(), frame, s, n));
        }
    }

    /// A fence poll: parked lists older than the age limit go, if no other
    /// thread holds `CO` (never blocks the poll). `spin`: the polled fence
    /// has a parked signal and its value has not moved since its last poll:
    /// they go once older than the signal-poll limit (default: at once).
    pub(super) fn poll(spin: bool) {
        if PENDING.load(Ordering::Acquire) == 0 || IN_FLUSH.with(Cell::get) {
            return;
        }
        let age = if spin {
            SIG_POLLS.fetch_add(1, Ordering::Relaxed);
            env().sig_poll_ns.min(env().cfg.max_age_ns)
        } else {
            env().cfg.max_age_ns
        };
        if clock().saturating_sub(SINCE_NS.load(Ordering::Acquire)) < age {
            return;
        }
        let Ok(mut g) = CO.try_lock() else {
            return;
        };
        // T2.3 v2 (C2): never wait for room inside `GetCompletedValue`
        // while holding `CO`: with the pipe full the work stays parked (the
        // next call, the age limit or the breaker takes it).
        if !pipe::room() {
            pipe::refused(false);
            return;
        }
        let c = co(&mut g);
        for f in c.core.flush_if_older(FlushReason::Poll, age, clock()) {
            run(&mut c.flush_tids, f, Push::Try);
        }
        publish(c);
    }
}

/// B1: whether `ExecuteCommandLists` calls are coalesced
/// (`VICTORY_VK_ECL_COALESCE`, on unless `=0`).
#[cfg(windows)]
pub(crate) fn coalesce_on() -> bool {
    coalesce::on()
}

/// B1: `ExecuteCommandLists[X]` on `q`, coalesced (see the section notes).
/// The caller checked [`coalesce_on`].
#[cfg(windows)]
pub(crate) fn coalesce_execute(q: &QueueVk, count: u32, lists: *const This) {
    if !execute(count, lists) || lists.is_null() {
        return;
    }
    // SAFETY: the title passes `count` lists.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    coalesce::execute(q.b, q.kind, lists);
}

/// T2.3: the pipelined submit's running totals (`None` with it off), for
/// the frame trace.
#[cfg(windows)]
pub(crate) fn pipe_stats() -> Option<victory_vk::pipe::PipeStats> {
    coalesce::pipe_stats()
}

/// T2.3 v2 phase B: whether a present's flip goes to `vk-pipe-submit` as a
/// job (`VICTORY_VK_PIPE_PRESENT=1` with the pipe on).
#[cfg(windows)]
pub(crate) fn pipe_present_on() -> bool {
    coalesce::on() && coalesce::pipe_present_on()
}

/// T2.3 v2 phase B: `PresentX`'s vk side with [`pipe_present_on`] (see
/// `coalesce::present`).
#[cfg(windows)]
pub(crate) fn pipe_present(
    graphics: bool,
    frame: u64,
    scene: crate::vklist::flip::Scene,
    ui: Option<crate::queue::UiPlane>,
) {
    coalesce::present(graphics, frame, scene, ui);
}

/// B1: every parked `ExecuteCommandLists` goes to the submitter now, for
/// `reason` (nothing when nothing is parked: one atomic load).
pub(crate) fn coalesce_flush(reason: victory_vk::submit::FlushReason) {
    #[cfg(windows)]
    coalesce::flush(reason);
    #[cfg(not(windows))]
    let _ = reason;
}

/// Lists counted by [`execute`].
#[cfg(test)]
fn lists_counted() -> u64 {
    LISTS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    use super::*;
    use crate::fence::FENCE_IIDS;
    use crate::object::slot;
    use crate::queue::for_tests::{execute_lists, queue};

    /// Runs the test in a child with the vk backend (it is latched once per
    /// process). `true` in the child, where the test does its work. Run
    /// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
    /// inherits).
    fn in_vk(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        crate::test_child::run_in_child(
            "vkq",
            &["vkq::tests::gpu_vk_"],
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    /// In the child: the vk backend exists, so fences and queues are vk ones.
    fn backend() -> &'static Backend {
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    /// The validation layer saw nothing wrong.
    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
    }

    fn fence(initial: u64) -> This {
        let mut f = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
        f
    }

    // The old layouts (the title's newer ones are not on in a test process).
    fn completed(f: This) -> u64 {
        slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
    }
    fn on_completion(f: This, value: u64, event: *mut c_void) -> HRESULT {
        slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48)(f, value, event)
    }
    fn cpu_signal(f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50)(f, value)
    }
    fn address_of(f: This) -> u64 {
        slot::<extern "system" fn(This) -> u64>(f, 0x60)(f)
    }
    fn release(o: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
    }
    fn queue_signal(q: This, f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x70)(q, f, value)
    }
    fn queue_wait(q: This, f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x78)(q, f, value)
    }
    fn queue_signal_x(q: This, f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, This, u64, *const u8, *const u8) -> HRESULT>(q, 0x100)(
            q,
            f,
            value,
            std::ptr::null(),
            std::ptr::null(),
        )
    }

    /// What the title reads at the fence's address.
    fn read_at(address: u64) -> u64 {
        // SAFETY: the fence's slot, 8-aligned, alive while the fence is.
        unsafe { (*(address as *const AtomicU64)).load(Ordering::Acquire) }
    }

    /// A manual-reset event.
    fn event() -> *mut c_void {
        // SAFETY: a plain unnamed event.
        let e = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!e.is_null());
        e
    }
    fn is_set(e: *mut c_void, ms: u32) -> bool {
        // SAFETY: our event.
        unsafe { WaitForSingleObject(e, ms) == WAIT_OBJECT_0 }
    }
    fn close(e: *mut c_void) {
        // SAFETY: our event, not waited for any more.
        unsafe { CloseHandle(e) };
    }

    /// Whether `done` became true within `limit` (polled).
    fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        loop {
            if done() {
                return true;
            }
            if start.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Whether `held` stayed true for all of `span`.
    fn stays(span: Duration, mut held: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < span {
            if !held() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        held()
    }

    /// `SetEventOnCompletion(value, null)` on another thread: its result
    /// arrives on the channel when the call returns.
    fn blocking_wait(f: This, value: u64) -> mpsc::Receiver<HRESULT> {
        let (tx, rx) = mpsc::channel();
        let at = f as usize;
        std::thread::spawn(move || {
            let _ = tx.send(on_completion(at as This, value, std::ptr::null_mut()));
        });
        rx
    }

    // P1, main 12-02: a fence under vk reads its value from the slab slot,
    // at the address the title gets; events fire for the values they were
    // registered for and for no others; an event-less wait blocks until a CPU
    // signal reaches it.
    #[test]
    fn gpu_vk_fence_values_events_and_address() {
        if !in_vk("gpu_vk_fence_values_events_and_address") {
            return;
        }
        backend();
        let f = fence(1);
        assert_eq!(completed(f), 1);
        let at = address_of(f);
        assert_ne!(at, 0);
        assert_eq!(read_at(at), 1, "the title reads the value at the address");

        let (e5, e9) = (event(), event());
        assert_eq!(on_completion(f, 5, e5), S_OK);
        assert_eq!(on_completion(f, 9, e9), S_OK);
        assert!(!is_set(e5, 50) && !is_set(e9, 0), "neither is reached yet");
        assert_eq!(cpu_signal(f, 5), S_OK);
        assert!(is_set(e5, 1000), "the event for 5 fires on a signal of 5");
        assert!(!is_set(e9, 200), "the event for 9 does not");
        assert_eq!(completed(f), 5);
        assert_eq!(read_at(at), 5);

        // A value already reached sets the event at once.
        let again = event();
        assert_eq!(on_completion(f, 5, again), S_OK);
        assert!(is_set(again, 1000));

        // No event: blocks until the value is reached.
        let reached = blocking_wait(f, 5);
        assert_eq!(
            reached.recv_timeout(Duration::from_secs(2)),
            Ok(S_OK),
            "a value already reached returns at once"
        );
        let blocked = blocking_wait(f, 7);
        assert_eq!(
            blocked.recv_timeout(Duration::from_millis(200)),
            Err(RecvTimeoutError::Timeout),
            "the wait for 7 blocks while the fence is at 5"
        );
        assert_eq!(cpu_signal(f, 7), S_OK);
        assert_eq!(
            blocked.recv_timeout(Duration::from_secs(2)),
            Ok(S_OK),
            "the wait for 7 returns after a signal of 7"
        );
        assert!(!is_set(e9, 0));
        assert_eq!(cpu_signal(f, 9), S_OK);
        assert!(is_set(e9, 1000), "the event for 9 fires on 9");

        for e in [e5, e9, again] {
            close(e);
        }
        assert_eq!(release(f), 0);
        vvl_clean();
    }

    // P1, main 12-02, the fallback check: a queue that waits for F1 >= 1 and
    // then signals F2 = 1 must not set F2 before F1 is signalled. Either
    // D3D12 fallback (`fence::signal` at the call, an early `S_OK` of `wait`)
    // would have F2 at 1 at once.
    #[test]
    fn gpu_vk_queue_signal_is_ordered_behind_a_wait() {
        if !in_vk("gpu_vk_queue_signal_is_ordered_behind_a_wait") {
            return;
        }
        backend();
        let q = queue(0);
        let (f1, f2) = (fence(0), fence(0));
        let event = event();
        assert_eq!(on_completion(f2, 1, event), S_OK);
        assert_eq!(queue_wait(q, f1, 1), S_OK);
        assert_eq!(queue_signal(q, f2, 1), S_OK);
        assert!(
            stays(Duration::from_millis(200), || completed(f2) == 0),
            "F2 stays 0 while the queue waits for F1"
        );
        assert!(!is_set(event, 0), "F2's event does not fire");
        assert_eq!(cpu_signal(f1, 1), S_OK);
        assert!(
            within(Duration::from_secs(1), || completed(f2) == 1),
            "F2 reaches 1 after F1's signal"
        );
        assert!(is_set(event, 1000), "and its event fires");

        close(event);
        for o in [f1, f2, q] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P1, main 12-02: two queues order work between themselves through a
    // title fence. Compute waits for F >= 3 and then signals G = 1, and is
    // given the work before graphics signals F: G stays 0 until F is 3.
    #[test]
    fn gpu_vk_two_queues_signal_and_wait() {
        if !in_vk("gpu_vk_two_queues_signal_and_wait") {
            return;
        }
        backend();
        let (graphics, compute) = (queue(0), queue(2));
        let (f, g) = (fence(0), fence(0));
        assert_eq!(queue_wait(compute, f, 3), S_OK);
        assert_eq!(queue_signal(compute, g, 1), S_OK);
        assert!(
            stays(Duration::from_millis(200), || completed(g) == 0),
            "G stays 0 while compute waits for F"
        );
        // SignalX on the graphics queue, behind nothing.
        assert_eq!(queue_signal_x(graphics, f, 3), S_OK);
        assert!(
            within(Duration::from_secs(2), || completed(f) == 3),
            "graphics sets F to 3"
        );
        assert!(
            within(Duration::from_secs(2), || completed(g) == 1),
            "compute passes its wait and sets G"
        );

        // The lists of ExecuteCommandLists are counted and nothing runs.
        let before = lists_counted();
        let lists = [std::ptr::null::<crate::object::Object>(); 2];
        execute_lists(graphics, &lists);
        assert_eq!(lists_counted() - before, 2);

        for o in [f, g, graphics, compute] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P2c (vk-mem, D1): a page-mapping call is counted, and counted as held
    // when the calling queue holds work (a wait not yet met, a signal behind
    // it). The map itself goes to the runtime's mapper as before.
    #[test]
    fn gpu_vk_page_calls_count_the_ones_that_land_while_the_queue_holds_work() {
        use crate::queue::for_tests::copy_pages;
        use crate::vk_pages::counters;
        if !in_vk("gpu_vk_page_calls_count_the_ones_that_land_while_the_queue_holds_work") {
            return;
        }
        static MAPS: AtomicU64 = AtomicU64::new(0);
        fn mapper(_to: u64, _from: u64, _len: u64) -> bool {
            MAPS.fetch_add(1, Ordering::Relaxed);
            true
        }
        let b = backend();
        crate::resource::use_page_mapper(mapper);
        let (pool, to) = (0x2_0000_0000, 0x4_0000_0000);
        let q = queue(0);
        let (f1, f2) = (fence(0), fence(0));
        let c0 = counters();

        // Nothing held: a call that maps 2 pages and unmaps 1.
        assert!(!b.submit.handle().held(QueueKind::Graphics));
        assert_eq!(
            copy_pages(q, &[(to, &[(0, 0, 2), (2, 0, 1)])], pool, 4),
            S_OK
        );
        let c1 = counters();
        assert_eq!(c1.calls - c0.calls, 1);
        assert_eq!(c1.calls_held - c0.calls_held, 0, "the queue held nothing");
        assert_eq!(c1.pages_mapped - c0.pages_mapped, 2);
        assert_eq!(c1.pages_unmapped - c0.pages_unmapped, 1);
        assert_eq!(MAPS.load(Ordering::Relaxed), 2, "the mapper still ran");

        // A wait not yet met and a signal behind it: the queue holds work.
        assert_eq!(queue_wait(q, f1, 1), S_OK);
        assert_eq!(queue_signal(q, f2, 1), S_OK);
        assert!(
            within(Duration::from_secs(1), || b
                .submit
                .handle()
                .held(QueueKind::Graphics)),
            "the signal is held behind the wait"
        );
        assert_eq!(
            copy_pages(q, &[(to, &[(1, 3, 5)]), (to, &[(2, 0, 3)])], pool, 4),
            S_OK
        );
        let c2 = counters();
        assert_eq!(c2.calls - c1.calls, 1);
        assert_eq!(c2.calls_held - c1.calls_held, 1, "a call while held");
        assert_eq!(c2.pages_mapped - c1.pages_mapped, 5);
        assert_eq!(c2.pages_unmapped - c1.pages_unmapped, 3);

        // Released: the queue holds nothing, the next call is not held.
        assert_eq!(cpu_signal(f1, 1), S_OK);
        assert!(within(Duration::from_secs(2), || completed(f2) == 1));
        assert!(within(Duration::from_secs(1), || !b
            .submit
            .handle()
            .held(QueueKind::Graphics)));
        assert_eq!(copy_pages(q, &[(to, &[(0, 0, 1)])], pool, 4), S_OK);
        assert_eq!(counters().calls_held, c2.calls_held);

        for o in [f1, f2, q] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P1, main 12-02: a fence's slot goes back to the slab once its signal
    // has passed, so creating and releasing twice the slab's size, each
    // signalled, never runs it dry.
    #[test]
    fn gpu_vk_released_fence_slots_come_back() {
        if !in_vk("gpu_vk_released_fence_slots_come_back") {
            return;
        }
        let b = backend();
        let q = queue(0);
        // The slots of the earlier tests' fences may still be on their way
        // back: wait until the count stops moving.
        let mut start = b.fences.free();
        assert!(
            within(Duration::from_secs(5), || {
                std::thread::sleep(Duration::from_millis(100));
                let now = b.fences.free();
                let settled = now == start;
                start = now;
                settled
            }),
            "the free slots settle"
        );
        assert!(start >= 64, "a slab of {start} slots");
        // Rounds of 1024 (or a quarter of the slab): the slots of a round
        // come back before the next one needs them.
        let round = (start / 4).clamp(1, 1024);
        let mut made = 0;
        while made < 2 * start {
            let fences: Vec<This> = (0..round).map(|_| fence(0)).collect();
            for &f in &fences {
                assert_eq!(queue_signal(q, f, 1), S_OK);
            }
            assert!(
                within(Duration::from_secs(10), || fences
                    .iter()
                    .all(|&f| completed(f) == 1)),
                "the round's signals reach the fences"
            );
            for f in fences {
                assert_eq!(release(f), 0);
            }
            made += round;
            assert!(
                within(Duration::from_secs(2), || b.fences.free() >= start),
                "round {}: {} of {start} slots are free",
                made / round,
                b.fences.free()
            );
        }
        assert!(made >= 2 * start);
        assert_eq!(release(q), 0);
        vvl_clean();
    }
}
