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
    if !crate::backend::on() {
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
mod coalesce;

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
mod tests;
