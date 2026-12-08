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
fn active() -> Option<&'static Backend> {
    if crate::backend::selected() != crate::backend::Backend::Vk {
        return None;
    }
    crate::backend::vk()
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
        #[cfg(windows)]
        coalesce::poll(
            self.parked.load(Ordering::Acquire) > 0
                && self.seen.load(Ordering::Relaxed) == self.slot.value(),
        );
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
        coalesce_flush(victory_vk::submit::FlushReason::CpuWait);
        if !event.is_null() {
            self.b
                .submit
                .on_completion(&self.slot, value, event as usize);
            return S_OK;
        }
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
fn map_kind(kind: u32) -> QueueKind {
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
    #[cfg(windows)]
    if async_submit_on() {
        crate::object::add_ref(fence);
        let _ = submit_tx().send(VkSubmitJob::Signal {
            b: q.b,
            kind: q.kind,
            fence: fence as usize,
            value,
        });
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
    // lists given before it (or another queue's).
    coalesce_flush(victory_vk::submit::FlushReason::Wait);
    #[cfg(windows)]
    if async_submit_on() {
        let _ = submit_tx().send(VkSubmitJob::Wait {
            b: q.b,
            kind: q.kind,
            slot: f.slot,
            value,
        });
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

/// Wave 20B: dedicated `vk-submit` thread (`VICTORY_VK_ASYNC_SUBMIT`, default
/// ON in production, `=0` off; off in unit tests) so `ExecuteCommandLists`,
/// `Signal`, `Wait`, and `Present` run off title threads in strict FIFO order.
#[cfg(windows)]
pub(crate) fn async_submit_on() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var("VICTORY_VK_ASYNC_SUBMIT").map_or(true, |v| v != "0");
            if on {
                tracing::info!("vk: async submit thread enabled (VICTORY_VK_ASYNC_SUBMIT=1)");
            }
            on
        })
    }
}

#[cfg(windows)]
enum VkSubmitJob {
    Execute {
        b: &'static Backend,
        kind: QueueKind,
        recs: Vec<victory_vk::submit::Executable>,
        holds: Vec<std::sync::Arc<crate::vklist::ListKeep>>,
        frame: u32,
    },
    Signal {
        b: &'static Backend,
        kind: QueueKind,
        fence: usize,
        value: u64,
    },
    Wait {
        b: &'static Backend,
        kind: QueueKind,
        slot: FenceSlot,
        value: u64,
    },
    Present {
        graphics: bool,
        frame: u64,
        resource: Option<usize>,
    },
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

#[cfg(windows)]
fn submit_tx() -> &'static mpsc::SyncSender<VkSubmitJob> {
    static TX: std::sync::OnceLock<mpsc::SyncSender<VkSubmitJob>> = std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<VkSubmitJob>(64);
        let _ = std::thread::Builder::new()
            .name("vk-submit".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        VkSubmitJob::Execute {
                            b,
                            kind,
                            recs,
                            holds,
                            frame,
                        } => {
                            let t_entry = Instant::now();
                            crate::vk_tex::title_entry();
                            if crate::vk_tex::active() {
                                crate::vk_heap::harvest_writes();
                            }
                            let entry_ns = t_entry.elapsed().as_nanos() as u64;
                            let t_sync = Instant::now();
                            crate::descriptor::sync_heaps();
                            let sync_ns = t_sync.elapsed().as_nanos() as u64;
                            let t_submit = Instant::now();
                            crate::vklist::execute_taken(b, kind, recs, holds, frame);
                            crate::vram_home::clear_vk_ring_ww_cache();
                            let submit_ns = t_submit.elapsed().as_nanos() as u64;
                            crate::queue::record_vk_ecl(entry_ns, sync_ns, submit_ns);
                        }
                        VkSubmitJob::Signal {
                            b,
                            kind,
                            fence,
                            value,
                        } => {
                            let ptr = fence as This;
                            if let Ok(f) = fence_of(ptr, "Signal (async)") {
                                match b.submit.signal_title_fence(&b.dev, kind, &f.slot, value) {
                                    Ok(epoch) => f.signalled_at(epoch),
                                    Err(e) => {
                                        tracing::error!(error = %e, value, "vk: async queue Signal failed");
                                    }
                                }
                            }
                            com_release(ptr);
                        }
                        VkSubmitJob::Wait {
                            b,
                            kind,
                            slot,
                            value,
                        } => {
                            if let Err(e) = b.submit.wait_title_fence(kind, &slot, value) {
                                tracing::error!(error = %e, value, "vk: async queue Wait failed");
                            }
                        }
                        VkSubmitJob::Present {
                            graphics,
                            frame,
                            resource,
                        } => {
                            crate::vklist::flip::present(
                                graphics,
                                frame,
                                resource.map(|r| r as This),
                            );
                            if let Some(r) = resource {
                                com_release(r as This);
                            }
                        }
                    }
                }
            });
        tx
    })
}

/// Wave 20B: enqueue a `ExecuteCommandLists` onto `vk-submit` after taking the
/// closed recordings synchronously on the title thread.
#[cfg(windows)]
pub(crate) fn enqueue_execute(q: &QueueVk, count: u32, lists: *const This) {
    if !execute(count, lists) || lists.is_null() {
        return;
    }
    // SAFETY: the title passes `count` lists.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    let (recs, holds) = crate::vklist::take_for_execute(lists);
    let _ = submit_tx().send(VkSubmitJob::Execute {
        b: q.b,
        kind: q.kind,
        recs,
        holds,
        frame: crate::frame::current() as u32,
    });
}

/// Wave 20B: enqueue a `Present` onto `vk-submit` (AddRef'ing `resource` if any).
#[cfg(windows)]
pub(crate) fn enqueue_present(graphics: bool, frame: u64, resource: Option<This>) {
    if let Some(r) = resource {
        crate::object::add_ref(r);
    }
    let _ = submit_tx().send(VkSubmitJob::Present {
        graphics,
        frame,
        resource: resource.map(|r| r as usize),
    });
}

/// `CopyPageMappingsBatchX` on this queue (P2c): counted, and counted as
/// held when the queue holds title work now (lock-free, may be one push or
/// pump stale). The map itself is the caller's, as on D3D12.
pub(crate) fn note_page_call(q: &QueueVk, pages: crate::vk_pages::Pages) {
    // B1: the page table changes at the call; lists given before it go
    // first, so they are no more exposed to it than without coalescing.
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
// most; every `coalesce_flush` drains it, so still nothing crosses a frame.
//
// Lock order: `CO` before anything the pipeline takes (the submitter's
// lock, the descriptor and texture locks). Nothing under those calls back
// into this module; a nested call on the flushing thread (`IN_FLUSH`)
// bypasses the parking and never takes `CO` again. Fence polls only
// `try_lock`.

#[cfg(windows)]
mod coalesce {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
    use std::time::{Duration, Instant};

    use victory_vk::backend::Backend;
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

    static CO: Mutex<Option<Co>> = Mutex::new(None);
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
        on: bool,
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
            let mut on = std::env::var("VICTORY_VK_ECL_COALESCE").as_deref() == Ok("1");
            if on && super::async_submit_on() {
                tracing::warn!(
                    "vk: VICTORY_VK_ECL_COALESCE=1 is ignored with the async submit thread \
                     on (set VICTORY_VK_ASYNC_SUBMIT=0)"
                );
                on = false;
            }
            let stall_ms = env_u64("VICTORY_VK_ECL_COALESCE_STALL_MS", 20);
            // Without the stall breaker nothing bounds a spin on a parked
            // write: writes flush at their call then, whatever was asked.
            let hold_writes = stall_ms > 0
                && std::env::var("VICTORY_VK_ECL_COALESCE_WRITES").as_deref() != Ok("flush");
            // B1.2: the cap counts calls (1599: ~10 lists a call tripped a
            // cap of 6 lists at every call); lists are a backstop.
            let cfg = CoalesceConfig {
                max_calls: env_u64("VICTORY_VK_ECL_COALESCE_MAX", 8) as usize,
                max_lists: env_u64("VICTORY_VK_ECL_COALESCE_MAX_LISTS", 64) as usize,
                max_age_ns: env_u64("VICTORY_VK_ECL_COALESCE_AGE_US", 2000) * 1000,
                hold_writes,
                park_signals: std::env::var("VICTORY_VK_ECL_COALESCE_SIGNALS").as_deref()
                    != Ok("0"),
                // T1.5: one batch per queue (no `diff_q` flushes).
                per_queue: std::env::var("VICTORY_VK_ECL_COALESCE_PERQ").as_deref() == Ok("1"),
            };
            let idle = std::env::var("VICTORY_VK_ECL_COALESCE_IDLE").as_deref() == Ok("1");
            let sig_poll_ns = env_u64("VICTORY_VK_ECL_COALESCE_SIG_POLL_US", 0) * 1000;
            if on {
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
                    "vk: ExecuteCommandLists coalescing on (VICTORY_VK_ECL_COALESCE=1)"
                );
            }
            Env {
                on,
                cfg,
                stall_ns: stall_ms * 1_000_000,
                idle,
                sig_poll_ns,
            }
        })
    }

    pub(super) fn on() -> bool {
        env().on
    }

    fn clock() -> u64 {
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }

    fn lock() -> MutexGuard<'static, Option<Co>> {
        CO.lock().unwrap_or_else(|e| e.into_inner())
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

    /// The pipeline the uncoalesced `ExecuteCommandLists` runs per call,
    /// once for `f`'s calls, then `f`'s parked signals in title order on
    /// the same queue (under `CO`; `tids`: the flush thread histogram).
    fn run(tids: &mut TidHist, f: CoalesceFlush<Pend, SigPend>) {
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
                mut recs,
                mut holds,
                frame,
            } = first;
            for p in it {
                recs.extend(p.recs);
                holds.extend(p.holds);
            }
            let t_entry = Instant::now();
            crate::vk_tex::title_entry();
            if crate::vk_tex::active() {
                crate::vk_heap::harvest_writes();
            }
            let entry_ns = t_entry.elapsed().as_nanos() as u64;
            let t_sync = Instant::now();
            crate::descriptor::sync_heaps();
            let sync_ns = t_sync.elapsed().as_nanos() as u64;
            (b, recs, holds, frame, entry_ns, sync_ns)
        });
        let heavy = taken.is_some();
        let signals = f.signals;
        // The submit side: `release` (ring take, hash, copy, binds,
        // uploads, `vkQueueSubmit2`, `after`), then the parked signals.
        let work = move || {
            if let Some((b, recs, holds, frame, entry_ns, sync_ns)) = taken {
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
            for s in signals {
                signal_now(&s);
            }
        };
        match pipe::q() {
            // T2.3: on `vk-pipe-submit`, behind the previous flush (which
            // this waits for: one in flight at most). Signals alone go
            // behind what is in flight, or at once when nothing is.
            Some(p) if heavy => pipe::push(p, true, work),
            Some(p) if p.outstanding() > 0 => pipe::push(p, false, work),
            _ => work(),
        }
        IN_FLUSH.with(|c| c.set(false));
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
            ecl_tids,
            flush_tids,
            "ecl_coalesce: ExecuteCommandLists calls parked and flushed (10 s; park_ms per frame)"
        );
        c.line = Some((Instant::now(), frame, s, c.park_ns, sig_polls));
    }

    /// The stall breaker: started with the first parked call.
    fn start_breaker() {
        let stall = env().stall_ns;
        if stall == 0 || BREAKER.swap(true, Ordering::AcqRel) {
            return;
        }
        let tick = Duration::from_nanos((stall / 4).clamp(1_000_000, 10_000_000));
        let _ = std::thread::Builder::new()
            .name("vk-ecl-stall".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(tick);
                    let n = PENDING.load(Ordering::Acquire);
                    if n == 0 || clock().saturating_sub(SINCE_NS.load(Ordering::Acquire)) < stall {
                        continue;
                    }
                    // A title thread holding `CO` is flushing or parking:
                    // it publishes; look again next tick.
                    let Ok(mut g) = CO.try_lock() else {
                        continue;
                    };
                    let c = co(&mut g);
                    for f in c.core.flush_if_older(FlushReason::Stall, stall, clock()) {
                        static SAID: AtomicU64 = AtomicU64::new(0);
                        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                lists = f.lists,
                                queue = f.qi,
                                stall_ms = stall / 1_000_000,
                                "vk: parked ExecuteCommandLists flushed by the stall breaker \
                                 (no title call flushed them; said 8 times)"
                            );
                        }
                        run(&mut c.flush_tids, f);
                    }
                    publish(c);
                }
            });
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
        let force = match kind {
            // The transfer queue never holds title work (submit's rule):
            // nothing parks there.
            QueueKind::Transfer => Some(FlushReason::Direct),
            _ if env().idle && b.submit.handle().queue_idle(kind) => Some(FlushReason::Idle),
            _ => None,
        };
        let pend = Pend {
            b,
            recs,
            holds,
            frame: crate::frame::current() as u32,
        };
        let c = co(&mut g);
        c.ecl_tids.note();
        let flushes = c
            .core
            .execute(kind as usize, pend, n, writes, force, clock());
        c.park_ns += t.elapsed().as_nanos() as u64;
        for f in flushes {
            run(&mut c.flush_tids, f);
        }
        publish(c);
        drop(g);
        start_breaker();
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
                    run(&mut c.flush_tids, fl);
                }
                false
            }
        };
        publish(c);
        parked
    }

    /// Everything parked goes now (`Wait`, `Present`, ...); with T2.3 on,
    /// it has also been given to the submitter when this returns (every
    /// reason is a barrier: a queue `Wait`, a present, a CPU wait, a page
    /// mapping change, a queue's last release).
    pub(super) fn flush(reason: FlushReason) {
        if IN_FLUSH.with(Cell::get) {
            return;
        }
        if PENDING.load(Ordering::Acquire) != 0 {
            let mut g = lock();
            let c = co(&mut g);
            // T1.5: one flush per queue with parked lists, oldest first.
            for f in c.core.flush(reason) {
                run(&mut c.flush_tids, f);
            }
            publish(c);
        }
        // Outside `CO`: other title threads may park meanwhile; the drain
        // waits only for what was pushed before it.
        pipe::drain();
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
        pipe::push(p, false, move || signal_now(&s));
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
        use std::sync::{Mutex, OnceLock};
        use std::time::{Duration, Instant};

        use victory_vk::pipe::{PipeQueue, PipeStats};

        pub(super) fn q() -> Option<&'static PipeQueue> {
            static Q: OnceLock<Option<PipeQueue>> = OnceLock::new();
            Q.get_or_init(|| {
                if !super::on() || std::env::var("VICTORY_VK_PIPE_SUBMIT").as_deref() != Ok("1") {
                    return None;
                }
                match PipeQueue::new("vk-pipe-submit", 1, || {
                    super::IN_FLUSH.with(|c| c.set(true));
                }) {
                    Ok(q) => {
                        tracing::info!(
                            depth = 1,
                            "vk: pipelined submit on (VICTORY_VK_PIPE_SUBMIT=1): coalesced \
                             flushes are submitted on vk-pipe-submit"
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

        /// Pushes `work` (a flush when `heavy`), logs a job's failure.
        pub(super) fn push(p: &PipeQueue, heavy: bool, work: impl FnOnce() + Send + 'static) {
            let job: victory_vk::pipe::PipeJob = Box::new(move || {
                work();
                Ok(())
            });
            let failed = if heavy {
                p.push_flush(job)
            } else {
                p.push_light(job)
            };
            report(failed);
            line(p);
        }

        /// The barrier: every job pushed so far has run (nothing when off).
        pub(super) fn drain() {
            if let Some(p) = q() {
                report(p.drain());
            }
        }

        fn report(failed: Option<String>) {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if let Some(e) = failed
                && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16
            {
                tracing::error!(error = %e, "vk: a pipelined submit job failed (said 16 times)");
            }
        }

        /// The 10 s line: ms per frame.
        fn line(p: &PipeQueue) {
            static LINE: Mutex<Option<(Instant, u64, PipeStats)>> = Mutex::new(None);
            let Ok(mut g) = LINE.try_lock() else {
                return;
            };
            let frame = crate::frame::current();
            let s = p.stats();
            let Some((t0, f0, s0)) = *g else {
                *g = Some((Instant::now(), frame, s));
                return;
            };
            if t0.elapsed() < Duration::from_secs(10) {
                return;
            }
            let frames = frame.saturating_sub(f0).max(1) as f64;
            let ms = |ns: u64| ns as f64 / 1e6 / frames;
            let wait = s.wait_ns - s0.wait_ns;
            let drain = s.drain_ns - s0.drain_ns;
            let worker = s.worker_ns - s0.worker_ns;
            tracing::info!(
                frames = frames as u64,
                flushes = s.flushes - s0.flushes,
                queued = s.light - s0.light,
                waited = s.waited - s0.waited,
                drains = s.drains - s0.drains,
                drained = s.drained - s0.drained,
                wait_ms = format!("{:.2}", ms(wait)),
                drain_ms = format!("{:.2}", ms(drain)),
                worker_ms = format!("{:.2}", ms(worker)),
                overlap_ms = format!(
                    "{:.2}",
                    ms(worker.saturating_sub(wait).saturating_sub(drain))
                ),
                errors = s.errors - s0.errors,
                inline = s.inline - s0.inline,
                "vk pipe_submit: flushes on vk-pipe-submit (10 s; *_ms per frame; overlap = \
                 worker - wait - drain)"
            );
            *g = Some((Instant::now(), frame, s));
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
        let c = co(&mut g);
        for f in c.core.flush_if_older(FlushReason::Poll, age, clock()) {
            run(&mut c.flush_tids, f);
        }
        publish(c);
    }
}

/// B1: whether `ExecuteCommandLists` calls are coalesced
/// (`VICTORY_VK_ECL_COALESCE=1` and the async submit thread off).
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
