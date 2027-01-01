//! The title's queue calls: parked, flushed, or put behind the pipe, in the
//! order the title made them.

use super::*;

/// `ExecuteCommandLists` on a queue of `kind`: the recordings are taken
/// now and parked, or flushed with what is parked.
pub(in crate::vkq) fn execute(b: &'static Backend, kind: QueueKind, lists: &[This]) {
    crate::desc_ring_hook::flush_tls();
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
    // Asked for only where a value write flushes (not by default).
    let writes = !env().cfg.hold_writes
        && recs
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
    run_all(&mut c.flush_tids, flushes, Push::Block);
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
pub(in crate::vkq) fn signal(
    b: &'static Backend,
    kind: QueueKind,
    fence: This,
    f: &super::super::FenceVk,
    value: u64,
) -> bool {
    // Nothing parked (one atomic load), or a call made by the pipeline
    // itself: as without coalescing.
    if PENDING.load(Ordering::Acquire) == 0 || IN_FLUSH.with(Cell::get) {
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
pub(in crate::vkq) fn flush(reason: FlushReason) {
    if IN_FLUSH.with(Cell::get) {
        return;
    }
    if PENDING.load(Ordering::Acquire) != 0 {
        let mut g = lock();
        let c = co(&mut g);
        // T1.5: one flush per queue with parked lists, oldest first.
        run_all(&mut c.flush_tids, c.core.flush(reason), Push::Block);
        publish(c);
    }
    // Outside `CO`: other title threads may park meanwhile; the drain
    // waits only for what was pushed before it.
    if drains(reason) {
        pipe::drain(pipe::DrainWhy::of(reason));
    }
}

/// T2.3 v2: whether a flush for `reason` also drains the pipe.
pub(super) fn drains(reason: FlushReason) -> bool {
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
pub(super) static PAGES_BEHIND: AtomicU64 = AtomicU64::new(0);

/// T2.3 v2 (§3.2 A1): a queue `Wait` while `vk-pipe-submit` holds jobs
/// not run yet: it goes behind them (a light job; `wait_title_fence`
/// only pushes a held item under `st`, never waits), so the queue holds
/// what it is given after the wait and nothing given before. The fence
/// object is kept until the job has run. Whether it went (the caller
/// returns).
pub(in crate::vkq) fn wait_behind_pipe(
    b: &'static Backend,
    kind: QueueKind,
    fence: This,
    f: &super::super::FenceVk,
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
        super::super::com_release(at as This);
    });
    true
}

/// T2.3 v2 phase B: `PresentX`'s flip as a
/// light job behind the frame's flushes (the present's flush did not
/// drain). The title keeps the frame accounting and the texture lookup
/// (`flip::present_split`); the job does the swapchain and the
/// submitter (`Backend::present`: pacing, acquire, a remake, the blit
/// and present item). One present in flight at most: before pushing
/// this one the title waits for the last one's job (`wait_done`). A
/// captured frame, or one before the window is attached, runs inline
/// after a drain.
pub(in crate::vkq) fn present(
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
                    super::super::com_release(r as This);
                }
            });
            pipe::presented(seq);
            // `VICTORY_FPS_LIMIT`: the cap holds the title, never the pipe.
            crate::vklist::flip::pace_after_job();
        }
    }
}

/// T2.3: a queue `Signal` that did not park, while `vk-pipe-submit`
/// holds flushes not yet given to the submitter: it goes behind them
/// (a light job), so the title never sees the fence pass before the
/// work given ahead of it is submitted. Whether it went (the caller
/// returns).
pub(in crate::vkq) fn signal_behind_pipe(
    b: &'static Backend,
    kind: QueueKind,
    fence: This,
    f: &super::super::FenceVk,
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

/// A fence poll: parked lists older than the age limit go, if no other
/// thread holds `CO` (never blocks the poll). `spin`: the polled fence
/// has a parked signal and its value has not moved since its last poll:
/// they go once older than the signal-poll limit (default: at once).
pub(in crate::vkq) fn poll(spin: bool) {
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
    let old = c.core.flush_if_older(FlushReason::Poll, age, clock());
    run_all(&mut c.flush_tids, old, Push::Try);
    publish(c);
}
