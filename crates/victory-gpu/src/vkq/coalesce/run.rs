//! A flush carried out: the preludes and the recordings to the submitter in
//! the title's order, then the signals parked behind them.

use super::*;

/// How [`run()`] may push a flush job to the pipe.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Push {
    /// Wait for room (a title API call, the stall breaker).
    Block,
    /// A fence poll (T2.3 v2, C2): the caller saw room under `CO`, so
    /// the first push cannot be refused; a later one of the same poll
    /// that is (per-queue batches) is counted and waits after all.
    Try,
}

/// The pipeline the uncoalesced `ExecuteCommandLists` runs per call,
/// once for `f`'s calls, then `f`'s parked signals in title order on
/// the same queue (under `CO`; `tids`: the flush thread histogram).
pub(super) fn run(tids: &mut TidHist, f: CoalesceFlush<Pend, SigPend>, how: Push) {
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
        let mut paired: Vec<(Executable, u64)> = recs.into_iter().map(|e| (e, ecl_id)).collect();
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
        super::super::TITLE_SIDE_NS[super::super::TS_ENTRY].fetch_add(entry_ns, Ordering::Relaxed);
        super::super::TITLE_SIDE_NS[super::super::TS_SYNC].fetch_add(sync_ns, Ordering::Relaxed);
        super::super::TITLE_SIDE_NS[super::super::TS_SYNC_MAX]
            .fetch_max(sync_ns, Ordering::Relaxed);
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

/// What [`run()`]'s submit side takes from the title side: the backend,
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

/// H18b-B: [`run()`]'s submit side in one submitter call: `taken`'s lists
/// (if any), then `signals` in title order on `kind` behind them, one
/// pump. Each fence gets its signal's epoch and its parked reference
/// back, as [`signal_now`] does for one.
fn single_pump(b: &'static Backend, kind: QueueKind, taken: Option<Taken>, signals: &[SigPend]) {
    let fences: Vec<Option<&super::super::FenceVk>> = signals
        .iter()
        .map(|s| super::super::fence_of(s.fence as This, "Signal (coalesced)").ok())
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
            let r = crate::vklist::execute_taken_then_signal(b, kind, recs, holds, frame, &slots);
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
        super::super::com_release(s.fence as This);
    }
}

/// A parked signal goes to the submitter; the fence reference taken
/// when it parked is given back.
pub(super) fn signal_now(s: &SigPend) {
    let ptr = s.fence as This;
    if let Ok(f) = super::super::fence_of(ptr, "Signal (coalesced)") {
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
    super::super::com_release(ptr);
}
