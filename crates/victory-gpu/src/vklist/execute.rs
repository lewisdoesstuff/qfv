//! `ExecuteCommandLists`: closed recordings are taken from their lists and
//! handed to the submitter in order, their keeps held until they have run.

use super::*;

// ---- Execute ----------------------------------------------------------

/// `ExecuteCommandLists[X]` on a queue of `kind`: each list's recording goes
/// to the submitter, in the title's order. A list that has none (made before
/// the backend, still open, failed, or named again) is skipped and counted.
pub(crate) fn take_for_execute(lists: &[This]) -> (Vec<Executable>, Vec<Arc<ListKeep>>) {
    let mut recs = Vec::with_capacity(lists.len());
    let mut holds: Vec<Arc<ListKeep>> = Vec::with_capacity(lists.len());
    // Observe recording writes published by the recording thread at Close.
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    for &list in lists {
        if list.is_null() {
            continue;
        }
        let Some(mut side) = crate::list::vk_side(list) else {
            count(C::NotVk, 1);
            continue;
        };
        match side.take() {
            Take::Ready(e, again, h) => {
                if again {
                    count(C::Twice, 1);
                }
                recs.push(e);
                holds.push(h);
            }
            Take::Gone => count(C::NotClosed, 1),
            Take::NotClosed => {
                count(C::NotClosed, 1);
                say_once(&OPEN_SAID, "a list executed while still open is skipped");
            }
            Take::Failed(why) => {
                count(C::FailedLists, 1);
                tracing::warn!(%why, "vk: a list whose recording failed is skipped");
            }
        }
    }
    (recs, holds)
}

/// Monotonic non-zero id for each title `ExecuteCommandLists` call, used by
/// `victory_vk::submit::MergeBar::Ecl` to skip full-GPU merge barriers
/// between lists submitted in the same `ExecuteCommandLists` call.
pub(crate) fn next_ecl_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

pub(crate) fn execute_taken(
    b: &'static Backend,
    kind: QueueKind,
    recs: Vec<(Executable, u64)>,
    holds: Vec<Arc<ListKeep>>,
    frame: u32,
) {
    let _ = execute_taken_then_signal(b, kind, recs, holds, frame, &[]);
}

/// H18b-B (`victory_vk::submit::flush_single_pump`): [`execute_taken`], then
/// the title's queue `Signal`s `signals` on `kind` behind the lists, given
/// to the submitter in the same call (one pump:
/// `Submitter::execute_batches_then_signal`; signals alone:
/// `Submitter::signal_title_fences`). Each signal's epoch, in order; `Err`
/// if the submitter refused them (said here).
pub(crate) fn execute_taken_then_signal(
    b: &'static Backend,
    kind: QueueKind,
    recs: Vec<(Executable, u64)>,
    holds: Vec<Arc<ListKeep>>,
    frame: u32,
    signals: &[(victory_vk::submit::FenceSlot, u64)],
) -> Result<Vec<victory_vk::submit::GpuEpoch>, ()> {
    if recs.is_empty() {
        if signals.is_empty() {
            return Ok(Vec::new());
        }
        return b.submit.signal_title_fences(kind, signals).map_err(|e| {
            tracing::error!(error = %e, signals = signals.len(), "vk: coalesced queue Signals failed");
        });
    }
    let n = recs.len() as u64;
    // Main 12-07: each list's alias-pool images claim their tiles in
    // submission order; one that takes tiles over is discarded ahead of the
    // list (`vk_alias_own`), in one prelude for the Execute where nothing
    // between moves them (`vk_alias_own::place`).
    let recs = if recs.len() == holds.len()
        && crate::vk_alias_own::on()
        && holds.iter().any(|k| !k.alias.is_empty())
    {
        with_alias_preludes(b, kind, recs, &holds)
    } else {
        recs
    };
    // r1z3: the recordings, for their watched calls (`watched_ran`): none
    // unless `VICTORY_VK_WATCH_SHADERS` names a shader.
    let seqs: Vec<u32> = if watch().is_empty() {
        Vec::new()
    } else {
        recs.iter().map(|(e, _)| e.rec().seq).collect()
    };
    // Each execution holds its list's `Executable` (and so its textures,
    // the P2b contract) until it has run.
    let r = match b
        .submit
        .execute_batches_then_signal(&b.dev, kind, recs, frame, signals)
    {
        Ok((epoch, sigs)) => {
            count(C::Executed, n);
            if !seqs.is_empty() {
                watched_ran(&seqs, epoch);
            }
            // The images the lists recorded against retire (if a swap
            // replaced them) at the later of their `last` and the latest
            // epoch of any execution (WP-20b): `used_until` keeps the max, and
            // the last `Executable` clone drops once every execution passed.
            for h in holds.iter().flat_map(|l| l.held.iter()) {
                h.used_until(epoch);
            }
            for img in holds.iter().flat_map(|l| l.alias.items()) {
                img.used_until(epoch);
            }
            // Texture readbacks land once this execution has run
            // (`crate::vk_texback`).
            for backs in holds.iter().filter_map(|l| l.backs.as_ref()) {
                backs.executed(b, epoch);
            }
            Ok(sigs)
        }
        Err(e) => {
            count(C::SubmitErrors, 1);
            tracing::error!(
                error = %e,
                lists = n,
                signals = signals.len(),
                "vk: the submitter refused lists"
            );
            Err(())
        }
    };
    log_now();
    values::log_now();
    crate::vk_mempath::log_after_fill();
    r
}

pub(crate) fn execute(b: &'static Backend, kind: QueueKind, lists: &[This]) {
    let (recs, holds) = take_for_execute(lists);
    let ecl_id = next_ecl_id();
    let paired = recs.into_iter().map(|e| (e, ecl_id)).collect();
    execute_taken(b, kind, paired, holds, crate::frame::current() as u32);
}
