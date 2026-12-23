//! A flush's title side: the entry's steps, here or as a job of the pipe.

use super::*;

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
pub(super) fn title_entry(how: Push) {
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
pub(super) static ENTRY_DEFERRED: AtomicU64 = AtomicU64::new(0);
pub(super) static ENTRY_DRAINS: AtomicU64 = AtomicU64::new(0);
/// vk-pipe-entry-opt: a mutate job is queued on the pipe and has not
/// started; entry jobs pushed, and entries the queued one covered.
static ENTRY_JOB_QUEUED: AtomicBool = AtomicBool::new(false);
pub(super) static ENTRY_PIPED: AtomicU64 = AtomicU64::new(0);
pub(super) static ENTRY_COALESCED: AtomicU64 = AtomicU64::new(0);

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
