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
    let skips = ENTRY_SKIPS.load(Ordering::Relaxed);
    let step = Mutators {
        idle: p.heavy_out() == 0 && !pipe::present_in_flight(p),
        bake: crate::vk_tex::bake_pending(),
        on_pipe: entry_on_pipe(),
        always: entry_always_on_pipe(),
        blocks: how == Push::Block,
    }
    .step(skips);
    // (Written under `CO` alone.)
    let skips = if step == Step::Defer { skips + 1 } else { 0 };
    ENTRY_SKIPS.store(skips, Ordering::Relaxed);
    match step {
        Step::Here => crate::vk_tex::title_entry_mutate(),
        Step::Job => {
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
        }
        Step::Drain => {
            pipe::drain(pipe::DrainWhy::Entry);
            ENTRY_DRAINS.fetch_add(1, Ordering::Relaxed);
            crate::vk_tex::title_entry_mutate();
        }
        Step::Defer => {
            ENTRY_DEFERRED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// What decides where an entry's mutating steps run ([`title_entry`]).
#[derive(Clone, Copy, Debug)]
struct Mutators {
    /// No flush job is queued or running and no present is in flight.
    idle: bool,
    /// A decoration bake is pending: its flush never runs on the pipe.
    bake: bool,
    /// `VICTORY_VK_ENTRY_ON_PIPE`, and with the pipe idle too (`_ALWAYS`).
    on_pipe: bool,
    always: bool,
    /// The caller may wait for the pipe.
    blocks: bool,
}

/// Where an entry's mutating steps run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// On this thread, now.
    Here,
    /// As a job of the pipe.
    Job,
    /// On this thread, once the pipe is empty.
    Drain,
    /// Not at this entry.
    Defer,
}

impl Mutators {
    /// The step of an entry after `skips` deferred ones in a row.
    fn step(self, skips: u32) -> Step {
        if self.idle && (self.bake || !self.always) {
            return Step::Here;
        }
        let bound = skips + 1 >= ENTRY_DEFER_MOST;
        if !self.bake && self.on_pipe && (bound || self.idle) {
            Step::Job
        } else if self.blocks && bound {
            Step::Drain
        } else {
            Step::Defer
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every state an entry can meet (`always` only with `on_pipe`).
    fn states() -> impl Iterator<Item = Mutators> {
        (0..32u32)
            .map(|n| Mutators {
                idle: n & 1 != 0,
                bake: n & 2 != 0,
                on_pipe: n & 4 != 0,
                always: n & 8 != 0,
                blocks: n & 16 != 0,
            })
            .filter(|m| m.on_pipe || !m.always)
    }

    /// I1: with a flush or a present on the pipe the steps never run on this
    /// thread without the pipe drained first.
    #[test]
    fn the_mutators_never_run_beside_a_flush() {
        for m in states().filter(|m| !m.idle) {
            for skips in 0..20 {
                assert_ne!(m.step(skips), Step::Here, "{m:?} after {skips}");
            }
        }
    }

    /// A bake's flush may wait for textures to grow: never on the pipe.
    #[test]
    fn a_pending_bake_is_never_a_job_of_the_pipe() {
        for m in states().filter(|m| m.bake) {
            for skips in 0..20 {
                assert_ne!(m.step(skips), Step::Job, "{m:?} after {skips}");
            }
        }
    }

    /// Only a caller that may wait drains, and only at the bound.
    #[test]
    fn only_a_blocking_caller_drains_and_only_at_the_bound() {
        for m in states() {
            for skips in 0..20 {
                if m.step(skips) == Step::Drain {
                    assert!(m.blocks && !m.idle && skips + 1 >= ENTRY_DEFER_MOST);
                }
            }
        }
    }

    /// However busy the pipe is, the steps run at least once in
    /// [`ENTRY_DEFER_MOST`] entries, unless the caller may not wait and
    /// nothing may go to the pipe.
    #[test]
    fn the_mutators_are_not_put_off_for_ever() {
        for m in states() {
            let most = (0..).find(|&skips| skips > 64 || m.step(skips) != Step::Defer);
            let starves = !m.idle && !m.blocks && (m.bake || !m.on_pipe);
            match most {
                Some(n) if n <= 64 => assert!(!starves && n < ENTRY_DEFER_MOST, "{m:?}: {n}"),
                _ => assert!(starves, "{m:?}"),
            }
        }
    }

    /// With the pipe idle the steps run at once: here, or as a job if asked.
    #[test]
    fn an_idle_pipe_defers_nothing() {
        for m in states().filter(|m| m.idle) {
            let want = if m.always && !m.bake {
                Step::Job
            } else {
                Step::Here
            };
            assert_eq!(m.step(0), want, "{m:?}");
        }
    }
}
