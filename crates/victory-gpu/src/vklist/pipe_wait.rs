//! A recording's wait for a pipeline of the compile pool ([`wait_ticket`]).
//!
//! **A graphics pipeline is waited for once.** With async pipelines a draw
//! whose pipeline is not made waits for up to [`gfx_wait_limit`] (50 ms) and
//! is then skipped. A compile can take a second, and the draw comes back
//! every frame: a 9950X3D log had nine frames in a row of 54-72 ms, each
//! waiting for the same 887 ms compile only to skip the draw again. So the
//! pool keeps, by ticket, when its first wait began
//! ([`victory_vk::shader::pipeline::WaitOnce`]); from the limit after that on
//! the draw is skipped at once, on every thread, until the pipeline is there.
//! One made, or let go by the pool's eviction, starts over.
//!
//! Compute is not limited so: a skipped dispatch leaves its output unwritten
//! for the title to read, so it has the thread's budget ([`WaitBudget`]).

use std::time::{Duration, Instant};

use victory_vk::error::Result as VkResult;
use victory_vk::shader::pipeline::{CompilePool, Pipeline, Ticket};

use super::{BUDGET, C, WaitBudget, count, count_longest, ticket_limit, wait_pipelines_on};

/// Why a ticket gave no pipeline.
#[derive(Debug)]
pub(super) enum Wait {
    /// Not made within the wait it has: the draw is skipped, the recording
    /// goes on.
    Busy,
    /// The pool made none: the pipeline is refused.
    Failed(String),
    /// It did not come in time: the recording fails.
    TimedOut(String),
}

/// What a wait needs of the compile pool.
pub(super) trait Pool {
    fn get(&self, t: Ticket) -> Option<VkResult<Pipeline>>;
    fn hurry(&self, t: Ticket) -> Option<usize>;
    /// What is left of the one wait of `limit` for `t`, which begins with the
    /// first call; `None` once it is over.
    fn wait_left(&self, t: Ticket, limit: Duration) -> Option<Duration>;
    /// Sleeps for up to `d`, or until a pipeline is made.
    fn park(&self, d: Duration);
}

impl Pool for CompilePool {
    fn get(&self, t: Ticket) -> Option<VkResult<Pipeline>> {
        CompilePool::get(self, t)
    }
    fn hurry(&self, t: Ticket) -> Option<usize> {
        CompilePool::hurry(self, t)
    }
    fn wait_left(&self, t: Ticket, limit: Duration) -> Option<Duration> {
        CompilePool::wait_left(self, t, limit)
    }
    fn park(&self, d: Duration) {
        // W39-2: woken by any publish (`VICTORY_VK_PIPE_HURRY_ALL`); `=0`, a
        // plain sleep. The recording sees only this draw's pipeline: the
        // list's later ones were queued when they were made, and each is
        // hurried when its draw comes.
        if victory_vk::shader::pipeline::hurry_all_on() {
            CompilePool::park(self, d);
        } else {
            std::thread::sleep(d);
        }
    }
}

/// `VICTORY_VK_GFX_WAIT_MS=n` (main 12-03, run 1182): when async pipelines are
/// active (`wait_pipelines_on() == false`), a graphics pipeline is waited for
/// once, for at most `n` ms, and its draws are skipped from then on until it
/// is made; unset defaults to 50 ms (the production profile's value), and a
/// non-number disables the cap.
fn gfx_wait_limit() -> Option<Duration> {
    static L: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("VICTORY_VK_GFX_WAIT_MS")
            .map_or(Some(50), |v| v.trim().parse::<u64>().ok())
            .map(Duration::from_millis)
    })
}

/// The pipeline of `ticket`, waited for within the thread's [`WaitBudget`]
/// (a graphics one: once, [`gfx_wait_limit`]), or until it is made where
/// pipelines are waited for ([`wait_pipelines_on`]).
pub(super) fn wait_ticket(
    pool: &CompilePool,
    ticket: Ticket,
    graphics: bool,
) -> Result<Pipeline, Wait> {
    // H23: a pipeline already made is taken as the wait's first look takes
    // it, without the wait's clock reads and the thread's budget (a wait of
    // no time spends none of it; a window the clock would have rolled is
    // rolled by the next real wait just the same).
    if crate::vkpipe::rec_opt_on()
        && let Some(Ok(p)) = pool.get(ticket)
    {
        return Ok(p);
    }
    let start = Instant::now();
    if wait_pipelines_on() {
        return wait_for(pool, ticket, start, None);
    }
    let mut budget = BUDGET.get().unwrap_or_else(|| WaitBudget::new(start));
    let limit = budget.allowed(start);
    let once = if graphics { gfx_wait_limit() } else { None };
    let r = wait_within(pool, ticket, start, limit, once);
    budget.spend(start.elapsed());
    BUDGET.set(Some(budget));
    r
}

/// Waits for up to `limit`; with `once`, no longer than what is left of the
/// ticket's one wait, and not at all when that is over.
fn wait_within(
    pool: &impl Pool,
    ticket: Ticket,
    start: Instant,
    limit: Duration,
    once: Option<Duration>,
) -> Result<Pipeline, Wait> {
    let Some(once) = once else {
        return wait_for(pool, ticket, start, Some(limit));
    };
    // (`get` also asks for an evicted pipeline to be made again.)
    match pool.get(ticket) {
        Some(Ok(p)) => return Ok(p),
        Some(Err(e)) => return Err(Wait::Failed(e.to_string())),
        None => {}
    }
    match pool.wait_left(ticket, once) {
        Some(left) => wait_for(pool, ticket, start, Some(limit.min(left))),
        // Its first wait has hurried it: nothing to do but go on.
        None => Err(Wait::Busy),
    }
}

fn wait_for(
    pool: &impl Pool,
    ticket: Ticket,
    start: Instant,
    limit: Option<Duration>,
) -> Result<Pipeline, Wait> {
    let mut waited = false;
    // Where the hurried ticket stood in the queue (main 12-02: a wait over
    // 1 s is logged with it, to judge hurrying against deferring the draw).
    let mut place = None;
    let mut said = false;
    loop {
        match pool.get(ticket) {
            Some(Ok(p)) => {
                if waited {
                    let us = start.elapsed().as_micros() as u64;
                    count(C::Waits, 1);
                    count_longest(us);
                    if said {
                        tracing::warn!(
                            ticket = ticket.0,
                            queued_at = ?place,
                            ms = us / 1000,
                            "vk: a recording's pipeline came after a long wait"
                        );
                    }
                }
                return Ok(p);
            }
            Some(Err(e)) => return Err(Wait::Failed(e.to_string())),
            None => {
                if !waited {
                    // Ahead of the title's boot-time pipelines (run 1114).
                    place = pool.hurry(ticket);
                }
                waited = true;
                if !said && start.elapsed() >= Duration::from_secs(1) {
                    said = true;
                    tracing::warn!(
                        ticket = ticket.0,
                        queued_at = ?place,
                        "vk: a recording has waited 1 s for a pipeline (a title thread)"
                    );
                }
                if let Some(limit) = limit {
                    if limit < ticket_limit() && start.elapsed() >= limit {
                        // The thread's budget, not the ticket's limit: the draw
                        // goes, the recording stays (the job stays hurried).
                        return Err(Wait::Busy);
                    }
                    if start.elapsed() >= ticket_limit() {
                        count(C::Waits, 1);
                        count_longest(start.elapsed().as_micros() as u64);
                        return Err(Wait::TimedOut(format!(
                            "no pipeline for ticket {} after {:?}",
                            ticket.0,
                            ticket_limit()
                        )));
                    }
                }
                pool.park(Duration::from_micros(200));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use ash::vk;
    use victory_vk::shader::pipeline::WaitOnce;

    use super::*;

    /// A pool of one pipeline, on a clock that only `park` moves.
    #[derive(Default)]
    struct Fake {
        now_ns: Cell<u64>,
        ready_at_ns: Cell<Option<u64>>,
        once: WaitOnce,
        hurried: Cell<u32>,
        parked: Cell<u32>,
    }

    impl Pool for Fake {
        fn get(&self, _: Ticket) -> Option<VkResult<Pipeline>> {
            let ready = self
                .ready_at_ns
                .get()
                .is_some_and(|at| self.now_ns.get() >= at);
            ready.then(|| {
                Ok(Pipeline {
                    pipeline: vk::Pipeline::null(),
                    layout: vk::PipelineLayout::null(),
                    bind_point: vk::PipelineBindPoint::GRAPHICS,
                    optimised: true,
                    push: Default::default(),
                    push_bytes: 0,
                    robust: false,
                    strip_cut: false,
                    uav_writes: false,
                    has_dynamic_stride: false,
                    uses_ray_query: false,
                })
            })
        }
        fn hurry(&self, _: Ticket) -> Option<usize> {
            self.hurried.set(self.hurried.get() + 1);
            None
        }
        fn wait_left(&self, _: Ticket, limit: Duration) -> Option<Duration> {
            self.once.left(self.now_ns.get(), limit)
        }
        fn park(&self, d: Duration) {
            // The wait's own limit is on the real clock.
            std::thread::sleep(d);
            self.parked.set(self.parked.get() + 1);
            self.now_ns.set(self.now_ns.get() + 1_000_000);
        }
    }

    const T: Ticket = Ticket(7);
    const LIMIT: Duration = Duration::from_millis(5);
    const BUDGET: Duration = Duration::from_secs(1);

    fn draw(pool: &Fake) -> Result<Pipeline, Wait> {
        wait_within(pool, T, Instant::now(), BUDGET, Some(LIMIT))
    }

    #[test]
    fn vk_cpu_a_missing_graphics_pipeline_is_waited_for_once() {
        let pool = Fake::default();
        assert!(matches!(draw(&pool), Err(Wait::Busy)));
        let (hurried, parked) = (pool.hurried.get(), pool.parked.get());
        assert_eq!(hurried, 1);
        assert!(parked > 0, "the first draw waits");
        pool.now_ns.set(1_000_000_000);
        // Every later draw is skipped with no wait and no look at the queue.
        for _ in 0..1000 {
            assert!(matches!(draw(&pool), Err(Wait::Busy)));
        }
        assert_eq!((pool.hurried.get(), pool.parked.get()), (hurried, parked));
        // Made: the next draw has it.
        pool.ready_at_ns.set(Some(0));
        assert!(draw(&pool).is_ok());
        assert_eq!(pool.parked.get(), parked);
        // The pool forgets the wait when it makes the pipeline, so one that
        // was evicted since is waited for again.
        pool.once.clear();
        pool.ready_at_ns.set(None);
        assert!(matches!(draw(&pool), Err(Wait::Busy)));
        assert_eq!(pool.hurried.get(), hurried + 1);
        assert!(pool.parked.get() > parked);
    }

    #[test]
    fn vk_cpu_a_pipeline_made_during_its_wait_is_drawn_with() {
        let pool = Fake::default();
        pool.ready_at_ns.set(Some(2_000_000));
        assert!(wait_within(&pool, T, Instant::now(), BUDGET, Some(BUDGET)).is_ok());
        assert_eq!(pool.parked.get(), 2);
    }

    #[test]
    fn vk_cpu_other_waits_do_not_end_with_the_one_wait() {
        let pool = Fake::default();
        assert!(matches!(draw(&pool), Err(Wait::Busy)));
        pool.now_ns.set(1_000_000_000);
        assert!(matches!(draw(&pool), Err(Wait::Busy)));
        // `VICTORY_WAIT_PIPELINES=1`: until it is made.
        pool.ready_at_ns.set(Some(pool.now_ns.get() + 20_000_000));
        assert!(wait_for(&pool, T, Instant::now(), None).is_ok());
        // No cap (compute, or `VICTORY_VK_GFX_WAIT_MS=off`): the budget.
        pool.ready_at_ns.set(Some(pool.now_ns.get() + 3_000_000));
        assert!(wait_within(&pool, T, Instant::now(), BUDGET, None).is_ok());
        // No budget left: not even the first wait.
        let pool = Fake::default();
        let none = wait_within(&pool, T, Instant::now(), Duration::ZERO, Some(LIMIT));
        assert!(matches!(none, Err(Wait::Busy)));
        assert_eq!((pool.hurried.get(), pool.parked.get()), (1, 0));
    }
}
