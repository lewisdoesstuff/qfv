//! Wave 28B (`victory_mem::w28b`): the release's re-arm protect on a helper
//! thread (`vk-arm`), while the submitting thread takes the binds and builds
//! the copy plan, which read no title byte.
//!
//! Order kept: the guard table's step runs on the submitting thread first
//! ([`Engine::arm_split`]); the protect ([`Engine::arm_protect`]) runs here;
//! the release waits for it ([`ArmTicket::wait`]) before it reads any byte of
//! the submission (the hash, the copy, the final check, the claim audit), so
//! a store after the protect faults and is logged for the next release, as
//! with the inline arm. A ticket that is dropped waits too.
//!
//! One helper, FIFO: a second release (another queue's) queues behind the
//! first. If the helper can't be started, the protect runs inline.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use victory_mem::Engine;
use victory_mem::engine::ArmOps;

struct Job {
    engine: Arc<Engine>,
    ops: ArmOps,
}

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Jobs queued so far (a job's number is this after its push).
    queued: u64,
    /// A job panicked on the helper (its waiter panics too).
    panicked: bool,
}

struct Helper {
    state: Mutex<State>,
    /// The helper waits here for a job.
    work: Condvar,
    /// Waiters wait here for `done`.
    finished: Condvar,
    /// Jobs finished so far (in order).
    done: AtomicU64,
}

fn lock(h: &Helper) -> MutexGuard<'_, State> {
    h.state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The helper, started on first use; `None` if its thread could not start.
fn helper() -> Option<&'static Helper> {
    static H: OnceLock<Option<&'static Helper>> = OnceLock::new();
    *H.get_or_init(|| {
        let h: &'static Helper = Box::leak(Box::new(Helper {
            state: Mutex::new(State::default()),
            work: Condvar::new(),
            finished: Condvar::new(),
            done: AtomicU64::new(0),
        }));
        std::thread::Builder::new()
            .name("vk-arm".into())
            .spawn(move || run(h))
            .ok()
            .map(|_| h)
    })
}

fn run(h: &'static Helper) {
    // As the vk-par workers: the title's own priority, so a title thread
    // does not hold the release's protect up.
    crate::set_current_thread_priority(2);
    loop {
        // The release waits for the protect, which holds the views' stripes.
        crate::feed_prio::apply_shared(2);
        let job = {
            let mut s = lock(h);
            loop {
                if let Some(j) = s.jobs.pop_front() {
                    break j;
                }
                s = h.work.wait(s).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.engine.arm_protect(&job.ops);
        }))
        .is_ok();
        drop(job);
        let mut s = lock(h);
        if !ok {
            s.panicked = true;
        }
        h.done.fetch_add(1, Ordering::Release);
        drop(s);
        h.finished.notify_all();
    }
}

/// A protect under way on the helper (or done inline). Wait before reading
/// any byte of the submission.
pub(crate) struct ArmTicket {
    /// The job's number on the helper (0: nothing to wait for).
    n: u64,
    /// Its counters' side.
    on: bool,
}

impl ArmTicket {
    /// Waits for the protect (once; later calls return at once).
    pub(crate) fn wait(&mut self) {
        let n = std::mem::take(&mut self.n);
        if n == 0 {
            return;
        }
        let Some(h) = helper() else {
            return;
        };
        if h.done.load(Ordering::Acquire) >= n {
            return;
        }
        let t = std::time::Instant::now();
        // A short spin: the protect is often a few microseconds from done.
        let mut spins = 0u32;
        while h.done.load(Ordering::Acquire) < n && spins < 2000 {
            std::hint::spin_loop();
            spins += 1;
        }
        if h.done.load(Ordering::Acquire) < n {
            let mut s = lock(h);
            while h.done.load(Ordering::Acquire) < n {
                s = h.finished.wait(s).unwrap_or_else(PoisonError::into_inner);
            }
            let panicked = s.panicked;
            drop(s);
            assert!(!panicked, "vk-arm: a release's protect panicked");
        }
        victory_mem::w28b::add_since(self.on, victory_mem::w28b::C_ARM_WAIT_NS, t);
    }
}

impl Drop for ArmTicket {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            self.wait();
        } else if self.n != 0 {
            // Unwinding already: still never leave a protect running past
            // the release, but don't panic again.
            if let Some(h) = helper() {
                let mut s = lock(h);
                while h.done.load(Ordering::Acquire) < self.n {
                    s = h.finished.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }
}

/// The release's arm: with Wave 28B on and no page newly backed, the table
/// step here and the protect on the helper (the returned ticket waits for
/// it); otherwise `arm` inline, as before (the ticket has nothing to wait
/// for).
///
/// `on`: the release's read of `victory_mem::w28b::on`.
pub(crate) fn arm(engine: &Arc<Engine>, plan: &victory_mem::SubmissionPlan, on: bool) -> ArmTicket {
    if on && let Some(ops) = engine.arm_split(plan, on) {
        if ops.ops().is_empty() {
            // Nothing to wait for: the protector's (empty) call inline, as
            // `arm` makes it.
            engine.arm_protect(&ops);
            return ArmTicket { n: 0, on };
        }
        let Some(h) = helper() else {
            victory_mem::w28b::add(on, victory_mem::w28b::C_ARM_INLINE, 1);
            engine.arm_protect(&ops);
            return ArmTicket { n: 0, on };
        };
        victory_mem::w28b::add(on, victory_mem::w28b::C_ARM_ASYNC, 1);
        let n = {
            let mut s = lock(h);
            s.jobs.push_back(Job {
                engine: engine.clone(),
                ops,
            });
            s.queued += 1;
            s.queued
        };
        h.work.notify_one();
        return ArmTicket { n, on };
    }
    engine.arm(plan);
    ArmTicket { n: 0, on }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A protector that records each call's ops after a delay, so a ticket
    /// that did not wait would see nothing recorded.
    struct Slow(Arc<Mutex<Vec<victory_mem::guard::GuardOp>>>);

    impl victory_mem::engine::Protector for Slow {
        fn protect(&self, ops: &[victory_mem::guard::GuardOp]) {
            std::thread::sleep(std::time::Duration::from_millis(20));
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(ops);
        }
    }

    #[test]
    fn vk_cpu_w28b_an_empty_plan_needs_no_wait_and_a_ticket_with_nothing_returns() {
        let e = Arc::new(Engine::new(victory_mem::Range::new(
            0x8_0000_0000,
            0x100_0000,
        )));
        let seen = Arc::new(Mutex::new(Vec::new()));
        e.set_protector(Box::new(Slow(seen.clone())));
        let plan = e.begin_submission(1, &[]);
        let mut t = arm(&e, &plan, true);
        t.wait();
        t.wait();
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn vk_cpu_w28b_the_ticket_waits_for_the_helpers_protect() {
        // Queue jobs straight onto the helper and wait: each wait returns
        // only after its protect ran (the protector sleeps first).
        let e = Arc::new(Engine::new(victory_mem::Range::new(
            0x8_0000_0000,
            0x100_0000,
        )));
        let seen = Arc::new(Mutex::new(Vec::new()));
        e.set_protector(Box::new(Slow(seen.clone())));
        let h = helper().expect("helper");
        for round in 1..=3usize {
            let ops = ArmOps::for_tests(vec![victory_mem::guard::GuardOp {
                page: victory_mem::PhysPage {
                    section: victory_mem::SectionId(1),
                    page: round as u32,
                },
                units: 0xffff,
                to: victory_mem::guard::Protect::WriteGuard,
            }]);
            let n = {
                let mut s = lock(h);
                s.jobs.push_back(Job {
                    engine: e.clone(),
                    ops,
                });
                s.queued += 1;
                s.queued
            };
            h.work.notify_one();
            let mut t = ArmTicket { n, on: true };
            t.wait();
            assert_eq!(
                seen.lock().unwrap().len(),
                round,
                "the protect ran before the wait returned"
            );
        }
    }
}
