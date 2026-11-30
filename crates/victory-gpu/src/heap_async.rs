//! The pass over the view heap's buffer views on a thread of its own
//! (`VICTORY_HEAP_ASYNC`, on by default since base30l after run 317: 96.2
//! -> 89.0 ms a frame by wall against ref6 305, with HEAP_WIDE and
//! RECORD_LOCKS; `=0`: inside the `bind` that needs it, as before).
//!
//! The pass runs once a frame inside the first `bind` of a shader that
//! picks buffers from the heap by index (`draw::State::heap_buffers`), on
//! that recording thread: 20-36 ms of its frame in runs 289-300, the
//! heaviest recording job, which the title's phase waits for. What the
//! binding list needs of it is the table's GPU address (fixed) and, before
//! the card runs the list, the slots made and the host copies' refreshes
//! among its steps. So with the switch the bind hands the pass to this
//! thread and records on; the list notes the place among its steps where
//! the refreshes would have gone, and before it closes waits for the pass
//! and puts them there (`HostList::close`). A draw of the same list that
//! reads a slot through a table makes it itself, under the slot's lock, as
//! it does beside any other thread making slots.

use std::sync::{Arc, Condvar, Mutex};

use crate::shadow::Shadow;

/// Whether the pass runs on its own thread (`VICTORY_HEAP_ASYNC`, on;
/// `=0` off).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_ASYNC").is_none_or(|v| v != "0"))
}

/// Whether the list waits for its pass only when it is submitted, not when
/// it closes (`VICTORY_HEAP_JOIN_LATE`; on by default since the sw4 pair,
/// `=0` off: at its close; 406/411: 11.2 -> 1.0 ms a frame joining). In run 317
/// 0.8 of 0.9 lists a frame closed before their pass was done and waited
/// 9.8 ms in all on the recording thread; the steps the pass adds are read
/// first by the submission (`Host::submit`, on the submitting thread), so
/// the wait can move there.
pub(crate) fn join_late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_HEAP_JOIN_LATE").as_deref())
    })
}

/// A refresh the pass asks of the list: copy, title address, bytes.
pub(crate) type Refresh = (Arc<Shadow>, u64, u64);

/// A pass handed to the thread: whether it is done, and its refreshes
/// until they are taken.
pub(crate) struct Job {
    done: Mutex<(bool, Vec<Refresh>)>,
    ready: Condvar,
}

impl Job {
    /// Waits for the pass, and takes its refreshes (once: empty after).
    pub(crate) fn wait(&self) -> Vec<Refresh> {
        let since = std::time::Instant::now();
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        while !done.0 {
            waited = true;
            done = self.ready.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        if waited {
            WAITS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WAITS[1].fetch_add(
                since.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        WAITS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::mem::take(&mut done.1)
    }
}

/// Since the last frame-rate line: lists that waited for their pass (at
/// their close, or with [`join_late`] at their submission), the
/// microseconds they waited, and passes joined.
pub(crate) static WAITS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

type Work = Box<dyn FnOnce(&mut dyn FnMut(&Arc<Shadow>, u64, u64)) + Send>;

/// The passes waiting for the thread.
static QUEUE: Mutex<Vec<(Work, Arc<Job>)>> = Mutex::new(Vec::new());
static MORE: Condvar = Condvar::new();

/// Runs `work` (the pass, given where to put its refreshes) on the pass's
/// thread; the job says when it is done.
pub(crate) fn start(
    work: impl FnOnce(&mut dyn FnMut(&Arc<Shadow>, u64, u64)) + Send + 'static,
) -> Arc<Job> {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-heap-pass".into())
            .spawn(run);
    });
    let job = Arc::new(Job {
        done: Mutex::new((false, Vec::new())),
        ready: Condvar::new(),
    });
    QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((Box::new(work), job.clone()));
    MORE.notify_one();
    job
}

/// The pass's thread: one pass at a time, in the order handed.
fn run() {
    loop {
        let next = {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !queue.is_empty() {
                    break queue.remove(0);
                }
                queue = MORE.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        let (work, job) = next;
        // `VICTORY_HEAP_PRIORITY`: at the title's priority while on.
        crate::gating_priority::apply_heap();
        let mut refreshes: Vec<Refresh> = Vec::new();
        work(&mut |shadow, address, len| {
            refreshes.push((shadow.clone(), address, len));
        });
        *job.done.lock().unwrap_or_else(|e| e.into_inner()) = (true, refreshes);
        job.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    /// A pass handed to the thread gives its refreshes to the one who
    /// waits, in the order asked, once.
    #[test]
    fn a_pass_on_the_thread_gives_its_refreshes_once() {
        let job = super::start(|_refresh| {
            std::thread::sleep(std::time::Duration::from_millis(20));
        });
        assert!(job.wait().is_empty());
        assert!(job.wait().is_empty(), "taken once");
        let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let jobs: Vec<_> = (0..3)
            .map(|i| {
                let order = order.clone();
                super::start(move |_| order.lock().unwrap().push(i))
            })
            .collect();
        for job in &jobs {
            job.wait();
        }
        assert_eq!(*order.lock().unwrap(), [0, 1, 2], "one at a time, in order");
    }
}
