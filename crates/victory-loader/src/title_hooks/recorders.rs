//! The title's five command recorders, woken and waited for less.
//!
//! The render thread hands draw lists to a pool of five recorder threads, a
//! batch at a time. A batch is a run of lists that may be recorded in
//! parallel; a list that has to be recorded in line ends it. For each batch the
//! title does this:
//!
//! 1. it queues the first list and signals **all five** threads' start events;
//! 2. it queues the rest;
//! 3. it queues an end mark for each thread, waits for each list in order and
//!    submits it;
//! 4. it waits until **all five** threads have taken their end mark and
//!    signalled that they are done.
//!
//! By step 4 every list is recorded and submitted, so the render thread waits
//! only for threads that have nothing left to do. On a PC with fewer free
//! processors than the title has threads, each of them needs a turn first.
//!
//! **The change.** The wait of step 4 ([`ACK`]) is put off to the start of the
//! next batch ([`START`]). It has to happen by then: the start events reset
//! themselves, so a second signal before a thread is back at its wait would be
//! lost.
//!
//! **Why it is safe.** The queue is first in, first out. When the next batch
//! begins, the end marks still in it are as many as the threads still running,
//! and each of those takes exactly one more entry. So none of them can take a
//! list of the new batch. After a list's own event is signalled, its recorder
//! touches only the queue, the semaphore and its own events. Shutdown pushes
//! one end mark a thread and works as before.
//!
//! The render thread alone runs both hooks.
//!
//! **Not done:** starting only as many recorders as a batch has lists. In a
//! stress of the title's own code it was sometimes faster and sometimes slower,
//! by up to a factor of two both ways: with exactly `n` threads for `n`
//! lists, the batch waits for the slowest of `n` wake-ups.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, title, wait_for};

pub static HOOK: Hook = Hook {
    name: "recorders",
    switch: "VICTORY_HOOK_RECORDERS",
    class: Class::Parity,
    what: "command recorders: a batch does not end by waiting for idle threads",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// `mov eax, [threads] ; mov [started], eax`, before the starts of a batch.
/// `eax` is how many are started.
const START: usize = 0x43C_405C;
const START_CODE: [u8; 12] = [
    0x8B, 0x05, 0xFE, 0x95, 0x87, 0x05, 0x89, 0x05, 0x74, 0x97, 0x87, 0x05,
];
/// The call that waits for one thread's done event.
const ACK: usize = 0x43C_3DA0;
const ACK_CODE: [u8; 5] = [0xE8, 0x2B, 0x47, 0xDB, 0xFB];

/// The number of recorder threads, and how many this batch started (0: no
/// batch is open).
const THREADS: usize = 0x9C3_D660;
const STARTED: usize = 0x9C3_D7DC;

/// More than the title's five.
const MOST: usize = 8;
/// Done events not waited for yet, and how many.
static OWED: [AtomicUsize; MOST] = [const { AtomicUsize::new(0) }; MOST];
static OWED_LEN: AtomicUsize = AtomicUsize::new(0);

static BATCHES: AtomicU64 = AtomicU64::new(0);
static WAITED_NS: AtomicU64 = AtomicU64::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    // call batch_start ; nop: `eax` is the number started, as before.
    let to = d.place(&super::plan::far_jump(batch_start as *const () as usize));
    let mut code = vec![0xE8];
    code.extend(d.rel32("recorder start", START + 5, to)?);
    code.extend([0x0F, 0x1F, 0x80, 0, 0, 0, 0]);
    d.code("recorder start", START, &START_CODE, &code)?;
    let owe = owe as *const () as usize;
    d.retarget("recorder done wait", ACK, ACK_CODE, owe)?;
    Ok("a batch's idle recorders are waited for before the next batch".into())
}

fn report() -> String {
    format!(
        "{} batches, {:.1} ms waited for idle recorders",
        BATCHES.load(Relaxed),
        WAITED_NS.load(Relaxed) as f64 / 1e6,
    )
}

/// In place of the wait for one thread's done event.
extern "win64" fn owe(event: usize) {
    let n = OWED_LEN.load(Relaxed);
    if LIVE.load(Relaxed) && n < MOST {
        OWED[n].store(event, Relaxed);
        OWED_LEN.store(n + 1, Relaxed);
    } else {
        wait_for(event);
    }
}

/// Waits for every event that is owed.
fn settle(wait: impl Fn(usize)) {
    for event in &OWED[..OWED_LEN.swap(0, Relaxed)] {
        wait(event.load(Relaxed));
    }
}

/// The first list of a batch is queued: once every thread of the last one is
/// back at its start event, does what the title does here.
extern "win64" fn batch_start() -> u32 {
    if OWED_LEN.load(Relaxed) != 0 {
        let from = std::time::Instant::now();
        settle(wait_for);
        WAITED_NS.fetch_add(from.elapsed().as_nanos() as u64, Relaxed);
    }
    BATCHES.fetch_add(1, Relaxed);
    // SAFETY: two words of the title's `.data` that this thread alone uses.
    unsafe {
        let threads = *(title(THREADS) as *const u32);
        (*(title(STARTED) as *const AtomicU32)).store(threads, Relaxed);
        threads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_owed_is_waited_for_once_and_in_order() {
        let waited = std::cell::RefCell::new(vec![]);
        for event in [3, 1, 2] {
            owe(event);
        }
        settle(|e| waited.borrow_mut().push(e));
        settle(|e| waited.borrow_mut().push(e));
        assert_eq!(*waited.borrow(), [3, 1, 2]);
    }
}
