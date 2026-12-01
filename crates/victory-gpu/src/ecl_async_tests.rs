//! `VICTORY_ECL_ASYNC` (`crate::ecl_async`) with the queues' lines: what
//! the title does right after a submission that returned at once sees it
//! as made, in order. Each list records a call that sleeps, so its
//! recording is still running when the submission returns.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

use super::*;
use crate::object::slot;

/// The switch on for one test (and back as it was after).
struct On;

impl On {
    /// `Some` when this process runs these tests (a host device, and the
    /// relay's second stage with submissions behind our thread). Else the
    /// module's `gpu_` tests are run once in a process of their own with
    /// `VICTORY_RELAY=2` (both are latched for a process: a test cannot
    /// turn them on for itself alone), this test's result there is its
    /// result, and `None` says it ran there. Main 12-01: these tests returned quietly without the relay,
    /// and counted as passed in every suite.
    fn new(name: &str) -> Option<On> {
        if crate::host::host().is_some() && behind() {
            crate::ecl_async::FORCE.store(2, SeqCst);
            return Some(On);
        }
        const CHILD: &str = "VICTORY_ECL_TEST_CHILD";
        assert!(
            std::env::var_os(CHILD).is_none(),
            "{name}: in a process of its own with VICTORY_RELAY=2, and still no host device or submissions not behind our thread"
        );
        let test = std::thread::current()
            .name()
            .map(str::to_owned)
            .expect("the test's thread is named after it");
        // One process for all of them (a host device each would cost the
        // GPU lock ~14 s a test): the first asks, the others read its log.
        static RAN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let log = RAN.get_or_init(|| {
            let out = std::process::Command::new(std::env::current_exe().expect("the test exe"))
                .args(["ecl_async_tests::gpu_", "--test-threads=1"])
                .env("VICTORY_RELAY", "2")
                .env(CHILD, "1")
                .output()
                .expect("the test exe runs again");
            format!(
                "{}\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        });
        assert!(
            log.lines().any(|l| l == format!("test {test} ... ok")),
            "{name} ({test}) in a process of its own with VICTORY_RELAY=2 did not pass:\n{log}"
        );
        None
    }
}

impl Drop for On {
    fn drop(&mut self) {
        crate::ecl_async::drain(false);
        crate::ecl_async::FORCE.store(0, SeqCst);
    }
}

fn new_queue() -> This {
    let null = std::ptr::null();
    let desc = QueueDesc {
        kind: 0,
        priority: 0,
        flags: 0,
        nodes: 0,
    };
    let mut q = null;
    assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
    q
}

fn new_fence() -> This {
    let null = std::ptr::null();
    let mut fence = null;
    assert_eq!(
        crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
        S_OK
    );
    fence
}

fn new_allocator() -> This {
    let null = std::ptr::null();
    let mut allocator = null;
    assert_eq!(
        crate::list::create_allocator(null, 0, &crate::list::ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    allocator
}

/// A list that records its calls.
fn new_list(allocator: This) -> This {
    let null = std::ptr::null();
    let mut list = null;
    assert_eq!(
        crate::list::create_list(
            null,
            0,
            0,
            allocator,
            null,
            &crate::list::LIST_IIDS[1],
            &mut list
        ),
        S_OK
    );
    crate::list::begin_as_for_test(list, true);
    list
}

fn close(list: This) {
    assert_eq!(
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
        S_OK
    );
}

fn reset(list: This, allocator: This) {
    let reset = slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50);
    assert_eq!(reset(list, allocator, std::ptr::null()), S_OK);
}

fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

/// Records a call that sleeps `ms`, then notes that it ran (at `n`, the
/// order it ran in, from 1).
fn slow(list: This, ms: u64, ran: &Arc<AtomicU64>, order: &Arc<AtomicU64>) {
    let (ran, order) = (ran.clone(), order.clone());
    crate::list_defer::push(list, move || {
        std::thread::sleep(Duration::from_millis(ms));
        ran.store(order.fetch_add(1, SeqCst) + 1, SeqCst);
    });
}

fn submit(q: This, lists: &[This]) -> Duration {
    let began = Instant::now();
    execute(q, lists.len() as u32, lists.as_ptr());
    began.elapsed()
}

/// Whether `fence` reaches `value` within five seconds.
fn reaches(fence: This, value: u64) -> bool {
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(5) {
        if crate::fence::completed(fence) >= value {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    false
}

/// A signal right after the submission goes behind it: the fence is
/// reached only once the list's recording has run and the list has run.
#[test]
fn gpu_a_signal_stays_behind_a_submission_that_returned_at_once() {
    let Some(_on) = On::new("signal behind") else {
        return;
    };
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    let l = new_list(a);
    let (ran, order) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    slow(l, 150, &ran, &order);
    close(l);
    let took = submit(q, &[l]);
    assert!(
        took < Duration::from_millis(100),
        "returned at once: {took:?}"
    );
    assert_eq!(signal(q, f, 1), S_OK);
    assert_eq!(
        crate::fence::completed(f),
        0,
        "the signal is behind the submission"
    );
    assert!(reaches(f, 1), "the fence is reached");
    assert_ne!(ran.load(SeqCst), 0, "after the recording ran");
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// `VICTORY_PAGES_NARROW`: a page mapping waits for the recordings of the
/// submissions made before it (they read through the old mappings), and
/// for nothing made after.
#[test]
fn gpu_a_page_mapping_waits_for_the_recordings_made_before() {
    let Some(_on) = On::new("pages narrow") else {
        return;
    };
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    let l = new_list(a);
    let (ran, order) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    slow(l, 150, &ran, &order);
    close(l);
    submit(q, &[l]);
    assert_eq!(ran.load(SeqCst), 0, "still recording");
    crate::ecl_async::wait_recorded(false);
    assert_ne!(ran.load(SeqCst), 0, "the recording ran first");
    // Nothing made since: no wait.
    let began = Instant::now();
    crate::ecl_async::wait_recorded(false);
    assert!(began.elapsed() < Duration::from_millis(20));
    assert_eq!(signal(q, f, 1), S_OK);
    assert!(reaches(f, 1));
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// A title reset of a list right after its submission waits until the
/// submission has taken the list's host side; the list records and is
/// submitted again.
#[test]
fn gpu_a_reset_right_after_the_submission_waits_for_it() {
    let Some(_on) = On::new("reset after") else {
        return;
    };
    let _deferred = Deferred::set(false);
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    let l = new_list(a);
    let (first, second, order) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
    );
    slow(l, 150, &first, &order);
    close(l);
    submit(q, &[l]);
    let began = Instant::now();
    reset(l, a);
    assert_ne!(first.load(SeqCst), 0, "the recording ran before the reset");
    assert!(
        began.elapsed() >= Duration::from_millis(50),
        "the reset waited"
    );
    // Recorded again (the reset latches recording) and submitted again.
    crate::list::begin_as_for_test(l, true);
    slow(l, 20, &second, &order);
    close(l);
    submit(q, &[l]);
    assert_eq!(signal(q, f, 1), S_OK);
    assert!(reaches(f, 1));
    assert_eq!(
        (first.load(SeqCst), second.load(SeqCst)),
        (1, 2),
        "both recordings, in order"
    );
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// Another queue that waits for a fence the first signals behind its
/// submission runs its own work only after it: its signal comes after.
#[test]
fn gpu_another_queue_waiting_for_the_signal_runs_after_it() {
    let Some(_on) = On::new("other queue") else {
        return;
    };
    let (q1, q2, f, f2, a) = (
        new_queue(),
        new_queue(),
        new_fence(),
        new_fence(),
        new_allocator(),
    );
    let (l1, l2) = (new_list(a), new_list(a));
    let (r1, r2, order) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
    );
    slow(l1, 150, &r1, &order);
    close(l1);
    slow(l2, 1, &r2, &order);
    close(l2);
    submit(q1, &[l1]);
    assert_eq!(signal(q1, f, 1), S_OK);
    assert_eq!(wait(q2, f, 1), S_OK);
    submit(q2, &[l2]);
    assert_eq!(signal(q2, f2, 1), S_OK);
    assert_eq!(crate::fence::completed(f2), 0, "behind the wait");
    assert!(reaches(f2, 1));
    assert!(
        crate::fence::completed(f) >= 1,
        "the second queue's signal came after the first's"
    );
    for l in [l1, l2] {
        reset(l, a);
        assert_eq!(release(l), 0);
    }
    assert_eq!(release(a), 0);
    for o in [q1, q2, f, f2] {
        assert_eq!(release(o), 0);
    }
}

/// The title's blocking fence wait (no event) for a signal behind a
/// submission that returned at once sees the signal.
#[test]
fn gpu_a_blocking_fence_wait_sees_the_signal() {
    let Some(_on) = On::new("blocking wait") else {
        return;
    };
    if !crate::host::late() {
        eprintln!("blocking wait: submissions are waited for");
        return;
    }
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    let l = new_list(a);
    let (ran, order) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    slow(l, 100, &ran, &order);
    close(l);
    submit(q, &[l]);
    assert_eq!(signal(q, f, 1), S_OK);
    let wait_on = slot::<extern "system" fn(This, u64, *mut std::ffi::c_void) -> HRESULT>(f, 0x48);
    assert_eq!(wait_on(f, 1, std::ptr::null_mut()), S_OK);
    assert!(crate::fence::completed(f) >= 1);
    assert_ne!(ran.load(SeqCst), 0);
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// Flipped off with a submission not taken apart yet: the next one, made
/// the old way, goes behind it, and the signal behind both.
#[test]
fn gpu_a_flip_off_keeps_the_order() {
    let Some(_on) = On::new("flip off") else {
        return;
    };
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    let (l1, l2) = (new_list(a), new_list(a));
    let (r1, r2, order) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
    );
    slow(l1, 150, &r1, &order);
    close(l1);
    slow(l2, 1, &r2, &order);
    close(l2);
    submit(q, &[l1]);
    crate::ecl_async::FORCE.store(1, SeqCst);
    // The old way: waits for its own recording only.
    submit(q, &[l2]);
    assert_eq!(signal(q, f, 1), S_OK);
    crate::ecl_async::FORCE.store(2, SeqCst);
    assert!(reaches(f, 1));
    assert_ne!(r1.load(SeqCst), 0);
    for l in [l1, l2] {
        reset(l, a);
        assert_eq!(release(l), 0);
    }
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// A queue released with a submission not taken apart yet: the release
/// waits for it first.
#[test]
fn gpu_a_queue_released_right_after_waits() {
    let Some(_on) = On::new("queue release") else {
        return;
    };
    let (q, a) = (new_queue(), new_allocator());
    let l = new_list(a);
    let (ran, order) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    slow(l, 100, &ran, &order);
    close(l);
    submit(q, &[l]);
    assert_eq!(release(q), 0);
    assert_ne!(ran.load(SeqCst), 0, "taken apart before the queue went");
    assert!(!crate::ecl_async::pending());
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
}

/// Many submissions on two queues, each list reset and submitted again at
/// once, fences in between: every signal is reached, in order on each.
#[test]
fn gpu_many_submissions_with_resets_between() {
    many_rounds(false);
}

/// The same with the resets deferred (`VICTORY_RESET_DEFER`).
#[test]
fn gpu_many_submissions_with_deferred_resets_between() {
    many_rounds(true);
}

fn many_rounds(deferred: bool) {
    let Some(_on) = On::new("many") else {
        return;
    };
    let _deferred = Deferred::set(deferred);
    let (q1, q2, f1, f2, a) = (
        new_queue(),
        new_queue(),
        new_fence(),
        new_fence(),
        new_allocator(),
    );
    let lists: Vec<This> = (0..4).map(|_| new_list(a)).collect();
    let order = Arc::new(AtomicU64::new(0));
    let ran: Vec<Arc<AtomicU64>> = (0..4).map(|_| Arc::new(AtomicU64::new(0))).collect();
    let seen_out_of_order = Arc::new(AtomicBool::new(false));
    for round in 1..=12u64 {
        for (i, &l) in lists.iter().enumerate() {
            if round > 1 {
                reset(l, a);
                if !deferred {
                    crate::list::begin_as_for_test(l, true);
                }
            }
            slow(l, 2 + (i as u64 * 3) % 7, &ran[i], &order);
            close(l);
        }
        submit(q1, &lists[..2]);
        assert_eq!(signal(q1, f1, round), S_OK);
        assert_eq!(wait(q2, f1, round), S_OK);
        submit(q2, &lists[2..]);
        assert_eq!(signal(q2, f2, round), S_OK);
        if crate::fence::completed(f2) > crate::fence::completed(f1) {
            seen_out_of_order.store(true, SeqCst);
        }
    }
    assert!(reaches(f1, 12) && reaches(f2, 12));
    assert!(!seen_out_of_order.load(SeqCst), "q2 never ahead of q1");
    for &l in &lists {
        reset(l, a);
        assert_eq!(release(l), 0);
    }
    assert_eq!(release(a), 0);
    for o in [q1, q2, f1, f2] {
        assert_eq!(release(o), 0);
    }
}

/// `VICTORY_RESET_DEFER` on for one test (and as the switch says after).
struct Deferred;

impl Deferred {
    fn set(on: bool) -> Deferred {
        crate::list_defer::RESET_FORCE.store(if on { 2 } else { 1 }, SeqCst);
        Deferred
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        crate::list_defer::RESET_FORCE.store(0, SeqCst);
    }
}

fn allocate_upload(list: This, size: u64) -> *mut u8 {
    // (Newer lists' 0x4a0: slot 148 of the newer table; called directly.)
    crate::list::allocate_upload_for_test(list, size, 256)
}

/// `VICTORY_RESET_DEFER`: the title resets a list right after submitting
/// it, while its recording still runs, and records and submits it again.
/// The reset returns at once; the two recordings run in order, each into
/// its own host list; the second recording's upload memory, written by
/// the title before the first submission was taken apart, is still the
/// title's afterwards; both submissions run.
#[test]
fn gpu_a_deferred_reset_rerecords_while_the_last_recording_runs() {
    let Some(_on) = On::new("deferred reset") else {
        return;
    };
    let _deferred = Deferred::set(true);
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    let l = new_list(a);
    let (first, second, order) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
    );
    let old = allocate_upload(l, 64);
    slow(l, 150, &first, &order);
    close(l);
    submit(q, &[l]);
    let began = Instant::now();
    reset(l, a);
    let took = began.elapsed();
    assert!(
        took < Duration::from_millis(60),
        "the reset returned at once: {took:?}"
    );
    assert_eq!(first.load(SeqCst), 0, "the first recording still runs");
    assert!(crate::list_defer::recording(l), "the title records at once");
    let new = allocate_upload(l, 64);
    assert!(!new.is_null() && new != old);
    // SAFETY: 64 bytes handed out.
    unsafe { new.write_bytes(0x5a, 64) };
    // The first submission runs to its end (and lets its memory go) while
    // the second recording is open: what the title allocated since the
    // reset is not the first submission's.
    assert_eq!(signal(q, f, 1), S_OK);
    assert!(reaches(f, 1));
    assert_eq!(first.load(SeqCst), 1);
    // SAFETY: the open recording's upload memory (it goes with its submission).
    let kept = unsafe { std::slice::from_raw_parts(new, 64) };
    assert!(
        kept.iter().all(|&b| b == 0x5a),
        "the new upload memory outlives the first submission"
    );
    slow(l, 20, &second, &order);
    close(l);
    submit(q, &[l]);
    assert_eq!(signal(q, f, 2), S_OK);
    assert!(reaches(f, 2));
    assert_eq!(
        (first.load(SeqCst), second.load(SeqCst)),
        (1, 2),
        "the recordings ran in order"
    );
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// A submission whose recordings are done is taken apart before an
/// earlier one still recording (another list, another queue): its signal
/// is reached first. With `VICTORY_RESET_DEFER`, its list's next recording
/// is not held for the other list's submission.
#[test]
fn gpu_submissions_are_taken_apart_when_their_own_recordings_are_done() {
    let Some(_on) = On::new("out of order") else {
        return;
    };
    let _deferred = Deferred::set(true);
    let (q1, q2, f1, f2, a) = (
        new_queue(),
        new_queue(),
        new_fence(),
        new_fence(),
        new_allocator(),
    );
    let (slow_list, quick_list) = (new_list(a), new_list(a));
    let (s1, q1ran, q2ran, order) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
    );
    slow(slow_list, 300, &s1, &order);
    close(slow_list);
    submit(q1, &[slow_list]);
    assert_eq!(signal(q1, f1, 1), S_OK);
    slow(quick_list, 1, &q1ran, &order);
    close(quick_list);
    submit(q2, &[quick_list]);
    assert_eq!(signal(q2, f2, 1), S_OK);
    // The quick list is reset and recorded again while the slow one runs.
    reset(quick_list, a);
    slow(quick_list, 1, &q2ran, &order);
    close(quick_list);
    submit(q2, &[quick_list]);
    assert_eq!(signal(q2, f2, 2), S_OK);
    assert!(reaches(f2, 2), "the quick list's submissions ran");
    assert_eq!(
        s1.load(SeqCst),
        0,
        "before the slow recording ended (not behind it)"
    );
    assert_ne!(q2ran.load(SeqCst), 0, "the next recording was not held");
    assert!(reaches(f1, 1));
    for l in [slow_list, quick_list] {
        reset(l, a);
        assert_eq!(release(l), 0);
    }
    assert_eq!(release(a), 0);
    for o in [q1, q2, f1, f2] {
        assert_eq!(release(o), 0);
    }
}

/// `VICTORY_RESET_DEFER`: a list released after a deferred reset, before
/// its next close, waits for the list to be free and runs the reset there;
/// one closed and released waits for its held recording.
#[test]
fn gpu_a_release_after_a_deferred_reset_waits() {
    let Some(_on) = On::new("release after deferred reset") else {
        return;
    };
    let _deferred = Deferred::set(true);
    let (q, f, a) = (new_queue(), new_fence(), new_allocator());
    for close_first in [false, true] {
        let l = new_list(a);
        let (first, second, order) = (
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
        );
        slow(l, 100, &first, &order);
        close(l);
        submit(q, &[l]);
        reset(l, a);
        slow(l, 1, &second, &order);
        if close_first {
            close(l);
        }
        assert_eq!(release(l), 0, "released (close first: {close_first})");
        assert_ne!(first.load(SeqCst), 0, "the first recording ran before");
        if close_first {
            assert_eq!(second.load(SeqCst), 2, "the held recording ran");
        }
    }
    assert_eq!(signal(q, f, 1), S_OK);
    assert!(reaches(f, 1));
    assert_eq!(release(a), 0);
    assert_eq!(release(q), 0);
    assert_eq!(release(f), 0);
}

/// A recording with a call that fails (panics) runs on without it to its
/// close: its job ends, its submission is taken apart and runs (a list
/// left open would remove the device at its submission), the signal behind
/// it is reached, the list is reset (deferred or not) and recorded again.
/// A removed device itself ends the run (`crate::host::fail`); nothing here
/// waits on the card.
#[test]
fn gpu_a_failed_recording_does_not_hold_anything() {
    let Some(_on) = On::new("failed recording") else {
        return;
    };
    for deferred in [false, true] {
        let _deferred = Deferred::set(deferred);
        let (q, f, a) = (new_queue(), new_fence(), new_allocator());
        let l = new_list(a);
        let (after, order) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let failed = crate::list_defer::FAILED.load(SeqCst);
        crate::list_defer::push(l, || {
            std::thread::sleep(Duration::from_millis(30));
            panic!("a recorded call fails (test)");
        });
        slow(l, 1, &after, &order);
        close(l);
        submit(q, &[l]);
        reset(l, a);
        if !deferred {
            crate::list::begin_as_for_test(l, true);
        }
        let again = Arc::new(AtomicU64::new(0));
        slow(l, 1, &again, &order);
        close(l);
        submit(q, &[l]);
        assert_eq!(signal(q, f, 1), S_OK);
        assert!(reaches(f, 1), "deferred {deferred}");
        assert_ne!(after.load(SeqCst), 0, "the calls after the failed one ran");
        assert_ne!(again.load(SeqCst), 0, "the next recording ran");
        assert!(crate::list_defer::FAILED.load(SeqCst) > failed);
        reset(l, a);
        assert_eq!(release(l), 0);
        assert_eq!(release(a), 0);
        assert_eq!(release(q), 0);
        assert_eq!(release(f), 0);
    }
}

/// Diagnostics: a byte a recording read and the title rewrote before the
/// submission is counted; one left alone is not.
#[cfg(feature = "diagnostics")]
#[test]
fn gpu_the_hash_check_counts_rewritten_memory() {
    use crate::ecl_async::hash::{self, Kind};
    if crate::host::host().is_none() {
        eprintln!("hash check: no host device");
        return;
    }
    let a = new_allocator();
    let l = new_list(a);
    crate::list::begin_as_for_test(l, false);
    let host = crate::list::host_list(l).expect("a list running its calls holds a host list");
    hash::FORCE.store(true, SeqCst);
    let mut memory = vec![7u8; 4096];
    hash::read(host, Kind::Fill, memory.as_ptr() as u64, 256);
    assert_eq!(hash::check(&[host]), 0, "left alone");
    hash::read(host, Kind::Fill, memory.as_ptr() as u64, 256);
    memory[10] = 8;
    assert_eq!(hash::check(&[host]), 1, "rewritten");
    assert_eq!(hash::check(&[host]), 0, "each read is checked once");
    // Records: 12 bytes of each 32 count.
    hash::read(host, Kind::Records, memory.as_ptr() as u64, 4);
    memory[32 + 20] = 9;
    assert_eq!(hash::check(&[host]), 0, "past a record's words");
    hash::read(host, Kind::Records, memory.as_ptr() as u64, 4);
    memory[64 + 4] = 9;
    assert_eq!(hash::check(&[host]), 1, "a record's words");
    hash::FORCE.store(false, SeqCst);
    close(l);
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
}

/// Diagnostics, a bench (`--ignored`): ns a read noted and a read checked
/// by `VICTORY_ECL_HASH`, by kind and size, on one thread.
#[cfg(feature = "diagnostics")]
#[test]
#[ignore]
fn gpu_hash_cost_bench() {
    use crate::ecl_async::hash::{self, Kind};
    if crate::host::host().is_none() {
        eprintln!("hash bench: no host device");
        return;
    }
    let a = new_allocator();
    let l = new_list(a);
    crate::list::begin_as_for_test(l, false);
    let host = crate::list::host_list(l).expect("a host list");
    hash::FORCE.store(true, SeqCst);
    let memory = vec![7u8; 1 << 16];
    const N: usize = 20_000;
    for (kind, len) in [
        (Kind::Records, 1u32),
        (Kind::Records, 8),
        (Kind::Records, 32),
        (Kind::Fill, 256),
        (Kind::Fill, 4096),
        (Kind::Place, 256),
    ] {
        let began = Instant::now();
        for k in 0..N {
            let at = memory.as_ptr() as u64 + (k as u64 * 64) % (1 << 15);
            hash::read(host, kind, at, len);
        }
        let noted = began.elapsed().as_nanos() as f64 / N as f64;
        let began = Instant::now();
        hash::check(&[host]);
        let checked = began.elapsed().as_nanos() as f64 / N as f64;
        eprintln!("hash bench: {kind:?} {len}: {noted:.0} ns noted, {checked:.0} ns checked");
    }
    hash::FORCE.store(false, SeqCst);
    close(l);
    reset(l, a);
    assert_eq!(release(l), 0);
    assert_eq!(release(a), 0);
}

/// The references a fence has now (one taken and given back to count).
fn refs(f: This) -> u32 {
    let n = crate::object::add_ref(f);
    release(f);
    n - 1
}

/// The title may release a fence right after `Signal` or `Wait` (D3D12
/// keeps it alive until the signal or wait is done; upstream #3227). A
/// line that names the fence, held back behind a submission or behind a
/// flight in the air, keeps a reference of its own until the entry goes:
/// the fence is set and the waiting queue runs on, with no freed memory
/// touched, and the references come back down after.
#[test]
fn gpu_a_fence_the_title_released_stays_alive_while_a_line_names_it() {
    let Some(_on) = On::new("fence kept") else {
        return;
    };
    let (q1, q2, f, f2, a) = (
        new_queue(),
        new_queue(),
        new_fence(),
        new_fence(),
        new_allocator(),
    );
    // The test's own reference, so that it may look at the fence after the
    // title let go of its own.
    crate::object::add_ref(f);
    assert_eq!(refs(f), 2);
    let (l1, l2) = (new_list(a), new_list(a));
    let (r1, r2, order) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
    );
    slow(l1, 150, &r1, &order);
    close(l1);
    slow(l2, 1, &r2, &order);
    close(l2);
    submit(q1, &[l1]);
    assert_eq!(signal(q1, f, 1), S_OK);
    assert_eq!(wait(q2, f, 1), S_OK);
    submit(q2, &[l2]);
    assert_eq!(signal(q2, f2, 1), S_OK);
    assert!(
        refs(f) > 2,
        "the lines hold the fence: {} references",
        refs(f)
    );
    // The title's own reference goes at once.
    assert!(release(f) >= 2, "still held by the lines and the test");
    assert!(reaches(f2, 1), "the waiting queue ran on");
    assert!(crate::fence::completed(f) >= 1);
    // Every entry that named it is gone by now, or goes with the landing.
    let began = Instant::now();
    while refs(f) > 1 && began.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(refs(f), 1, "only the test's reference is left");
    assert_eq!(release(f), 0);
    for l in [l1, l2] {
        reset(l, a);
        assert_eq!(release(l), 0);
    }
    assert_eq!(release(a), 0);
    for o in [q1, q2, f2] {
        assert_eq!(release(o), 0);
    }
}
