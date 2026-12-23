use std::ffi::c_void;

use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use super::*;
use crate::fence::FENCE_IIDS;
use crate::object::slot;
use crate::queue::for_tests::{execute_lists, queue};

/// Runs the test in a child with the vk backend (it is latched once per
/// process). `true` in the child, where the test does its work. Run
/// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
/// inherits).
fn in_vk(name: &str) -> bool {
    if crate::backend::on() {
        return true;
    }
    crate::test_child::run_in_child(
        "vkq",
        &["vkq::tests::gpu_vk_"],
        &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
        &format!("{name}: the backend is chosen once per process"),
    );
    false
}

/// In the child: the vk backend exists, so fences and queues are vk ones.
fn backend() -> &'static Backend {
    crate::backend::vk().expect("the vk backend is made in the child")
}

/// The validation layer saw nothing wrong.
fn vvl_clean() {
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

fn fence(initial: u64) -> This {
    let mut f = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut f),
        S_OK
    );
    assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
    f
}

// The old layouts (the title's newer ones are not on in a test process).
fn completed(f: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
}
fn on_completion(f: This, value: u64, event: *mut c_void) -> HRESULT {
    slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48)(f, value, event)
}
fn cpu_signal(f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50)(f, value)
}
fn address_of(f: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(f, 0x60)(f)
}
fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}
fn queue_signal(q: This, f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x70)(q, f, value)
}
fn queue_wait(q: This, f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x78)(q, f, value)
}
fn queue_signal_x(q: This, f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, This, u64, *const u8, *const u8) -> HRESULT>(q, 0x100)(
        q,
        f,
        value,
        std::ptr::null(),
        std::ptr::null(),
    )
}

/// What the title reads at the fence's address.
fn read_at(address: u64) -> u64 {
    // SAFETY: the fence's slot, 8-aligned, alive while the fence is.
    unsafe { (*(address as *const AtomicU64)).load(Ordering::Acquire) }
}

/// A manual-reset event.
fn event() -> *mut c_void {
    // SAFETY: a plain unnamed event.
    let e = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!e.is_null());
    e
}
fn is_set(e: *mut c_void, ms: u32) -> bool {
    // SAFETY: our event.
    unsafe { WaitForSingleObject(e, ms) == WAIT_OBJECT_0 }
}
fn close(e: *mut c_void) {
    // SAFETY: our event, not waited for any more.
    unsafe { CloseHandle(e) };
}

/// Whether `done` became true within `limit` (polled).
fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Whether `held` stayed true for all of `span`.
fn stays(span: Duration, mut held: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < span {
        if !held() {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    held()
}

/// `SetEventOnCompletion(value, null)` on another thread: its result
/// arrives on the channel when the call returns.
fn blocking_wait(f: This, value: u64) -> mpsc::Receiver<HRESULT> {
    let (tx, rx) = mpsc::channel();
    let at = f as usize;
    std::thread::spawn(move || {
        let _ = tx.send(on_completion(at as This, value, std::ptr::null_mut()));
    });
    rx
}

// P1, main 12-02: a fence under vk reads its value from the slab slot,
// at the address the title gets; events fire for the values they were
// registered for and for no others; an event-less wait blocks until a CPU
// signal reaches it.
#[test]
fn gpu_vk_fence_values_events_and_address() {
    if !in_vk("gpu_vk_fence_values_events_and_address") {
        return;
    }
    backend();
    let f = fence(1);
    assert_eq!(completed(f), 1);
    let at = address_of(f);
    assert_ne!(at, 0);
    assert_eq!(read_at(at), 1, "the title reads the value at the address");

    let (e5, e9) = (event(), event());
    assert_eq!(on_completion(f, 5, e5), S_OK);
    assert_eq!(on_completion(f, 9, e9), S_OK);
    assert!(!is_set(e5, 50) && !is_set(e9, 0), "neither is reached yet");
    assert_eq!(cpu_signal(f, 5), S_OK);
    assert!(is_set(e5, 1000), "the event for 5 fires on a signal of 5");
    assert!(!is_set(e9, 200), "the event for 9 does not");
    assert_eq!(completed(f), 5);
    assert_eq!(read_at(at), 5);

    // A value already reached sets the event at once.
    let again = event();
    assert_eq!(on_completion(f, 5, again), S_OK);
    assert!(is_set(again, 1000));

    // No event: blocks until the value is reached.
    let reached = blocking_wait(f, 5);
    assert_eq!(
        reached.recv_timeout(Duration::from_secs(2)),
        Ok(S_OK),
        "a value already reached returns at once"
    );
    let blocked = blocking_wait(f, 7);
    assert_eq!(
        blocked.recv_timeout(Duration::from_millis(200)),
        Err(RecvTimeoutError::Timeout),
        "the wait for 7 blocks while the fence is at 5"
    );
    assert_eq!(cpu_signal(f, 7), S_OK);
    assert_eq!(
        blocked.recv_timeout(Duration::from_secs(2)),
        Ok(S_OK),
        "the wait for 7 returns after a signal of 7"
    );
    assert!(!is_set(e9, 0));
    assert_eq!(cpu_signal(f, 9), S_OK);
    assert!(is_set(e9, 1000), "the event for 9 fires on 9");

    for e in [e5, e9, again] {
        close(e);
    }
    assert_eq!(release(f), 0);
    vvl_clean();
}

// P1, main 12-02, the fallback check: a queue that waits for F1 >= 1 and
// then signals F2 = 1 must not set F2 before F1 is signalled. Either
// D3D12 fallback (`fence::signal` at the call, an early `S_OK` of `wait`)
// would have F2 at 1 at once.
#[test]
fn gpu_vk_queue_signal_is_ordered_behind_a_wait() {
    if !in_vk("gpu_vk_queue_signal_is_ordered_behind_a_wait") {
        return;
    }
    backend();
    let q = queue(0);
    let (f1, f2) = (fence(0), fence(0));
    let event = event();
    assert_eq!(on_completion(f2, 1, event), S_OK);
    assert_eq!(queue_wait(q, f1, 1), S_OK);
    assert_eq!(queue_signal(q, f2, 1), S_OK);
    assert!(
        stays(Duration::from_millis(200), || completed(f2) == 0),
        "F2 stays 0 while the queue waits for F1"
    );
    assert!(!is_set(event, 0), "F2's event does not fire");
    assert_eq!(cpu_signal(f1, 1), S_OK);
    assert!(
        within(Duration::from_secs(1), || completed(f2) == 1),
        "F2 reaches 1 after F1's signal"
    );
    assert!(is_set(event, 1000), "and its event fires");

    close(event);
    for o in [f1, f2, q] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P1, main 12-02: two queues order work between themselves through a
// title fence. Compute waits for F >= 3 and then signals G = 1, and is
// given the work before graphics signals F: G stays 0 until F is 3.
#[test]
fn gpu_vk_two_queues_signal_and_wait() {
    if !in_vk("gpu_vk_two_queues_signal_and_wait") {
        return;
    }
    backend();
    let (graphics, compute) = (queue(0), queue(2));
    let (f, g) = (fence(0), fence(0));
    assert_eq!(queue_wait(compute, f, 3), S_OK);
    assert_eq!(queue_signal(compute, g, 1), S_OK);
    assert!(
        stays(Duration::from_millis(200), || completed(g) == 0),
        "G stays 0 while compute waits for F"
    );
    // SignalX on the graphics queue, behind nothing.
    assert_eq!(queue_signal_x(graphics, f, 3), S_OK);
    assert!(
        within(Duration::from_secs(2), || completed(f) == 3),
        "graphics sets F to 3"
    );
    assert!(
        within(Duration::from_secs(2), || completed(g) == 1),
        "compute passes its wait and sets G"
    );

    // The lists of ExecuteCommandLists are counted and nothing runs.
    let before = lists_counted();
    let lists = [std::ptr::null::<crate::object::Object>(); 2];
    execute_lists(graphics, &lists);
    assert_eq!(lists_counted() - before, 2);

    for o in [f, g, graphics, compute] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P2c (vk-mem, D1): a page-mapping call is counted, and counted as held
// when the calling queue holds work (a wait not yet met, a signal behind
// it). The map itself goes to the runtime's mapper as before.
#[test]
fn gpu_vk_page_calls_count_the_ones_that_land_while_the_queue_holds_work() {
    use crate::queue::for_tests::copy_pages;
    use crate::vk_pages::counters;
    if !in_vk("gpu_vk_page_calls_count_the_ones_that_land_while_the_queue_holds_work") {
        return;
    }
    static MAPS: AtomicU64 = AtomicU64::new(0);
    fn mapper(_to: u64, _from: u64, _len: u64) -> bool {
        MAPS.fetch_add(1, Ordering::Relaxed);
        true
    }
    let b = backend();
    crate::resource::use_page_mapper(mapper);
    let (pool, to) = (0x2_0000_0000, 0x4_0000_0000);
    let q = queue(0);
    let (f1, f2) = (fence(0), fence(0));
    let c0 = counters();

    // Nothing held: a call that maps 2 pages and unmaps 1.
    assert!(!b.submit.handle().held(QueueKind::Graphics));
    assert_eq!(
        copy_pages(q, &[(to, &[(0, 0, 2), (2, 0, 1)])], pool, 4),
        S_OK
    );
    let c1 = counters();
    assert_eq!(c1.calls - c0.calls, 1);
    assert_eq!(c1.calls_held - c0.calls_held, 0, "the queue held nothing");
    assert_eq!(c1.pages_mapped - c0.pages_mapped, 2);
    assert_eq!(c1.pages_unmapped - c0.pages_unmapped, 1);
    assert_eq!(MAPS.load(Ordering::Relaxed), 2, "the mapper still ran");

    // A wait not yet met and a signal behind it: the queue holds work.
    assert_eq!(queue_wait(q, f1, 1), S_OK);
    assert_eq!(queue_signal(q, f2, 1), S_OK);
    assert!(
        within(Duration::from_secs(1), || b
            .submit
            .handle()
            .held(QueueKind::Graphics)),
        "the signal is held behind the wait"
    );
    assert_eq!(
        copy_pages(q, &[(to, &[(1, 3, 5)]), (to, &[(2, 0, 3)])], pool, 4),
        S_OK
    );
    let c2 = counters();
    assert_eq!(c2.calls - c1.calls, 1);
    assert_eq!(c2.calls_held - c1.calls_held, 1, "a call while held");
    assert_eq!(c2.pages_mapped - c1.pages_mapped, 5);
    assert_eq!(c2.pages_unmapped - c1.pages_unmapped, 3);

    // Released: the queue holds nothing, the next call is not held.
    assert_eq!(cpu_signal(f1, 1), S_OK);
    assert!(within(Duration::from_secs(2), || completed(f2) == 1));
    assert!(within(Duration::from_secs(1), || !b
        .submit
        .handle()
        .held(QueueKind::Graphics)));
    assert_eq!(copy_pages(q, &[(to, &[(0, 0, 1)])], pool, 4), S_OK);
    assert_eq!(counters().calls_held, c2.calls_held);

    for o in [f1, f2, q] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P1, main 12-02: a fence's slot goes back to the slab once its signal
// has passed, so creating and releasing twice the slab's size, each
// signalled, never runs it dry.
#[test]
fn gpu_vk_released_fence_slots_come_back() {
    if !in_vk("gpu_vk_released_fence_slots_come_back") {
        return;
    }
    let b = backend();
    let q = queue(0);
    // The slots of the earlier tests' fences may still be on their way
    // back: wait until the count stops moving.
    let mut start = b.fences.free();
    assert!(
        within(Duration::from_secs(5), || {
            std::thread::sleep(Duration::from_millis(100));
            let now = b.fences.free();
            let settled = now == start;
            start = now;
            settled
        }),
        "the free slots settle"
    );
    assert!(start >= 64, "a slab of {start} slots");
    // Rounds of 1024 (or a quarter of the slab): the slots of a round
    // come back before the next one needs them.
    let round = (start / 4).clamp(1, 1024);
    let mut made = 0;
    while made < 2 * start {
        let fences: Vec<This> = (0..round).map(|_| fence(0)).collect();
        for &f in &fences {
            assert_eq!(queue_signal(q, f, 1), S_OK);
        }
        assert!(
            within(Duration::from_secs(10), || fences
                .iter()
                .all(|&f| completed(f) == 1)),
            "the round's signals reach the fences"
        );
        for f in fences {
            assert_eq!(release(f), 0);
        }
        made += round;
        assert!(
            within(Duration::from_secs(2), || b.fences.free() >= start),
            "round {}: {} of {start} slots are free",
            made / round,
            b.fences.free()
        );
    }
    assert!(made >= 2 * start);
    assert_eq!(release(q), 0);
    vvl_clean();
}
