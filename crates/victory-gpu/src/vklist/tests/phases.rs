//! A list from one state to the next: what an Execute finds after each of the
//! title's calls, and what a closed recording shares with its executions.

use super::*;

/// What [`Side::take`] finds on `l`, named; for a recording, whether an
/// Execute took it before, and what it keeps.
fn take(l: This) -> (&'static str, Option<(bool, Arc<ListKeep>)>) {
    let mut side = crate::list::vk_side(l).expect("the list has a side");
    match side.take() {
        Take::Ready(_, ran, keep) => ("ready", Some((ran, keep))),
        Take::NotClosed => ("not closed", None),
        Take::Failed(_) => ("failed", None),
        Take::Gone => ("gone", None),
    }
}

/// Open until Close, then ready for any number of executions, which share one
/// keep; a second Close changes nothing; a Reset begins again. A recording that
/// failed closes as failed and a Reset clears it.
#[test]
fn gpu_vk_a_list_goes_from_open_to_closed_and_back() {
    if !in_vk("gpu_vk_a_list_goes_from_open_to_closed_and_back") {
        return;
    }
    let b = backend();
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    assert_eq!(take(l).0, "not closed");

    assert_eq!(close(l), S_OK);
    let (state, first) = take(l);
    let (ran, keep) = first.expect("a closed list is ready");
    assert_eq!((state, ran), ("ready", false));
    let (ran, again) = take(l).1.expect("it stays ready");
    assert!(ran, "an Execute took it before");
    assert!(Arc::ptr_eq(&keep, &again), "every execution keeps the same");

    assert_eq!(close(l), S_OK);
    let (_, twice) = take(l).1.expect("closed twice is closed");
    assert!(Arc::ptr_eq(&keep, &twice));
    drop((again, twice));

    // The next recording is another one: not run, with a keep of its own,
    // and the first keep is ours alone once the list let go of it.
    assert_eq!(reset(l, a, std::ptr::null()), S_OK);
    assert_eq!(take(l).0, "not closed");
    assert!(within(Duration::from_secs(5), || Arc::strong_count(&keep) == 1));
    assert_eq!(close(l), S_OK);
    let (ran, next) = take(l).1.expect("closed again");
    assert!(!ran && !Arc::ptr_eq(&keep, &next));
    drop(next);

    // A failure inside a recording is kept for the Execute, until a Reset.
    assert_eq!(reset(l, a, std::ptr::null()), S_OK);
    crate::list::vk_side(l).expect("a side").failed = Some("a test's failure".into());
    assert_eq!(close(l), S_OK);
    assert_eq!(take(l).0, "failed");
    assert_eq!(take(l).0, "failed");
    assert_eq!(reset(l, a, std::ptr::null()), S_OK);
    assert_eq!(take(l).0, "not closed");

    for o in [l, a] {
        assert_eq!(release(o), 0);
    }
    assert_eq!(arenas_out(b), 0);
    vvl_clean();
}
