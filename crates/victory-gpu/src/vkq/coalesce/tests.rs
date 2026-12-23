use super::calls::drains;
use super::*;

#[test]
fn coalesce_dry_wake_only_with_parked_lists_on_graphics_or_compute() {
    assert!(dry_wake_wanted(true, true, 1, 0), "graphics");
    assert!(dry_wake_wanted(true, true, 3, 1), "compute");
    assert!(!dry_wake_wanted(true, true, 1, 2), "transfer never parks");
    assert!(!dry_wake_wanted(true, true, 0, 0), "nothing parked");
    assert!(!dry_wake_wanted(false, true, 1, 0), "=0");
    assert!(!dry_wake_wanted(true, false, 1, 0), "18B off: no dry flush");
}

/// A queue's wait goes behind the pipe and a CPU wait registers with the
/// fence: neither drains it. What must see everything submitted does. (A
/// present's and a page call's answers are their switches'.)
#[test]
fn a_wait_leaves_the_pipe_running_and_a_release_drains_it() {
    for reason in FlushReason::ALL {
        let waits = matches!(reason, FlushReason::Wait | FlushReason::CpuWait);
        if !matches!(reason, FlushReason::Present | FlushReason::Pages) {
            assert_eq!(drains(reason), !waits, "{}", reason.name());
        }
    }
}

/// The queues' numbers in the coalescer and back.
#[test]
fn a_queues_number_names_it_again() {
    for (qi, kind) in [
        (0, QueueKind::Graphics),
        (1, QueueKind::Compute),
        (2, QueueKind::Transfer),
    ] {
        assert_eq!(kind_of(qi), kind);
    }
}
