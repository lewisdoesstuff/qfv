
use super::dry_wake_wanted;

#[test]
fn coalesce_dry_wake_only_with_parked_lists_on_graphics_or_compute() {
    assert!(dry_wake_wanted(true, true, 1, 0), "graphics");
    assert!(dry_wake_wanted(true, true, 3, 1), "compute");
    assert!(!dry_wake_wanted(true, true, 1, 2), "transfer never parks");
    assert!(!dry_wake_wanted(true, true, 0, 0), "nothing parked");
    assert!(!dry_wake_wanted(false, true, 1, 0), "=0");
    assert!(!dry_wake_wanted(true, false, 1, 0), "18B off: no dry flush");
}
