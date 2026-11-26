//! Shorter lock holds on the recording threads' path
//! (`VICTORY_RECORD_LOCKS`, on by default since base30l after run 317;
//! `=0` off, as before), beside the buffer-slot sets
//! in parts and the heap pass's quick hashing (`local/rec30`). From run
//! 283's profile, where the five busy recording threads each waited
//! 6.2 ms a frame for our locks:
//!
//! - **`key_of` (0.4 ms):** the pass over buffer views (`draw.rs`, once a
//!   frame, on a recording thread) held the heap's slot keys (`made`)
//!   while it checked each slot it looked at (`HostHeap::made_as`, 1.1 ms,
//!   a view look-up per slot). With the switch only the keys are read
//!   under the lock, and the checks follow outside it.
//! - **`retire` (0.7 ms):** every slot write hands its old resource to one
//!   list behind one lock, which the submit thread also sorts through
//!   ([`crate::host`]'s `bury`). With the switch the list is in parts, by
//!   thread, and `bury` sorts each part outside its lock.

/// Whether the recording threads' locks are held shorter
/// (`VICTORY_RECORD_LOCKS`, on; `=0` off).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECORD_LOCKS").is_none_or(|v| v != "0"))
}

/// Parts of the list of retired objects with the switch.
pub(crate) const RETIRED_PARTS: usize = 16;

/// This thread's part of something kept in `parts` parts.
pub(crate) fn part(parts: usize) -> usize {
    thread_local! {
        static PART: usize = {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
    }
    PART.with(|p| *p % parts)
}
