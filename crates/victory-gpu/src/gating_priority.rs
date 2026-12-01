//! `VICTORY_GATING_PRIORITY` (toggled!, on; =0 off): our threads that gate a frame
//! (the list workers `victory-defer-N`, `victory-submit`, the wide workers
//! `victory-wide-N`) at the title's own thread priority. review3 §7 (run
//! 688, ETW): every logical processor busy 48% of the time, the title's
//! threads at priority 10 and ours at 8; the list workers were preempted
//! ~356 times a frame and waited ~350 us a wake when nothing was idle, and
//! the submit chain spent 9 ms of a 57 ms frame runnable with no processor.
//! Run 560 tried above normal (9) for the submit, wide and heap threads
//! alone (`VICTORY_SUBMIT_PRIORITY`): noise; the list workers were not in it.
//!
//! `VICTORY_GATING_PRIORITY_LEVEL`: 2 (default) `THREAD_PRIORITY_HIGHEST`,
//! 10 in the normal class, the title's; 1 `THREAD_PRIORITY_ABOVE_NORMAL`
//! (9). A gating thread applies the switch at the top of its loop, so it
//! follows the in-run A/B phase.
//!
//! Run 692 (in-run A/B, mission1, LEVEL=2): wall -3.5 +-0.6 ms (6/6 clean
//! cycles), p90 -7.5, p99 -3.8; the title waited 7.4 ms less for
//! recordings, run in -22 thread-ms, process CPU -8 (noise); no title
//! starvation seen (pacing, audio or input lines). On by default.

/// Whether gating threads run at the title's priority.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_GATING_PRIORITY", on)
}

/// The priority asked for when on (`VICTORY_GATING_PRIORITY_LEVEL`).
fn level() -> i32 {
    static LEVEL: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        match std::env::var("VICTORY_GATING_PRIORITY_LEVEL")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
        {
            Some(1) => 1,
            _ => 2,
        }
    })
}

thread_local! {
    /// What this thread last set (none: never).
    static APPLIED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HEAP_PRIORITY` (toggled!, on by default since run 960's
/// in-run A/B at the house with 6 list workers: wall -0.4 +-0.6, 4/5
/// cycles, p99 +0.8 (noise); the submission's wait for the pass 5.4 -> 0.5
/// ms a frame; processor time not ours +1 to +3 %, so no title starvation;
/// picture clean. Lands under the 11-30 rule. =0 off): the heap pass's
/// thread (`victory-heap-pass`, [`crate::heap_async`]) is a gating thread
/// too. Run 946's trace (gpu, 11-30): the submission waits ~18 ms a frame
/// for the pass (joined late), which ran 7.7 ms and stood 9.4 ms runnable
/// with no processor, preempted 2,791 times in 4 s, 2,727 of them by the
/// title's threads at 10; the pass's thread was left at 8 when the switch
/// above took the others to the title's priority.
pub(crate) fn heap_on() -> bool {
    crate::toggled!("VICTORY_HEAP_PRIORITY", on)
}

/// At the top of the heap pass thread's loop: [`apply`] while
/// [`heap_on`], else the normal priority.
pub(crate) fn apply_heap() {
    set(on() && heap_on());
}

/// `VICTORY_GATING_RELAY` (toggled!, on by default; `=0` off; reaudit
/// 12-01): the relay (`victory-relay`, which lands submissions sent ahead
/// and resets their lists) is a gating thread too. Neon's review of run
/// 1035's trace (reviews/neon-trace-review-2026-12-01.md, a 3 s CSwitch
/// slice): it was the one gating-chain thread left at 8, on the processor
/// 12.3 ms a frame and runnable with none 12.9 ms, preempted ~57 times a
/// frame. Run 1040 (in-run A/B at the house, 4 clean cycles): wall -0.4
/// +-0.2 (4/4), p99 -1.1, process thread-ms -1.1 +-2.8 (null); picture
/// clean. Caveat: SIGNAL_TIMES' "card done until the fence is set" reads
/// ~3 ms with it on against ~1 ms off (p90 ~8 vs ~3; the line lags one
/// phase), while the wall improves: likely the observing thread (at 8)
/// starved by the relay at 10, not fences set later. To be checked in a
/// CSwitch trace (the observer's Ready time).
pub(crate) fn relay_on() -> bool {
    crate::toggled!("VICTORY_GATING_RELAY", on)
}

/// At the top of the relay's loop: [`apply`] while [`relay_on`], else the
/// normal priority.
pub(crate) fn apply_relay() {
    set(on() && relay_on());
}

/// At the top of a gating thread's loop: this thread's priority as the
/// switch says now, set only when that changed.
pub(crate) fn apply() {
    set(on());
}

/// This thread at the gating level (`want`) or the normal one, set only
/// when that changed.
fn set(want: bool) {
    if APPLIED.with(std::cell::Cell::get) == Some(want) {
        return;
    }
    APPLIED.with(|a| a.set(Some(want)));
    #[cfg(windows)]
    {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY,
        };
        let priority = THREAD_PRIORITY(if want { level() } else { 0 });
        // SAFETY: a plain call on our own thread.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), priority) };
    }
}

#[cfg(test)]
mod tests {
    /// The thread's priority follows the switch, set once per change.
    #[cfg(windows)]
    #[test]
    fn a_gating_thread_follows_the_switch() {
        use windows::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
        std::thread::spawn(|| {
            super::apply();
            // SAFETY: a plain call on our own thread.
            let now = unsafe { GetThreadPriority(GetCurrentThread()) };
            let want = if super::on() { super::level() } else { 0 };
            assert_eq!(now, want);
        })
        .join()
        .unwrap();
    }

    /// The heap pass's thread: at the gating level only with both
    /// switches on, else normal; and set again when the switch says
    /// otherwise on the same thread.
    #[cfg(windows)]
    #[test]
    fn the_heap_pass_thread_follows_its_switch() {
        use windows::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
        std::thread::spawn(|| {
            super::apply_heap();
            // SAFETY: a plain call on our own thread.
            let now = unsafe { GetThreadPriority(GetCurrentThread()) };
            let want = if super::on() && super::heap_on() {
                super::level()
            } else {
                0
            };
            assert_eq!(now, want);
            // The other gating threads' setting, then back.
            super::apply();
            super::apply_heap();
            // SAFETY: as above.
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, want);
        })
        .join()
        .unwrap();
    }
}
