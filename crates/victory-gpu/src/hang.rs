//! r1x (run 1150, main 12-03): the process stood still for 30 s with no
//! device loss (every log line stopped; the title's own heartbeat watchdog
//! then wrote to 0), and nothing said which thread waited on what. A
//! watchdog thread looks at the frame counter once a second; when it has not
//! moved for [`STILL`], every thread's stack is written to stderr
//! (`profile::all_stacks`), once per stall. `VICTORY_HANG_DUMP=0` turns it
//! off; `VICTORY_HANG_DUMP_S=<n>` sets the seconds.

use std::sync::Once;
use std::time::{Duration, Instant};

/// How long the frame counter stands still before the stacks are written.
const STILL: Duration = Duration::from_secs(10);

/// Frames kept of each stack.
const DEPTH: usize = 40;

/// Starts the watchdog (once; nothing with `VICTORY_HANG_DUMP=0`).
pub(crate) fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if std::env::var("VICTORY_HANG_DUMP").is_ok_and(|v| v == "0") {
            return;
        }
        let still = std::env::var("VICTORY_HANG_DUMP_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(STILL, Duration::from_secs);
        let _ = std::thread::Builder::new()
            .name("victory-hang-watch".into())
            .spawn(move || watch(still));
    });
}

fn watch(still: Duration) {
    let mut last = crate::frame::current();
    let mut since = Instant::now();
    let mut said = false;
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let now = crate::frame::current();
        if stalled(now, &mut last, &mut since, &mut said, still, Instant::now()) {
            use std::io::Write;
            eprintln!(
                "victory: no frame for {} s (frame {now}); every thread's stack, innermost first (r1x):",
                still.as_secs()
            );
            if let Some(b) = crate::backend::vk_if_made() {
                let (used, budget, shared) = b.vram_mb();
                eprintln!(
                    "victory: vk submitter: {} | vram: {used}/{budget} MB, shared {shared} MB",
                    b.submit.hang_summary()
                );
            }
            eprint!("{}", crate::profile::all_stacks(DEPTH));
            eprintln!("victory: (end of the stacks)");
            let _ = std::io::stderr().flush();
        }
    }
}

/// One look: whether the stacks are due now (a frame counter past 0 that
/// stood still for `still`, not said yet for this stall). A frame re-arms it.
fn stalled(
    now: u64,
    last: &mut u64,
    since: &mut Instant,
    said: &mut bool,
    still: Duration,
    at: Instant,
) -> bool {
    if now != *last {
        *last = now;
        *since = at;
        *said = false;
        return false;
    }
    if now == 0 || *said || at.duration_since(*since) < still {
        return false;
    }
    *said = true;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_the_hang_watch_speaks_once_per_stall_and_a_frame_rearms_it() {
        // r1x (run 1150): stacks after `still` without a frame, once; a frame
        // re-arms; frame 0 (nothing presented yet: start-up) never counts.
        let still = Duration::from_secs(10);
        let t0 = Instant::now();
        let (mut last, mut since, mut said) = (5u64, t0, false);
        let at = |s: u64| t0 + Duration::from_secs(s);
        assert!(!stalled(5, &mut last, &mut since, &mut said, still, at(9)));
        assert!(stalled(5, &mut last, &mut since, &mut said, still, at(10)));
        assert!(
            !stalled(5, &mut last, &mut since, &mut said, still, at(30)),
            "once"
        );
        assert!(!stalled(6, &mut last, &mut since, &mut said, still, at(31)));
        assert!(
            stalled(6, &mut last, &mut since, &mut said, still, at(41)),
            "re-armed"
        );
        let (mut last, mut since, mut said) = (0u64, t0, false);
        assert!(!stalled(
            0,
            &mut last,
            &mut since,
            &mut said,
            still,
            at(100)
        ));
    }

    #[test]
    #[ignore = "suspends this process's threads: run by hand with --nocapture"]
    fn vk_cpu_all_stacks_names_a_waiting_thread() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let h = std::thread::Builder::new()
            .name("hang-test-waiter".into())
            .spawn(move || rx.recv())
            .unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let text = crate::profile::all_stacks(24);
        eprintln!("{text}");
        assert!(text.contains("hang-test-waiter"), "{text}");
        tx.send(()).unwrap();
        let _ = h.join();
    }
}
