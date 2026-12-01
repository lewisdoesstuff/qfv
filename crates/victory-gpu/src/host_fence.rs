//! The host fence confirmed after its event wakes (upstream #2899), and the
//! diagnostics of the submission lock's waits and of list preludes'
//! barriers (local/fencecheck 13413bc0), out of `host.rs` for its size.

use super::*;

/// [`Host::confirm_fence`] for `fence` and `event`.
///
/// # Safety
/// `value` was or will be signalled on `fence` (or its device is lost).
pub(super) unsafe fn confirm_fence(
    fence: &ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    registered: bool,
) {
    use windows::Win32::Foundation::WAIT_OBJECT_0;
    let mut registered = registered;
    // SAFETY: plain queries and waits on live objects.
    unsafe {
        while fence.GetCompletedValue() < value {
            if registered {
                FENCE_EARLY[0].fetch_add(1, Ordering::Relaxed);
                if WaitForSingleObject(event, INFINITE) != WAIT_OBJECT_0 {
                    registered = false;
                }
            } else {
                FENCE_EARLY[1].fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

/// Of the lists' preludes at submission (diagnostics, for upstream #2908's
/// threaded preludes): preludes recorded, their barriers, submissions of
/// four or more preludes holding 2,048 barriers or more (where #2908's
/// threads pay), and the most barriers one submission's preludes held.
#[cfg(feature = "diagnostics")]
pub(super) static PRELUDES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Waits on the host fence's event that woke before the fence had reached
/// its value ([`Host::confirm_fence`]), and millisecond polls of the fence
/// where no wait could be had.
pub(super) static FENCE_EARLY: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Who holds the submission lock, as [`lock_submitted`] notes it: 1 a
/// submission, 2 + `why` a settle for that reason ([`settle_now`]), 30 the
/// thread that settles when the card is done (diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) static HOLDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Microseconds threads waited for the submission lock, by waiter (0 a
/// submission, 1 a settle, 2 the card-done thread) and by who held it when
/// the wait began ([`HOLDER`]); and the times each holder held it
/// (diagnostics: the submitting thread's ~34 ms a frame, run 220).
#[cfg(feature = "diagnostics")]
pub(super) static LOCK_WAITS: [[std::sync::atomic::AtomicU64; 32]; 3] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 32] }; 3];

/// Takes the submission lock for `waiter` (see [`LOCK_WAITS`]), noting
/// itself as the holder `code` ([`HOLDER`]) with diagnostics.
pub(super) fn lock_submitted(
    lock: &std::sync::Mutex<u64>,
    #[allow(unused_variables)] waiter: usize,
    #[allow(unused_variables)] code: usize,
) -> std::sync::MutexGuard<'_, u64> {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::TryLockError;
        let guard = match lock.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                let holder = HOLDER.load(Ordering::Relaxed).min(31);
                let waiting = std::time::Instant::now();
                let g = lock.lock().unwrap_or_else(|e| e.into_inner());
                LOCK_WAITS[waiter][holder]
                    .fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
                g
            }
        };
        HOLDER.store(code, Ordering::Relaxed);
        guard
    }
    #[cfg(not(feature = "diagnostics"))]
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`LOCK_WAITS`] since the last call, in ms a frame over `frames`: for
/// each waiter, the holders it waited for most (diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) fn lock_waits_line(frames: f64) {
    let name = |code: usize| match code {
        0 => "unknown".to_string(),
        1 => "a submission".to_string(),
        30 => "the card-done settle".to_string(),
        c => format!("a settle why={}", c - 2),
    };
    let mut parts = Vec::new();
    for (w, waiter) in ["submissions", "settles", "the card-done thread"]
        .iter()
        .enumerate()
    {
        let mut by: Vec<(usize, u64)> = (0..32)
            .map(|h| (h, LOCK_WAITS[w][h].swap(0, Ordering::Relaxed)))
            .filter(|&(_, us)| us > 0)
            .collect();
        if by.is_empty() {
            continue;
        }
        by.sort_by_key(|&(_, us)| std::cmp::Reverse(us));
        let list: Vec<String> = by
            .iter()
            .take(5)
            .map(|&(h, us)| format!("{} {:.1}", name(h), us as f64 / 1e3 / frames))
            .collect();
        parts.push(format!("{waiter} waited for {}", list.join(", ")));
    }
    let [preludes, barriers, big, most] =
        [0, 1, 2, 3].map(|i| PRELUDES[i].swap(0, Ordering::Relaxed));
    if preludes > 0 {
        tracing::info!(
            "list preludes per frame: {:.1}, {:.0} barriers; submissions of 4+ preludes and 2,048+ barriers              (upstream #2908's threads pay there): {:.2}; the most barriers in one submission's preludes since the              last line: {most}",
            preludes as f64 / frames,
            barriers as f64 / frames,
            big as f64 / frames,
        );
    }
    let [early, polls] = [0, 1].map(|i| FENCE_EARLY[i].swap(0, Ordering::Relaxed));
    if early + polls > 0 {
        tracing::warn!(
            "the host fence's event woke {early} times before the fence's value since the last line, and the fence was              polled {polls} times (upstream #2899)"
        );
    }
    if !parts.is_empty() {
        tracing::info!(
            "the submission lock per frame, ms by who held it when the wait began: {}",
            parts.join("; ")
        );
    }
}

/// A wait on a fence's event that a signal left from before ends early goes
/// on until the fence has its value (upstream #2899).
#[cfg(test)]
mod fence_confirm {
    use super::super::*;

    #[test]
    fn gpu_a_stale_signal_does_not_end_the_wait() {
        let Some(host) = host() else {
            return;
        };
        // SAFETY: plain creation; the event and fence are the test's.
        unsafe {
            let fence: ID3D12Fence = host
                .device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            let event = CreateEventW(None, false, false, None).expect("an event");
            // A signal left over: the event is set before anything waits.
            windows::Win32::System::Threading::SetEvent(event).expect("set");
            fence.SetEventOnCompletion(1, event).expect("registered");
            let early = FENCE_EARLY[0].load(Ordering::Relaxed);
            let late = fence.clone();
            let signaller = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                // SAFETY: the test's fence.
                unsafe { late.Signal(1) }.expect("signalled");
            });
            let started = std::time::Instant::now();
            WaitForSingleObject(event, INFINITE);
            // The stale signal ended the plain wait at once.
            assert_eq!(fence.GetCompletedValue(), 0, "woken before the value");
            confirm_fence(&fence, event, 1, true);
            assert_eq!(fence.GetCompletedValue(), 1);
            assert!(started.elapsed() >= std::time::Duration::from_millis(90));
            assert!(FENCE_EARLY[0].load(Ordering::Relaxed) > early);
            signaller.join().unwrap();
            // Without a registration: the fence is polled.
            let polled = FENCE_EARLY[1].load(Ordering::Relaxed);
            let late = fence.clone();
            let signaller = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                // SAFETY: the test's fence.
                unsafe { late.Signal(2) }.expect("signalled");
            });
            confirm_fence(&fence, event, 2, false);
            assert_eq!(fence.GetCompletedValue(), 2);
            assert!(FENCE_EARLY[1].load(Ordering::Relaxed) > polled);
            signaller.join().unwrap();
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }
}
