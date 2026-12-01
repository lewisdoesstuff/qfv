//! `VICTORY_GPU_CLASS` (toggled!, off; flips in-run): the process in the
//! card scheduler's high class (`D3DKMTSetProcessSchedulingPriorityClass`,
//! class 4; no admin needed; realtime, 5, is not used), and back to normal
//! (2) when turned off. Ported by hand from upstream #3921 (Marvisak/VIctory,
//! read 12-01; its queue-priority half left out): over 61 runs there, the
//! same passes took 24 to 52 ms a frame, slow when other programs were busy
//! on the card. At the house in the runner only dwm shares the card (run
//! 964: ~1.6 ms of packets a frame), so the expected effect there is small;
//! the case is real play with a browser or video beside the game.

use std::sync::atomic::{AtomicU8, Ordering};

/// Whether the process asks for the card's high class.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_GPU_CLASS")
}

/// The class last asked for: 0 none yet (left as the system made it).
static ASKED: AtomicU8 = AtomicU8::new(0);

/// The class the switch wants, given what was asked last: high while on;
/// normal once it was on and is turned off; else nothing to ask.
fn wanted(on: bool, asked: u8) -> Option<u8> {
    match (on, asked) {
        (true, 4) => None,
        (true, _) => Some(4),
        (false, 0 | 2) => None,
        (false, _) => Some(2),
    }
}

/// With the frame line, once a second: the class asked for as the switch
/// says now, only when that changed.
pub(crate) fn apply() {
    let Some(class) = wanted(on(), ASKED.load(Ordering::Relaxed)) else {
        return;
    };
    ASKED.store(class, Ordering::Relaxed);
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        type SetClass = unsafe extern "system" fn(*mut core::ffi::c_void, i32) -> i32;
        // SAFETY: gdi32 is loaded in every process that draws; the entry
        // point has this signature (a process handle and the class) and
        // takes the current process's pseudo handle.
        let status = unsafe {
            let gdi = LoadLibraryA(c"gdi32.dll".as_ptr().cast());
            match GetProcAddress(
                gdi,
                c"D3DKMTSetProcessSchedulingPriorityClass".as_ptr().cast(),
            ) {
                Some(f) => {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, SetClass>(f)(
                        GetCurrentProcess(),
                        i32::from(class),
                    )
                }
                None => -1,
            }
        };
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::info!(
                class,
                status = format_args!("{status:#x}"),
                "the process's class in the card's scheduler (VICTORY_GPU_CLASS)"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    /// High while on; back to normal only once it was raised; nothing
    /// asked while it stays as it is.
    #[test]
    fn the_class_follows_the_switch_and_is_asked_only_on_a_change() {
        use super::wanted;
        assert_eq!(wanted(false, 0), None);
        assert_eq!(wanted(true, 0), Some(4));
        assert_eq!(wanted(true, 4), None);
        assert_eq!(wanted(false, 4), Some(2));
        assert_eq!(wanted(false, 2), None);
        assert_eq!(wanted(true, 2), Some(4));
    }
}
