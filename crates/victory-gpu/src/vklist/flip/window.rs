//! The title's window and the swapchain on it.

use super::*;

// ---- the window -------------------------------------------------------

/// The title's window of ours, once made, and whether the swapchain is on it.
pub(super) struct Win {
    /// `(hwnd, hinstance)`, once made.
    pub(super) window: Option<(isize, isize)>,
    pub(super) attached: bool,
    /// The frame from which a failed attach is tried again.
    retry_at: u64,
}

pub(super) static WINDOW: Mutex<Win> = Mutex::new(Win {
    window: None,
    attached: false,
    retry_at: 0,
});

/// A window at the source's size, with its module's `HINSTANCE`.
fn make_window(width: u32, height: u32) -> Option<(isize, isize)> {
    #[cfg(test)]
    if HIDDEN.load(Relaxed) {
        return tests::hidden_window(width, height);
    }
    match crate::window::window(width, height) {
        Ok(hwnd) => Some((hwnd.0 as isize, module())),
        Err(e) => {
            tracing::warn!(error = %e, "vk: no window for the flip");
            None
        }
    }
}

/// This process's module handle (the `HINSTANCE` of the window class).
fn module() -> isize {
    // SAFETY: a plain query of the process's own module.
    unsafe {
        windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as isize
    }
}

/// The swapchain is on the title's window: made at the first flip, attached
/// at the source's size; a failure is counted, said, and tried again
/// [`RETRY_FRAMES`] later (the window is kept).
pub(super) fn ensure_window(b: &Backend, frame: u64, extent: vk::Extent2D) -> bool {
    let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if w.attached {
        return true;
    }
    if frame < w.retry_at {
        return false;
    }
    w.retry_at = frame + RETRY_FRAMES;
    let (hwnd, hinstance) = match w.window {
        Some(made) => made,
        None => match make_window(extent.width, extent.height) {
            Some(made) => {
                w.window = Some(made);
                made
            }
            None => {
                WINDOW_ERRORS.fetch_add(1, Relaxed);
                return false;
            }
        },
    };
    let mode = victory_vk::backend::Mode::from_env();
    match b.attach_window(Window { hwnd, hinstance }, extent, mode) {
        Ok(()) => {
            w.attached = true;
            tracing::info!(
                width = extent.width,
                height = extent.height,
                frame,
                mode = mode.name(),
                "vk: presenting to a window"
            );
            true
        }
        Err(e) => {
            WINDOW_ERRORS.fetch_add(1, Relaxed);
            tracing::warn!(error = %e, "vk: the swapchain could not be made; trying again later");
            false
        }
    }
}

/// The attached flip window handle (for live display-mode toggling).
pub(crate) fn flip_hwnd() -> Option<isize> {
    attached_window()
}

/// The window's handle, once the swap chain is on it.
pub(super) fn attached_window() -> Option<isize> {
    let w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if w.attached {
        w.window.map(|(hwnd, _)| hwnd)
    } else {
        None
    }
}
