//! The window the presenters flip into: one per process, owned by its own
//! message thread. It lived in `host.rs` (the D3D12 host) and the vk flip
//! (`vklist::flip`) borrowed it from there; D3D12 Stage 0 of the cleanup
//! plan (victory-notes/vk/CLEANUP-PLAN-2026-12-09.md, 1.3) re-homed it so
//! `host.rs` can go later. `host` still re-exports [`window`] and
//! [`on_window_close`], so nothing else changed.

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

/// The dark title bar and the icon.
pub(crate) mod chrome;

/// A window of the given client size, owned by its own message thread. The
/// window the splash made at process start (`crate::splash`) if there is
/// one: sized for the flip (a framed window takes the source's client size)
/// and no longer painted by the splash.
pub(crate) fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    if let Some(early) = crate::splash::taken() {
        let hwnd = HWND(early as *mut _);
        let p = placement(width, height)?;
        if !p.borderless {
            let mut flags = SWP_NOZORDER | SWP_NOACTIVATE;
            if p.x == CW_USEDEFAULT {
                flags |= SWP_NOMOVE;
            }
            // SAFETY: our window; its thread pumps the messages this sends.
            unsafe {
                let _ = SetWindowPos(hwnd, None, p.x, p.y, p.w, p.h, flags);
            }
        }
        return Ok(hwnd);
    }
    spawn_window(width, height)
}

/// The flip window made now, before the title, for the splash: at the
/// output's size (`VICTORY_OUTPUT`, else 1920x1080) until the first flip
/// sizes it (a borderless window covers the monitor either way).
pub(crate) fn open_early() -> windows::core::Result<isize> {
    let (w, h) = std::env::var("VICTORY_OUTPUT")
        .ok()
        .and_then(|v| {
            let (w, h) = v.trim().split_once(['x', 'X'])?;
            Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
        })
        .filter(|&(w, h): &(u32, u32)| w >= 64 && h >= 64 && w <= 16384 && h <= 16384)
        .unwrap_or((1920, 1080));
    spawn_window(w, h).map(|h| h.0 as isize)
}

fn spawn_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

/// What a user close of our window does (main 12-03, user: under vk every
/// runner stop waited out its 60 s: the flip window is ours, its close only
/// destroyed it, and the title ran on). The HLE layer sets it to its
/// `end_title`, as a close of the title's own window.
static ON_CLOSE: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what a user close of our window does (once).
pub fn on_window_close(f: fn()) {
    let _ = ON_CLOSE.set(f);
}

/// Whether a user close of our window ends the title ([`on_window_close`]
/// was set): not yet while the splash is up before the title's modules.
pub(crate) fn close_handled() -> bool {
    ON_CLOSE.get().is_some()
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // The splash at process start: its paint, keys and close, while it is up.
    if let Some(r) = crate::splash::handle(hwnd.0 as isize, message, wparam.0) {
        return LRESULT(r);
    }
    if message == WM_SYSCOMMAND
        && wparam.0 & 0xFFF0 == SC_CLOSE as usize
        && let Some(f) = ON_CLOSE.get()
    {
        f();
        return LRESULT(0);
    }
    // Alt+Enter (borderless <-> windowed) and mouse look's hidden cursor.
    if let Some(r) = crate::window_mode::handle(hwnd.0 as isize, message, wparam.0, lparam.0) {
        return LRESULT(r);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Where a flip window of client size `width` x `height` goes, and how.
struct Placement {
    style: WINDOW_STYLE,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    borderless: bool,
}

fn placement(width: u32, height: u32) -> windows::core::Result<Placement> {
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    };
    // SAFETY: plain queries; `rect` is ours.
    unsafe {
        // Borderless by default (Stage 0 cleanup, runs 2072..2089; off with
        // `VICTORY_BORDERLESS=0`, `VICTORY_VK_BORDERLESS=0`, or
        // `VICTORY_DISPLAY=windowed`): a borderless popup covering the primary
        // monitor exactly, so the driver can flip the swapchain straight to
        // the display (independent flip) instead of DWM composing every
        // present (10-12% of the card on house-still, Nsight 1890/1945). The
        // flip's blit scales the source to it.
        let windowed = std::env::var("VICTORY_DISPLAY")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("windowed"));
        let borderless = !windowed
            && !["VICTORY_BORDERLESS", "VICTORY_VK_BORDERLESS"]
                .iter()
                .any(|k| std::env::var_os(k).is_some_and(|v| v == "0"));
        let (style, x, y, w, h) = if borderless {
            let (mw, mh) = (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN));
            (WS_POPUP, 0, 0, mw.max(1), mh.max(1))
        } else if let Some([l, t, r, b]) =
            crate::window_mode::initial_rect(width as i32, height as i32, WS_OVERLAPPEDWINDOW.0)
        {
            // `VICTORY_FIT_MONITOR` (default on): larger than the work area,
            // shrunk to it and centred (the swapchain takes the client size).
            (WS_OVERLAPPEDWINDOW, l, t, r - l, b - t)
        } else {
            AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
            (
                WS_OVERLAPPEDWINDOW,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                rect.right - rect.left,
                rect.bottom - rect.top,
            )
        };
        Ok(Placement {
            style,
            x,
            y,
            w,
            h,
            borderless,
        })
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        // `VICTORY_WINDOW_HIDDEN=1` (`victory replay --headless`): the flips
        // go to a window never shown.
        let hidden = std::env::var_os("VICTORY_WINDOW_HIDDEN").is_some_and(|v| v == "1");
        let Placement {
            style, x, y, w, h, ..
        } = placement(width, height)?;
        // Made hidden, given its dark title bar and icon, then shown, so the
        // first frame of the bar is not the light one.
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            style,
            x,
            y,
            w,
            h,
            None,
            None,
            Some(instance.into()),
            None,
        )?;
        chrome::apply(hwnd.0 as isize);
        if !hidden {
            let _ = ShowWindow(hwnd, SW_SHOW);
        }
        Ok(hwnd)
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}
