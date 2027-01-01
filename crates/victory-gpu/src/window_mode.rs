//! Window mode: Alt+Enter switches a window of ours between borderless full
//! screen (`WS_POPUP` over its monitor) and a framed window, and
//! `VICTORY_FIT_MONITOR` keeps a framed window inside the monitor.
//!
//! Used by both window procedures that can get the keys: our flip window
//! (`window::window`, the one vk presents to) and the title's own window
//! (victory-hle `lifecycle`, D3D12's swap chain window).
//!
//! Alt+Enter is derived from Project Luna, `crates/victory-hle/src/modules/
//! lifecycle.rs` (`borderless_style`, `is_alt_enter`, `toggle_fullscreen`
//! and its call site; release v2026.12.08.2), GPL-3.0. Changes here: one
//! shared module with pure helpers, key repeat and `WM_SYSCHAR` folded into
//! [`alt_enter`], and a window that starts borderless (`VICTORY_BORDERLESS=1`)
//! goes to a centred framed window instead of staying full screen. The
//! fit-to-monitor idea is Luna's `fit_monitor_enabled` / `fit_dimensions`
//! (`crates/victory-gpu/src/host.rs`), GPL-3.0; no code from it.
//!
//! F8 toggles the stats overlay in game, and Shift+F8 steps its detail
//! ([`osd_key`]); handled here alongside Alt+Enter so it does not conflict
//! with F10's mouse-look release in `victory-hle`.
//!
//! The swapchain follows the window: on Windows the surface's current
//! extent is the client size, and `Backend::present` re-makes the swapchain
//! when a present finds it out of date (`remake_idle`).

use std::sync::atomic::{AtomicBool, Ordering};

/// `WM_SYSKEYDOWN`, `WM_SYSKEYUP`, `WM_SYSCHAR` and `VK_RETURN` (also here
/// off Windows, for the pure tests).
const WM_SYSKEYDOWN: u32 = 0x0104;
const WM_SYSKEYUP: u32 = 0x0105;
const WM_SYSCHAR: u32 = 0x0106;
const VK_RETURN: usize = 0x0D;
/// `WM_KEYDOWN`, `WM_KEYUP`, `VK_F8` and `VK_F9` (also catches `SYS` variants
/// when Alt is held).
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const VK_F8: usize = 0x77;
const VK_F9: usize = 0x78;
/// `lparam` bits of a key message: Alt held (29), key already down (30).
const ALT_HELD: isize = 1 << 29;
const REPEAT: isize = 1 << 30;

/// What a window procedure does with a key message ([`alt_enter`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AltEnter {
    /// Not Alt+Enter: handle it as usual.
    Pass,
    /// Alt+Enter pressed (not a repeat): toggle, and return 0.
    Toggle,
    /// The rest of Alt+Enter (repeat, key up, the character): return 0, so
    /// the title never sees it and the system does not beep.
    Swallow,
}

/// Alt+Enter as a window procedure sees it.
pub fn alt_enter(message: u32, wparam: usize, lparam: isize) -> AltEnter {
    let alt = lparam & ALT_HELD != 0;
    match message {
        WM_SYSKEYDOWN if alt && wparam == VK_RETURN => {
            if lparam & REPEAT == 0 {
                AltEnter::Toggle
            } else {
                AltEnter::Swallow
            }
        }
        WM_SYSKEYUP if alt && wparam == VK_RETURN => AltEnter::Swallow,
        WM_SYSCHAR if alt && wparam == 0x0D => AltEnter::Swallow,
        _ => AltEnter::Pass,
    }
}

/// What a window procedure does with F8 ([`osd_key`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OsdKey {
    /// Not F8: handle it as usual.
    Pass,
    /// F8 pressed (not a repeat): show or hide the stats overlay, and return 0.
    Toggle,
    /// Shift+F8 pressed (not a repeat): the overlay's next level of detail,
    /// and return 0.
    Detail,
    /// The rest of F8 (repeat, key up): return 0, so the title never sees it.
    Swallow,
}

/// F8 as a window procedure sees it: `shift` is whether Shift is held
/// (a query of the key state, made by the caller for an F8 press only).
pub fn osd_key(message: u32, wparam: usize, lparam: isize, shift: bool) -> OsdKey {
    if wparam != VK_F8 {
        return OsdKey::Pass;
    }
    match message {
        WM_SYSKEYDOWN | WM_KEYDOWN if lparam & REPEAT != 0 => OsdKey::Swallow,
        WM_SYSKEYDOWN | WM_KEYDOWN if shift => OsdKey::Detail,
        WM_SYSKEYDOWN | WM_KEYDOWN => OsdKey::Toggle,
        WM_SYSKEYUP | WM_KEYUP => OsdKey::Swallow,
        _ => OsdKey::Pass,
    }
}

/// What a window procedure does with F9 when `VICTORY_BENCH_RECORD` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordKey {
    /// Not F9 (or recording is off): handle as usual.
    Pass,
    /// F9 pressed (not a repeat): toggle recording, and return 0.
    Toggle,
    /// F9 repeat or key up: return 0 so the title never sees it.
    Swallow,
}

/// F9 as a window procedure sees it when `enabled` (`VICTORY_BENCH_RECORD` set).
pub fn record_key(message: u32, wparam: usize, lparam: isize, enabled: bool) -> RecordKey {
    if !enabled || wparam != VK_F9 {
        return RecordKey::Pass;
    }
    match message {
        WM_SYSKEYDOWN | WM_KEYDOWN if lparam & REPEAT != 0 => RecordKey::Swallow,
        WM_SYSKEYDOWN | WM_KEYDOWN => RecordKey::Toggle,
        WM_SYSKEYUP | WM_KEYUP => RecordKey::Swallow,
        _ => RecordKey::Pass,
    }
}

/// `WS_POPUP`, the frame (`WS_OVERLAPPEDWINDOW`) and the edge extended
/// styles (client, window, modal frame, static edge).
const WS_POPUP: u32 = 0x8000_0000;
const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
const EDGES_EX: u32 = 0x0200 | 0x0100 | 0x0001 | 0x0002_0000;

/// The styles of a borderless full-screen window: no frame or title bar,
/// `WS_POPUP`, none of the edge extended styles; the rest kept.
pub fn borderless_style(style: u32, ex: u32) -> (u32, u32) {
    ((style & !WS_OVERLAPPEDWINDOW) | WS_POPUP, ex & !EDGES_EX)
}

/// The style of a framed window made from `style` (a window that started
/// borderless has no framed style to go back to).
pub fn framed_style(style: u32) -> u32 {
    (style & !WS_POPUP) | WS_OVERLAPPEDWINDOW
}

/// A rectangle: left, top, right, bottom (screen coordinates).
pub type Rect = [i32; 4];

/// Whether `window` covers all of `monitor` (a borderless full-screen
/// window, as `VICTORY_BORDERLESS=1` makes it).
pub fn covers(window: Rect, monitor: Rect) -> bool {
    window[0] <= monitor[0]
        && window[1] <= monitor[1]
        && window[2] >= monitor[2]
        && window[3] >= monitor[3]
}

/// `width` x `height` scaled down to fit `area_w` x `area_h`, keeping its
/// proportions, or unchanged if it fits (or is not a size).
pub fn fit_into(width: i32, height: i32, area_w: i32, area_h: i32) -> (i32, i32) {
    if width <= 0 || height <= 0 || area_w <= 0 || area_h <= 0 {
        return (width, height);
    }
    if width <= area_w && height <= area_h {
        return (width, height);
    }
    // Exact integer scaling by whichever side binds.
    let (w, h, aw, ah) = (
        i64::from(width),
        i64::from(height),
        i64::from(area_w),
        i64::from(area_h),
    );
    if w * ah > h * aw {
        (area_w, ((h * aw / w) as i32).max(1))
    } else {
        (((w * ah / h) as i32).max(1), area_h)
    }
}

/// The client size a window that started borderless gets when Alt+Enter
/// frames it: 1600x900, or less to stay within 80% of the work area.
pub fn framed_client(work: Rect) -> (i32, i32) {
    let (w, h) = (work[2] - work[0], work[3] - work[1]);
    fit_into(1600, 900, w * 4 / 5, h * 4 / 5)
}

/// A `width` x `height` rectangle centred in `area`.
pub fn centred(area: Rect, width: i32, height: i32) -> Rect {
    let left = area[0] + (area[2] - area[0] - width) / 2;
    let top = area[1] + (area[3] - area[1] - height) / 2;
    [left, top, left + width, top + height]
}

/// `VICTORY_FIT_MONITOR` (on by default, `=0` off): a framed window we make
/// for a title size larger than the screen (3840x2160 on a 1080p monitor)
/// is shrunk to the work area, keeping its proportions, and centred.
/// Without it the system clamps the oversized window at the screen's edge,
/// partly off the work area, and the swapchain takes that size.
pub fn fit_monitor() -> bool {
    std::env::var_os("VICTORY_FIT_MONITOR").is_none_or(|v| v != "0")
}

/// Cursor hidden over the client area of our windows (mouse look has the
/// mouse: victory-hle `gameinput::mouse`).
static CURSOR_HIDDEN: AtomicBool = AtomicBool::new(false);

/// Hides (or shows again) the cursor over our windows' client areas. The
/// window procedures apply it at the next `WM_SETCURSOR`.
pub fn set_cursor_hidden(hidden: bool) {
    CURSOR_HIDDEN.store(hidden, Ordering::Relaxed);
}

/// What runs after an Alt+Enter toggle (mouse look lets the mouse go).
static ON_TOGGLE: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs after each Alt+Enter toggle (once).
pub fn on_toggle(f: fn()) {
    let _ = ON_TOGGLE.set(f);
}

#[cfg(windows)]
pub use os::{handle, initial_rect, is_borderless, refresh_hz, toggle};

#[cfg(windows)]
mod os {
    use std::sync::Mutex;

    use windows_sys::Win32::Foundation::{HWND, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW,
        MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MONITORINFOEXW,
        MonitorFromPoint, MonitorFromWindow,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, VK_SHIFT};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    use super::*;

    fn rect(r: &RECT) -> Rect {
        [r.left, r.top, r.right, r.bottom]
    }

    /// What a window was before Alt+Enter made it borderless.
    struct Framed {
        window: usize,
        style: u32,
        ex: u32,
        rect: RECT,
    }

    /// One per window that Alt+Enter made borderless (our flip window and
    /// the title's can both be).
    static FRAMED: Mutex<Vec<Framed>> = Mutex::new(Vec::new());

    /// The monitor's full and work rectangles.
    fn monitor_of(info: &MONITORINFO) -> (Rect, Rect) {
        (rect(&info.rcMonitor), rect(&info.rcWork))
    }

    /// # Safety
    /// A plain query; `hmonitor` may be null (then `None`).
    unsafe fn info(hmonitor: windows_sys::Win32::Graphics::Gdi::HMONITOR) -> Option<MONITORINFO> {
        if hmonitor.is_null() {
            return None;
        }
        // SAFETY: zeroed is a valid MONITORINFO; its size is set.
        let mut info: MONITORINFO = unsafe { std::mem::zeroed() };
        info.cbSize = size_of::<MONITORINFO>() as u32;
        // SAFETY: `info` is ours and sized.
        (unsafe { GetMonitorInfoW(hmonitor, &mut info) } != 0).then_some(info)
    }

    /// The refresh rate, Hz, of the monitor `hwnd` is mostly on.
    pub fn refresh_hz(hwnd: isize) -> Option<u32> {
        // SAFETY: plain queries into zeroed (valid), sized structures of ours;
        // a window that is gone gives a null monitor.
        unsafe {
            let monitor = MonitorFromWindow(hwnd as HWND, MONITOR_DEFAULTTONEAREST);
            if monitor.is_null() {
                return None;
            }
            let mut info: MONITORINFOEXW = std::mem::zeroed();
            info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
            if GetMonitorInfoW(monitor, (&raw mut info).cast()) == 0 {
                return None;
            }
            let mut mode: DEVMODEW = std::mem::zeroed();
            mode.dmSize = size_of::<DEVMODEW>() as u16;
            let got =
                EnumDisplaySettingsW(info.szDevice.as_ptr(), ENUM_CURRENT_SETTINGS, &mut mode);
            // 0 and 1 mean "the hardware's default".
            (got != 0 && mode.dmDisplayFrequency > 1).then_some(mode.dmDisplayFrequency)
        }
    }

    /// # Safety
    /// `hwnd` is a window of the calling thread.
    unsafe fn set(hwnd: HWND, style: u32, ex: u32, r: Rect) {
        // SAFETY: the caller's window.
        unsafe {
            wm::SetWindowLongW(hwnd, wm::GWL_STYLE, style as i32);
            wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, ex as i32);
            wm::SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                r[0],
                r[1],
                r[2] - r[0],
                r[3] - r[1],
                wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOACTIVATE,
            );
        }
    }

    /// Whether `hwnd` currently has the borderless (`WS_POPUP`) window style.
    pub fn is_borderless(hwnd: isize) -> bool {
        // SAFETY: plain read of the window style.
        let style = unsafe { wm::GetWindowLongW(hwnd as HWND, wm::GWL_STYLE) as u32 };
        style & WS_POPUP != 0
    }

    /// Alt+Enter on `hwnd`: borderless over its monitor, or back to the
    /// style and rectangle it had; a window that started borderless (and
    /// so has nothing saved) gets a framed, centred [`framed_client`] size.
    /// Exclusive full screen is not used. Runs on the window's thread.
    pub fn toggle(hwnd: isize) {
        let hwnd = hwnd as HWND;
        // SAFETY: called from the window's own procedure; local structures.
        unsafe {
            let saved = {
                let mut framed = FRAMED.lock().unwrap_or_else(|e| e.into_inner());
                framed
                    .iter()
                    .position(|f| f.window == hwnd as usize)
                    .map(|i| framed.swap_remove(i))
            };
            let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            let ex = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
            let mut now = RECT::default();
            wm::GetWindowRect(hwnd, &mut now);
            let mon = info(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST));
            if let Some(f) = saved {
                set(hwnd, f.style, f.ex, rect(&f.rect));
                crate::window::chrome::dark_titlebar(hwnd as isize);
                tracing::info!(rect = ?rect(&f.rect), "Alt+Enter: windowed");
            } else if let Some(mon) = mon {
                let (monitor, work) = monitor_of(&mon);
                toggle_out(hwnd, style, ex, now, monitor, work);
            }
        }
        let _ = crate::menu::persist::save_borderless(is_borderless(hwnd as isize));
        if let Some(f) = ON_TOGGLE.get() {
            f();
        }
    }

    /// [`toggle`] of a window with nothing saved: framed if it covers its
    /// monitor without a frame (started borderless), else borderless.
    ///
    /// # Safety
    /// `hwnd` is a window of the calling thread.
    unsafe fn toggle_out(hwnd: HWND, style: u32, ex: u32, now: RECT, monitor: Rect, work: Rect) {
        // SAFETY: the caller's window; local structures.
        unsafe {
            if style & WS_POPUP != 0 && covers(rect(&now), monitor) {
                // Started borderless (`VICTORY_BORDERLESS=1`): frame it.
                let framed = framed_style(style);
                let (cw, ch) = framed_client(work);
                let mut r = RECT {
                    left: 0,
                    top: 0,
                    right: cw,
                    bottom: ch,
                };
                wm::AdjustWindowRectEx(&mut r, framed, 0, ex);
                let r = centred(work, r.right - r.left, r.bottom - r.top);
                set(hwnd, framed, ex, r);
                crate::window::chrome::dark_titlebar(hwnd as isize);
                tracing::info!(client = ?(cw, ch), rect = ?r, "Alt+Enter: windowed (was borderless from the start)");
            } else {
                FRAMED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(Framed {
                        window: hwnd as usize,
                        style,
                        ex,
                        rect: now,
                    });
                let (style, ex) = borderless_style(style, ex);
                set(hwnd, style, ex, monitor);
                tracing::info!(rect = ?monitor, "Alt+Enter: borderless full screen");
            }
        }
    }

    /// Whether Shift is held (the key state the message queue has reached).
    fn shift_held() -> bool {
        // SAFETY: a plain query of the key state.
        let state = unsafe { GetKeyState(i32::from(VK_SHIFT)) };
        state < 0
    }

    /// For a window procedure of ours, before its own handling: Alt+Enter
    /// (toggles a top-level window), F8 and Shift+F8 (the stats overlay)
    /// and the hidden cursor. `Some(result)` when the message was handled
    /// here.
    pub fn handle(hwnd: isize, message: u32, wparam: usize, lparam: isize) -> Option<isize> {
        // In-game settings menu (`F1` toggle, and keyboard/mouse capture while open).
        if let Some(r) = crate::menu::handle_window_message(hwnd, message, wparam, lparam) {
            return Some(r);
        }
        // F8 first: only a key message of F8 costs the key-state query.
        let key = if wparam == VK_F8
            && matches!(message, WM_KEYDOWN | WM_KEYUP | WM_SYSKEYDOWN | WM_SYSKEYUP)
        {
            osd_key(message, wparam, lparam, shift_held())
        } else {
            OsdKey::Pass
        };
        match key {
            OsdKey::Pass => {}
            OsdKey::Toggle => {
                crate::stats::hotkey(crate::stats::Press::Toggle);
                return Some(0);
            }
            OsdKey::Detail => {
                crate::stats::hotkey(crate::stats::Press::Detail);
                return Some(0);
            }
            OsdKey::Swallow => return Some(0),
        }
        match record_key(message, wparam, lparam, crate::bench::recording_enabled()) {
            RecordKey::Pass => {}
            RecordKey::Toggle => {
                crate::bench::toggle_record();
                return Some(0);
            }
            RecordKey::Swallow => return Some(0),
        }
        match alt_enter(message, wparam, lparam) {
            AltEnter::Toggle => {
                // SAFETY: a plain query on the window of this call.
                if unsafe { wm::GetParent(hwnd as HWND) }.is_null() {
                    toggle(hwnd);
                }
                return Some(0);
            }
            AltEnter::Swallow => return Some(0),
            AltEnter::Pass => {}
        }
        if message == wm::WM_SETCURSOR
            && CURSOR_HIDDEN.load(Ordering::Relaxed)
            && (lparam & 0xFFFF) as u32 == wm::HTCLIENT
        {
            // SAFETY: no cursor over our client area while mouse look has it.
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            return Some(1);
        }
        None
    }

    /// Where a framed window of client size `width` x `height` with
    /// `style` goes ([`fit_monitor`]): `None` to leave it to the system
    /// (it fits the work area, or fitting is off).
    pub fn initial_rect(width: i32, height: i32, style: u32) -> Option<Rect> {
        if !fit_monitor() {
            return None;
        }
        // SAFETY: plain queries of the primary monitor.
        let mon = unsafe {
            info(MonitorFromPoint(
                windows_sys::Win32::Foundation::POINT { x: 0, y: 0 },
                MONITOR_DEFAULTTOPRIMARY,
            ))
        }?;
        let (_, work) = monitor_of(&mon);
        // The frame's size: what a 0x0 client adds.
        let mut frame = RECT::default();
        // SAFETY: `frame` is ours.
        unsafe { wm::AdjustWindowRectEx(&mut frame, style, 0, 0) };
        let (fw, fh) = (frame.right - frame.left, frame.bottom - frame.top);
        let (aw, ah) = (work[2] - work[0] - fw, work[3] - work[1] - fh);
        let fitted = fit_into(width, height, aw, ah);
        if fitted == (width, height) {
            return None;
        }
        tracing::info!(
            width,
            height,
            to = ?fitted,
            "VICTORY_FIT_MONITOR: our window fitted to the work area"
        );
        Some(centred(work, fitted.0 + fw, fitted.1 + fh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alt_enter_toggles_once_and_swallows_the_rest() {
        let alt = ALT_HELD;
        assert_eq!(alt_enter(WM_SYSKEYDOWN, VK_RETURN, alt), AltEnter::Toggle);
        assert_eq!(
            alt_enter(WM_SYSKEYDOWN, VK_RETURN, alt | REPEAT),
            AltEnter::Swallow,
            "key repeat does not toggle again"
        );
        assert_eq!(alt_enter(WM_SYSKEYUP, VK_RETURN, alt), AltEnter::Swallow);
        assert_eq!(alt_enter(WM_SYSCHAR, 0x0D, alt), AltEnter::Swallow);
        assert_eq!(alt_enter(WM_SYSKEYDOWN, VK_RETURN, 0), AltEnter::Pass);
        assert_eq!(alt_enter(0x0100, VK_RETURN, alt), AltEnter::Pass); // WM_KEYDOWN
        assert_eq!(alt_enter(WM_SYSKEYDOWN, 0x73, alt), AltEnter::Pass); // F4
        assert_eq!(alt_enter(WM_SYSCHAR, b'a' as usize, alt), AltEnter::Pass);
    }

    #[test]
    fn f8_toggles_once_shift_f8_steps_the_detail_and_the_rest_is_swallowed() {
        // Plain messages and SYS variants (when Alt is held).
        assert_eq!(osd_key(WM_KEYDOWN, VK_F8, 0, false), OsdKey::Toggle);
        assert_eq!(osd_key(WM_KEYDOWN, VK_F8, 0, true), OsdKey::Detail);
        assert_eq!(osd_key(WM_SYSKEYDOWN, VK_F8, 0, false), OsdKey::Toggle);
        assert_eq!(
            osd_key(WM_SYSKEYDOWN, VK_F8, ALT_HELD, false),
            OsdKey::Toggle
        );
        assert_eq!(osd_key(WM_SYSKEYDOWN, VK_F8, 0, true), OsdKey::Detail);
        // Key repeat does nothing but is consumed, either way.
        for shift in [false, true] {
            assert_eq!(
                osd_key(WM_SYSKEYDOWN, VK_F8, REPEAT, shift),
                OsdKey::Swallow
            );
            assert_eq!(
                osd_key(WM_KEYDOWN, VK_F8, REPEAT | 1, shift),
                OsdKey::Swallow
            );
            assert_eq!(osd_key(WM_SYSKEYUP, VK_F8, 0, shift), OsdKey::Swallow);
            assert_eq!(osd_key(WM_KEYUP, VK_F8, 0, shift), OsdKey::Swallow);
        }
        // Other keys (including F10, used for mouse look) and other messages are left alone.
        assert_eq!(osd_key(WM_KEYDOWN, 0x76, 0, false), OsdKey::Pass); // F7
        assert_eq!(osd_key(WM_KEYDOWN, 0x78, 0, false), OsdKey::Pass); // F9
        assert_eq!(osd_key(WM_SYSKEYDOWN, 0x79, 0, false), OsdKey::Pass); // F10
        assert_eq!(
            record_key(WM_KEYDOWN, VK_F9, 0, false),
            RecordKey::Pass,
            "off without VICTORY_BENCH_RECORD"
        );
        assert_eq!(record_key(WM_KEYDOWN, VK_F9, 0, true), RecordKey::Toggle);
        assert_eq!(
            record_key(WM_KEYDOWN, VK_F9, REPEAT, true),
            RecordKey::Swallow
        );
        assert_eq!(record_key(WM_KEYUP, VK_F9, 0, true), RecordKey::Swallow);
        assert_eq!(record_key(WM_KEYDOWN, VK_F8, 0, true), RecordKey::Pass);
        assert_eq!(
            osd_key(WM_SYSKEYDOWN, VK_RETURN, ALT_HELD, false),
            OsdKey::Pass
        );
        assert_eq!(osd_key(WM_SYSCHAR, VK_F8, 0, false), OsdKey::Pass);
        assert_eq!(osd_key(0x0020, VK_F8, 0, false), OsdKey::Pass); // WM_SETCURSOR
        // Alt+Enter is not touched by F8's rules, nor F8 by Alt+Enter's.
        assert_eq!(alt_enter(WM_SYSKEYDOWN, VK_F8, ALT_HELD), AltEnter::Pass);
    }

    #[test]
    fn borderless_drops_the_frame_and_framed_puts_it_back() {
        const WS_VISIBLE: u32 = 0x1000_0000;
        let style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
        let ex = 0x0100 | 0x0008; // window edge, topmost
        let (s, e) = borderless_style(style, ex);
        assert_eq!(s, WS_POPUP | WS_VISIBLE);
        assert_eq!(e, 0x0008);
        assert_eq!(borderless_style(s, e), (s, e));
        assert_eq!(framed_style(s), WS_OVERLAPPEDWINDOW | WS_VISIBLE);
        assert_eq!(framed_style(WS_POPUP), WS_OVERLAPPEDWINDOW);
    }

    #[test]
    fn window_rects() {
        let mon = [0, 0, 1920, 1080];
        assert!(covers(mon, mon));
        assert!(covers([-8, -8, 1928, 1088], mon));
        assert!(!covers([0, 0, 1600, 900], mon));
        // 1080p work area (taskbar 40): 1600x900 fits in 80%? 1536x832 does.
        let work = [0, 0, 1920, 1040];
        assert_eq!(framed_client(work), (1479, 832));
        assert_eq!(framed_client([0, 0, 2560, 1400]), (1600, 900));
        assert_eq!(centred(work, 1600, 900), [160, 70, 1760, 970]);
        assert_eq!(fit_into(3840, 2160, 1904, 1001), (1779, 1001));
        assert_eq!(fit_into(1280, 720, 1904, 1001), (1280, 720));
        assert_eq!(fit_into(-1, 0, 100, 100), (-1, 0));
    }
}
