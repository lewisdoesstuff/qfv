//! gameinput's raw input. A message-only window on the poll thread gets
//! `WM_INPUT` for:
//! - the keyboard: a key going down or up wakes the poll at once, and the
//!   keys are read then (so a press is at most about a millisecond old when
//!   the title reads it, and the 241-key sweep does not run every poll);
//! - the mouse, while mouse look has it: its counts turn the right stick.
//!
//! **Mouse look** (`VICTORY_MNK`): a left click in the client area of a
//! window of ours captures the mouse. The cursor is hidden and centre-locked
//! (`ClipCursor` to 1x1, so relative counts never stall at the screen's
//! edge) and the mouse drives the right stick; left button = right trigger,
//! right button = left trigger, middle button = right stick click. The
//! mouse is let go on focus loss (Alt+Tab), F10, Alt+Enter, a real pad being
//! used (it takes over), and the title's end; a new click captures again.
//! `VICTORY_MNK=auto` (default: on unless `VICTORY_BENCH` runs a route),
//! `=0` off, `=1` on. `VICTORY_MOUSE_SENS` (1.0), `VICTORY_MOUSE_INVERT_Y=1`.
//! A bench route's pad always wins: no look is applied while it runs.
//! With a `bindings.ini` ([`super::mnk`]) the buttons (all five), the wheel
//! and the keyboard are bound as the file says, and its `Sensitivity` sets
//! the look; without one the buttons are the ones above.
//!
//! The look curve (velocity filter and radial dead-zone clear), the centre
//! lock and the release rules are derived from LarpCity `larp`,
//! `crates/larp-hle/src/modules/gameinput/mouse.rs` (commit 323edde:
//! `smooth_mouse_stick`, `clip_cursor_to_client_center`, the capture and
//! release rules), GPL-3.0-or-later. A small subset: no map mouse or menus.

use super::{PadState, RIGHT_STICK};

/// `VICTORY_MNK`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mnk {
    Off,
    Auto,
    On,
}

pub(super) fn mnk_mode(value: Option<&str>) -> Mnk {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "pad") => Mnk::Off,
        Some("1" | "on" | "mnk") => Mnk::On,
        _ => Mnk::Auto,
    }
}

/// Effective MNK mode combining `VICTORY_MNK` with pre-map mod coexistence
/// signals (`LARP_MNK=0` / `LARP_CONTROLS=pad`). An explicit `VICTORY_MNK=1`
/// still wins; under `Auto`, a pre-map mod disabling MNK stands QFV down.
pub(super) fn effective_mnk_mode(
    victory_mnk: Option<&str>,
    larp_mnk: Option<&str>,
    larp_controls: Option<&str>,
) -> Mnk {
    let mode = mnk_mode(victory_mnk);
    if mode != Mnk::Auto {
        return mode;
    }
    if larp_mnk.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "pad"
        )
    }) || larp_controls.is_some_and(|v| v.trim().eq_ignore_ascii_case("pad"))
    {
        return Mnk::Off;
    }
    Mnk::Auto
}

/// Whether mouse look runs: `auto` stays out of the way of a bench route.
pub(super) fn mnk_wanted(mode: Mnk, bench: bool) -> bool {
    match mode {
        Mnk::Off => false,
        Mnk::On => true,
        Mnk::Auto => !bench,
    }
}

/// What the mouse adds to a pad this poll.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Look {
    pub right_x: f32,
    pub right_y: f32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub buttons: u32,
    /// The mouse buttons held (bits [`LEFT`] to [`X2`]), for the bindings.
    pub held: u32,
    /// The wheel's pseudo key pressed now (`mnk::WHEEL_UP`, `WHEEL_DOWN`).
    pub wheel: Option<u8>,
}

/// Mouse buttons held (bits).
pub(super) const LEFT: u32 = 1;
pub(super) const RIGHT: u32 = 2;
pub(super) const MIDDLE: u32 = 4;
/// The side buttons (Mouse4 and Mouse5 in the bindings).
pub(super) const X1: u32 = 8;
pub(super) const X2: u32 = 16;

/// The bit of the mouse button with virtual-key code `vk` (1 left, 2 right,
/// 4 middle, 5 and 6 the side buttons).
pub(super) fn bit_of_key(vk: u8) -> Option<u32> {
    match vk {
        1 => Some(LEFT),
        2 => Some(RIGHT),
        4 => Some(MIDDLE),
        5 => Some(X1),
        6 => Some(X2),
        _ => None,
    }
}

impl Look {
    pub(super) fn new(stick: (f32, f32), held: u32) -> Look {
        let on = |b: u32| if held & b != 0 { 1.0 } else { 0.0 };
        Look {
            right_x: stick.0,
            right_y: stick.1,
            right_trigger: on(LEFT),
            left_trigger: on(RIGHT),
            buttons: if held & MIDDLE != 0 { RIGHT_STICK } else { 0 },
            held,
            wheel: None,
        }
    }

    /// Whether the mouse holds `vk` at this poll: a button's key code, or
    /// a wheel notch's pseudo key.
    pub(super) fn holds(&self, vk: u8) -> bool {
        match vk {
            super::mnk::WHEEL_UP | super::mnk::WHEEL_DOWN => self.wheel == Some(vk),
            _ => bit_of_key(vk).is_some_and(|bit| self.held & bit != 0),
        }
    }
}

/// The mouse over a pad: the right stick where the mouse moves it, the
/// triggers and buttons it holds.
pub(super) fn look_overlay(pad: &mut PadState, look: Look) {
    if look.right_x != 0.0 || look.right_y != 0.0 {
        pad.right_x = look.right_x;
        pad.right_y = look.right_y;
    }
    pad.left_trigger = pad.left_trigger.max(look.left_trigger);
    pad.right_trigger = pad.right_trigger.max(look.right_trigger);
    pad.buttons |= look.buttons;
}

/// A raw mouse packet's button flags (`usButtonFlags`) over the buttons held.
pub(super) fn fold_buttons(held: u32, flags: u16) -> u32 {
    let flags = u32::from(flags);
    // (down, up) flag bits: left, right, middle, side 1, side 2.
    [
        (0x1, 0x2, LEFT),
        (0x4, 0x8, RIGHT),
        (0x10, 0x20, MIDDLE),
        (0x40, 0x80, X1),
        (0x100, 0x200, X2),
    ]
    .iter()
    .fold(held, |h, &(down, up, bit)| {
        if flags & down != 0 {
            h | bit
        } else if flags & up != 0 {
            h & !bit
        } else {
            h
        }
    })
}

/// A real pad being used (it takes the look back from the mouse).
pub(super) fn deliberate(pad: &PadState) -> bool {
    pad.buttons != 0
        || pad.left_trigger > 0.3
        || pad.right_trigger > 0.3
        || pad.left_x.hypot(pad.left_y) > 0.5
        || pad.right_x.hypot(pad.right_y) > 0.5
}

/// The look's velocity filter.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LookFilter {
    vx: f32,
    vy: f32,
    /// Seconds since the last count.
    still: f32,
}

/// Mouse counts `dx`, `dy` over `dt` seconds to a right stick: smoothed
/// (~20 ms), `sens` 1.0 = about 800 counts a second to full deflection,
/// back to centre 40 ms after the mouse stops, and the title's ~0.24 stick
/// dead zone cleared radially (the angle kept). Derived from `larp`'s
/// `smooth_mouse_stick` (GPL-3.0-or-later).
pub(super) fn look_stick(
    f: &mut LookFilter,
    dx: i32,
    dy: i32,
    dt: f32,
    sens: f32,
    invert_y: bool,
) -> (f32, f32) {
    let dt = dt.clamp(0.001, 0.05);
    if dx != 0 || dy != 0 {
        f.still = 0.0;
    } else {
        f.still += dt;
    }
    if f.still >= 0.040 {
        f.vx = 0.0;
        f.vy = 0.0;
        return (0.0, 0.0);
    }
    let weight = 1.0 - (-dt / 0.020).exp();
    let scale = sens * 0.00125 / dt;
    // Mouse down (positive counts) is stick down (negative), unless inverted.
    let y_sign = if invert_y { 1.0 } else { -1.0 };
    f.vx += weight * (dx as f32 * scale - f.vx);
    f.vy += weight * (dy as f32 * y_sign * scale - f.vy);
    let length = f.vx.hypot(f.vy);
    if length <= 0.001 {
        return (0.0, 0.0);
    }
    let gain = (0.24 + 0.76 * length.min(1.0)) / length;
    (
        (f.vx * gain).clamp(-1.0, 1.0),
        (f.vy * gain).clamp(-1.0, 1.0),
    )
}

#[cfg(windows)]
pub(super) use os::{
    Capture, Raw, release_now, set_enabled_override, take_key_event, take_raw_key_downs, wanted,
};

#[cfg(windows)]
mod os {
    use std::sync::OnceLock;
    use std::sync::atomic::{
        AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed,
    };
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F10, VK_LBUTTON};
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
        RIDEV_INPUTSINK, RIDEV_REMOVE, RIM_TYPEKEYBOARD, RIM_TYPEMOUSE, RegisterRawInputDevices,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    use windows_sys::core::w;

    use super::super::mnk::Wheel;
    use super::*;

    /// A key went down or up since the poll last looked.
    static KEY_EVENT: AtomicBool = AtomicBool::new(false);
    /// Raw keyboard key-down bitmask (256 virtual-key bits) since the poll last
    /// looked, so ultra-short synthetic taps (e.g. `pynput` press+release with
    /// 0 ms hold) are never missed by `GetAsyncKeyState` polling.
    static RAW_KEY_DOWNS: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    /// F10 went down (lets the mouse go).
    static F10: AtomicBool = AtomicBool::new(false);
    /// Another thread asks the mouse to be let go (Alt+Enter).
    static RELEASE: AtomicBool = AtomicBool::new(false);
    /// The mouse is captured: raw counts and buttons are kept.
    static CAPTURED: AtomicBool = AtomicBool::new(false);
    static RAW_DX: AtomicI32 = AtomicI32::new(0);
    static RAW_DY: AtomicI32 = AtomicI32::new(0);
    static RAW_BUTTONS: AtomicU32 = AtomicU32::new(0);
    /// The wheel's counts since the poll last looked (`WHEEL_DELTA` a notch).
    static RAW_WHEEL: AtomicI32 = AtomicI32::new(0);
    /// `usButtonFlags` bit: `usButtonData` holds a wheel delta (a signed word).
    const RI_MOUSE_WHEEL: u16 = 0x0400;
    /// The message-only window raw input goes to (0 before it is made).
    static RAW_HWND: AtomicUsize = AtomicUsize::new(0);

    /// Whether a key went down or up since the last call.
    pub(in super::super) fn take_key_event() -> bool {
        KEY_EVENT.swap(false, Relaxed)
    }

    /// Takes and clears the 256-bit mask of virtual keys that saw a raw
    /// key-down event since the last call.
    pub(in super::super) fn take_raw_key_downs() -> [u64; 4] {
        [
            RAW_KEY_DOWNS[0].swap(0, Relaxed),
            RAW_KEY_DOWNS[1].swap(0, Relaxed),
            RAW_KEY_DOWNS[2].swap(0, Relaxed),
            RAW_KEY_DOWNS[3].swap(0, Relaxed),
        ]
    }

    /// Asks the poll to let the mouse go (from any thread).
    pub(in super::super) fn request_release() {
        RELEASE.store(true, Relaxed);
    }

    /// Lets the cursor go now, from any thread (the title is ending).
    pub(in super::super) fn release_now() {
        if CAPTURED.swap(false, Relaxed) {
            super::super::super::mouselook::set_captured(false);
            // SAFETY: plain calls; a null rectangle frees the cursor.
            unsafe { wm::ClipCursor(std::ptr::null()) };
            victory_gpu::window_mode::set_cursor_hidden(false);
        }
    }

    /// 0 = unset, 1 = stood down by pre-map input mod, 2 = forced on.
    static ENABLED_OVERRIDE: AtomicU8 = AtomicU8::new(0);

    /// Overrides mouse look capture (used by the mod loader when a pre-map
    /// input mod like `native_input.dll` owns raw mouse / `ClipCursor`).
    pub(in super::super) fn set_enabled_override(on: Option<bool>) {
        ENABLED_OVERRIDE.store(
            match on {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            },
            Relaxed,
        );
    }

    /// Whether mouse look runs (`VICTORY_MNK`, [`mnk_wanted`]), overridable
    /// live from the in-game menu and automatically stood down when a pre-map
    /// input mod sets `LARP_MNK=0` / `LARP_CONTROLS=pad` (unless `VICTORY_MNK`
    /// was explicitly forced to `1`).
    pub(in super::super) fn wanted() -> bool {
        let explicit = mnk_mode(std::env::var("VICTORY_MNK").ok().as_deref());
        match ENABLED_OVERRIDE.load(Relaxed) {
            1 if explicit != Mnk::On => return false,
            2 => return true,
            _ => {}
        }
        if let Some(m) = victory_gpu::menu::live_mnk_mode() {
            let mode = match m {
                0 => Mnk::Off,
                2 => Mnk::On,
                _ => Mnk::Auto,
            };
            return mnk_wanted(mode, victory_gpu::bench::on());
        }
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let mode = effective_mnk_mode(
                std::env::var("VICTORY_MNK").ok().as_deref(),
                std::env::var("LARP_MNK").ok().as_deref(),
                std::env::var("LARP_CONTROLS").ok().as_deref(),
            );
            let on = mnk_wanted(mode, victory_gpu::bench::on());
            if on {
                victory_gpu::window_mode::on_toggle(request_release);
            }
            tracing::info!(?mode, on, "VICTORY_MNK: mouse look");
            on
        })
    }

    /// `VICTORY_MOUSE_SENS`, else the bindings' `Sensitivity`, else 1.0,
    /// overridable live from the in-game menu.
    fn sens() -> f32 {
        if let Some(s) = victory_gpu::menu::live_mouse_sens() {
            return s.clamp(0.05, 20.0);
        }
        static S: OnceLock<f32> = OnceLock::new();
        *S.get_or_init(|| {
            let init = std::env::var("VICTORY_MOUSE_SENS")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|s| s.is_finite())
                .or_else(|| {
                    super::super::mnk::active()
                        .and_then(|b| b.sensitivity)
                        .map(|s| s * super::super::mnk::SENSITIVITY_UNIT)
                })
                .map_or(1.0, |s| s.clamp(0.05, 20.0));
            victory_gpu::menu::set_default_mouse_sens(init);
            init
        })
    }

    fn invert_y() -> bool {
        if let Some(inv) = victory_gpu::menu::live_mouse_invert_y() {
            return inv;
        }
        static I: OnceLock<bool> = OnceLock::new();
        *I.get_or_init(|| std::env::var_os("VICTORY_MOUSE_INVERT_Y").is_some_and(|v| v == "1"))
    }

    extern "system" fn raw_proc(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_INPUT {
            read(lparam);
        }
        // SAFETY: the default handling (for WM_INPUT, the system's cleanup).
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    fn read(lparam: LPARAM) {
        // SAFETY: zeroed is a valid RAWINPUT.
        let mut raw: RAWINPUT = unsafe { std::mem::zeroed() };
        let mut size = size_of::<RAWINPUT>() as u32;
        // SAFETY: the packet of this WM_INPUT, into `raw` (its size given).
        let got = unsafe {
            GetRawInputData(
                lparam as HRAWINPUT,
                RID_INPUT,
                (&raw mut raw).cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if got == u32::MAX || got == 0 {
            return;
        }
        match raw.header.dwType {
            RIM_TYPEKEYBOARD => {
                // SAFETY: a keyboard packet.
                let k = unsafe { raw.data.keyboard };
                KEY_EVENT.store(true, Relaxed);
                if u32::from(k.Flags) & wm::RI_KEY_BREAK == 0 {
                    if k.VKey == VK_F10 {
                        F10.store(true, Relaxed);
                    }
                    if k.VKey < 256 {
                        let vk = usize::from(k.VKey);
                        RAW_KEY_DOWNS[vk / 64].fetch_or(1u64 << (vk % 64), Relaxed);
                    }
                }
            }
            RIM_TYPEMOUSE if CAPTURED.load(Relaxed) => {
                // SAFETY: a mouse packet.
                let m = unsafe { raw.data.mouse };
                // Relative counts only (a tablet's absolute ones are not look).
                if m.usFlags & windows_sys::Win32::UI::Input::MOUSE_MOVE_ABSOLUTE == 0 {
                    let lx = m.lLastX;
                    let ly = m.lLastY;
                    RAW_DX.fetch_add(lx, Relaxed);
                    RAW_DY.fetch_add(ly, Relaxed);
                    // Deliberate mouse motion (>= 48 raw counts) switches active
                    // device back to KB/M without desk vibration stealing focus.
                    static MOTION_SUM: AtomicI32 = AtomicI32::new(0);
                    let step = lx.abs().saturating_add(ly.abs());
                    if step > 0 && MOTION_SUM.fetch_add(step, Relaxed) + step >= 48 {
                        MOTION_SUM.store(0, Relaxed);
                        victory_core::pad::note_keyboard_mouse();
                    }
                }
                // SAFETY: the button half of the union, as the system fills it.
                let flags = unsafe { m.Anonymous.Anonymous.usButtonFlags };
                if flags != 0 {
                    let held = RAW_BUTTONS.load(Relaxed);
                    RAW_BUTTONS.store(fold_buttons(held, flags), Relaxed);
                    victory_core::pad::note_keyboard_mouse();
                }
                if flags & RI_MOUSE_WHEEL != 0 {
                    // SAFETY: the button half of the union, as above; the
                    // wheel's delta is its signed data word.
                    let delta = unsafe { m.Anonymous.Anonymous.usButtonData } as i16;
                    RAW_WHEEL.fetch_add(i32::from(delta), Relaxed);
                }
            }
            _ => {}
        }
    }

    /// The poll thread's message-only window and its high-resolution timer.
    pub(in super::super) struct Raw {
        _hwnd: HWND,
        timer: HANDLE,
    }

    impl Raw {
        /// Made on the poll thread, which then waits with [`Raw::wait`].
        /// The keyboard is registered at once (key wake-ups); the mouse only
        /// while it is captured. `None` if the window cannot be made.
        pub(in super::super) fn new() -> Option<Raw> {
            let class = w!("victory-gameinput");
            // SAFETY: registers our class (again is harmless) and makes a
            // message-only window of it on this thread; plain queries.
            unsafe {
                let instance = GetModuleHandleW(std::ptr::null());
                let wc = wm::WNDCLASSEXW {
                    cbSize: size_of::<wm::WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(raw_proc),
                    hInstance: instance,
                    lpszClassName: class,
                    ..Default::default()
                };
                wm::RegisterClassExW(&wc);
                let hwnd = wm::CreateWindowExW(
                    0,
                    class,
                    std::ptr::null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    wm::HWND_MESSAGE,
                    std::ptr::null_mut(),
                    instance,
                    std::ptr::null(),
                );
                if hwnd.is_null() {
                    tracing::warn!(
                        "gameinput: no raw input window; keys are swept on the clock only"
                    );
                    return None;
                }
                if !register(1, 6, RIDEV_INPUTSINK, hwnd) {
                    tracing::warn!(
                        "gameinput: raw keyboard not registered; keys are swept on the clock only"
                    );
                }
                let timer = CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    0x1F_0003,
                );
                RAW_HWND.store(hwnd as usize, Relaxed);
                Some(Raw { _hwnd: hwnd, timer })
            }
        }

        /// Handles raw input until `until`, or (with `keys`) until a key
        /// goes down or up.
        pub(in super::super) fn wait(&self, until: Instant, keys: bool) {
            loop {
                let now = Instant::now();
                if now >= until {
                    return;
                }
                let left = until - now;
                // A high-resolution timer when we have one (a millisecond
                // wait is a millisecond); else the message wait's own.
                let due = -((left.as_nanos() / 100) as i64).max(1);
                // SAFETY: our timer; no completion routine.
                let timed = !self.timer.is_null()
                    && unsafe { SetWaitableTimer(self.timer, &due, 0, None, std::ptr::null(), 0) }
                        != 0;
                let (n, ms) = if timed {
                    (1, INFINITE)
                } else {
                    (0, left.as_millis().max(1) as u32)
                };
                // SAFETY: waits on our timer (or none) and this thread's
                // messages; then drains them to our window procedure.
                unsafe {
                    wm::MsgWaitForMultipleObjectsEx(
                        n,
                        &self.timer,
                        ms,
                        wm::QS_ALLINPUT,
                        wm::MWMO_INPUTAVAILABLE,
                    );
                    let mut msg: wm::MSG = std::mem::zeroed();
                    while wm::PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, wm::PM_REMOVE) != 0
                    {
                        wm::DispatchMessageW(&msg);
                    }
                }
                if keys && KEY_EVENT.load(Relaxed) {
                    return;
                }
            }
        }
    }

    // SAFETY: the handles are only used on the poll thread that made them;
    // `Raw` moves there once, inside the thread's closure.
    unsafe impl Send for Raw {}

    fn register(page: u16, usage: u16, flags: u32, target: HWND) -> bool {
        let device = RAWINPUTDEVICE {
            usUsagePage: page,
            usUsage: usage,
            dwFlags: flags,
            hwndTarget: target,
        };
        // SAFETY: one device, its size given.
        unsafe { RegisterRawInputDevices(&device, 1, size_of::<RAWINPUTDEVICE>() as u32) != 0 }
    }

    /// The centre of `hwnd`'s client area on the screen.
    fn centre(hwnd: HWND) -> Option<POINT> {
        let mut rc = RECT::default();
        // SAFETY: plain queries into locals.
        unsafe {
            if wm::GetClientRect(hwnd, &mut rc) == 0 || rc.right <= 0 || rc.bottom <= 0 {
                return None;
            }
            let mut p = POINT {
                x: rc.right / 2,
                y: rc.bottom / 2,
            };
            (ClientToScreen(hwnd, &mut p) != 0).then_some(p)
        }
    }

    /// The cursor is over `hwnd`'s client area (and `hwnd` is what is there).
    fn in_client(hwnd: HWND) -> bool {
        let mut p = POINT::default();
        let mut rc = RECT::default();
        let mut origin = POINT::default();
        // SAFETY: plain queries into locals.
        unsafe {
            if wm::GetCursorPos(&mut p) == 0
                || wm::WindowFromPoint(p) != hwnd
                || wm::GetClientRect(hwnd, &mut rc) == 0
                || ClientToScreen(hwnd, &mut origin) == 0
            {
                return false;
            }
        }
        let (x, y) = (p.x - origin.x, p.y - origin.y);
        x >= 0 && y >= 0 && x < rc.right && y < rc.bottom
    }

    /// Pins the cursor at `p` (a 1x1 clip).
    fn pin(p: POINT) {
        let clip = RECT {
            left: p.x,
            top: p.y,
            right: p.x + 1,
            bottom: p.y + 1,
        };
        // SAFETY: plain calls with a local rectangle.
        unsafe {
            wm::SetCursorPos(p.x, p.y);
            wm::ClipCursor(&clip);
        }
    }

    /// Mouse look's state, kept by the host source (poll thread).
    #[derive(Default)]
    pub(in super::super) struct Capture {
        /// The captured window (0: not captured).
        hwnd: usize,
        centre: Option<(i32, i32)>,
        checked: Option<Instant>,
        last: Option<Instant>,
        filter: LookFilter,
        /// The left button was down at the last look (a capture needs a
        /// new click).
        was_down: bool,
        /// The wheel's notches, played as presses ([`Wheel`]).
        wheel: Wheel,
    }

    /// Milliseconds since the first look, the wheel's clock.
    fn clock() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    /// How often a captured window's centre is looked at again (moved or
    /// resized).
    const RECHECK: Duration = Duration::from_millis(250);

    impl Capture {
        /// One poll: `foreground` is our foreground window (0 when it is
        /// not ours), `pad_used` whether a real pad was used. The look to
        /// apply while captured.
        pub(in super::super) fn poll(&mut self, foreground: usize, pad_used: bool) -> Option<Look> {
            let f10 = F10.swap(false, Relaxed);
            let asked = RELEASE.swap(false, Relaxed);
            let menu_open = victory_gpu::menu::is_open();
            if self.hwnd != 0 {
                let why = if menu_open {
                    Some("in-game menu")
                } else if foreground != self.hwnd {
                    Some("focus lost")
                } else if f10 {
                    Some("F10")
                } else if asked {
                    Some("Alt+Enter")
                } else if pad_used {
                    Some("a pad was used")
                } else {
                    None
                };
                if let Some(why) = why {
                    self.release(why);
                    return None;
                }
                let now = Instant::now();
                if self
                    .checked
                    .is_none_or(|t| now.duration_since(t) >= RECHECK)
                {
                    self.checked = Some(now);
                    let c = centre(self.hwnd as HWND);
                    let c = c.map(|p| (p.x, p.y));
                    if c != self.centre {
                        if let Some((x, y)) = c {
                            pin(POINT { x, y });
                        }
                        self.centre = c;
                    }
                }
                let (dx, dy) = (RAW_DX.swap(0, Relaxed), RAW_DY.swap(0, Relaxed));
                let dt = self
                    .last
                    .replace(now)
                    .map_or(0.001, |t| now.duration_since(t).as_secs_f32());
                let direct = super::super::super::mouselook::hook_installed()
                    && super::super::super::mouselook::enabled()
                    && !victory_gpu::bench::on();
                let stick = if direct {
                    super::super::super::mouselook::feed_raw_delta(dx, dy);
                    super::super::super::mouselook::take_wheel_stick().unwrap_or((0.0, 0.0))
                } else {
                    look_stick(&mut self.filter, dx, dy, dt, sens(), invert_y())
                };
                let notches = RAW_WHEEL.swap(0, Relaxed);
                if notches != 0 {
                    self.wheel.scroll(notches);
                }
                let wheel = self.wheel.poll(clock());
                return Some(Look {
                    wheel,
                    ..Look::new(stick, RAW_BUTTONS.load(Relaxed))
                });
            }
            // SAFETY: a plain query.
            let down = foreground != 0 && unsafe { GetAsyncKeyState(i32::from(VK_LBUTTON)) } < 0;
            let click = down && !self.was_down;
            self.was_down = down;
            if !menu_open && click && !pad_used && in_client(foreground as HWND) {
                self.capture(foreground);
            }
            None
        }

        fn capture(&mut self, hwnd: usize) {
            let target = RAW_HWND.load(Relaxed);
            if target == 0 {
                return;
            }
            let Some(c) = centre(hwnd as HWND) else {
                return;
            };
            if !register(1, 2, RIDEV_INPUTSINK, target as HWND) {
                tracing::warn!("mouse look: raw mouse not registered; not captured");
                return;
            }
            RAW_DX.store(0, Relaxed);
            RAW_DY.store(0, Relaxed);
            RAW_WHEEL.store(0, Relaxed);
            // The capturing click came before the registration: it is not
            // a trigger pull.
            RAW_BUTTONS.store(0, Relaxed);
            CAPTURED.store(true, Relaxed);
            super::super::super::mouselook::set_captured(true);
            pin(c);
            victory_gpu::window_mode::set_cursor_hidden(true);
            *self = Capture {
                hwnd,
                centre: Some((c.x, c.y)),
                checked: Some(Instant::now()),
                was_down: true,
                ..Default::default()
            };
            tracing::info!(
                hwnd = format_args!("{hwnd:#x}"),
                "mouse look: captured (click; F10, Alt+Tab or Alt+Enter lets go)"
            );
        }

        fn release(&mut self, why: &str) {
            CAPTURED.store(false, Relaxed);
            super::super::super::mouselook::set_captured(false);
            register(1, 2, RIDEV_REMOVE, std::ptr::null_mut());
            // SAFETY: a null rectangle frees the cursor.
            unsafe { wm::ClipCursor(std::ptr::null()) };
            victory_gpu::window_mode::set_cursor_hidden(false);
            RAW_DX.store(0, Relaxed);
            RAW_DY.store(0, Relaxed);
            RAW_WHEEL.store(0, Relaxed);
            RAW_BUTTONS.store(0, Relaxed);
            *self = Capture {
                // A button still held does not capture again at once.
                was_down: true,
                ..Default::default()
            };
            tracing::info!("mouse look: let go ({why})");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mnk_modes() {
        assert_eq!(mnk_mode(None), Mnk::Auto);
        assert_eq!(mnk_mode(Some("auto")), Mnk::Auto);
        assert_eq!(mnk_mode(Some(" 0 ")), Mnk::Off);
        assert_eq!(mnk_mode(Some("1")), Mnk::On);
        assert!(mnk_wanted(Mnk::Auto, false));
        assert!(
            !mnk_wanted(Mnk::Auto, true),
            "auto stays off under a bench route"
        );
        assert!(mnk_wanted(Mnk::On, true));
        assert!(!mnk_wanted(Mnk::Off, false));
        // Pre-map input mod coexistence (`LARP_MNK=0` / `LARP_CONTROLS=pad`).
        assert_eq!(effective_mnk_mode(None, Some("0"), None), Mnk::Off);
        assert_eq!(effective_mnk_mode(Some("auto"), Some("0"), None), Mnk::Off);
        assert_eq!(effective_mnk_mode(None, None, Some("pad")), Mnk::Off);
        assert_eq!(
            effective_mnk_mode(Some("1"), Some("0"), Some("pad")),
            Mnk::On
        );
        assert_eq!(effective_mnk_mode(None, None, None), Mnk::Auto);
    }

    #[test]
    fn buttons_fold_and_map_to_the_pad() {
        let held = fold_buttons(0, 0x1 | 0x10); // left and middle down
        assert_eq!(held, LEFT | MIDDLE);
        let held = fold_buttons(held, 0x2 | 0x4); // left up, right down
        assert_eq!(held, MIDDLE | RIGHT);
        assert_eq!(fold_buttons(held, 0), held);
        // Each button is its own bit: the side ones, and two triggers at once.
        let held = fold_buttons(held, 0x1 | 0x40 | 0x100); // left, side 1, side 2 down
        assert_eq!(held, MIDDLE | RIGHT | LEFT | X1 | X2);
        let held = fold_buttons(held, 0x80 | 0x200 | 0x2); // sides and left up
        assert_eq!(held, MIDDLE | RIGHT);
        let held = fold_buttons(0, 0x1 | 0x4);
        let look = Look::new((0.0, 0.0), held);
        assert_eq!((look.left_trigger, look.right_trigger), (1.0, 1.0));
        assert!(look.holds(1) && look.holds(2) && !look.holds(4) && !look.holds(5));
        assert!(!look.holds(b'W'), "a key is not a mouse button");
        let look = Look::new((0.5, -0.25), RIGHT | MIDDLE);
        assert_eq!(
            (look.left_trigger, look.right_trigger, look.buttons),
            (1.0, 0.0, RIGHT_STICK)
        );
        let mut pad = PadState {
            right_x: 0.1,
            left_trigger: 0.2,
            right_trigger: 0.7,
            ..Default::default()
        };
        look_overlay(&mut pad, look);
        assert_eq!(
            (
                pad.right_x,
                pad.right_y,
                pad.left_trigger,
                pad.right_trigger
            ),
            (0.5, -0.25, 1.0, 0.7)
        );
        // A still mouse leaves the pad's own stick alone.
        let mut pad = PadState {
            right_x: 0.3,
            ..Default::default()
        };
        look_overlay(&mut pad, Look::default());
        assert_eq!(pad.right_x, 0.3);
    }

    #[test]
    fn the_look_stick_clears_the_dead_zone_keeps_the_angle_and_recentres() {
        let mut f = LookFilter::default();
        // A steady 3 counts a millisecond right and 4 down: the stick
        // settles towards (0.6, -0.8) in direction, at full length.
        let mut stick = (0.0, 0.0);
        for _ in 0..200 {
            stick = look_stick(&mut f, 3, 4, 0.001, 1.0, false);
        }
        assert!((stick.0 / stick.1 + 0.75).abs() < 1e-3, "{stick:?}");
        assert!(stick.1 < 0.0, "mouse down is stick down");
        assert!(stick.0.hypot(stick.1) <= 1.0 + 1e-4);
        // A small move is past the dead zone (0.24) at once.
        let mut g = LookFilter::default();
        let small = look_stick(&mut g, 1, 0, 0.001, 1.0, false);
        assert!(small.0 >= 0.24 && small.1 == 0.0, "{small:?}");
        // Inverted Y.
        let mut h = LookFilter::default();
        assert!(look_stick(&mut h, 0, 5, 0.001, 1.0, true).1 > 0.0);
        // Still for a moment: not yet centred (smoothed down).
        let soon = look_stick(&mut f, 0, 0, 0.001, 1.0, false);
        assert!(soon.0 > 0.0, "{soon:?}");
        // Still for over 40 ms: centred.
        for _ in 0..45 {
            look_stick(&mut f, 0, 0, 0.001, 1.0, false);
        }
        assert_eq!(look_stick(&mut f, 0, 0, 0.001, 1.0, false), (0.0, 0.0));
    }

    #[test]
    fn only_a_deliberate_pad_takes_the_look_back() {
        assert!(!deliberate(&PadState {
            right_x: 0.1,
            left_y: -0.2,
            left_trigger: 0.1,
            ..Default::default()
        }));
        assert!(deliberate(&PadState {
            buttons: 4,
            ..Default::default()
        }));
        assert!(deliberate(&PadState {
            right_x: 0.6,
            ..Default::default()
        }));
    }
}
