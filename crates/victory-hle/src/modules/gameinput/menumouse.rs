//! Menu and map mouse state machine.
//!
//! On a menu (`UiMode::Menu`): left click is A, right click is B, the wheel
//! sends D-pad Up/Down pulses, and side buttons send LB/RB. On the map
//! (`UiMode::Map`): dragging with left or middle button past
//! [`DRAG_THRESHOLD_SQ`] pans 1:1 (emitting [`DragStep`]), wheel zooms (or
//! sends trigger pulses if no zoom hook is active), a non-drag left click is
//! A (place waypoint), right click is B, and a non-drag middle click is X.
//!
//! Ported from `proneon/Vertex` (`engine/crates/larp-hle/src/modules/gameinput/menumouse.rs`,
//! GPL-3.0-or-later), originally from Darner (`gameinput.rs`).

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::{A, B, DOWN, LEFT_SHOULDER, PadState, RIGHT_SHOULDER, UP, X};

/// What the mouse is currently driving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UiMode {
    /// Normal gameplay / world (or overlay open / hooks inactive).
    #[default]
    None,
    Menu,
    Map,
}

/// Squared pixel distance before a held press becomes a map drag.
pub const DRAG_THRESHOLD_SQ: i32 = 16;
/// How long a click's virtual button pulse stays asserted.
pub const PULSE: Duration = Duration::from_millis(80);
/// Duration of one wheel notch press and the gap before the next queued notch.
pub const WHEEL_PULSE: Duration = Duration::from_millis(70);
pub const WHEEL_GAP: Duration = Duration::from_millis(40);
/// One standard Windows mouse wheel notch (`WHEEL_DELTA`).
pub const WHEEL_DELTA: i32 = 120;

/// One drag step since the map last consumed drag input.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DragStep {
    pub prev_norm: [f32; 2],
    pub cur_norm: [f32; 2],
    pub dx_px: i32,
    pub dy_px: i32,
}

static CURSOR_X: AtomicU32 = AtomicU32::new(0x3f00_0000); // 0.5f32
static CURSOR_Y: AtomicU32 = AtomicU32::new(0x3f00_0000); // 0.5f32
static HOVER_SEQ: AtomicU64 = AtomicU64::new(0);
static HOVER_TAKEN: AtomicU64 = AtomicU64::new(0);
static MAP_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static ZOOM_WHEEL: AtomicI32 = AtomicI32::new(0);
static DRAG: Mutex<Option<DragStep>> = Mutex::new(None);

fn lock<T>(m: &'static Mutex<T>) -> MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Normalizes client-area pixel coordinates `(x, y)` into `0.0..=1.0`.
#[must_use]
pub fn norm_at(x: i32, y: i32, size: (i32, i32)) -> [f32; 2] {
    if size.0 <= 0 || size.1 <= 0 {
        return [0.5, 0.5];
    }
    [
        (x as f32 / size.0 as f32).clamp(0.0, 1.0),
        (y as f32 / size.1 as f32).clamp(0.0, 1.0),
    ]
}

/// Current cursor position normalized to the client area (`0.0..=1.0`).
#[must_use]
pub fn cursor_norm() -> [f32; 2] {
    [
        f32::from_bits(CURSOR_X.load(Ordering::Relaxed)),
        f32::from_bits(CURSOR_Y.load(Ordering::Relaxed)),
    ]
}

/// Returns the cursor position if it moved since the menu last polled it.
#[must_use]
pub fn take_hover_if_moved() -> Option<[f32; 2]> {
    let seq = HOVER_SEQ.load(Ordering::Acquire);
    (HOVER_TAKEN.swap(seq, Ordering::AcqRel) != seq).then(cursor_norm)
}

#[must_use]
pub fn map_cursor_active() -> bool {
    MAP_CURSOR_ACTIVE.load(Ordering::Relaxed)
}

pub fn set_map_cursor_active(on: bool) {
    MAP_CURSOR_ACTIVE.store(on, Ordering::Relaxed);
}

/// Accumulated wheel delta on the map since the last consume (positive: zoom in).
#[must_use]
pub fn take_zoom_wheel() -> i32 {
    ZOOM_WHEEL.swap(0, Ordering::AcqRel)
}

/// Accumulated drag step since the map last consumed it.
#[must_use]
pub fn take_drag() -> Option<DragStep> {
    lock(&DRAG).take()
}

fn clear_map_inputs() {
    ZOOM_WHEEL.store(0, Ordering::Relaxed);
    *lock(&DRAG) = None;
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Held {
    pub(super) down: bool,
    pub(super) origin: (i32, i32),
    pub(super) last: (i32, i32),
    pub(super) origin_norm: [f32; 2],
    pub(super) last_norm: [f32; 2],
    pub(super) dragged: bool,
}

impl Default for Held {
    fn default() -> Self {
        Self {
            down: false,
            origin: (0, 0),
            last: (0, 0),
            origin_norm: [0.5; 2],
            last_norm: [0.5; 2],
            dragged: false,
        }
    }
}

impl Held {
    pub(super) fn press(&mut self, at: (i32, i32), norm: [f32; 2]) {
        *self = Held {
            down: true,
            origin: at,
            last: at,
            origin_norm: norm,
            last_norm: norm,
            dragged: false,
        };
    }

    /// Returns `((dx, dy), prev_norm)` once movement exceeds [`DRAG_THRESHOLD_SQ`].
    pub(super) fn moved(
        &mut self,
        at: (i32, i32),
        norm: [f32; 2],
    ) -> Option<((i32, i32), [f32; 2])> {
        if !self.down {
            return None;
        }
        let from = if self.dragged {
            (self.last, self.last_norm)
        } else {
            let (dx, dy) = (at.0 - self.origin.0, at.1 - self.origin.1);
            if dx * dx + dy * dy < DRAG_THRESHOLD_SQ {
                return None;
            }
            self.dragged = true;
            (self.origin, self.origin_norm)
        };
        self.last = at;
        self.last_norm = norm;
        Some(((at.0 - from.0.0, at.1 - from.0.1), from.1))
    }
}

/// Pure, deterministic state machine for menu/map mouse input.
#[derive(Debug, Default)]
pub(super) struct UiState {
    pub(super) mode: UiMode,
    pub(super) lmb: Held,
    pub(super) mmb: Held,
    pub(super) rmb: bool,
    pub(super) xb1: bool,
    pub(super) xb2: bool,
    pub(super) pulses: Vec<(u32, Instant)>,
    pub(super) wheel_steps: i32,
    pub(super) wheel_rest: i32,
    pub(super) wheel_now: Option<(bool, Instant)>,
    pub(super) wheel_free_at: Option<Instant>,
}

impl UiState {
    pub(super) fn pulse_at(&mut self, button: u32, now: Instant) {
        self.pulses.retain(|(b, _)| *b != button);
        self.pulses.push((button, now));
    }

    /// Switches mode cleanly so buttons held across a transition never trigger
    /// unintended clicks in the new mode.
    pub(super) fn sync(&mut self, mode: UiMode) -> bool {
        if self.mode != mode {
            *self = Self {
                mode,
                ..Default::default()
            };
            true
        } else {
            false
        }
    }

    /// Queues wheel delta into discrete notch pulses (clamped to `±16`).
    pub(super) fn queue_wheel(&mut self, delta: i32) {
        self.wheel_rest = self.wheel_rest.saturating_add(delta);
        let notches = self.wheel_rest / WHEEL_DELTA;
        self.wheel_rest %= WHEEL_DELTA;
        self.wheel_steps = (self.wheel_steps + notches).clamp(-16, 16);
    }

    /// Evaluates the virtual gamepad state at `now` for the active `mode`.
    pub(super) fn poll_pad(&mut self, mode: UiMode, buttons_held: u32, now: Instant) -> PadState {
        self.sync(mode);
        if mode == UiMode::None {
            return PadState::default();
        }
        let held = |vk: u32| buttons_held & (1 << vk) != 0;
        if !held(1) {
            self.lmb = Held::default();
        }
        if !held(2) {
            self.rmb = false;
        }
        if !held(4) {
            self.mmb = Held::default();
        }
        if !held(5) {
            self.xb1 = false;
        }
        if !held(6) {
            self.xb2 = false;
        }
        self.pulses
            .retain(|(_, at)| now.duration_since(*at) < PULSE);
        let mut buttons = self.pulses.iter().fold(0, |v, (b, _)| v | b);
        if mode == UiMode::Menu && self.lmb.down {
            buttons |= A;
        }
        if self.rmb {
            buttons |= B;
        }
        if self.xb1 {
            buttons |= LEFT_SHOULDER;
        }
        if self.xb2 {
            buttons |= RIGHT_SHOULDER;
        }
        if let Some((_, since)) = self.wheel_now
            && now.duration_since(since) >= WHEEL_PULSE
        {
            self.wheel_now = None;
            self.wheel_free_at = Some(now + WHEEL_GAP);
        }
        if self.wheel_now.is_none()
            && self.wheel_steps != 0
            && self.wheel_free_at.is_none_or(|t| now >= t)
        {
            let up = self.wheel_steps > 0;
            self.wheel_steps -= if up { 1 } else { -1 };
            self.wheel_now = Some((up, now));
        }
        let mut pad = PadState {
            buttons,
            ..Default::default()
        };
        if let Some((up, _)) = self.wheel_now {
            match mode {
                UiMode::Menu => pad.buttons |= if up { UP } else { DOWN },
                UiMode::Map => {
                    if up {
                        pad.right_trigger = 1.0;
                    } else {
                        pad.left_trigger = 1.0;
                    }
                }
                UiMode::None => {}
            }
        }
        pad
    }
}

static UI: Mutex<UiState> = Mutex::new(UiState {
    mode: UiMode::None,
    lmb: Held {
        down: false,
        origin: (0, 0),
        last: (0, 0),
        origin_norm: [0.5; 2],
        last_norm: [0.5; 2],
        dragged: false,
    },
    mmb: Held {
        down: false,
        origin: (0, 0),
        last: (0, 0),
        origin_norm: [0.5; 2],
        last_norm: [0.5; 2],
        dragged: false,
    },
    rmb: false,
    xb1: false,
    xb2: false,
    pulses: Vec::new(),
    wheel_steps: 0,
    wheel_rest: 0,
    wheel_now: None,
    wheel_free_at: None,
});

#[cfg(windows)]
fn client_size(hwnd: *mut std::ffi::c_void) -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let mut rect = RECT::default();
    // SAFETY: plain query on a window belonging to this process.
    (unsafe { wm::GetClientRect(hwnd, &mut rect) } != 0 && rect.right > 0 && rect.bottom > 0)
        .then_some((rect.right, rect.bottom))
}

/// Feeds a window message while `mode` is `Menu` or `Map`.
/// Returns `true` if the message was consumed.
#[cfg(windows)]
pub(super) fn window_message(
    mode: UiMode,
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
    map_zoom_hooked: bool,
) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let mut ui = lock(&UI);
    if ui.sync(mode) {
        clear_map_inputs();
        if mode != UiMode::Map {
            set_map_cursor_active(false);
        }
    }
    if mode == UiMode::None {
        return false;
    }
    let at = (
        (lparam & 0xffff) as u16 as i16 as i32,
        ((lparam >> 16) & 0xffff) as u16 as i16 as i32,
    );
    let size = client_size(hwnd);
    let norm = size.map_or_else(cursor_norm, |s| norm_at(at.0, at.1, s));
    let place = |norm: [f32; 2]| {
        let moved = cursor_norm() != norm;
        CURSOR_X.store(norm[0].to_bits(), Ordering::Relaxed);
        CURSOR_Y.store(norm[1].to_bits(), Ordering::Relaxed);
        if moved {
            HOVER_SEQ.fetch_add(1, Ordering::AcqRel);
        }
    };
    let now = Instant::now();
    let map = mode == UiMode::Map;
    match message {
        wm::WM_MOUSEMOVE => {
            if size.is_some() {
                place(norm);
            }
            if map {
                set_map_cursor_active(true);
                let step = ui.lmb.moved(at, norm).or_else(|| ui.mmb.moved(at, norm));
                if let Some(((dx, dy), prev)) = step {
                    let mut drag = lock(&DRAG);
                    match drag.as_mut() {
                        Some(s) => {
                            s.cur_norm = norm;
                            s.dx_px = s.dx_px.saturating_add(dx);
                            s.dy_px = s.dy_px.saturating_add(dy);
                        }
                        None => {
                            *drag = Some(DragStep {
                                prev_norm: prev,
                                cur_norm: norm,
                                dx_px: dx,
                                dy_px: dy,
                            });
                        }
                    }
                }
            }
        }
        wm::WM_LBUTTONDOWN => {
            place(norm);
            ui.lmb.press(at, norm);
            if map {
                set_map_cursor_active(true);
            } else {
                ui.pulse_at(A, now);
            }
        }
        wm::WM_LBUTTONUP => {
            let was = std::mem::take(&mut ui.lmb);
            if map && was.down && !was.dragged {
                ui.pulse_at(A, now);
            }
        }
        wm::WM_MBUTTONDOWN if map => {
            place(norm);
            set_map_cursor_active(true);
            ui.mmb.press(at, norm);
        }
        wm::WM_MBUTTONUP if map => {
            let was = std::mem::take(&mut ui.mmb);
            if was.down && !was.dragged {
                ui.pulse_at(X, now);
            }
        }
        wm::WM_MBUTTONDOWN | wm::WM_MBUTTONUP => {}
        wm::WM_RBUTTONDOWN => {
            if map {
                set_map_cursor_active(true);
            }
            ui.rmb = true;
            ui.pulse_at(B, now);
        }
        wm::WM_RBUTTONUP => ui.rmb = false,
        wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP => {
            let down = message == wm::WM_XBUTTONDOWN;
            let (held, button) = if (wparam >> 16) & 0xffff == 2 {
                (&mut ui.xb2, RIGHT_SHOULDER)
            } else {
                (&mut ui.xb1, LEFT_SHOULDER)
            };
            *held = down;
            if down {
                ui.pulse_at(button, now);
            }
        }
        wm::WM_MOUSEWHEEL => {
            let delta = i32::from((wparam >> 16) as u16 as i16);
            if map && map_zoom_hooked {
                set_map_cursor_active(true);
                ZOOM_WHEEL.fetch_add(delta, Ordering::Relaxed);
            } else {
                ui.queue_wheel(delta);
            }
        }
        _ => return false,
    }
    true
}

/// Evaluates the virtual gamepad state produced by menu/map mouse input.
pub(super) fn pad(mode: UiMode, buttons_held: u32) -> PadState {
    let mut ui = lock(&UI);
    let changed = ui.sync(mode);
    if changed {
        clear_map_inputs();
        if mode != UiMode::Map {
            set_map_cursor_active(false);
        }
    }
    ui.poll_pad(mode, buttons_held, Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_at_clamps_and_handles_empty_size() {
        assert_eq!(norm_at(50, 25, (100, 100)), [0.5, 0.25]);
        assert_eq!(norm_at(-10, 200, (100, 100)), [0.0, 1.0]);
        assert_eq!(norm_at(10, 10, (0, 100)), [0.5, 0.5]);
    }

    #[test]
    fn held_drag_respects_threshold_and_tracks_deltas() {
        let mut h = Held::default();
        h.press((100, 100), [0.5, 0.5]);
        // 3^2 + 2^2 = 13 < 16 -> not a drag yet.
        assert!(h.moved((103, 102), [0.51, 0.51]).is_none());
        assert!(!h.dragged);
        // 4^2 + 0^2 = 16 >= 16 -> starts dragging from origin.
        let step = h.moved((104, 100), [0.52, 0.5]).unwrap();
        assert_eq!(step, ((4, 0), [0.5, 0.5]));
        assert!(h.dragged);
        // Next step reports delta from previous point.
        let step2 = h.moved((110, 105), [0.55, 0.525]).unwrap();
        assert_eq!(step2, ((6, 5), [0.52, 0.5]));
    }

    #[test]
    fn click_pulse_and_mode_sync_behave_cleanly() {
        let t0 = Instant::now();
        let mut ui = UiState::default();
        ui.sync(UiMode::Menu);
        ui.pulse_at(A, t0);
        assert_eq!(ui.poll_pad(UiMode::Menu, 0, t0).buttons, A);
        assert_eq!(
            ui.poll_pad(UiMode::Menu, 0, t0 + PULSE - Duration::from_millis(1))
                .buttons,
            A
        );
        assert_eq!(ui.poll_pad(UiMode::Menu, 0, t0 + PULSE).buttons, 0);

        // Switching modes clears held state and pending pulses.
        ui.pulse_at(B, t0);
        assert!(ui.sync(UiMode::Map));
        assert_eq!(ui.poll_pad(UiMode::Map, 0, t0).buttons, 0);
    }

    #[test]
    fn wheel_pulses_with_gap_in_menu_and_triggers_on_map() {
        let t0 = Instant::now();
        let mut ui = UiState::default();
        ui.sync(UiMode::Menu);
        ui.queue_wheel(240); // two up notches
        assert_eq!(ui.poll_pad(UiMode::Menu, 0, t0).buttons, UP);
        assert_eq!(
            ui.poll_pad(UiMode::Menu, 0, t0 + WHEEL_PULSE - Duration::from_millis(1))
                .buttons,
            UP
        );
        // Gap after first notch.
        assert_eq!(ui.poll_pad(UiMode::Menu, 0, t0 + WHEEL_PULSE).buttons, 0);
        // Second notch starts after gap.
        let t2 = t0 + WHEEL_PULSE + WHEEL_GAP;
        assert_eq!(ui.poll_pad(UiMode::Menu, 0, t2).buttons, UP);

        // On the map without zoom hook, wheel drives triggers.
        ui.sync(UiMode::Map);
        ui.queue_wheel(-120);
        let p = ui.poll_pad(UiMode::Map, 0, t2);
        assert_eq!((p.left_trigger, p.right_trigger), (1.0, 0.0));
    }

    #[test]
    fn zoom_wheel_accumulator_round_trips() {
        ZOOM_WHEEL.store(0, Ordering::Relaxed);
        ZOOM_WHEEL.fetch_add(120, Ordering::Relaxed);
        ZOOM_WHEEL.fetch_add(120, Ordering::Relaxed);
        assert_eq!(take_zoom_wheel(), 240);
        assert_eq!(take_zoom_wheel(), 0);
    }
}
