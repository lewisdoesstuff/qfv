//! In-game GTA VI-styled settings menu (`F1` to open/close; `VICTORY_MENU=0`
//! disables it completely).
//!
//! While closed, [`is_open`] is a single relaxed atomic load and [`flip_step`]
//! does nothing (zero CPU or GPU overhead). While open:
//! - `victory-hle` suppresses keyboard, mouse, and gamepad inputs to the title,
//!   releases mouse-look capture so the cursor is free, and feeds gamepad
//!   navigation events to [`feed_gamepad`].
//! - `window_mode::handle` routes `F1` (toggle), keyboard navigation, mouse
//!   hover/click/drag, and scroll wheel to [`handle_window_message`].
//! - [`flip_step`] rasterizes the GTA VI-styled translucent drawer ONLY when
//!   state changes (`version` bumped) and composites it on top of every flip
//!   (both SDR and HDR10, and every DLSS Frame Generation frame).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub(crate) mod canvas;
pub(crate) mod items;
pub(crate) mod persist;
#[cfg(feature = "vk")]
mod vk_surface;

pub use items::{
    RageField, RageLiveHooks, live_mnk_mode, live_mouse_invert_y, live_mouse_sens,
    register_rage_hooks, set_live_mnk_mode, set_live_mouse_invert_y, set_live_mouse_sens,
};

use canvas::{FrameInput, HitMap};
use items::{CachedSettings, Tab};

/// Global fast-path flag checked by `gameinput`, `window_mode`, and `vklist::flip`.
static OPEN: AtomicBool = AtomicBool::new(false);

/// Whether the in-game menu feature is enabled (`VICTORY_MENU`, on unless `=0`).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VICTORY_MENU").is_ok_and(|v| {
            let v = v.trim();
            ["0", "false", "off", "no"]
                .iter()
                .any(|o| v.eq_ignore_ascii_case(o))
        })
    })
}

/// Optional test switch (`VICTORY_MENU_START_OPEN=1`): starts the menu open
/// on the first flip so GPU/runq captures can inspect it automatically.
fn start_open() -> bool {
    static START: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *START.get_or_init(|| {
        enabled()
            && std::env::var("VICTORY_MENU_START_OPEN")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
    })
}

/// True while the in-game menu is open and consuming input.
#[inline]
pub fn is_open() -> bool {
    OPEN.load(Relaxed)
}

/// Records the most recent frame time (in microseconds) for the menu header readout.
pub(crate) fn note_frame_us(us: u32) {
    items::note_frame_us(us);
}

struct State {
    initialized: bool,
    tab: Tab,
    selected: usize,
    scroll: usize,
    hover_tab: Option<Tab>,
    hover_row: Option<usize>,
    dragging_slider: Option<usize>,
    cached: Option<CachedSettings>,
    hits: HitMap,
    version: u64,
    toast: Option<(String, Instant)>,
    last_telemetry_tick: Instant,
    pad: PadNavState,
    #[cfg(feature = "vk")]
    surface: vk_surface::VkMenuSurface,
}

impl State {
    fn new() -> Self {
        Self {
            initialized: false,
            tab: Tab::Upscaling,
            selected: 0,
            scroll: 0,
            hover_tab: None,
            hover_row: None,
            dragging_slider: None,
            cached: None,
            hits: HitMap::default(),
            version: 1,
            toast: None,
            last_telemetry_tick: Instant::now(),
            pad: PadNavState::default(),
            #[cfg(feature = "vk")]
            surface: vk_surface::VkMenuSurface::default(),
        }
    }

    fn cached(&mut self) -> &mut CachedSettings {
        self.cached.get_or_insert_with(CachedSettings::load)
    }

    fn bump(&mut self) {
        self.version = self.version.wrapping_add(1);
    }

    fn set_toast(&mut self, msg: Option<String>) {
        if let Some(m) = msg {
            self.toast = Some((m, Instant::now() + Duration::from_secs(3)));
            self.bump();
        }
    }

    fn clamp_selection(&mut self, len: usize) {
        if len == 0 {
            self.selected = 0;
            self.scroll = 0;
            return;
        }
        self.selected = self.selected.min(len - 1);
        let vis = self.hits.visible_rows.max(6);
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + vis {
            self.scroll = self.selected + 1 - vis;
        }
        let max_scroll = len.saturating_sub(vis);
        self.scroll = self.scroll.min(max_scroll);
    }

    fn set_tab(&mut self, tab: Tab) {
        if self.tab != tab {
            self.tab = tab;
            self.selected = 0;
            self.scroll = 0;
            self.hover_row = None;
            self.dragging_slider = None;
            self.bump();
        }
    }

    fn step_tab(&mut self, delta: i32) {
        let idx = ((self.tab.index() as isize + delta as isize).rem_euclid(Tab::ALL.len() as isize))
            as usize;
        self.set_tab(Tab::from_index(idx));
    }

    fn move_row(&mut self, delta: i32) {
        let len = items::rows_for(self.tab, self.cached()).len();
        if len == 0 {
            return;
        }
        let next = ((self.selected as isize + delta as isize).rem_euclid(len as isize)) as usize;
        self.selected = next;
        self.clamp_selection(len);
        self.bump();
    }

    fn adjust_selected(&mut self, delta: i32, slider_frac: Option<f32>) {
        let tab = self.tab;
        let sel = self.selected;
        let rows = items::rows_for(tab, self.cached());
        let Some(row) = rows.get(sel) else { return };
        let id = row.id;
        let msg = items::adjust(id, delta, slider_frac, self.cached());
        self.set_toast(msg);
        self.bump();
    }

    fn scroll_by(&mut self, lines: i32) {
        let len = items::rows_for(self.tab, self.cached()).len();
        let vis = self.hits.visible_rows.max(6);
        let max_scroll = len.saturating_sub(vis);
        let next = (self.scroll as isize + lines as isize).clamp(0, max_scroll as isize) as usize;
        if next != self.scroll {
            self.scroll = next;
            self.bump();
        }
    }
}

static STATE: std::sync::LazyLock<Mutex<State>> =
    std::sync::LazyLock::new(|| Mutex::new(State::new()));

fn lock_state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Toggles the in-game menu open or closed (`F1`).
pub fn toggle() {
    if !enabled() {
        return;
    }
    let mut s = lock_state();
    let next = !OPEN.load(Relaxed);
    OPEN.store(next, Relaxed);
    if next {
        // Reload persisted values cleanly on open and show the cursor.
        s.cached = Some(CachedSettings::load());
        s.dragging_slider = None;
        s.hover_row = None;
        s.hover_tab = None;
        s.bump();
        crate::window_mode::set_cursor_hidden(false);
        tracing::info!("in-game menu opened (F1)");
    } else {
        s.dragging_slider = None;
        tracing::info!("in-game menu closed");
    }
}

/// Closes the in-game menu if open (`Esc` / `B`).
pub fn close() {
    if OPEN.swap(false, Relaxed) {
        let mut s = lock_state();
        s.dragging_slider = None;
        tracing::info!("in-game menu closed");
    }
}

// ---- Gamepad navigation (called from `victory-hle::modules::gameinput`) ---

// GameInput button bitmasks (matches `victory-hle/src/modules/gameinput.rs`).
const PAD_MENU: u32 = 0x1;
const PAD_A: u32 = 0x4;
const PAD_B: u32 = 0x8;
const PAD_UP: u32 = 0x40;
const PAD_DOWN: u32 = 0x80;
const PAD_LEFT: u32 = 0x100;
const PAD_RIGHT: u32 = 0x200;
const PAD_LB: u32 = 0x400;
const PAD_RB: u32 = 0x800;

#[derive(Default)]
struct PadNavState {
    prev_buttons: u32,
    prev_dir: (i8, i8),
    repeat_at: Option<Instant>,
}

/// Feeds the first connected gamepad's raw reading while the menu is open.
/// Handles edge-triggered D-pad/stick navigation, auto-repeat, A/B, LB/RB.
pub fn feed_gamepad(buttons: u32, left_x: f32, left_y: f32) {
    if !is_open() {
        return;
    }
    let mut s = lock_state();
    let now = Instant::now();
    let prev = s.pad.prev_buttons;
    let pressed = buttons & !prev;
    s.pad.prev_buttons = buttons;

    // Close on B or Menu/Start.
    if pressed & (PAD_B | PAD_MENU) != 0 {
        OPEN.store(false, Relaxed);
        s.dragging_slider = None;
        return;
    }
    if pressed & PAD_LB != 0 {
        s.step_tab(-1);
    }
    if pressed & PAD_RB != 0 {
        s.step_tab(1);
    }
    if pressed & PAD_A != 0 {
        s.adjust_selected(1, None);
    }

    let dx: i8 = if buttons & PAD_LEFT != 0 || left_x < -0.55 {
        -1
    } else if buttons & PAD_RIGHT != 0 || left_x > 0.55 {
        1
    } else {
        0
    };
    let dy: i8 = if buttons & PAD_UP != 0 || left_y > 0.55 {
        -1
    } else if buttons & PAD_DOWN != 0 || left_y < -0.55 {
        1
    } else {
        0
    };

    let dir = (dx, dy);
    let fire = if dir == (0, 0) {
        s.pad.repeat_at = None;
        false
    } else if dir != s.pad.prev_dir {
        s.pad.repeat_at = Some(now + Duration::from_millis(320));
        true
    } else if s.pad.repeat_at.is_some_and(|t| now >= t) {
        s.pad.repeat_at = Some(now + Duration::from_millis(95));
        true
    } else {
        false
    };
    s.pad.prev_dir = dir;

    if fire {
        if dy != 0 {
            s.move_row(i32::from(dy));
        } else if dx != 0 {
            s.adjust_selected(i32::from(dx), None);
        }
    }
}

// ---- Win32 window message routing (called from `window_mode::handle`) -----

#[cfg(windows)]
pub(crate) fn handle_window_message(
    hwnd: isize,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> Option<isize> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        VK_BACK, VK_DOWN, VK_ESCAPE, VK_F1, VK_LEFT, VK_RETURN, VK_RIGHT, VK_SPACE, VK_TAB, VK_UP,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    if !enabled() {
        return None;
    }

    // F1 toggles the menu open/closed regardless of state.
    const REPEAT: isize = 1 << 30;
    if wparam == usize::from(VK_F1) {
        match message {
            wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN => {
                if lparam & REPEAT == 0 {
                    toggle();
                }
                return Some(0);
            }
            wm::WM_KEYUP | wm::WM_SYSKEYUP => return Some(0),
            _ => {}
        }
    }

    if !is_open() {
        return None;
    }

    let client_norm = |lp: isize| -> Option<(f32, f32)> {
        let mut rc = RECT::default();
        // SAFETY: plain query of our own window's client size.
        unsafe {
            if wm::GetClientRect(hwnd as _, &mut rc) == 0 || rc.right <= 0 || rc.bottom <= 0 {
                return None;
            }
        }
        let x = (lp as i32 as i16) as f32;
        let y = ((lp as i32 >> 16) as i16) as f32;
        Some((x / rc.right as f32, y / rc.bottom as f32))
    };

    match message {
        wm::WM_KEYDOWN => {
            let vk = wparam as u16;
            let mut s = lock_state();
            if vk == VK_ESCAPE || vk == VK_BACK {
                drop(s);
                close();
            } else if vk == VK_UP {
                s.move_row(-1);
            } else if vk == VK_DOWN {
                s.move_row(1);
            } else if vk == VK_LEFT {
                s.adjust_selected(-1, None);
            } else if vk == VK_RIGHT || vk == VK_RETURN || vk == VK_SPACE {
                s.adjust_selected(1, None);
            } else if vk == b'Q' as u16 {
                s.step_tab(-1);
            } else if vk == b'E' as u16 || vk == VK_TAB {
                s.step_tab(1);
            }
            Some(0)
        }
        wm::WM_KEYUP | wm::WM_CHAR => Some(0),
        wm::WM_MOUSEMOVE => {
            if let Some((nx, ny)) = client_norm(lparam) {
                let mut s = lock_state();
                if let Some(drag_row) = s.dragging_slider {
                    if let Some(hit) = s.hits.rows.iter().find(|r| r.row_idx == drag_row)
                        && let Some(sl) = hit.slider
                    {
                        let frac = ((nx - sl[0]) / (sl[2] - sl[0]).max(1e-4)).clamp(0.0, 1.0);
                        s.selected = drag_row;
                        s.adjust_selected(0, Some(frac));
                    }
                    return Some(0);
                }
                let ht = s
                    .hits
                    .tabs
                    .iter()
                    .find(|(_, r)| in_rect(nx, ny, *r))
                    .map(|(t, _)| *t);
                let hr = s
                    .hits
                    .rows
                    .iter()
                    .find(|r| in_rect(nx, ny, r.rect))
                    .map(|r| r.row_idx);
                if ht != s.hover_tab || hr != s.hover_row {
                    s.hover_tab = ht;
                    s.hover_row = hr;
                    s.bump();
                }
            }
            Some(0)
        }
        wm::WM_LBUTTONDOWN => {
            if let Some((nx, ny)) = client_norm(lparam) {
                let mut s = lock_state();
                if let Some((tab, _)) = s.hits.tabs.iter().find(|(_, r)| in_rect(nx, ny, *r)) {
                    let tab = *tab;
                    s.set_tab(tab);
                    return Some(0);
                }
                if let Some(hit) = s
                    .hits
                    .rows
                    .iter()
                    .find(|r| in_rect(nx, ny, r.rect))
                    .cloned()
                {
                    s.selected = hit.row_idx;
                    if let Some(sl) = hit.slider
                        && in_rect(nx, ny, sl)
                    {
                        let frac = ((nx - sl[0]) / (sl[2] - sl[0]).max(1e-4)).clamp(0.0, 1.0);
                        s.dragging_slider = Some(hit.row_idx);
                        s.adjust_selected(0, Some(frac));
                    } else if hit.left_arrow.is_some_and(|r| in_rect(nx, ny, r)) {
                        s.adjust_selected(-1, None);
                    } else if hit.right_arrow.is_some_and(|r| in_rect(nx, ny, r)) {
                        s.adjust_selected(1, None);
                    } else {
                        s.adjust_selected(1, None);
                    }
                    return Some(0);
                }
                // Clicking outside the drawer closes the menu cleanly.
                if !in_rect(nx, ny, s.hits.drawer) {
                    drop(s);
                    close();
                }
            }
            Some(0)
        }
        wm::WM_LBUTTONUP => {
            let mut s = lock_state();
            s.dragging_slider = None;
            Some(0)
        }
        wm::WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) as u16) as i16;
            let lines = if delta > 0 { -2 } else { 2 };
            lock_state().scroll_by(lines);
            Some(0)
        }
        _ => None,
    }
}

#[inline]
fn in_rect(x: f32, y: f32, r: [f32; 4]) -> bool {
    x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]
}

// ---- Per-flip Vulkan integration (called from `vklist::flip`) -------------

/// Updates the Vulkan menu overlay plane before a flip.
/// Zero cost when closed (one relaxed atomic load).
#[cfg(feature = "vk")]
pub(crate) fn flip_step(b: &victory_vk::backend::Backend, fallback_extent: ash::vk::Extent2D) {
    if !enabled() {
        return;
    }
    if !OPEN.load(Relaxed) {
        if start_open() {
            let mut s = lock_state();
            if !s.initialized {
                s.initialized = true;
                OPEN.store(true, Relaxed);
                s.cached = Some(CachedSettings::load());
                s.bump();
            } else {
                s.surface.hide(b);
                return;
            }
        } else {
            // Fast path when menu was never opened or already detached.
            let mut s = lock_state();
            s.surface.hide(b);
            return;
        }
    }

    let mut s = lock_state();
    s.initialized = true;
    let now = Instant::now();
    // Clear expired toast and refresh header FPS telemetry at 2 Hz while open.
    if let Some((_, until)) = &s.toast
        && now >= *until
    {
        s.toast = None;
        s.bump();
    }
    if now.duration_since(s.last_telemetry_tick) >= Duration::from_millis(500) {
        s.last_telemetry_tick = now;
        s.bump();
    }

    let extent = b.swapchain_extent().unwrap_or(fallback_extent);
    let tab = s.tab;
    let selected = s.selected;
    let scroll = s.scroll;
    let hover_tab = s.hover_tab;
    let hover_row = s.hover_row;
    let toast = s.toast.as_ref().map(|(m, _)| m.clone());
    let rows = items::rows_for(tab, s.cached());
    let telemetry = items::header_telemetry((extent.width, extent.height));
    let version = s.version;

    let mut new_hits: Option<HitMap> = None;
    s.surface.sync(b, extent, version, |rw, rh, dst| {
        let input = FrameInput {
            tab,
            rows: &rows,
            selected: selected.min(rows.len().saturating_sub(1)),
            scroll,
            hover_tab,
            hover_row,
            telemetry: &telemetry,
            toast: toast.as_deref(),
        };
        new_hits = Some(canvas::render(rw, rh, dst, &input));
    });
    if let Some(h) = new_hits {
        s.hits = h;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_cleanly_at_all_standard_and_ultrawide_resolutions() {
        let cached = CachedSettings::load();
        for (w, h) in [
            (1280u32, 720u32),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (3440, 1440),
        ] {
            let (rw, rh) = vk_surface::render_extent(ash::vk::Extent2D {
                width: w,
                height: h,
            });
            let rows = items::rows_for(Tab::Upscaling, &cached);
            let mut buf = vec![0u8; (rw * rh * 4) as usize];
            let hits = canvas::render(
                rw,
                rh,
                &mut buf,
                &FrameInput {
                    tab: Tab::Upscaling,
                    rows: &rows,
                    selected: 0,
                    scroll: 0,
                    hover_tab: None,
                    hover_row: Some(2),
                    telemetry: "60 FPS  ·  4K  ·  HDR10",
                    toast: Some("DLSS preset: Preset K (Transformer)"),
                },
            );
            assert_eq!(hits.tabs.len(), 4);
            assert!(!hits.rows.is_empty());
            // Drawer stays strictly inside viewport and never covers the whole screen.
            assert!(
                hits.drawer[2] > 0.35 && hits.drawer[2] < 0.80,
                "{w}x{h}: {:?}",
                hits.drawer
            );
            // Non-empty rendered pixels on the left drawer, transparent on upper right.
            let drawer_alpha = buf[(rh as usize / 2 * rw as usize + 80) * 4 + 3];
            let right_alpha = buf[(rh as usize / 3 * rw as usize + rw as usize - 40) * 4 + 3];
            assert!(drawer_alpha > 200, "{w}x{h} drawer should be visible");
            assert_eq!(
                right_alpha, 0,
                "{w}x{h} right live view should remain clear"
            );

            // Optional PNG export when `VICTORY_MENU_PREVIEW_DIR` is set for visual QA.
            if let Ok(dir) = std::env::var("VICTORY_MENU_PREVIEW_DIR") {
                let p = std::path::PathBuf::from(&dir).join(format!("menu-{w}x{h}.png"));
                let _ = write_unpremultiplied_png(&p, rw, rh, &buf);
                if (w, h) == (1920, 1080) {
                    let g_rows = items::rows_for(Tab::Graphics, &cached);
                    let mut g_buf = vec![0u8; (rw * rh * 4) as usize];
                    let _ = canvas::render(
                        rw,
                        rh,
                        &mut g_buf,
                        &FrameInput {
                            tab: Tab::Graphics,
                            rows: &g_rows,
                            selected: 3,
                            scroll: 0,
                            hover_tab: Some(Tab::Display),
                            hover_row: Some(5),
                            telemetry: "60 FPS  ·  4K  ·  HDR10",
                            toast: Some("World LOD Scale: 0.75"),
                        },
                    );
                    let gp = std::path::PathBuf::from(&dir).join("menu-graphics-1920x1080.png");
                    let _ = write_unpremultiplied_png(&gp, rw, rh, &g_buf);
                }
            }
        }
    }

    /// Tiny zero-dep PNG writer for test visual inspection only.
    fn write_unpremultiplied_png(
        path: &std::path::Path,
        w: u32,
        h: u32,
        premul_rgba: &[u8],
    ) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Composite over a warm dark-teal mock scene backdrop so translucent
        // glass and bottom-right prompts are directly visible in the preview.
        let mut raw = Vec::with_capacity((h as usize) * (w as usize * 3 + 1));
        for y in 0..h {
            raw.push(0); // filter: None
            let vy = y as f32 / h as f32;
            for x in 0..w {
                let vx = x as f32 / w as f32;
                let bg_r = (34.0 + 90.0 * (1.0 - vy) + 30.0 * vx) as u32;
                let bg_g = (72.0 + 85.0 * (1.0 - vy) + 20.0 * (1.0 - vx)) as u32;
                let bg_b = (96.0 + 95.0 * (1.0 - vy)) as u32;
                let o = ((y * w + x) * 4) as usize;
                let a = u32::from(premul_rgba[o + 3]);
                let inv = 255 - a;
                let r = (u32::from(premul_rgba[o]) + (bg_r * inv + 127) / 255).min(255) as u8;
                let g = (u32::from(premul_rgba[o + 1]) + (bg_g * inv + 127) / 255).min(255) as u8;
                let b = (u32::from(premul_rgba[o + 2]) + (bg_b * inv + 127) / 255).min(255) as u8;
                raw.push(r);
                raw.push(g);
                raw.push(b);
            }
        }
        let mut idat = Vec::new();
        // Write valid uncompressed zlib stream (RFC 1950) — tiny & 100% self-contained.
        idat.push(0x78);
        idat.push(0x01);
        let mut pos = 0;
        while pos < raw.len() {
            let chunk = (raw.len() - pos).min(65535);
            let last = u8::from(pos + chunk == raw.len());
            idat.push(last);
            let len = chunk as u16;
            idat.extend_from_slice(&len.to_le_bytes());
            idat.extend_from_slice(&(!len).to_le_bytes());
            idat.extend_from_slice(&raw[pos..pos + chunk]);
            pos += chunk;
        }
        let adler = adler32(&raw);
        idat.extend_from_slice(&adler.to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        write_chunk(&mut png, b"IHDR", &ihdr);
        write_chunk(&mut png, b"IDAT", &idat);
        write_chunk(&mut png, b"IEND", &[]);
        std::fs::write(path, png)
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in data {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn write_chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(data);
        let mut crc = 0xFFFF_FFFFu32;
        for &b in ty.iter().chain(data.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
    }
}
