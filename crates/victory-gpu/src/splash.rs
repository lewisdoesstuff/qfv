//! The window at process start (`victory run --execute` under vk): the flip
//! window is made before the title boots, and until the first flip takes it
//! (`window::window`) it shows a dark status screen drawn with GDI: the
//! name, a status line, a progress bar and a hint. So a cold start never
//! sits on a console and a black screen while shaders are prepared
//! (`victory run`'s pre-warm gate) or the title's boot compiles its
//! pipelines.
//!
//! The window is the same one the flip uses (same class, dark title bar
//! and icon, made hidden and shown dark): no second window and no light
//! frame. Painting stops the moment the flip takes the window, before the
//! swapchain is made on it.
//!
//! Keys while a step asks for them ([`hint`]): Enter or Esc asks to skip
//! ([`skip_asked`]). A close while a step before the title holds the window
//! ([`gate`]) asks to end ([`close_asked`]); after it, a close ends the
//! title as before (`window::on_window_close`), or the process when the
//! title's modules are not up yet.
//!
//! Off with `VICTORY_SPLASH=0` (the window is then made at the first flip,
//! as before) and with `VICTORY_WINDOW_HIDDEN=1`. Pattern after Luna's
//! `splash.rs` (a GDI window before the game; GPL-3.0); code new.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering::Relaxed};

/// What the screen says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shown {
    pub status: String,
    pub detail: String,
    /// The bar's fill, 0..=1; no bar when `None`.
    pub fraction: Option<f32>,
    /// The line at the foot (the keys), empty for none.
    pub hint: String,
}

static SHOWN: Mutex<Option<Shown>> = Mutex::new(None);
/// The window while the splash paints it (0: none, or taken by the flip).
static HWND: AtomicIsize = AtomicIsize::new(0);
/// The window was made here and not taken yet.
static OPEN: AtomicBool = AtomicBool::new(false);
static SKIP: AtomicBool = AtomicBool::new(false);
static CLOSE: AtomicBool = AtomicBool::new(false);
static GATE: AtomicBool = AtomicBool::new(false);

fn shown() -> std::sync::MutexGuard<'static, Option<Shown>> {
    SHOWN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the splash is wanted: not `VICTORY_SPLASH=0`, not a hidden
/// window.
pub fn wanted() -> bool {
    let off = |k: &str| {
        std::env::var(k).is_ok_and(|v| {
            let v = v.trim();
            ["0", "false", "off", "no"]
                .iter()
                .any(|o| v.eq_ignore_ascii_case(o))
        })
    };
    !off("VICTORY_SPLASH") && !std::env::var_os("VICTORY_WINDOW_HIDDEN").is_some_and(|v| v == "1")
}

/// Makes the window now and shows the splash on it. False if it is not
/// wanted, was made already, or could not be made (the flip makes its
/// window as before).
pub fn open(status: &str) -> bool {
    if !wanted() || OPEN.load(Relaxed) || HWND.load(Relaxed) != 0 {
        return false;
    }
    *shown() = Some(Shown {
        status: status.to_owned(),
        ..Shown::default()
    });
    match crate::window::open_early() {
        Ok(hwnd) => {
            HWND.store(hwnd, Relaxed);
            OPEN.store(true, Relaxed);
            repaint();
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, "splash: no early window; the flip makes it");
            *shown() = None;
            false
        }
    }
}

/// Whether the splash is up (made, not taken by the flip yet).
pub fn is_open() -> bool {
    OPEN.load(Relaxed)
}

/// Shows `status`, `detail` and the bar's fill (none: no bar).
pub fn set(status: &str, detail: &str, fraction: Option<f32>) {
    {
        let mut s = shown();
        let Some(s) = s.as_mut() else { return };
        let fraction = fraction.map(|f| f.clamp(0.0, 1.0));
        if s.status == status && s.detail == detail && s.fraction == fraction {
            return;
        }
        s.status = status.to_owned();
        s.detail = detail.to_owned();
        s.fraction = fraction;
    }
    repaint();
}

/// The line at the foot; Enter and Esc ask to skip while it is not empty.
pub fn hint(text: &str) {
    {
        let mut s = shown();
        let Some(s) = s.as_mut() else { return };
        if s.hint == text {
            return;
        }
        s.hint = text.to_owned();
    }
    SKIP.store(false, Relaxed);
    repaint();
}

/// Enter or Esc was pressed since the last ask (while a hint is up).
pub fn skip_asked() -> bool {
    SKIP.swap(false, Relaxed)
}

/// The window was closed while a step before the title held it.
pub fn close_asked() -> bool {
    CLOSE.load(Relaxed)
}

/// A step before the title holds the window (`true`): a close asks it to
/// end the process rather than the title.
pub fn gate(on: bool) {
    GATE.store(on, Relaxed);
}

fn repaint() {
    let hwnd = HWND.load(Relaxed);
    if hwnd != 0 {
        // SAFETY: our window; a stale handle makes this fail, no more.
        unsafe {
            windows_sys::Win32::Graphics::Gdi::InvalidateRect(hwnd as _, std::ptr::null(), 0)
        };
    }
}

/// The flip takes the window: painting stops here, before its swapchain.
pub(crate) fn taken() -> Option<isize> {
    if !OPEN.swap(false, Relaxed) {
        return None;
    }
    let hwnd = HWND.swap(0, Relaxed);
    GATE.store(false, Relaxed);
    (hwnd != 0).then_some(hwnd)
}

/// The boot's own compile work on the splash until the first flip: the
/// compile pool's queue, four times a second (one try-lock each; the
/// thread ends with the splash).
pub fn follow_boot() {
    if !is_open() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("victory-splash".into())
        .spawn(|| {
            let started = std::time::Instant::now();
            let mut last_busy = 0usize;
            while is_open() {
                let (busy, built) = compile_load(last_busy);
                last_busy = busy;
                let detail = if busy > 0 {
                    format!(
                        "Compiling shaders: {busy} in the queue, {built} made ({} s)",
                        started.elapsed().as_secs()
                    )
                } else {
                    format!("{} s", started.elapsed().as_secs())
                };
                set("Starting the game...", &detail, None);
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        });
}

/// The pool's load if the backend is made (never made here).
fn compile_load(last: usize) -> (usize, u64) {
    #[cfg(feature = "vk")]
    {
        match crate::backend::vk_if_made() {
            Some(b) => (
                b.compile.busy_try().unwrap_or(last),
                victory_vk::shader::pipeline::jobs_finished(),
            ),
            None => (0, 0),
        }
    }
    #[cfg(not(feature = "vk"))]
    {
        let _ = last;
        (0, 0)
    }
}

// ---- the window procedure's part ----------------------------------------

/// For the window procedure, first: the splash's paint, keys and close
/// while it is up. `None`: not handled here.
pub(crate) fn handle(hwnd: isize, message: u32, wparam: usize) -> Option<isize> {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{VK_ESCAPE, VK_RETURN};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if !OPEN.load(Relaxed) || HWND.load(Relaxed) != hwnd {
        return None;
    }
    match message {
        wm::WM_ERASEBKGND => Some(1),
        wm::WM_PAINT => {
            paint(hwnd);
            Some(0)
        }
        wm::WM_SIZE => {
            repaint();
            None
        }
        wm::WM_KEYDOWN
            if (wparam == usize::from(VK_RETURN) || wparam == usize::from(VK_ESCAPE))
                && shown().as_ref().is_some_and(|s| !s.hint.is_empty()) =>
        {
            SKIP.store(true, Relaxed);
            Some(0)
        }
        wm::WM_SYSCOMMAND if wparam & 0xFFF0 == wm::SC_CLOSE as usize => {
            if GATE.load(Relaxed) {
                CLOSE.store(true, Relaxed);
                return Some(0);
            }
            if !crate::window::close_handled() {
                // Closed before the title's modules are up: nothing of it
                // runs yet, and a destroyed window would leave the first
                // flip without one.
                std::process::exit(0);
            }
            // The title's own close (`window::on_window_close`).
            None
        }
        _ => None,
    }
}

/// `r, g, b` as GDI takes it.
const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    r as u32 | (g as u32) << 8 | (b as u32) << 16
}

const BACK: u32 = rgb(10, 13, 20);
const TITLE: u32 = rgb(238, 243, 251);
const STATUS: u32 = rgb(200, 208, 222);
const DETAIL: u32 = rgb(122, 135, 156);
const HINT: u32 = rgb(86, 98, 120);
const TRACK: u32 = rgb(33, 42, 58);
const FILL: u32 = rgb(125, 211, 252);

/// Where each part goes in a client area of `w` by `h`: `[x, y, w, h]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) title: [i32; 4],
    pub(crate) status: [i32; 4],
    pub(crate) bar: [i32; 4],
    pub(crate) detail: [i32; 4],
    pub(crate) hint: [i32; 4],
    /// Font heights: title, status, detail.
    pub(crate) fonts: [i32; 3],
}

pub(crate) fn layout(w: i32, h: i32) -> Layout {
    let (w, h) = (w.max(64), h.max(64));
    let col = (w * 3 / 5).clamp(48, 900);
    let x = (w - col) / 2;
    let title_f = (h / 11).clamp(18, 140);
    let status_f = (h / 38).clamp(12, 40);
    let detail_f = (h / 54).clamp(10, 28);
    let title_y = h * 2 / 5 - title_f;
    let status_y = title_y + title_f + status_f / 2;
    let bar_h = (h / 160).clamp(4, 10);
    let bar_y = status_y + status_f * 2;
    let detail_y = bar_y + bar_h + detail_f;
    Layout {
        title: [0, title_y, w, title_f + title_f / 4],
        status: [x, status_y, col, status_f + status_f / 2],
        bar: [x, bar_y, col, bar_h],
        detail: [x, detail_y, col, detail_f + detail_f / 2],
        hint: [x, h - detail_f * 4, col, detail_f + detail_f / 2],
        fonts: [title_f, status_f, detail_f],
    }
}

/// The bar's filled width.
pub(crate) fn filled(bar_w: i32, fraction: f32) -> i32 {
    ((bar_w as f32) * fraction.clamp(0.0, 1.0)).round() as i32
}

fn paint(hwnd: isize) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi as gdi;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;
    let s = shown().clone().unwrap_or_default();
    // SAFETY: the standard paint of our window on its own thread: every
    // object made here is selected out and deleted before it returns.
    unsafe {
        let mut ps: gdi::PAINTSTRUCT = std::mem::zeroed();
        let dc = gdi::BeginPaint(hwnd as _, &mut ps);
        if dc.is_null() {
            return;
        }
        let mut rc: RECT = std::mem::zeroed();
        GetClientRect(hwnd as _, &mut rc);
        let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
        // Drawn off screen, then copied: no flicker.
        let mem = gdi::CreateCompatibleDC(dc);
        let bmp = gdi::CreateCompatibleBitmap(dc, w.max(1), h.max(1));
        let old_bmp = gdi::SelectObject(mem, bmp as _);
        let fill = |r: [i32; 4], colour: u32| {
            let brush = gdi::CreateSolidBrush(colour);
            let rect = RECT {
                left: r[0],
                top: r[1],
                right: r[0] + r[2],
                bottom: r[1] + r[3],
            };
            gdi::FillRect(mem, &rect, brush);
            gdi::DeleteObject(brush as _);
        };
        fill([0, 0, w, h], BACK);
        let l = layout(w, h);
        gdi::SetBkMode(mem, gdi::TRANSPARENT as i32);
        let text = |r: [i32; 4], size: i32, weight: u32, colour: u32, words: &str| {
            if words.is_empty() {
                return;
            }
            let face: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
            let font = gdi::CreateFontW(
                -size,
                0,
                0,
                0,
                weight as i32,
                0,
                0,
                0,
                u32::from(gdi::DEFAULT_CHARSET),
                u32::from(gdi::OUT_DEFAULT_PRECIS),
                u32::from(gdi::CLIP_DEFAULT_PRECIS),
                u32::from(gdi::CLEARTYPE_QUALITY),
                u32::from(gdi::DEFAULT_PITCH | gdi::FF_SWISS),
                face.as_ptr(),
            );
            let old = gdi::SelectObject(mem, font as _);
            gdi::SetTextColor(mem, colour);
            let wide: Vec<u16> = words.encode_utf16().collect();
            let mut rect = RECT {
                left: r[0],
                top: r[1],
                right: r[0] + r[2],
                bottom: r[1] + r[3],
            };
            gdi::DrawTextW(
                mem,
                wide.as_ptr(),
                wide.len() as i32,
                &mut rect,
                gdi::DT_CENTER
                    | gdi::DT_SINGLELINE
                    | gdi::DT_VCENTER
                    | gdi::DT_NOPREFIX
                    | gdi::DT_END_ELLIPSIS,
            );
            gdi::SelectObject(mem, old);
            gdi::DeleteObject(font as _);
        };
        text(l.title, l.fonts[0], gdi::FW_SEMIBOLD, TITLE, "VIctory");
        text(l.status, l.fonts[1], gdi::FW_NORMAL, STATUS, &s.status);
        if let Some(f) = s.fraction {
            fill(l.bar, TRACK);
            let mut done = l.bar;
            done[2] = filled(l.bar[2], f);
            if done[2] > 0 {
                fill(done, FILL);
            }
        }
        text(l.detail, l.fonts[2], gdi::FW_NORMAL, DETAIL, &s.detail);
        text(l.hint, l.fonts[2], gdi::FW_NORMAL, HINT, &s.hint);
        gdi::BitBlt(dc, 0, 0, w, h, mem, 0, 0, gdi::SRCCOPY);
        gdi::SelectObject(mem, old_bmp);
        gdi::DeleteObject(bmp as _);
        gdi::DeleteDC(mem);
        gdi::EndPaint(hwnd as _, &ps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_is_stacked_and_inside_the_window() {
        for (w, h) in [
            (3840, 2160),
            (1920, 1080),
            (1280, 720),
            (640, 360),
            (10, 10),
        ] {
            let l = layout(w, h);
            let (w, h) = (w.max(64), h.max(64));
            for r in [l.title, l.status, l.bar, l.detail, l.hint] {
                assert!(r[0] >= 0 && r[1] >= 0, "{w}x{h}: {r:?}");
                assert!(r[0] + r[2] <= w, "{w}x{h}: {r:?}");
                assert!(r[2] > 0 && r[3] > 0, "{w}x{h}: {r:?}");
            }
            // Top to bottom: title, status, bar, detail; the hint lowest.
            assert!(l.title[1] < l.status[1] && l.status[1] < l.bar[1], "{l:?}");
            assert!(l.bar[1] + l.bar[3] <= l.detail[1], "{l:?}");
            assert!(l.detail[1] < l.hint[1] || h < 200, "{l:?}");
        }
    }

    #[test]
    fn the_bar_fills_by_the_fraction() {
        assert_eq!(filled(400, 0.0), 0);
        assert_eq!(filled(400, 0.5), 200);
        assert_eq!(filled(400, 1.5), 400);
        assert_eq!(filled(400, -1.0), 0);
    }

    #[test]
    fn colours_are_gdi_order() {
        assert_eq!(rgb(1, 2, 3), 0x0003_0201);
    }

    #[test]
    fn nothing_is_shown_or_taken_without_a_window() {
        // No `open`: setting the text and asking are harmless.
        set("a", "b", Some(0.5));
        hint("keys");
        assert!(!skip_asked());
        assert!(!is_open());
        assert_eq!(taken(), None);
    }
}
