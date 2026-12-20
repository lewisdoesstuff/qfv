//! The window at process start (`victory run --execute` under vk): the flip
//! window is made before the title boots, and until the first flip takes it
//! (`window::window`) it shows a dark Graphite status screen drawn with GDI:
//! the cursive QFV mark writing itself on with an emissive halo, a status
//! line, a progress bar, and a hint. So a cold start never sits on a console
//! and a black screen while shaders are prepared (`victory run`'s pre-warm
//! gate) or the title's boot compiles its pipelines.
//!
//! The window is the same one the flip uses (same class, dark title bar
//! and icon, made hidden and shown dark): no second window and no light
//! frame. Painting and the intro animation timer stop the moment the flip
//! takes the window, before the swapchain is made on it.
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
use std::time::Instant;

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
/// When the current splash opened, driving the QFV write-on animation.
static OPENED_AT: Mutex<Option<Instant>> = Mutex::new(None);
/// Cached supersampled QFV mask + per-pixel calligraphic timestamps for the
/// current mark size, so 60 Hz animation frames do zero path rasterization.
static MARK_CACHE: Mutex<Option<MarkMask>> = Mutex::new(None);
/// The window while the splash paints it (0: none, or taken by the flip).
static HWND: AtomicIsize = AtomicIsize::new(0);
/// The window was made here and not taken yet.
static OPEN: AtomicBool = AtomicBool::new(false);
static TIMER_ON: AtomicBool = AtomicBool::new(false);
static SKIP: AtomicBool = AtomicBool::new(false);
static CLOSE: AtomicBool = AtomicBool::new(false);
static GATE: AtomicBool = AtomicBool::new(false);

/// Win32 timer ID for the ~1.65 s QFV calligraphic write-on.
const ANIM_TIMER_ID: usize = 0x5146_5631;
/// Duration of the splash QFV write-on + finishing sheen (seconds).
const INTRO_SECONDS: f32 = 1.75;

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
    *OPENED_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    TIMER_ON.store(false, Relaxed);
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
            *OPENED_AT.lock().unwrap_or_else(|e| e.into_inner()) = None;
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
    if TIMER_ON.swap(false, Relaxed) && hwnd != 0 {
        // SAFETY: stopping our own timer on the splash window before hand-off.
        unsafe {
            windows_sys::Win32::UI::WindowsAndMessaging::KillTimer(hwnd as _, ANIM_TIMER_ID);
        }
    }
    *OPENED_AT.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *MARK_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = None;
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

fn intro_elapsed() -> f32 {
    OPENED_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .map_or(INTRO_SECONDS, |t0| t0.elapsed().as_secs_f32())
}

// ---- the window procedure's part ----------------------------------------

/// For the window procedure, first: the splash's paint, animation timer, keys
/// and close while it is up. `None`: not handled here.
pub(crate) fn handle(hwnd: isize, message: u32, wparam: usize) -> Option<isize> {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{VK_ESCAPE, VK_RETURN};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    if !OPEN.load(Relaxed) || HWND.load(Relaxed) != hwnd {
        if message == wm::WM_TIMER && wparam == ANIM_TIMER_ID {
            TIMER_ON.store(false, Relaxed);
            // SAFETY: stop leftover splash timer after window hand-off.
            unsafe { wm::KillTimer(hwnd as _, ANIM_TIMER_ID) };
            return Some(0);
        }
        return None;
    }
    match message {
        wm::WM_ERASEBKGND => Some(1),
        wm::WM_PAINT => {
            let t = intro_elapsed();
            if t < INTRO_SECONDS && !TIMER_ON.swap(true, Relaxed) {
                // SAFETY: start a 60 Hz animation timer on the window's own thread.
                unsafe { wm::SetTimer(hwnd as _, ANIM_TIMER_ID, 16, None) };
            }
            paint(hwnd, t);
            Some(0)
        }
        wm::WM_TIMER if wparam == ANIM_TIMER_ID => {
            if intro_elapsed() >= INTRO_SECONDS && TIMER_ON.swap(false, Relaxed) {
                // SAFETY: animation settled; stop the 60 Hz timer cleanly.
                unsafe { wm::KillTimer(hwnd as _, ANIM_TIMER_ID) };
            }
            repaint();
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

// Graphite palette matching the QFV launcher.
const BACK_RGB: [u8; 3] = [21, 24, 27]; // #15181b
const BACK: u32 = rgb(BACK_RGB[0], BACK_RGB[1], BACK_RGB[2]);
const STATUS: u32 = rgb(183, 192, 200); // #b7c0c8
const DETAIL: u32 = rgb(139, 150, 160); // #8b96a0
const HINT: u32 = rgb(108, 118, 128);
const TRACK: u32 = rgb(37, 41, 45); // #25292d
const FILL: u32 = rgb(110, 194, 255); // #6ec2ff

/// Where each part goes in a client area of `w` by `h`: `[x, y, w, h]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) title: [i32; 4],
    pub(crate) status: [i32; 4],
    pub(crate) bar: [i32; 4],
    pub(crate) detail: [i32; 4],
    pub(crate) hint: [i32; 4],
    /// Font heights: title/mark, status, detail.
    pub(crate) fonts: [i32; 3],
}

pub(crate) fn layout(w: i32, h: i32) -> Layout {
    let (w, h) = (w.max(64), h.max(64));
    let col = (w * 3 / 5).clamp(48, 900);
    let x = (w - col) / 2;
    let mark_h = (h / 9).clamp(24, 156);
    let mark_w = ((mark_h as f32) * QFV_ASPECT).round() as i32;
    let mark_w = mark_w.min(w.saturating_sub(16).max(32));
    let mark_x = (w - mark_w) / 2;
    let status_f = (h / 38).clamp(12, 40);
    let detail_f = (h / 54).clamp(10, 28);
    let title_y = (h * 2 / 5 - mark_h).max(8);
    let status_y = title_y + mark_h + status_f;
    let bar_h = (h / 160).clamp(4, 10);
    let bar_y = status_y + status_f * 2;
    let detail_y = bar_y + bar_h + detail_f;
    Layout {
        title: [mark_x, title_y, mark_w, mark_h],
        status: [x, status_y, col, status_f + status_f / 2],
        bar: [x, bar_y, col, bar_h],
        detail: [x, detail_y, col, detail_f + detail_f / 2],
        hint: [x, h - detail_f * 4, col, detail_f + detail_f / 2],
        fonts: [mark_h, status_f, detail_f],
    }
}

/// The bar's filled width.
pub(crate) fn filled(bar_w: i32, fraction: f32) -> i32 {
    ((bar_w as f32) * fraction.clamp(0.0, 1.0)).round() as i32
}

// ---- Cursive QFV mark rasterizer + emissive calligraphic reveal ----------

/// Aspect ratio of QFV's viewBox (`28 -760 2021 1033`).
pub(crate) const QFV_ASPECT: f32 = 1.956;
pub(crate) const QFV_VB_X: f32 = 28.0;
pub(crate) const QFV_VB_Y: f32 = -760.0;
pub(crate) const QFV_VB_W: f32 = 2021.0;
pub(crate) const QFV_VB_H: f32 = 1033.0;

/// The QFV wordmark outlines (Kaushan Script capitals, Copyright (c) 2011
/// Pablo Impallari and Igino Marini, SIL Open Font License 1.1; matches
/// `apps/victory-launcher/src/ui/icons.rs`).
pub(crate) const QFV_PATH: &str = "
M597 -728 Q614 -720 633 -708 Q652 -695 668 -682 Q684 -668 695 -656 Q706 -643 706 -636
Q692 -639 676 -641 Q659 -643 644 -643 Q590 -643 539 -620 Q488 -596 442 -552
Q396 -508 358 -444 Q319 -381 291 -301 Q268 -234 254 -168 Q240 -103 240 -59 Q240 -3 263 -1
Q269 -1 284 2 Q298 4 314 8 Q331 12 348 16 Q364 21 375 25 Q413 23 464 -10 Q515 -43 564 -98
Q607 -146 642 -204 Q676 -261 700 -324 Q724 -388 736 -455 Q749 -522 749 -588
Q749 -608 748 -627 Q747 -646 745 -653 Q786 -633 803 -606 Q820 -579 820 -537
Q820 -477 801 -408 Q782 -339 748 -270 Q715 -201 669 -138 Q623 -74 569 -24 Q498 42 453 50
Q480 64 515 80 Q550 97 583 112 Q616 126 642 136 Q668 146 677 147 Q687 146 703 134
Q719 123 730 107 Q735 113 740 123 Q744 133 745 138 Q741 152 728 170 Q716 189 700 206
Q684 224 668 237 Q651 250 639 253 Q622 252 608 248 Q593 245 576 238 Q559 230 538 216
Q517 203 486 182 Q431 144 390 119 Q349 94 315 79 Q281 64 251 58 Q221 52 189 52 Q77 52 65 127
Q50 120 48 108 Q54 57 86 30 Q117 3 183 -5 Q137 -45 137 -145 Q137 -215 154 -286
Q170 -358 198 -424 Q227 -490 266 -548 Q304 -605 348 -648 Q393 -691 441 -716
Q489 -740 536 -740 Q553 -740 568 -737 Q582 -734 597 -728 Z M1205 -417 Q1237 -417 1256 -399
Q1274 -381 1274 -349 Q1274 -341 1273 -332 Q1272 -324 1269 -318 Q1256 -320 1240 -322
Q1224 -323 1202 -323 Q1157 -323 1112 -315 Q1067 -307 1026 -302 Q981 -196 952 -103
Q923 -10 907 81 Q873 73 847 52 Q821 31 798 -7 Q805 -23 815 -46 Q825 -68 839 -102
Q853 -137 872 -186 Q892 -236 919 -305 Q877 -319 864 -354 Q869 -359 892 -366
Q915 -372 948 -380 Q963 -419 974 -450 Q985 -480 994 -508 Q1003 -535 1010 -562
Q1018 -588 1024 -618H1019 Q981 -618 958 -636 Q934 -654 934 -683 Q934 -691 936 -702
Q939 -713 943 -721 Q962 -718 980 -717 Q999 -716 1029 -716 Q1092 -716 1147 -720
Q1202 -723 1246 -727 Q1291 -731 1323 -734 Q1355 -738 1372 -738 Q1395 -738 1413 -714
Q1431 -690 1441 -646 Q1409 -649 1390 -650 Q1370 -651 1355 -651 Q1304 -651 1262 -646
Q1219 -642 1181 -636 Q1175 -627 1168 -613 Q1160 -599 1148 -574 Q1136 -548 1118 -507
Q1099 -466 1071 -403 Q1110 -409 1146 -413 Q1181 -417 1205 -417 Z M1621 64 Q1598 76 1572 76
Q1540 72 1510 60 Q1481 48 1467 31 Q1459 -18 1454 -59 Q1449 -100 1446 -136
Q1443 -173 1442 -206 Q1441 -240 1441 -274 Q1441 -319 1442 -369 Q1443 -419 1444 -476
Q1446 -532 1447 -596 Q1448 -661 1448 -737 Q1461 -737 1487 -730 Q1513 -722 1538 -712
Q1564 -702 1584 -692 Q1604 -681 1606 -674 Q1596 -646 1588 -601 Q1581 -556 1576 -501
Q1572 -446 1570 -385 Q1568 -324 1568 -264 Q1568 -219 1569 -184 Q1570 -148 1572 -120
Q1573 -91 1576 -66 Q1579 -42 1583 -18 Q1611 -103 1644 -188 Q1678 -273 1714 -352
Q1749 -430 1784 -498 Q1819 -566 1850 -616 Q1882 -667 1907 -696 Q1932 -726 1948 -728
Q1959 -726 1972 -720 Q1984 -713 1995 -704 Q2006 -695 2015 -684 Q2024 -673 2029 -662
Q1992 -649 1950 -601 Q1907 -553 1864 -486 Q1821 -418 1780 -338 Q1740 -259 1708 -183
Q1675 -107 1652 -41 Q1629 25 1621 64 Z";

/// Ordered calligraphic stroke segments matching the launcher's intro shader.
const STROKE_SEGS: [([f32; 2], [f32; 2], f32, f32); 20] = [
    ([0.342, 0.118], [0.238, 0.058], 0.00, 0.04),
    ([0.238, 0.058], [0.149, 0.174], 0.04, 0.08),
    ([0.149, 0.174], [0.093, 0.387], 0.08, 0.12),
    ([0.093, 0.387], [0.079, 0.629], 0.12, 0.16),
    ([0.079, 0.629], [0.149, 0.745], 0.16, 0.20),
    ([0.149, 0.745], [0.261, 0.663], 0.20, 0.24),
    ([0.261, 0.663], [0.340, 0.460], 0.24, 0.28),
    ([0.340, 0.460], [0.373, 0.208], 0.28, 0.32),
    ([0.016, 0.833], [0.083, 0.757], 0.33, 0.36),
    ([0.083, 0.757], [0.182, 0.811], 0.36, 0.39),
    ([0.182, 0.811], [0.281, 0.915], 0.39, 0.42),
    ([0.281, 0.915], [0.346, 0.862], 0.42, 0.45),
    ([0.454, 0.079], [0.570, 0.075], 0.47, 0.52),
    ([0.570, 0.075], [0.708, 0.062], 0.52, 0.56),
    ([0.538, 0.126], [0.488, 0.382], 0.57, 0.61),
    ([0.488, 0.382], [0.442, 0.605], 0.61, 0.65),
    ([0.442, 0.605], [0.409, 0.773], 0.65, 0.68),
    ([0.422, 0.401], [0.612, 0.382], 0.69, 0.76),
    ([0.738, 0.050], [0.752, 0.765], 0.78, 0.89),
    ([0.764, 0.757], [0.975, 0.077], 0.89, 1.00),
];

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn qfv_stroke_time(u: f32, v: f32) -> f32 {
    let mut best_d2 = f32::INFINITY;
    let mut best_t = 0.0f32;
    for &(a, b, t0, t1) in &STROKE_SEGS {
        let pax = (u - a[0]) * QFV_ASPECT;
        let pay = v - a[1];
        let bax = (b[0] - a[0]) * QFV_ASPECT;
        let bay = b[1] - a[1];
        let denom = (bax * bax + bay * bay).max(1e-6);
        let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
        let dx = pax - bax * h;
        let dy = pay - bay * h;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t0 + (t1 - t0) * h;
        }
    }
    best_t
}

/// Flattened line segments (`x0, y0, x1, y1` in normalized `[0, 1] x [0, 1]`
/// UV coordinates) parsed from `QFV_PATH`.
fn parse_qfv_edges() -> Vec<[f32; 4]> {
    let bytes = QFV_PATH.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let read_num = |i: &mut usize| -> f32 {
        skip_ws(i);
        let start = *i;
        if *i < bytes.len() && (bytes[*i] == b'-' || bytes[*i] == b'+') {
            *i += 1;
        }
        while *i < bytes.len() && (bytes[*i].is_ascii_digit() || bytes[*i] == b'.') {
            *i += 1;
        }
        std::str::from_utf8(&bytes[start..*i])
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
    };
    let to_uv = |x: f32, y: f32| [(x - QFV_VB_X) / QFV_VB_W, (y - QFV_VB_Y) / QFV_VB_H];

    let mut edges = Vec::with_capacity(512);
    let mut cur = [0.0f32; 2];
    let mut sub_start = [0.0f32; 2];
    let mut cmd = b' ';
    while i < bytes.len() {
        skip_ws(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        }
        match cmd {
            b'M' => {
                let x = read_num(&mut i);
                let y = read_num(&mut i);
                cur = [x, y];
                sub_start = cur;
            }
            b'H' => {
                let x = read_num(&mut i);
                let next = [x, cur[1]];
                let a = to_uv(cur[0], cur[1]);
                let b = to_uv(next[0], next[1]);
                edges.push([a[0], a[1], b[0], b[1]]);
                cur = next;
            }
            b'Q' => {
                let cx = read_num(&mut i);
                let cy = read_num(&mut i);
                let x = read_num(&mut i);
                let y = read_num(&mut i);
                let p0 = cur;
                let p1 = [cx, cy];
                let p2 = [x, y];
                // 5 chords per quadratic segment is visually exact at <= 320 px.
                const STEPS: usize = 5;
                let mut prev = to_uv(p0[0], p0[1]);
                for s in 1..=STEPS {
                    let t = s as f32 / STEPS as f32;
                    let mt = 1.0 - t;
                    let qx = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0];
                    let qy = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1];
                    let next = to_uv(qx, qy);
                    edges.push([prev[0], prev[1], next[0], next[1]]);
                    prev = next;
                }
                cur = p2;
            }
            b'Z' => {
                if (cur[0] - sub_start[0]).abs() > 1e-3 || (cur[1] - sub_start[1]).abs() > 1e-3 {
                    let a = to_uv(cur[0], cur[1]);
                    let b = to_uv(sub_start[0], sub_start[1]);
                    edges.push([a[0], a[1], b[0], b[1]]);
                }
                cur = sub_start;
                cmd = b' ';
            }
            _ => break,
        }
    }
    edges
}

/// Pre-rasterized 4x4 anti-aliased QFV mask + calligraphic timestamp per pixel,
/// padded by `pad` pixels on each side for the emissive glow halo.
struct MarkMask {
    mark_w: usize,
    mark_h: usize,
    pad: usize,
    roi_w: usize,
    roi_h: usize,
    /// Glyph coverage in `0.0..=1.0`, `roi_w * roi_h`.
    alpha: Vec<f32>,
    /// Calligraphic stroke time `0.0..=1.0`, `roi_w * roi_h`.
    stroke_t: Vec<f32>,
    /// Normalized `(u, v)` per pixel for tint/sheen, `roi_w * roi_h`.
    uv: Vec<[f32; 2]>,
}

impl MarkMask {
    fn build(mark_w: usize, mark_h: usize) -> Self {
        let mark_w = mark_w.max(16);
        let mark_h = mark_h.max(8);
        let pad = (mark_h / 3).clamp(14, 44);
        let roi_w = mark_w + pad * 2;
        let roi_h = mark_h + pad * 2;
        let edges = parse_qfv_edges();

        let mut alpha = vec![0.0f32; roi_w * roi_h];
        let mut stroke_t = vec![0.0f32; roi_w * roi_h];
        let mut uv = vec![[0.0f32; 2]; roi_w * roi_h];

        // 4x4 supersampled scanline even-odd fill across the mark area.
        const SS: usize = 4;
        let mut xs: Vec<f32> = Vec::with_capacity(32);
        for py in 0..mark_h {
            let mut row_cov = vec![0u8; mark_w];
            for sy in 0..SS {
                let fy = (py as f32 + (sy as f32 + 0.5) / SS as f32) / mark_h as f32;
                xs.clear();
                for &[x0, y0, x1, y1] in &edges {
                    if (y0 <= fy && y1 > fy) || (y1 <= fy && y0 > fy) {
                        let t = (fy - y0) / (y1 - y0);
                        xs.push((x0 + (x1 - x0) * t) * mark_w as f32);
                    }
                }
                xs.sort_by(|a, b| a.total_cmp(b));
                for pair in xs.chunks_exact(2) {
                    let x_start = pair[0];
                    let x_end = pair[1];
                    let ix0 = (x_start.floor() as isize).clamp(0, mark_w as isize) as usize;
                    let ix1 = (x_end.ceil() as isize).clamp(0, mark_w as isize) as usize;
                    for (px, cell) in row_cov.iter_mut().enumerate().take(ix1).skip(ix0) {
                        for sx in 0..SS {
                            let fx = px as f32 + (sx as f32 + 0.5) / SS as f32;
                            if fx >= x_start && fx < x_end {
                                *cell += 1;
                            }
                        }
                    }
                }
            }
            let ry = py + pad;
            let v = (py as f32 + 0.5) / mark_h as f32;
            for (px, &cov) in row_cov.iter().enumerate() {
                if cov > 0 {
                    let idx = ry * roi_w + (px + pad);
                    let u = (px as f32 + 0.5) / mark_w as f32;
                    alpha[idx] = cov as f32 / (SS * SS) as f32;
                    stroke_t[idx] = qfv_stroke_time(u, v);
                    uv[idx] = [u, v];
                }
            }
        }

        MarkMask {
            mark_w,
            mark_h,
            pad,
            roi_w,
            roi_h,
            alpha,
            stroke_t,
            uv,
        }
    }

    /// Renders the splash QFV ROI at elapsed time `t` into a top-down BGRA
    /// buffer (`roi_w * roi_h * 4` bytes) with all-emissive drawn-line glow.
    fn render_bgra(&self, t: f32) -> Vec<u8> {
        let w = self.roi_w;
        let h = self.roi_h;
        let raw_draw = ((t - 0.06) / 1.12).clamp(0.0, 1.15);
        let draw_p = if raw_draw <= 1.0 {
            let e = raw_draw * raw_draw * (3.0 - 2.0 * raw_draw);
            raw_draw * 0.45 + e * 0.55
        } else {
            raw_draw
        };
        let sheen_p = -0.20 + ((t - 1.06) / 0.44).clamp(0.0, 1.55);

        // 1. Revealed stroke alpha mask (fully blank until write-on begins).
        let mark_fade = smoothstep(0.0, 0.04, draw_p);
        let mut rev = vec![0.0f32; w * h];
        if mark_fade > 0.001 {
            for i in 0..(w * h) {
                let a = self.alpha[i];
                if a > 0.0 {
                    let r = smoothstep(self.stroke_t[i] - 0.025, self.stroke_t[i] + 0.045, draw_p);
                    rev[i] = a * r * mark_fade;
                }
            }
        }

        // 2. Fast 2-pass separable box blur (3 passes approximate Gaussian)
        //    for an even, soft emissive halo radiating from every drawn pixel.
        let r_wide = (self.pad as isize / 2).clamp(4, 18);
        let r_near = (self.pad as isize / 5).clamp(2, 6);
        let wide = blur_2d(&rev, w, h, r_wide);
        let near = blur_2d(&rev, w, h, r_near);

        // 3. Composite Graphite background + sky-cobalt emissive halo + crisp
        //    luminous QFV stroke into top-down BGRA.
        let bg = [
            BACK_RGB[0] as f32 / 255.0,
            BACK_RGB[1] as f32 / 255.0,
            BACK_RGB[2] as f32 / 255.0,
        ];
        let mut out = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            let bw = wide[i];
            let bn = near[i];
            let mut r = bg[0] + 0.14 * bw + 0.30 * bn;
            let mut g = bg[1] + 0.42 * bw + 0.56 * bn;
            let mut b = bg[2] + 0.72 * bw + 0.78 * bn;

            let fa = rev[i];
            if fa > 0.001 {
                let [u, v] = self.uv[i];
                let diag = u * 0.78 + v * 0.22;
                let sheen = (-((diag - sheen_p) / 0.14).powi(2)).exp()
                    * smoothstep(0.0, 0.15, sheen_p)
                    * (1.0 - smoothstep(0.95, 1.25, sheen_p));
                let tint_k = 0.14 + 0.06 * v;
                let accent_r = 0.45 * (1.0 - u) + 0.36 * u;
                let accent_g = 0.80 * (1.0 - u) + 0.88 * u;
                let accent_b = 1.00 * (1.0 - u) + 0.84 * u;
                let ir = (0.98 * (1.0 - tint_k) + accent_r * tint_k + 0.25 * sheen).min(1.0);
                let ig = (0.99 * (1.0 - tint_k) + accent_g * tint_k + 0.32 * sheen).min(1.0);
                let ib = (1.00 * (1.0 - tint_k) + accent_b * tint_k + 0.38 * sheen).min(1.0);
                r = r * (1.0 - fa) + ir * fa;
                g = g * (1.0 - fa) + ig * fa;
                b = b * (1.0 - fa) + ib * fa;
            }

            let o = i * 4;
            out[o] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 2] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 3] = 255;
        }
        out
    }
}

/// Two-pass separable box blur (run twice -> smooth tent/Gaussian kernel) in O(w*h).
fn blur_2d(src: &[f32], w: usize, h: usize, radius: isize) -> Vec<f32> {
    let mut a = src.to_vec();
    let mut b = vec![0.0f32; w * h];
    let inv = 1.0 / (2 * radius + 1) as f32;
    for _ in 0..2 {
        // Horizontal
        for y in 0..h {
            let row = y * w;
            let mut sum = 0.0f32;
            for k in -radius..=radius {
                let x = k.clamp(0, w as isize - 1) as usize;
                sum += a[row + x];
            }
            for x in 0..w {
                b[row + x] = sum * inv;
                let sub = (x as isize - radius).clamp(0, w as isize - 1) as usize;
                let add = (x as isize + radius + 1).clamp(0, w as isize - 1) as usize;
                sum += a[row + add] - a[row + sub];
            }
        }
        // Vertical
        for x in 0..w {
            let mut sum = 0.0f32;
            for k in -radius..=radius {
                let y = k.clamp(0, h as isize - 1) as usize;
                sum += b[y * w + x];
            }
            for y in 0..h {
                a[y * w + x] = sum * inv;
                let sub = (y as isize - radius).clamp(0, h as isize - 1) as usize;
                let add = (y as isize + radius + 1).clamp(0, h as isize - 1) as usize;
                sum += b[add * w + x] - b[sub * w + x];
            }
        }
    }
    a
}

fn render_cached_qfv(mark_w: usize, mark_h: usize, t: f32) -> (usize, usize, usize, Vec<u8>) {
    let mut guard = MARK_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let rebuild = guard
        .as_ref()
        .is_none_or(|m| m.mark_w != mark_w || m.mark_h != mark_h);
    if rebuild {
        *guard = Some(MarkMask::build(mark_w, mark_h));
    }
    let m = guard.as_ref().expect("mark cache populated");
    (m.roi_w, m.roi_h, m.pad, m.render_bgra(t))
}

fn paint(hwnd: isize, elapsed: f32) {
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

        // Draw the animated emissive cursive QFV mark via a small top-down DIB.
        let (roi_w, roi_h, pad, bgra) = render_cached_qfv(
            l.title[2].max(16) as usize,
            l.title[3].max(8) as usize,
            elapsed,
        );
        let mut bmi: gdi::BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader.biSize = std::mem::size_of::<gdi::BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = roi_w as i32;
        bmi.bmiHeader.biHeight = -(roi_h as i32); // top-down
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = gdi::BI_RGB;
        gdi::SetDIBitsToDevice(
            mem,
            l.title[0] - pad as i32,
            l.title[1] - pad as i32,
            roi_w as u32,
            roi_h as u32,
            0,
            0,
            0,
            roi_h as u32,
            bgra.as_ptr() as _,
            &bmi,
            gdi::DIB_RGB_COLORS,
        );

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

    #[test]
    fn qfv_mark_rasterizes_and_writes_calligraphically() {
        let m = MarkMask::build(196, 100);
        let lit_pixels = |buf: &[u8]| {
            buf.chunks_exact(4)
                .filter(|px| px[0] > BACK_RGB[2] + 8 || px[1] > BACK_RGB[1] + 8)
                .count()
        };
        let at_start = m.render_bgra(0.0);
        let at_mid = m.render_bgra(0.60);
        let at_end = m.render_bgra(INTRO_SECONDS);
        assert_eq!(lit_pixels(&at_start), 0, "t=0 should be blank");
        assert!(
            lit_pixels(&at_mid) > 500,
            "mid-animation should show Q/F strokes and glow"
        );
        assert!(
            lit_pixels(&at_end) > lit_pixels(&at_mid),
            "finished animation should show more lit pixels than mid-stroke"
        );
    }
}
