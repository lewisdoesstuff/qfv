//! What the system draws around our flip window: the dark title bar
//! (Windows 11, and Windows 10 from 1809) and a taskbar / Alt+Tab icon.
//!
//! Both use no new dependency and no file: `dwmapi.dll` is loaded by name,
//! and the icon is drawn here, a white "V" on a dark rounded square, at the
//! sizes the system asks for (so it is sharp at any scaling). The title's
//! own icon, where another module sets one, replaces it (`WM_SETICON`
//! again); `VICTORY_ICON=0` leaves the window to the system, and
//! `VICTORY_DARK_TITLEBAR=0` keeps the light bar.
//!
//! Every call is best effort: a failure leaves the window as the system
//! makes it. Called on the window's thread.

/// `DWMWA_USE_IMMERSIVE_DARK_MODE`, and its number before Windows 10 20H1.
const DWMWA_DARK: u32 = 20;
const DWMWA_DARK_OLD: u32 = 19;

/// Whether an environment value switches a feature off (`0`, `false`,
/// `off`, `no`).
fn is_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        ["0", "false", "off", "no"]
            .iter()
            .any(|off| v.eq_ignore_ascii_case(off))
    })
}

/// Straight RGBA pixels, `size` square, row by row from the top: a dark
/// rounded square with a white "V" on it. Edges are anti-aliased by their
/// distance to the shape, so it is the same picture at any size.
pub(super) fn icon_rgba(size: u32) -> Vec<u8> {
    let n = size.max(1) as f32;
    // The strokes of the V, in unit coordinates.
    let (top_left, tip, top_right) = ((0.27, 0.27), (0.5, 0.75), (0.73, 0.27));
    let half_stroke = 0.065;
    // Distance from `p` to the segment `a`-`b`.
    let segment = |p: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        let (abx, aby) = (b.0 - a.0, b.1 - a.1);
        let t = (((p.0 - a.0) * abx + (p.1 - a.1) * aby) / (abx * abx + aby * aby)).clamp(0.0, 1.0);
        (p.0 - a.0 - t * abx).hypot(p.1 - a.1 - t * aby)
    };
    // Coverage of a pixel from a signed distance (negative inside), in
    // pixels.
    let cover = |d: f32| (0.5 - d * n).clamp(0.0, 1.0);
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let p = ((x as f32 + 0.5) / n, (y as f32 + 0.5) / n);
            // Rounded square filling the icon.
            let (radius, edge) = (0.2, 0.5);
            let q = (
                (p.0 - 0.5).abs() - (edge - radius),
                (p.1 - 0.5).abs() - (edge - radius),
            );
            let outside = q.0.max(0.0).hypot(q.1.max(0.0));
            let body = cover(outside + q.0.max(q.1).min(0.0) - radius);
            let v = cover(segment(p, top_left, tip).min(segment(p, tip, top_right)) - half_stroke);
            // Background: a little lighter towards the top.
            let lift = (1.0 - p.1) * 14.0;
            let bg = [18.0 + lift, 22.0 + lift, 36.0 + lift * 1.5];
            let rgb = bg.map(|c| c + (245.0 - c) * v);
            out.extend_from_slice(&[
                rgb[0] as u8,
                rgb[1] as u8,
                rgb[2] as u8,
                (body * 255.0) as u8,
            ]);
        }
    }
    out
}

#[cfg(windows)]
pub(crate) use os::{apply, dark_titlebar};

#[cfg(not(windows))]
pub(crate) fn dark_titlebar(_hwnd: isize) {}
#[cfg(not(windows))]
pub(crate) fn apply(_hwnd: isize) {}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    use super::*;

    type SetAttribute = unsafe extern "system" fn(isize, u32, *const c_void, u32) -> i32;

    /// `DwmSetWindowAttribute`, once.
    fn set_attribute() -> Option<SetAttribute> {
        static F: OnceLock<Option<SetAttribute>> = OnceLock::new();
        *F.get_or_init(|| {
            let name: Vec<u16> = "dwmapi.dll\0".encode_utf16().collect();
            // SAFETY: a system library by name; the symbol has this
            // signature.
            unsafe {
                let lib = LoadLibraryW(name.as_ptr());
                if lib.is_null() {
                    return None;
                }
                let f = GetProcAddress(lib, c"DwmSetWindowAttribute".as_ptr().cast())?;
                Some(std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    SetAttribute,
                >(f))
            }
        })
    }

    /// Asks the system for a dark title bar on `hwnd` (kept across style
    /// changes, but Alt+Enter back to a frame asks again).
    pub(crate) fn dark_titlebar(hwnd: isize) {
        if is_off(std::env::var("VICTORY_DARK_TITLEBAR").ok().as_deref()) {
            return;
        }
        let Some(set) = set_attribute() else { return };
        let on: i32 = 1;
        // SAFETY: `on` outlives the calls; the window is ours.
        let hr = unsafe {
            let mut hr = set(hwnd, DWMWA_DARK, (&raw const on).cast(), 4);
            if hr < 0 {
                hr = set(hwnd, DWMWA_DARK_OLD, (&raw const on).cast(), 4);
            }
            hr
        };
        if hr < 0 {
            tracing::debug!(hr, "window: no dark title bar on this system");
        }
    }

    /// An icon of `size` pixels from [`icon_rgba`].
    fn make_icon(size: u32) -> Option<wm::HICON> {
        let rgba = icon_rgba(size);
        // XOR bits are BGRA; the AND mask is all zeros (the alpha decides).
        let mut xor = Vec::with_capacity(rgba.len());
        for px in rgba.chunks_exact(4) {
            xor.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
        let and = vec![0u8; (size.div_ceil(16) * 2 * size) as usize];
        // SAFETY: both buffers hold what the sizes say.
        let icon = unsafe {
            wm::CreateIcon(
                std::ptr::null_mut(),
                size as i32,
                size as i32,
                1,
                32,
                and.as_ptr(),
                xor.as_ptr(),
            )
        };
        (!icon.is_null()).then_some(icon)
    }

    /// Dark title bar and the icon (`WM_SETICON`, big and small) on `hwnd`.
    pub(crate) fn apply(hwnd: isize) {
        dark_titlebar(hwnd);
        if is_off(std::env::var("VICTORY_ICON").ok().as_deref()) {
            return;
        }
        // SAFETY: plain metrics queries; the window is ours, and the system
        // keeps the icons for its life.
        unsafe {
            for (which, metric) in [
                (wm::ICON_BIG, wm::SM_CXICON),
                (wm::ICON_SMALL, wm::SM_CXSMICON),
            ] {
                let size = wm::GetSystemMetrics(metric).clamp(16, 256) as u32;
                if let Some(icon) = make_icon(size) {
                    wm::SendMessageW(hwnd as _, wm::WM_SETICON, which as usize, icon as isize);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_icon_is_a_dark_rounded_square_with_a_light_v() {
        for size in [16u32, 32, 48, 256] {
            let px = icon_rgba(size);
            assert_eq!(px.len(), (size * size * 4) as usize);
            let at = |fx: f32, fy: f32| {
                let (x, y) = ((fx * size as f32) as usize, (fy * size as f32) as usize);
                let i = (y * size as usize + x) * 4;
                [px[i], px[i + 1], px[i + 2], px[i + 3]]
            };
            // The corner is outside the rounding: clear.
            assert_eq!(at(0.0, 0.0)[3], 0, "{size}");
            // The middle left, beside the V: opaque and dark.
            let side = at(0.1, 0.5);
            assert_eq!(side[3], 255, "{size}");
            assert!(side[0] < 80 && side[2] < 100, "{size}: {side:?}");
        }
        // Where the strokes meet (the tip), light. Checked at sizes where a
        // pixel is narrower than the stroke.
        for size in [32u32, 64, 256] {
            let px = icon_rgba(size);
            let (x, y) = (size as usize / 2, (0.7 * size as f32) as usize);
            let i = (y * size as usize + x) * 4;
            assert!(
                px[i] > 200 && px[i + 1] > 200,
                "{size}: {:?}",
                &px[i..i + 4]
            );
        }
    }

    #[test]
    fn switches_read_off_values() {
        assert!(!is_off(None));
        assert!(!is_off(Some("1")));
        assert!(!is_off(Some("game")));
        for off in ["0", "false", "OFF", " no "] {
            assert!(is_off(Some(off)), "{off:?}");
        }
    }
}
