//! Wave B: native HDR10 output. What `XDisplayTryEnableHdrMode`
//! (victory-hle's `display` module) tells the title, and what the Vulkan
//! backend is made with (`backend::vk`'s `Config::hdr`).
//!
//! `VICTORY_HDR=auto|1|0` (default `auto`):
//! - `auto`: HDR while the Windows desktop's output is in HDR (DXGI
//!   `IDXGIOutput6::GetDesc1` says `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`),
//!   so an HDR desktop gets HDR10 and an SDR one stays SDR;
//! - `1`: HDR whatever the desktop's mode (on a surface with no HDR10 the
//!   flip tone-maps the title's PQ scene to SDR, `victory_vk::hdr`);
//! - `0`: SDR, as before.
//!
//! Only under the Vulkan backend: the D3D12 presenter is SDR, so there the
//! title is always told HDR is disabled.
//!
//! When HDR is on, the title is given the display's luminance in nits
//! (`XDisplayHdrModeInfo`: min, max and max full-frame tone-map luminance)
//! from DXGI, with fallbacks for missing or bogus values ([`mode_info`]) and
//! `VICTORY_HDR_MAX_NITS` to override the maximum. The same levels become
//! the HDR10 swapchain's metadata (`VICTORY_HDR_METADATA=0` leaves it out).
//! SDR content on an HDR10 swapchain (the interface plane, the stats
//! overlay) is placed at `VICTORY_HDR_PAPER_WHITE` (default 150 nits).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// What `VICTORY_HDR` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asked {
    /// HDR while the desktop is in HDR (the default).
    Auto,
    /// HDR (`1`).
    On,
    /// SDR (`0`).
    Off,
}

/// `VICTORY_HDR`'s value: `1`/`on`/`true` is [`Asked::On`], `0`/`off`/`false`
/// [`Asked::Off`], anything else (or unset) [`Asked::Auto`].
pub fn asked_from(env: Option<&str>) -> Asked {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => Asked::On,
        Some("0" | "off" | "false" | "no") => Asked::Off,
        _ => Asked::Auto,
    }
}

/// [`asked_from`] of `VICTORY_HDR`, read once.
pub fn asked() -> Asked {
    static ASKED: OnceLock<Asked> = OnceLock::new();
    *ASKED.get_or_init(|| asked_from(std::env::var("VICTORY_HDR").ok().as_deref()))
}

/// The desktop's output as DXGI describes it (`DXGI_OUTPUT_DESC1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Display {
    /// The output is in HDR (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
    pub hdr: bool,
    pub min_nits: f32,
    pub max_nits: f32,
    pub max_full_frame_nits: f32,
    pub bits_per_color: u32,
}

/// Whether HDR is on for `asked` with the desktop in HDR (`Some(true)`),
/// SDR (`Some(false)`) or unknown (`None`: no DXGI output, auto stays SDR).
pub fn decide(asked: Asked, desktop_hdr: Option<bool>) -> bool {
    match asked {
        Asked::On => true,
        Asked::Off => false,
        Asked::Auto => desktop_hdr == Some(true),
    }
}

/// The desktop's output (the primary monitor's, else the first one attached
/// to the desktop), asked once; `None` where DXGI has none.
pub fn display() -> Option<Display> {
    static DISPLAY: OnceLock<Option<Display>> = OnceLock::new();
    *DISPLAY.get_or_init(query)
}

#[cfg(windows)]
fn query() -> Option<Display> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, IDXGIOutput6};
    use windows::core::Interface;
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTOPRIMARY, MonitorFromPoint};
    // SAFETY: a plain monitor query.
    let primary = unsafe { MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY) };
    let mut first = None;
    // SAFETY: plain factory creation and queries; every interface is
    // released when dropped.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for i in 0..16 {
            let Ok(adapter) = factory.EnumAdapters1(i) else {
                break;
            };
            for j in 0..16 {
                let Ok(output) = adapter.EnumOutputs(j) else {
                    break;
                };
                let Ok(o6) = output.cast::<IDXGIOutput6>() else {
                    continue;
                };
                let Ok(d) = o6.GetDesc1() else {
                    continue;
                };
                if !d.AttachedToDesktop.as_bool() {
                    continue;
                }
                let display = Display {
                    hdr: d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
                    min_nits: d.MinLuminance,
                    max_nits: d.MaxLuminance,
                    max_full_frame_nits: d.MaxFullFrameLuminance,
                    bits_per_color: d.BitsPerColor,
                };
                if d.Monitor.0 as isize == primary as isize {
                    return Some(display);
                }
                first.get_or_insert(display);
            }
        }
    }
    first
}

#[cfg(not(windows))]
fn query() -> Option<Display> {
    None
}

/// Whether HDR10 output is on for this run: [`decide`] of [`asked`] and the
/// desktop's mode, under the Vulkan backend only. Decided once.
pub fn wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| {
        #[cfg(all(windows, feature = "vk"))]
        let vk = crate::backend::selected() == crate::backend::Backend::Vk;
        #[cfg(not(all(windows, feature = "vk")))]
        let vk = false;
        let asked = asked();
        // Off never asks DXGI.
        let desktop = if asked == Asked::Off {
            None
        } else {
            display().map(|d| d.hdr)
        };
        let on = vk && decide(asked, desktop);
        tracing::info!(
            ?asked,
            desktop = match desktop {
                Some(true) => "HDR",
                Some(false) => "SDR",
                None => "unknown",
            },
            vulkan = vk,
            hdr = on,
            "HDR10 output (VICTORY_HDR=auto|1|0): {}",
            if on { "on" } else { "off (SDR)" }
        );
        on
    })
}

/// Luminance DXGI may give that is no real display's (0, NaN, an SDR
/// panel's few hundred nits read as HDR): the maximum's range, nits.
pub const MAX_NITS_RANGE: std::ops::RangeInclusive<f32> = 100.0..=10000.0;
/// Fallbacks for missing or bogus values, nits.
pub const FALLBACK_MIN_NITS: f32 = 0.001;
pub const FALLBACK_MAX_NITS: f32 = 1000.0;

/// `XDisplayHdrModeInfo` (min, max, max full-frame tone-map luminance in
/// nits) for a display `d` and an override of its maximum (`VICTORY_HDR_MAX_NITS`):
/// a minimum not in `(0, 10)` is 0.001; a maximum outside
/// [`MAX_NITS_RANGE`] is 1000; the override (kept in that range) replaces
/// the maximum; the full-frame value is the maximum when missing, never
/// above it; the minimum stays under a tenth of the maximum.
pub fn mode_info(d: Option<&Display>, max_override: Option<f32>) -> [f32; 3] {
    let (min, max, ff) = d.map_or((0.0, 0.0, 0.0), |d| {
        (d.min_nits, d.max_nits, d.max_full_frame_nits)
    });
    let min = if min.is_finite() && min > 0.0 && min < 10.0 {
        min
    } else {
        FALLBACK_MIN_NITS
    };
    let mut max = if max.is_finite() && MAX_NITS_RANGE.contains(&max) {
        max
    } else {
        FALLBACK_MAX_NITS
    };
    if let Some(o) = max_override.filter(|o| o.is_finite() && *o > 0.0) {
        max = o.clamp(*MAX_NITS_RANGE.start(), *MAX_NITS_RANGE.end());
    }
    let ff = if ff.is_finite() && ff > 0.0 {
        ff.min(max)
    } else {
        max
    };
    [min.min(max / 10.0), max, ff]
}

/// `VICTORY_HDR_MAX_NITS` as a number, if set.
fn max_override() -> Option<f32> {
    std::env::var("VICTORY_HDR_MAX_NITS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
}

/// The title was told HDR is enabled.
static GRANTED: AtomicBool = AtomicBool::new(false);

/// Whether the title was told HDR is enabled (`XDisplayTryEnableHdrMode`).
pub fn granted() -> bool {
    GRANTED.load(Ordering::Relaxed)
}

/// `XDisplayTryEnableHdrMode` (`preference`: 0 prefer HDR, 1 prefer the
/// refresh rate): `Some` of `XDisplayHdrModeInfo` (enabled) when HDR10
/// output is on ([`wanted`]), else `None` (disabled). Says what it answered
/// the first time and whenever the answer changes.
pub fn try_enable(preference: u32) -> Option<[f32; 3]> {
    let on = wanted();
    let info = on.then(|| mode_info(display().as_ref(), max_override()));
    let was = GRANTED.swap(on, Ordering::Relaxed);
    static ASKED_ONCE: AtomicBool = AtomicBool::new(false);
    if !ASKED_ONCE.swap(true, Ordering::Relaxed) || was != on {
        let d = display();
        match info {
            Some([min, max, ff]) => tracing::info!(
                preference,
                min_nits = min,
                max_nits = max,
                max_full_frame_nits = ff,
                dxgi = ?d,
                paper_white_nits = paper_white(),
                "HDR mode: enabled (HDR10, ST.2084 PQ over BT.2020)"
            ),
            None => tracing::info!(
                preference,
                asked = ?asked(),
                dxgi = ?d,
                "HDR mode: disabled (SDR presentation)"
            ),
        }
    }
    info
}

/// SDR white's level on an HDR10 swapchain (`VICTORY_HDR_PAPER_WHITE`,
/// default 150 nits, 80..=500).
pub fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    *NITS.get_or_init(|| paper_white_from(std::env::var("VICTORY_HDR_PAPER_WHITE").ok().as_deref()))
}

/// [`paper_white`]'s parse (mirrors `victory_vk::hdr::paper_white_from`).
fn paper_white_from(env: Option<&str>) -> f32 {
    match env.and_then(|v| v.trim().parse::<f32>().ok()) {
        Some(n) if n.is_finite() => n.clamp(80.0, 500.0),
        _ => 150.0,
    }
}

/// The Vulkan backend's HDR levels (`Config::hdr`): `Some` when HDR10
/// output is on, with the display's levels ([`mode_info`]), paper white
/// and whether to set the swapchain's metadata; `None` for SDR.
#[cfg(feature = "vk")]
pub fn backend_levels() -> Option<victory_vk::hdr::HdrLevels> {
    if !wanted() {
        return None;
    }
    let [min_nits, max_nits, max_full_frame_nits] = mode_info(display().as_ref(), max_override());
    Some(victory_vk::hdr::HdrLevels {
        min_nits,
        max_nits,
        max_full_frame_nits,
        paper_white_nits: paper_white(),
        metadata: victory_vk::hdr::metadata_on(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(min: f32, max: f32, ff: f32) -> Display {
        Display {
            hdr: true,
            min_nits: min,
            max_nits: max,
            max_full_frame_nits: ff,
            bits_per_color: 10,
        }
    }

    #[test]
    fn hdr_asked_and_decided() {
        assert_eq!(asked_from(None), Asked::Auto);
        assert_eq!(asked_from(Some("auto")), Asked::Auto);
        assert_eq!(asked_from(Some(" 1 ")), Asked::On);
        assert_eq!(asked_from(Some("ON")), Asked::On);
        assert_eq!(asked_from(Some("0")), Asked::Off);
        assert_eq!(asked_from(Some("off")), Asked::Off);
        assert_eq!(asked_from(Some("maybe")), Asked::Auto);
        // Auto follows the desktop; unknown stays SDR.
        assert!(decide(Asked::Auto, Some(true)));
        assert!(!decide(Asked::Auto, Some(false)));
        assert!(!decide(Asked::Auto, None));
        // 1 and 0 win over the desktop.
        assert!(decide(Asked::On, Some(false)));
        assert!(decide(Asked::On, None));
        assert!(!decide(Asked::Off, Some(true)));
    }

    /// `XDisplayHdrModeInfo`: a real display's values pass; missing or
    /// bogus ones fall back to 0.001 / 1000 / the maximum; the override
    /// replaces the maximum within 100..=10000 and caps the full-frame value.
    #[test]
    fn hdr_mode_info_fallbacks_and_clamping() {
        assert_eq!(
            mode_info(Some(&d(0.05, 800.0, 400.0)), None),
            [0.05, 800.0, 400.0]
        );
        // No display, or zeros: the fallbacks.
        assert_eq!(mode_info(None, None), [0.001, 1000.0, 1000.0]);
        assert_eq!(
            mode_info(Some(&d(0.0, 0.0, 0.0)), None),
            [0.001, 1000.0, 1000.0]
        );
        // NaN, negative, an SDR panel's 80 nits, past PQ's 10000.
        assert_eq!(
            mode_info(Some(&d(f32::NAN, f32::NAN, f32::NAN)), None),
            [0.001, 1000.0, 1000.0]
        );
        assert_eq!(
            mode_info(Some(&d(-1.0, 80.0, -5.0)), None),
            [0.001, 1000.0, 1000.0]
        );
        assert_eq!(mode_info(Some(&d(0.1, 20000.0, 600.0)), None)[1], 1000.0);
        // A full-frame value above the maximum is capped; a minimum of 50
        // nits is bogus.
        assert_eq!(
            mode_info(Some(&d(50.0, 600.0, 900.0)), None),
            [0.001, 600.0, 600.0]
        );
        // The override.
        assert_eq!(
            mode_info(Some(&d(0.05, 800.0, 400.0)), Some(1500.0)),
            [0.05, 1500.0, 400.0]
        );
        assert_eq!(
            mode_info(Some(&d(0.05, 800.0, 400.0)), Some(300.0)),
            [0.05, 300.0, 300.0]
        );
        assert_eq!(mode_info(None, Some(50.0))[1], 100.0);
        assert_eq!(mode_info(None, Some(1e9))[1], 10000.0);
        assert_eq!(mode_info(None, Some(f32::NAN))[1], 1000.0);
        assert_eq!(mode_info(None, Some(0.0))[1], 1000.0);
        // The minimum stays well under the maximum.
        assert_eq!(mode_info(Some(&d(9.0, 100.0, 100.0)), None)[0], 9.0);
        assert_eq!(
            mode_info(Some(&d(9.0, 50.0, 50.0)), None),
            [9.0, 1000.0, 50.0]
        );
        for case in [
            d(0.0, 0.0, 0.0),
            d(5.0, 120.0, 50.0),
            d(0.2, 4000.0, 4000.0),
        ] {
            let [min, max, ff] = mode_info(Some(&case), None);
            assert!(
                min > 0.0 && min <= max / 10.0 && ff <= max && ff > 0.0,
                "{case:?}"
            );
        }
    }

    #[test]
    fn hdr_paper_white_parse() {
        assert_eq!(paper_white_from(None), 150.0);
        assert_eq!(paper_white_from(Some("203")), 203.0);
        assert_eq!(paper_white_from(Some("40")), 80.0);
        assert_eq!(paper_white_from(Some("4000")), 500.0);
        assert_eq!(paper_white_from(Some("x")), 150.0);
    }
}
