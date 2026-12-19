//! DLSS Frame Generation's present side (victory-gpu `streamline::fg` makes
//! the generated images; this crate knows no NGX).
//!
//! A title flip with frame generation on is `M` generated images and the
//! real one, each its own flip ([`crate::backend::Backend::present_fg`]):
//! blitted (and the interface laid over) into a swapchain image and
//! presented by the `vk-present` thread, in order. Their pacing:
//!
//! - **Present metering** (`VK_NV_present_metering`, when the device has it
//!   and `VICTORY_DLSS_G_METER` allows): every present of a base frame
//!   carries `VkSetPresentConfigNV { numFramesPerBatch = M + 1 }` and they
//!   go back to back; the driver spaces the flips.
//! - **CPU spacing** otherwise: each paced present waits until the last
//!   present plus [`Pace::interval_ns`] (a base frame's interval over
//!   `M + 1`, a little short so the queue drains), sleeping, then spinning
//!   the last half millisecond. Paced from send times (run 2426: pacing
//!   from "last shown" adds each present's latency under VRR).
//!
//! `VK_NV_present_metering` is not in ash 0.38 (Vulkan 1.3.281): its two
//! structures are defined here by hand from vk.xml (extension 614).
//!
//! The generated frames are also offered to a [`GeneratedSink`] (vk-warp's
//! seam: a reprojecting presenter could take them instead of the swapchain
//! path). None is installed today.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use ash::vk;

pub const PRESENT_METERING_EXT: &str = "VK_NV_present_metering";
/// `VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV`.
pub const STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV: i32 = 1_000_613_000;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_METERING_FEATURES_NV`.
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_METERING_FEATURES_NV: i32 = 1_000_613_001;

/// `VkPhysicalDevicePresentMeteringFeaturesNV`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PresentMeteringFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub present_metering: vk::Bool32,
}

impl PresentMeteringFeatures {
    pub fn new(on: bool) -> Self {
        PresentMeteringFeatures {
            s_type: vk::StructureType::from_raw(
                STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_METERING_FEATURES_NV,
            ),
            p_next: std::ptr::null_mut(),
            present_metering: vk::Bool32::from(on),
        }
    }
}

/// `VkSetPresentConfigNV` (extends `VkPresentInfoKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SetPresentConfig {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub num_frames_per_batch: u32,
    pub present_config_feedback: u32,
}

impl SetPresentConfig {
    pub fn new(batch: u32) -> Self {
        SetPresentConfig {
            s_type: vk::StructureType::from_raw(STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV),
            p_next: std::ptr::null(),
            num_frames_per_batch: batch,
            present_config_feedback: 0,
        }
    }
}

/// Whether the card offers present metering (asked before the device is
/// made: victory-gpu adds the extension to its extras when it does).
pub fn metering_offered(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> bool {
    // SAFETY: a plain query of a live physical device.
    let exts = unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
    let has = exts.iter().any(|e| {
        e.extension_name_as_c_str()
            .is_ok_and(|n| n.to_bytes() == PRESENT_METERING_EXT.as_bytes())
    });
    if !has {
        return false;
    }
    let mut f = PresentMeteringFeatures::new(false);
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    f2.p_next = (&raw mut f).cast();
    // SAFETY: a feature query with a chain that lives through the call.
    unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
    f.present_metering != 0
}

/// How one present of a frame-generation flip is paced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pace {
    /// CPU spacing: at least this long after the last paced present (0: as
    /// soon as it is ready).
    pub interval_ns: u64,
    /// Present metering: `numFramesPerBatch` (0: none).
    pub batch: u32,
    /// A generated image (else the real one).
    pub generated: bool,
    /// Presents of this title frame still to go, this one included (the
    /// real one: 1). More flips than that waiting means the next title
    /// frame is already queued: CPU spacing is behind and catches up.
    pub left: u32,
}

/// Generated presents per real one at most this run (victory-gpu sets it
/// before the window is attached): the swapchain gets that many more images
/// and acquire semaphores.
static EXTRA_PRESENTS: AtomicU32 = AtomicU32::new(0);

pub fn set_extra_presents(n: u32) {
    EXTRA_PRESENTS.store(n.min(3), Relaxed);
}

pub fn extra_presents() -> u32 {
    EXTRA_PRESENTS.load(Relaxed)
}

/// The present thread's last paced present (CPU spacing).
static LAST: Mutex<Option<Instant>> = Mutex::new(None);
/// [`LAST`] holds a time (a plain flip clears it, with one load when not).
static PACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The interval to wait for `p` with `waiting` flips handed on and not yet
/// presented (this one included). Halved while the next title frame is
/// already queued, halved: the spacing is not to hold the title back. A
/// title waiting on the spacing flips later, and the interval measured with
/// that wait in it grows the spacing in turn (runs 2431/2434: 27 base fps
/// against 38 metered; halving, run 2438: 34-38, p90 1.35x the target).
/// Leaving the title's hand-off wait out of the interval instead (run 2441)
/// measured it short: that wait holds the card's time too.
pub fn turn_ns(p: &Pace, waiting: u64) -> u64 {
    let ns = p.interval_ns.min(100_000_000);
    if p.left != 0 && waiting > u64::from(p.left) {
        ns / 2
    } else {
        ns
    }
}

/// Waits (on the `vk-present` thread) until `p`'s turn: the last paced
/// present plus [`turn_ns`]. Bounded at 100 ms.
pub(crate) fn wait_turn(p: &Pace, waiting: u64) {
    if p.interval_ns == 0 || p.batch != 0 {
        return;
    }
    let last = *LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(last) = last else {
        return;
    };
    let ns = turn_ns(p, waiting);
    if ns < p.interval_ns.min(100_000_000) {
        STATS.caught_up.fetch_add(1, Relaxed);
    }
    let due = last + Duration::from_nanos(ns);
    let t0 = Instant::now();
    loop {
        let now = Instant::now();
        if now >= due {
            break;
        }
        let left = due - now;
        if left > Duration::from_micros(1500) {
            std::thread::sleep(left - Duration::from_micros(1000));
        } else {
            std::hint::spin_loop();
        }
    }
    STATS
        .paced_ns
        .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
}

/// The stats of presents (`FG_STATS`, every 10 s).
struct Stats {
    shown_gen: AtomicU64,
    shown_real: AtomicU64,
    paced_ns: AtomicU64,
    metered: AtomicU64,
    caught_up: AtomicU64,
    intervals: Mutex<Vec<u32>>,
}

static STATS: Stats = Stats {
    shown_gen: AtomicU64::new(0),
    shown_real: AtomicU64::new(0),
    paced_ns: AtomicU64::new(0),
    metered: AtomicU64::new(0),
    caught_up: AtomicU64::new(0),
    intervals: Mutex::new(Vec::new()),
};

/// A paced present returned from the driver at `at`.
pub(crate) fn presented(p: &Pace, at: Instant) {
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = *last {
        let us = at
            .saturating_duration_since(l)
            .as_micros()
            .min(u128::from(u32::MAX)) as u32;
        let mut iv = STATS.intervals.lock().unwrap_or_else(|e| e.into_inner());
        if iv.len() < 1 << 16 {
            iv.push(us);
        }
    }
    *last = Some(at);
    PACED.store(true, Relaxed);
    if p.generated {
        STATS.shown_gen.fetch_add(1, Relaxed);
    } else {
        STATS.shown_real.fetch_add(1, Relaxed);
    }
    if p.batch != 0 {
        STATS.metered.fetch_add(1, Relaxed);
    }
}

/// A non-paced present (frame generation off): the next paced one does not
/// wait on an old time.
pub(crate) fn unpaced() {
    if PACED.swap(false, Relaxed) {
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// The intervals' percentiles (µs) of `v` (sorted in place): p50, p90, p99,
/// max, and how many exceed `target_us * 1.5`.
pub fn percentiles(v: &mut [u32], target_us: u32) -> [u32; 5] {
    if v.is_empty() {
        return [0; 5];
    }
    v.sort_unstable();
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    let missed = v
        .iter()
        .filter(|&&x| u64::from(x) * 2 > u64::from(target_us) * 3)
        .count() as u32;
    [at(0.5), at(0.9), at(0.99), *v.last().unwrap_or(&0), missed]
}

/// What has been presented since the last call: (generated, real, metered,
/// intervals in µs, ms spent pacing, presents that caught up), and resets
/// it.
pub fn take_stats() -> (u64, u64, u64, Vec<u32>, f64, u64) {
    let iv = std::mem::take(&mut *STATS.intervals.lock().unwrap_or_else(|e| e.into_inner()));
    (
        STATS.shown_gen.swap(0, Relaxed),
        STATS.shown_real.swap(0, Relaxed),
        STATS.metered.swap(0, Relaxed),
        iv,
        STATS.paced_ns.swap(0, Relaxed) as f64 / 1e6,
        STATS.caught_up.swap(0, Relaxed),
    )
}

/// One base frame's generated images, as a [`GeneratedSink`] is offered
/// them: each image (`GENERAL`, written on the graphics queue before
/// `ready` passes), the interface plane to lay over them, if any, and the
/// base frame's interval.
#[derive(Clone, Debug)]
pub struct GeneratedFrame {
    pub frame: u64,
    pub images: Vec<(vk::Image, vk::Extent2D, vk::Format)>,
    pub ui: Option<(vk::Image, vk::Extent2D, vk::Format)>,
    pub ready: crate::submit::GpuEpoch,
    pub base_interval_ns: u64,
}

/// vk-warp's seam: a presenter that shows generated frames itself (late
/// reprojection, its own queue). `true`: taken (the swapchain path skips
/// them); `false`: shown as usual.
pub trait GeneratedSink: Send + Sync {
    fn offer(&self, f: &GeneratedFrame) -> bool;
}

static SINK: OnceLock<Box<dyn GeneratedSink>> = OnceLock::new();

/// Installs the sink (once; `false` if one is there).
pub fn set_sink(s: Box<dyn GeneratedSink>) -> bool {
    SINK.set(s).is_ok()
}

/// Offers `f` to the sink: whether it took it.
pub fn offer(f: &GeneratedFrame) -> bool {
    SINK.get().is_some_and(|s| s.offer(f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_fg_metering_structs_have_the_vk_xml_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<PresentMeteringFeatures>(), 24);
        assert_eq!(offset_of!(PresentMeteringFeatures, present_metering), 16);
        assert_eq!(size_of::<SetPresentConfig>(), 24);
        assert_eq!(offset_of!(SetPresentConfig, num_frames_per_batch), 16);
        assert_eq!(offset_of!(SetPresentConfig, present_config_feedback), 20);
        assert_eq!(
            SetPresentConfig::new(4).s_type.as_raw(),
            STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV
        );
    }

    #[test]
    fn vk_cpu_fg_percentiles_count_misses_over_one_and_a_half_targets() {
        let mut v = vec![8000, 8300, 8100, 13000, 7900];
        let p = percentiles(&mut v, 8333);
        assert_eq!(p[0], 8100);
        assert_eq!(p[3], 13000);
        assert_eq!(p[4], 1);
        assert_eq!(percentiles(&mut [], 1), [0; 5]);
    }

    #[test]
    fn vk_cpu_fg_extra_presents_are_capped_at_three() {
        set_extra_presents(9);
        assert_eq!(extra_presents(), 3);
        set_extra_presents(0);
        assert_eq!(extra_presents(), 0);
    }

    #[test]
    fn vk_cpu_fg_spacing_shortens_only_when_the_next_title_frame_waits() {
        let p = Pace {
            interval_ns: 8_000_000,
            batch: 0,
            generated: true,
            left: 3,
        };
        // This frame's 3 presents waiting: on time.
        assert_eq!(turn_ns(&p, 3), 8_000_000);
        assert_eq!(turn_ns(&p, 1), 8_000_000);
        // One of the next title frame behind them: catch up.
        assert_eq!(turn_ns(&p, 4), 4_000_000);
        // Unknown position: never shortened.
        assert_eq!(turn_ns(&Pace { left: 0, ..p }, 9), 8_000_000);
        // Bounded at 100 ms.
        let slow = Pace {
            interval_ns: 500_000_000,
            ..p
        };
        assert_eq!(turn_ns(&slow, 1), 100_000_000);
    }
}
