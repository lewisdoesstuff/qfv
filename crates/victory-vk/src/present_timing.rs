//! `VK_EXT_present_timing`: when each flip really reached the screen.
//!
//! `vkQueuePresentKHR` returning says nothing about the display: under
//! `FIFO` the driver may hand the image on milliseconds later. With this
//! extension every present of ours carries an id (`VK_KHR_present_id2`) and
//! asks for two times: when its queue work ended (the picture was ready)
//! and when its first pixel left for the display. They come back a few
//! frames later ([`Timing::poll`]) and feed the cadence meter
//! ([`crate::cadence`]).
//!
//! The extension's own word on the display (`refreshInterval`: fixed or
//! variable) is not asked for. On driver 621.40 it said "fixed" under `FIFO`
//! while the display followed every frame, and kept the old monitor's rate
//! after the window went to another; the meter tells from the times.
//!
//! Only feedback is used; no present names a target time. The driver's hold
//! (relative times) put every flip on the display's fixed refreshes and
//! showed the probe's frames 9 to 24% further apart than asked; the pacing is
//! [`crate::present_pace`]'s, on the host.
//!
//! On when the card and the surface offer it; `VICTORY_VK_PRESENT_TIMING=0`
//! leaves the extension, its swapchain flags and its queries out.
//!
//! `VK_EXT_present_timing` and `VK_KHR_present_id2` are not in ash 0.38
//! (Vulkan 1.3.281): their structures are defined here by hand from
//! `vulkan_core.h` 1.4.363 (extensions 209 and 480).

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

pub const EXT: &str = "VK_EXT_present_timing";
pub const ID2_EXT: &str = "VK_KHR_present_id2";
const CALIBRATED_EXT: &str = "VK_KHR_calibrated_timestamps";
/// The device extensions it takes.
pub const EXTENSIONS: &[&str] = &[ID2_EXT, CALIBRATED_EXT, EXT];

const ST_FEATURES: i32 = 1_000_208_000;
const ST_TIME_DOMAINS: i32 = 1_000_208_002;
const ST_TIMINGS_INFO: i32 = 1_000_208_003;
const ST_TIMING_INFO: i32 = 1_000_208_004;
const ST_PAST_INFO: i32 = 1_000_208_005;
const ST_PAST_PROPERTIES: i32 = 1_000_208_006;
const ST_PAST_TIMING: i32 = 1_000_208_007;
const ST_SURFACE_CAPS: i32 = 1_000_208_008;
const ST_SURFACE_ID2: i32 = 1_000_479_000;
const ST_PRESENT_ID2: i32 = 1_000_479_001;
const ST_ID2_FEATURES: i32 = 1_000_479_002;

/// `VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR | ..._PRESENT_TIMING_BIT_EXT`.
const SWAPCHAIN_FLAGS: u32 = 0x40 | 0x200;

/// `VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT`: the picture is ready.
const STAGE_READY: u32 = 0x1;
/// `VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT`: it leaves for the display.
const STAGE_OUT: u32 = 0x4;

/// `VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR`: times in its ticks.
const DOMAIN_QPC: i32 = 3;
/// `VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT`: one clock for every stage, in ns.
const DOMAIN_SWAPCHAIN: i32 = 1_000_208_001;

/// Presents whose times are not back yet that the driver keeps for us. A
/// present past it would be refused, so past [`ASK_MOST`] none asks.
const QUEUE: u32 = 64;
const ASK_MOST: u32 = 48;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TimingFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub present_timing: vk::Bool32,
    pub at_absolute_time: vk::Bool32,
    pub at_relative_time: vk::Bool32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Id2Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub present_id2: vk::Bool32,
}

#[repr(C)]
struct SurfaceTimingCaps {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    supported: vk::Bool32,
    at_absolute_time: vk::Bool32,
    at_relative_time: vk::Bool32,
    stages: u32,
}

#[repr(C)]
struct SurfaceId2Caps {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    supported: vk::Bool32,
}

#[repr(C)]
struct TimeDomains {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    count: u32,
    domains: *mut i32,
    ids: *mut u64,
}

#[repr(C)]
struct PastInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    flags: u32,
    swapchain: vk::SwapchainKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StageTime {
    stage: u32,
    time: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PastTiming {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    present_id: u64,
    target_time: u64,
    stage_count: u32,
    stages: *mut StageTime,
    domain: i32,
    domain_id: u64,
    complete: vk::Bool32,
}

#[repr(C)]
struct PastProperties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    properties_counter: u64,
    domains_counter: u64,
    count: u32,
    timings: *mut PastTiming,
}

/// `VkPresentTimingInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TimingInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    flags: u32,
    target_time: u64,
    domain_id: u64,
    stage_queries: u32,
    target_stage: u32,
}

/// `VkPresentTimingsInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TimingsInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    count: u32,
    infos: *const TimingInfo,
}

/// `VkPresentId2KHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Id2 {
    s_type: vk::StructureType,
    p_next: *const c_void,
    count: u32,
    ids: *const u64,
}

type SetQueueSize = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u32) -> vk::Result;
type GetTimeDomains = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    *mut TimeDomains,
    *mut u64,
) -> vk::Result;
type GetPast =
    unsafe extern "system" fn(vk::Device, *const PastInfo, *mut PastProperties) -> vk::Result;

fn st(n: i32) -> vk::StructureType {
    vk::StructureType::from_raw(n)
}

impl TimingFeatures {
    fn new(on: bool) -> Self {
        TimingFeatures {
            s_type: st(ST_FEATURES),
            p_next: std::ptr::null_mut(),
            present_timing: u32::from(on),
            at_absolute_time: 0,
            at_relative_time: 0,
        }
    }
}

impl Id2Features {
    fn new(on: bool) -> Self {
        Id2Features {
            s_type: st(ST_ID2_FEATURES),
            p_next: std::ptr::null_mut(),
            present_id2: u32::from(on),
        }
    }
}

/// `VICTORY_VK_PRESENT_TIMING=0` leaves it all out.
fn asked() -> bool {
    !std::env::var("VICTORY_VK_PRESENT_TIMING").is_ok_and(|v| v.trim() == "0")
}

/// The device extensions to turn on (none when it is off, or the card, its
/// features or the instance's `VK_KHR_get_surface_capabilities2` lack it).
/// Outside `device::WANTED`, so the caches' key is what it was.
pub(crate) fn extensions(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    has: &dyn Fn(&str) -> bool,
    surface_caps2: bool,
) -> &'static [&'static str] {
    if !asked() || !surface_caps2 || !EXTENSIONS.iter().all(|n| has(n)) {
        return &[];
    }
    let mut id2 = Id2Features::new(false);
    let mut timing = TimingFeatures::new(false);
    timing.p_next = (&raw mut id2).cast();
    let mut f2 = vk::PhysicalDeviceFeatures2 {
        p_next: (&raw mut timing).cast(),
        ..Default::default()
    };
    // SAFETY: a feature query with a chain that lives through the call.
    unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
    if timing.present_timing != 0 && id2.present_id2 != 0 {
        EXTENSIONS
    } else {
        &[]
    }
}

/// The two features to chain into the device's creation.
pub(crate) fn features() -> (Id2Features, TimingFeatures) {
    let mut timing = TimingFeatures::new(true);
    // Only the probe (`present_probe`) names target times.
    timing.at_relative_time = u32::from(cfg!(test));
    (Id2Features::new(true), timing)
}

/// A present's times (ns, on one clock of the swapchain's; 0: not given).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Times {
    pub id: u64,
    pub ready: u64,
    pub out: u64,
}

/// The next present's id: one count for every swapchain, so a time that
/// comes back late is never taken for a present of the swapchain after it.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// The current swapchain's side of it.
struct Current {
    swapchain: vk::SwapchainKHR,
    domain_id: u64,
    stages: u32,
    /// Presents that asked and whose times are not back.
    outstanding: u32,
}

/// The extension's functions and the current swapchain's state.
pub struct Timing {
    device: vk::Device,
    caps2: ash::khr::get_surface_capabilities2::Instance,
    set_queue_size: SetQueueSize,
    get_domains: GetTimeDomains,
    get_past: GetPast,
    now: Mutex<Option<Current>>,
}

// SAFETY: function pointers and handles; the state is behind the mutex, and
// the swapchain's external synchronisation is the callers' `swapchain` lock.
unsafe impl Send for Timing {}
// SAFETY: as above.
unsafe impl Sync for Timing {}

/// A present's chain, kept alive over `vkQueuePresentKHR`.
pub(crate) struct Chain {
    id: u64,
    id2: Id2,
    timing: TimingInfo,
    timings: TimingsInfo,
}

impl Chain {
    /// The present's id.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Asks the driver to show it no sooner than `ns` after the present
    /// before it (the probe's; the pacing is ours).
    #[cfg(all(test, windows))]
    pub(crate) fn at_least_after_last(&mut self, ns: u64) {
        // `VK_PRESENT_TIMING_INFO_PRESENT_AT_RELATIVE_TIME_BIT_EXT`.
        self.timing.flags = 1;
        self.timing.target_time = ns;
    }

    /// Links the chain (in place: it must not move until the present has
    /// returned) in front of `next`.
    pub(crate) fn link(&mut self, next: *const c_void) -> *const c_void {
        self.id2.ids = &raw const self.id;
        self.id2.p_next = next;
        self.timings.infos = &raw const self.timing;
        self.timings.p_next = (&raw const self.id2).cast();
        (&raw const self.timings).cast()
    }
}

impl Timing {
    /// Loads the functions of a device made with [`extensions`] on.
    pub(crate) fn load(
        entry: &ash::Entry,
        instance: &ash::Instance,
        device: &ash::Device,
    ) -> Option<Timing> {
        let get = |name: &std::ffi::CStr| {
            // SAFETY: a plain lookup on a live device.
            unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) }
        };
        let set_queue_size = get(c"vkSetSwapchainPresentTimingQueueSizeEXT")?;
        let get_domains = get(c"vkGetSwapchainTimeDomainPropertiesEXT")?;
        let get_past = get(c"vkGetPastPresentationTimingEXT")?;
        // SAFETY: the driver's functions of these names have these
        // signatures (`vulkan_core.h`).
        unsafe {
            Some(Timing {
                device: device.handle(),
                caps2: ash::khr::get_surface_capabilities2::Instance::new(entry, instance),
                set_queue_size: std::mem::transmute::<unsafe extern "system" fn(), SetQueueSize>(
                    set_queue_size,
                ),
                get_domains: std::mem::transmute::<unsafe extern "system" fn(), GetTimeDomains>(
                    get_domains,
                ),
                get_past: std::mem::transmute::<unsafe extern "system" fn(), GetPast>(get_past),
                now: Mutex::new(None),
            })
        }
    }

    /// The create flags for a swapchain on `surface`, and the stages it can
    /// time; `None` when the surface cannot.
    pub(crate) fn swapchain_flags(
        &self,
        pdev: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> Option<(vk::SwapchainCreateFlagsKHR, u32)> {
        let mut id2 = SurfaceId2Caps {
            s_type: st(ST_SURFACE_ID2),
            p_next: std::ptr::null_mut(),
            supported: 0,
        };
        let mut caps = SurfaceTimingCaps {
            s_type: st(ST_SURFACE_CAPS),
            p_next: (&raw mut id2).cast(),
            supported: 0,
            at_absolute_time: 0,
            at_relative_time: 0,
            stages: 0,
        };
        let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(surface);
        let mut out = vk::SurfaceCapabilities2KHR {
            p_next: (&raw mut caps).cast(),
            ..Default::default()
        };
        // SAFETY: the physical device and the surface are live; the chain
        // lives through the call.
        let r = unsafe {
            self.caps2
                .get_physical_device_surface_capabilities2(pdev, &info, &mut out)
        };
        (r.is_ok() && caps.supported != 0 && id2.supported != 0).then(|| {
            (
                vk::SwapchainCreateFlagsKHR::from_raw(SWAPCHAIN_FLAGS),
                caps.stages & (STAGE_READY | STAGE_OUT),
            )
        })
    }

    /// A swapchain made with [`swapchain_flags`](Self::swapchain_flags):
    /// its queue of times and the clock they are given on. The caller has
    /// it to itself (just made).
    pub(crate) fn begin(&self, swapchain: vk::SwapchainKHR, stages: u32) {
        let mut g = self.now.lock().unwrap_or_else(|e| e.into_inner());
        *g = None;
        // SAFETY: a live swapchain made with the timing flag, not yet shared.
        let r = unsafe { (self.set_queue_size)(self.device, swapchain, QUEUE) };
        if r != vk::Result::SUCCESS {
            tracing::warn!(result = ?r, "vk present timing: no queue of times; off for this swapchain");
            return;
        }
        let (mut domains, mut ids) = ([0i32; 8], [0u64; 8]);
        let mut d = TimeDomains {
            s_type: st(ST_TIME_DOMAINS),
            p_next: std::ptr::null_mut(),
            count: domains.len() as u32,
            domains: domains.as_mut_ptr(),
            ids: ids.as_mut_ptr(),
        };
        // SAFETY: as above; the arrays hold `count` entries.
        let r = unsafe { (self.get_domains)(self.device, swapchain, &mut d, std::ptr::null_mut()) };
        let n = (d.count as usize).min(domains.len());
        // The performance counter (comparable with the host's clock) first,
        // then one clock for every stage, then whatever there is.
        let pick = [DOMAIN_QPC, DOMAIN_SWAPCHAIN]
            .into_iter()
            .find_map(|want| domains[..n].iter().position(|&x| x == want))
            .or((n > 0).then_some(0));
        tracing::info!(
            result = ?r,
            domains = ?&domains[..n],
            ids = ?&ids[..n],
            picked = ?pick.map(|i| domains[i]),
            stages,
            "vk present timing: on for this swapchain (VICTORY_VK_PRESENT_TIMING=0: off)"
        );
        let Some(i) = pick else { return };
        *g = Some(Current {
            swapchain,
            domain_id: ids[i],
            stages,
            outstanding: 0,
        });
    }

    /// The swapchain is about to be destroyed (its presents have returned).
    pub(crate) fn end(&self, swapchain: vk::SwapchainKHR) {
        let mut g = self.now.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_some_and(|c| c.swapchain == swapchain) {
            *g = None;
        }
    }

    /// The chain for the next present on `swapchain` (link it with
    /// [`Chain::link`]); `None` when it is not timed.
    pub(crate) fn chain(&self, swapchain: vk::SwapchainKHR) -> Option<Chain> {
        let mut g = self.now.lock().unwrap_or_else(|e| e.into_inner());
        let c = g.as_mut().filter(|c| c.swapchain == swapchain)?;
        let id = NEXT_ID.fetch_add(1, Relaxed);
        // The driver has room for the times of `QUEUE` presents and refuses
        // one past that: with many still out, this one asks for none.
        let ask = c.outstanding < ASK_MOST;
        if ask {
            c.outstanding += 1;
        }
        Some(Chain {
            id,
            id2: Id2 {
                s_type: st(ST_PRESENT_ID2),
                p_next: std::ptr::null(),
                count: 1,
                ids: std::ptr::null(),
            },
            timing: TimingInfo {
                s_type: st(ST_TIMING_INFO),
                p_next: std::ptr::null(),
                flags: 0,
                target_time: 0,
                domain_id: c.domain_id,
                stage_queries: if ask { c.stages } else { 0 },
                target_stage: 0,
            },
            timings: TimingsInfo {
                s_type: st(ST_TIMINGS_INFO),
                p_next: std::ptr::null(),
                count: 1,
                infos: std::ptr::null(),
            },
        })
    }

    /// The times that have come back since the last call, given to `each`.
    /// The caller holds the swapchain (its `swapchain` lock).
    pub(crate) fn poll(&self, swapchain: vk::SwapchainKHR, mut each: impl FnMut(Times)) {
        const MOST: usize = 16;
        let mut g = self.now.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = g.as_mut().filter(|c| c.swapchain == swapchain) else {
            return;
        };
        let mut stages = [[StageTime::default(); 4]; MOST];
        let mut timings: [PastTiming; MOST] = std::array::from_fn(|i| PastTiming {
            s_type: st(ST_PAST_TIMING),
            p_next: std::ptr::null_mut(),
            present_id: 0,
            target_time: 0,
            stage_count: 4,
            stages: stages[i].as_mut_ptr(),
            domain: 0,
            domain_id: 0,
            complete: 0,
        });
        let info = PastInfo {
            s_type: st(ST_PAST_INFO),
            p_next: std::ptr::null(),
            flags: 0,
            swapchain,
        };
        let mut props = PastProperties {
            s_type: st(ST_PAST_PROPERTIES),
            p_next: std::ptr::null_mut(),
            properties_counter: 0,
            domains_counter: 0,
            count: MOST as u32,
            timings: timings.as_mut_ptr(),
        };
        // SAFETY: the swapchain is live and ours (the caller); the arrays
        // hold what their counts say and live through the call.
        let r = unsafe { (self.get_past)(self.device, &info, &mut props) };
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return;
        }
        let n = (props.count as usize).min(MOST);
        for (t, s) in timings[..n].iter().zip(&stages) {
            if t.complete != 0 {
                c.outstanding = c.outstanding.saturating_sub(1);
            }
            let ns = |stage: u32| {
                s[..(t.stage_count as usize).min(4)]
                    .iter()
                    .find(|x| x.stage == stage)
                    .map_or(0, |x| {
                        if t.domain == DOMAIN_QPC {
                            crate::pace::ticks_ns(x.time)
                        } else {
                            x.time
                        }
                    })
            };
            each(Times {
                id: t.present_id,
                ready: ns(STAGE_READY),
                out: ns(STAGE_OUT),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-made structures against `vulkan_core.h` on a 64-bit target.
    #[test]
    fn vk_cpu_present_timing_structs_have_the_header_s_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<TimingFeatures>(), 32);
        assert_eq!(offset_of!(TimingFeatures, at_relative_time), 24);
        assert_eq!(size_of::<Id2Features>(), 24);
        assert_eq!(size_of::<SurfaceTimingCaps>(), 32);
        assert_eq!(offset_of!(SurfaceTimingCaps, stages), 28);
        assert_eq!(size_of::<TimeDomains>(), 40);
        assert_eq!(offset_of!(TimeDomains, domains), 24);
        assert_eq!(size_of::<PastInfo>(), 32);
        assert_eq!(offset_of!(PastInfo, swapchain), 24);
        assert_eq!(size_of::<StageTime>(), 16);
        assert_eq!(offset_of!(StageTime, time), 8);
        assert_eq!(size_of::<PastTiming>(), 72);
        assert_eq!(offset_of!(PastTiming, stages), 40);
        assert_eq!(offset_of!(PastTiming, domain), 48);
        assert_eq!(offset_of!(PastTiming, domain_id), 56);
        assert_eq!(offset_of!(PastTiming, complete), 64);
        assert_eq!(size_of::<PastProperties>(), 48);
        assert_eq!(offset_of!(PastProperties, timings), 40);
        assert_eq!(size_of::<TimingInfo>(), 48);
        assert_eq!(offset_of!(TimingInfo, target_time), 24);
        assert_eq!(offset_of!(TimingInfo, target_stage), 44);
        assert_eq!(size_of::<TimingsInfo>(), 32);
        assert_eq!(size_of::<Id2>(), 32);
    }

    /// The chain a present carries: timings, then the id, then what was
    /// there (present metering).
    #[test]
    fn vk_cpu_present_timing_chain_keeps_what_was_behind_it() {
        let mut c = Chain {
            id: 7,
            id2: Id2 {
                s_type: st(ST_PRESENT_ID2),
                p_next: std::ptr::null(),
                count: 1,
                ids: std::ptr::null(),
            },
            timing: TimingInfo {
                s_type: st(ST_TIMING_INFO),
                p_next: std::ptr::null(),
                flags: 0,
                target_time: 0,
                domain_id: 0,
                stage_queries: STAGE_OUT,
                target_stage: 0,
            },
            timings: TimingsInfo {
                s_type: st(ST_TIMINGS_INFO),
                p_next: std::ptr::null(),
                count: 1,
                infos: std::ptr::null(),
            },
        };
        let behind = 5u32;
        let head: *const TimingsInfo = c.link((&raw const behind).cast()).cast();
        // SAFETY: every pointer names a field of `c` or `behind`, all live.
        unsafe {
            assert_eq!((*(*head).infos).stage_queries, STAGE_OUT);
            let id2: *const Id2 = (*head).p_next.cast();
            assert_eq!(*(*id2).ids, 7);
            assert_eq!(*(*id2).p_next.cast::<u32>(), 5);
        }
    }
}
