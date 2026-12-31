//! vk_mem: victory-mem's homes as Vulkan memory. One file per package
//! (review E1).
//!
//! | class | home | here | package |
//! |---|---|---|---|
//! | A in place (`0x2004`, `0x22004`) | the title's PC pages | [`host_import`] | WP-12 |
//! | C card arena (`0x2404` class C) | ReBAR card memory at the title's address, whole | [`bar`] | WP-13 |
//! | B sections | one card backing page per physical page, made when named; every alias bound to it | [`sparse`] | vk-lead |
//! | textures, targets | card images in sub-allocated arenas; render-target aliasing | [`image_arena`], [`residency`] | WP-14, WP-20 |
//! | uploads, copy-backs | timeline-recycled write-combined slabs | [`staging`] | WP-19 |
//!
//! Every allocation here is **zero-filled on the card before it is first
//! exposed** (Vulkan does not zero memory; review B3c, L28), and destroyed
//! only through `submit::Retire` after its last use (R8).
//!
//! M0 condition 1 (as written in vk/M0-2026-12-02.md): "Pre-touch the
//! sparse pool's 2 MiB regions; keep pages bound and remap rather than
//! unbind." Probe Q2 (12-02): 65,536 regions of 128 GiB in 1.47 s once,
//! 0 MiB of card memory; afterwards 950 binds take 6.0 ms against 23.1.

pub(crate) mod arm_async;
mod arm_work;
pub mod bar;
#[cfg(test)]
mod bar_sparse_probe;
pub mod cardbase;
pub(crate) mod claim_pool;
pub mod coalesce;
pub mod copyback;
pub mod grace;
/// Wave D: texture grows ahead of the sparse pool; the reclaim's backoff.
pub mod grow_reserve;
pub mod host_import;
pub mod hostmem;
pub mod image_arena;
pub mod mips_slab;
pub mod release;
pub mod residency;
pub mod sparse;
pub mod staging;
/// What WDDM demoted to the PC's memory, and getting it back.
pub mod wddm;
#[cfg(test)]
mod wddm_probe;

pub use coalesce::{BindRun, coalesce};

use ash::vk;

/// Every buffer over title memory (class A imports, class B's sparse pool,
/// class C BAR arenas): any title view may name it. The texel usages are for
/// typed SRVs/UAVs (VUID-VkDescriptorGetInfoEXT-type-12222; P3's finding,
/// p3-sonnet 12-02).
pub const TITLE_BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

use crate::device::Device;

/// Bytes of one sparse page (the card's sparse block: 64 KiB on NVIDIA).
pub const SPARSE_PAGE: u64 = 0x1_0000;

/// Simulated VRAM cap ballast (`VICTORY_VK_SIM_VRAM_MB`, default off): bytes
/// of high-priority `DEVICE_LOCAL` VRAM held exclusively to physically shrink
/// a larger GPU (e.g. 16 GB RTX 5070 Ti) down to a smaller VRAM size (e.g.
/// 12288 MiB for a 12 GB card). Subtracted from both `device_usage` and
/// `device_budget` in [`budget`] / [`budget_fast`] so allocators and logs see
/// the simulated card's true usable budget while WDDM genuinely enforces the
/// physical limit.
static SIM_BALLAST_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Effective `DEVICE_LOCAL` VRAM capacity recorded by [`init_vram_profile`]
/// (`total_device_local - SIM_BALLAST_BYTES`; 0 before device startup).
static EFFECTIVE_VRAM_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cards at or below 13 GiB effective VRAM (12 GB, 10 GB, 8 GB GPUs and
/// `VICTORY_VK_SIM_VRAM_MB<=12288`) activate the tight-VRAM profile. 16 GB+
/// cards (~15,995 MiB) stay on the unconstrained profile.
pub const TIGHT_VRAM_CEILING_BYTES: u64 = 13_312 << 20;

/// Records the effective `DEVICE_LOCAL` VRAM size for [`tight_vram`] after
/// optional [`allocate_sim_vram_ballast`] has run.
pub fn init_vram_profile(dev: &Device) {
    let mut total_local: u64 = 0;
    for i in 0..dev.mem.memory_heap_count as usize {
        if dev.mem.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            total_local += dev.mem.memory_heaps[i].size;
        }
    }
    let ballast = SIM_BALLAST_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    let effective = total_local.saturating_sub(ballast);
    EFFECTIVE_VRAM_BYTES.store(effective, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        total_vram_mb = total_local >> 20,
        ballast_mb = ballast >> 20,
        effective_vram_mb = effective >> 20,
        tight_vram = tight_vram(),
        mid_vram = mid_vram(),
        "vk vram profile initialized"
    );
}

/// Effective `DEVICE_LOCAL` VRAM capacity in bytes (0 before [`init_vram_profile`]).
pub fn effective_vram_bytes() -> u64 {
    EFFECTIVE_VRAM_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

fn tight_vram_for(env: Option<&str>, effective_bytes: u64) -> bool {
    match env.map(str::trim) {
        Some("1") | Some("on") | Some("true") => true,
        Some("0") | Some("off") | Some("false") => false,
        _ => effective_bytes > 0 && effective_bytes <= TIGHT_VRAM_CEILING_BYTES,
    }
}

/// Whether this card is on the tight-VRAM profile (<= 13 GiB effective VRAM,
/// e.g. 12 GB cards or `VICTORY_VK_SIM_VRAM_MB=12288`). Overridable with
/// `VICTORY_VK_TIGHT_VRAM=1` / `=0`.
#[inline]
pub fn tight_vram() -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let override_opt = *ENV.get_or_init(|| match std::env::var("VICTORY_VK_TIGHT_VRAM") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" => Some(true),
            "0" | "off" | "false" => Some(false),
            _ => None,
        },
        Err(_) => None,
    });
    if let Some(b) = override_opt {
        return b;
    }
    tight_vram_for(None, effective_vram_bytes())
}

/// The largest card of the middle profile ([`mid_vram`]): 16 GB ones
/// (~15,995 MiB).
pub const MID_VRAM_CEILING_BYTES: u64 = 17_408 << 20;

fn mid_vram_for(env: Option<&str>, tight: bool, effective_bytes: u64) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true") => !tight,
        Some("0" | "off" | "false") => false,
        _ => (TIGHT_VRAM_CEILING_BYTES + 1..=MID_VRAM_CEILING_BYTES).contains(&effective_bytes),
    }
}

/// Whether this card is on the middle profile (`VICTORY_VK_MID_VRAM`; unset:
/// over 13 GiB and up to 17). At 4K with ray tracing a 16 GB card is as full
/// as a 12 GB one (12-25: at 96-99 % of its budget for 99 % of 93 minutes),
/// but had every buffer at the size meant for a card with room. This profile
/// takes the reservations down, each to a size over the tight profile's, and
/// only where running out is no error (a counted fall-back to host memory). It
/// lowers no texture, and nothing whose cut has cost frame time before: not
/// the kept mips, the texture-header hold or the scratch stock of the ray
/// tracing builds.
#[inline]
pub fn mid_vram() -> bool {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("VICTORY_VK_MID_VRAM").ok());
    mid_vram_for(env.as_deref(), tight_vram(), effective_vram_bytes())
}

/// One of three sizes, by the card's profile.
#[inline]
pub(crate) fn by_vram<T>(tight: T, mid: T, full: T) -> T {
    if tight_vram() {
        tight
    } else if mid_vram() {
        mid
    } else {
        full
    }
}

/// Live physical VRAM ballast allocated for `VICTORY_VK_SIM_VRAM_MB`.
/// Holds an `Arc<Device>` so teardown always destroys its buffers and frees
/// its memory before the Vulkan device drops.
pub struct VramBallast {
    dev: std::sync::Arc<Device>,
    chunks: Vec<(vk::Buffer, vk::DeviceMemory, u64)>,
    total_bytes: u64,
}

impl Drop for VramBallast {
    fn drop(&mut self) {
        if self.total_bytes > 0 {
            SIM_BALLAST_BYTES.fetch_sub(self.total_bytes, std::sync::atomic::Ordering::Relaxed);
        }
        for (buf, mem, _) in self.chunks.drain(..) {
            // SAFETY: owned exclusively by this ballast and never exposed to any queue after init.
            unsafe {
                self.dev.device.destroy_buffer(buf, None);
                self.dev.device.free_memory(mem, None);
            }
        }
    }
}

/// Allocates physical `DEVICE_LOCAL` ballast if `VICTORY_VK_SIM_VRAM_MB` is set
/// below the physical device's `DEVICE_LOCAL` heap size.
pub fn allocate_sim_vram_ballast(dev: &std::sync::Arc<Device>) -> Option<VramBallast> {
    let sim_mb: u64 = std::env::var("VICTORY_VK_SIM_VRAM_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&mb| mb > 0)?;
    let mut total_local: u64 = 0;
    for i in 0..dev.mem.memory_heap_count as usize {
        if dev.mem.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            total_local += dev.mem.memory_heaps[i].size;
        }
    }
    let sim_bytes = sim_mb << 20;
    if total_local <= sim_bytes {
        tracing::info!(
            sim_vram_mb = sim_mb,
            total_vram_mb = total_local >> 20,
            "vk sim vram: physical VRAM already <= cap; no ballast needed"
        );
        return None;
    }
    let want = (total_local - sim_bytes) & !((64u64 << 20) - 1);
    if want == 0 {
        return None;
    }
    let d = &dev.device;
    let real_before = budget(dev);
    let mut chunks = Vec::new();
    let mut remaining = want;
    let mut allocated = 0u64;
    const CHUNK_MAX: u64 = 256 << 20;
    while remaining >= (64 << 20) {
        let sz = remaining.min(CHUNK_MAX);
        let bci = vk::BufferCreateInfo::default()
            .size(sz)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let Ok(buf) = (unsafe { d.create_buffer(&bci, None) }) else {
            break;
        };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let Some(ty) = (0..dev.mem.memory_type_count).find(|&i| {
            let flags = dev.mem.memory_types[i as usize].property_flags;
            req.memory_type_bits & (1 << i) != 0
                && flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        }) else {
            unsafe { d.destroy_buffer(buf, None) };
            break;
        };
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        if dev.feats.priority.memory_priority != 0 {
            ai = ai.push_next(&mut prio);
        }
        let mem = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!(error = ?e, sz_mb = sz >> 20, "vk sim vram: ballast chunk alloc failed");
                unsafe { d.destroy_buffer(buf, None) };
                break;
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buf, mem, 0) } {
            tracing::warn!(error = ?e, "vk sim vram: ballast bind failed");
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            break;
        }
        chunks.push((buf, mem, sz));
        allocated += req.size;
        remaining -= sz;
    }
    if chunks.is_empty() {
        return None;
    }
    // Touch every chunk on the GPU once so WDDM physically commits the pages
    // into dedicated VRAM at priority 1.0 before the game starts allocating.
    if let Err(e) = dev.once(|cb| {
        for &(buf, _, sz) in &chunks {
            // SAFETY: recording; every ballast buffer has TRANSFER_DST and is bound.
            unsafe { d.cmd_fill_buffer(cb, buf, 0, sz, 0x5a5a_5a5a) };
        }
    }) {
        tracing::warn!(error = %e, "vk sim vram: ballast GPU touch failed");
    }
    SIM_BALLAST_BYTES.fetch_add(allocated, std::sync::atomic::Ordering::Relaxed);
    let eff = budget(dev);
    tracing::info!(
        sim_vram_mb = sim_mb,
        total_vram_mb = total_local >> 20,
        ballast_mb = allocated >> 20,
        real_budget_mb = real_before.device_budget >> 20,
        effective_budget_mb = eff.device_budget >> 20,
        effective_usage_mb = eff.device_usage >> 20,
        "vk sim vram: physical VRAM ballast active (VICTORY_VK_SIM_VRAM_MB)"
    );
    Some(VramBallast {
        dev: dev.clone(),
        chunks,
        total_bytes: allocated,
    })
}

fn apply_sim_ballast(mut out: victory_mem::Budget, ballast: u64) -> victory_mem::Budget {
    if ballast > 0 {
        out.device_usage = out.device_usage.saturating_sub(ballast);
        out.device_budget = out.device_budget.saturating_sub(ballast);
    }
    out
}

/// The card's LUID (`None`: the driver names none).
pub(crate) fn device_luid(dev: &Device) -> Option<[u8; 8]> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: a plain query on our physical device; `id` outlives the call.
    unsafe {
        dev.instance
            .get_physical_device_properties2(dev.pdev, &mut p2)
    };
    (id.device_luid_valid == vk::TRUE).then_some(id.device_luid)
}

/// `VK_EXT_memory_budget`'s figures alone: device = the DEVICE_LOCAL heaps,
/// host = the others. Zeros if the extension was not enabled.
pub(crate) fn usage(dev: &Device) -> victory_mem::Budget {
    let mut mb = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut mb);
    // SAFETY: a plain query on our physical device; `mb` outlives the call.
    unsafe {
        dev.instance
            .get_physical_device_memory_properties2(dev.pdev, &mut p2)
    };
    let mut out = victory_mem::Budget::default();
    #[allow(clippy::needless_range_loop)]
    for i in 0..dev.mem.memory_heap_count as usize {
        let local = dev.mem.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        if local {
            out.device_budget += mb.heap_budget[i];
            out.device_usage += mb.heap_usage[i];
        } else {
            out.host_budget += mb.heap_budget[i];
            out.host_usage += mb.heap_usage[i];
        }
    }
    out.device_usage = out.device_usage.saturating_sub(wddm::hidden());
    out
}

/// The budget now (`VK_EXT_memory_budget`, plus the WDDM figures on Windows).
///
/// Device = the DEVICE_LOCAL heaps, host = the others. On Windows the card's
/// budget is the smallest of the Vulkan figure, the WDDM local-segment
/// budget and what the card really holds ([`wddm::capacity`]); usage always
/// comes from Vulkan. Zero means no figure (`Budget::reclaim` then does
/// nothing).
pub fn budget(dev: &Device) -> victory_mem::Budget {
    let mut out = usage(dev);
    // The WDDM figure, for the card's own LUID (None off Windows).
    if let Some(luid) = device_luid(dev)
        && let Some(os) = crate::platform::os_budget(luid)
        && os.budget > 0
    {
        out.device_budget = if out.device_budget == 0 {
            os.budget
        } else {
            out.device_budget.min(os.budget)
        };
        OS_BUDGET.store(os.budget, std::sync::atomic::Ordering::Relaxed);
    }
    let out = apply_sim_ballast(
        cap_budget(out, wddm::capacity()),
        SIM_BALLAST_BYTES.load(std::sync::atomic::Ordering::Relaxed),
    );
    let out = hold_back(
        out,
        FEATURE_RESERVE.load(std::sync::atomic::Ordering::Relaxed),
    );
    note_fill(&out);
    out
}

/// Reads the WDDM budget again for [`budget_fast`] (a DXGI factory: for a
/// thread nothing waits for).
pub(crate) fn refresh_os_budget(luid: [u8; 8]) {
    if let Some(os) = crate::platform::os_budget(luid)
        && os.budget > 0
    {
        OS_BUDGET.store(os.budget, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `b` with the device budget no larger than `capacity`, the usage at which
/// the card is full ([`wddm::capacity`]; `None`: no figure).
fn cap_budget(mut b: victory_mem::Budget, capacity: Option<u64>) -> victory_mem::Budget {
    if let Some(c) = capacity.filter(|_| b.device_budget > 0) {
        // Never 0, which means "no figure".
        b.device_budget = b.device_budget.min(c.max(1));
    }
    b
}

/// 12-17: the card's fill at the last [`budget`] or [`budget_fast`] read
/// (`[usage * 1000 / budget, pace ms + 1 of the read]`; 0 ms: none yet).
/// Kept so that [`vram_pressure`] costs no Vulkan query of its own.
static LAST_FILL: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A reading older than this is not believed ([`vram_pressure`] says
/// `Normal`): nothing reads the budget while nothing is short of memory.
const FILL_STALE_MS: u64 = 5_000;

fn note_fill(b: &victory_mem::Budget) {
    if b.device_budget == 0 {
        return;
    }
    let permille = fill_permille(b);
    LAST_FILL[0].store(permille, std::sync::atomic::Ordering::Relaxed);
    LAST_FILL[1].store(
        crate::pace::now_ns() / 1_000_000 + 1,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// How close the card is to its budget (12-17, the 2.5 h playtest: at
/// 15,535 of 14,673 MB the sparse pool still kept its 128 MiB cushion and
/// idle BLASes were never evicted).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VramPressure {
    /// Under 95 % of the budget.
    Normal,
    /// 95 % of the budget or more, under 100 %.
    High,
    /// At or over the budget.
    Over,
}

impl VramPressure {
    /// The pressure at a fill of `permille` (usage × 1000 / budget).
    pub fn from_permille(permille: u64) -> VramPressure {
        if permille >= 1000 {
            VramPressure::Over
        } else if permille >= 950 {
            VramPressure::High
        } else {
            VramPressure::Normal
        }
    }
}

/// The card's fill (per mille) at the last budget read, if one was made in
/// the last [`FILL_STALE_MS`].
pub fn last_device_fill_permille() -> Option<u64> {
    let at = LAST_FILL[1].load(std::sync::atomic::Ordering::Relaxed);
    let now = crate::pace::now_ns() / 1_000_000 + 1;
    (at != 0 && now.saturating_sub(at) <= FILL_STALE_MS)
        .then(|| LAST_FILL[0].load(std::sync::atomic::Ordering::Relaxed))
}

/// The card's fill for the measures kept for "at the budget" (the texture
/// burst, the kept mips' peak trim, the quarantine's early release): usage
/// per mille of the budget, and at least 1000 while the card is as good as
/// full ([`wddm::short`]). A card is full a little before usage says so,
/// and a cutscene's textures take the last of it in a second.
pub fn fill_permille(b: &victory_mem::Budget) -> u64 {
    let pm = b
        .device_usage
        .saturating_mul(1000)
        .checked_div(b.device_budget)
        .unwrap_or(0);
    if pm > 0 && wddm::short() {
        pm.max(1000)
    } else {
        pm
    }
}

/// The pressure at the last budget read ([`VramPressure`]); `Normal` with
/// no recent read. Two atomic loads: no Vulkan query.
pub fn vram_pressure() -> VramPressure {
    last_device_fill_permille().map_or(VramPressure::Normal, VramPressure::from_permille)
}

/// The WDDM budget [`budget`] last read (0: none yet), for
/// [`device_fill_fast`] and [`wddm::Watch`].
static OS_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns the cached WDDM per-process budget last read by [`budget`] (0 if none).
pub(crate) fn os_budget_cached() -> u64 {
    OS_BUDGET.load(std::sync::atomic::Ordering::Relaxed)
}

/// The card's fill (usage / budget) from `VK_EXT_memory_budget` alone, with
/// the WDDM budget [`budget`] last read (T1.8: that one builds a DXGI
/// factory per call). Cheap enough to look at before the full [`budget`];
/// 0.0 without a figure.
pub fn device_fill_fast(dev: &Device) -> f64 {
    budget_fast(dev).device_fill()
}

/// [`device_fill_fast`]'s figures: the card's usage and budget (the budget
/// the smaller of Vulkan's and the WDDM one [`budget`] last read). Host
/// figures are left at zero.
pub fn budget_fast(dev: &Device) -> victory_mem::Budget {
    let out = budget_whole(dev);
    let out = hold_back(
        out,
        FEATURE_RESERVE.load(std::sync::atomic::Ordering::Relaxed),
    );
    note_fill(&out);
    out
}

/// [`budget_fast`] without what [`set_feature_reserve`] holds back.
pub fn budget_whole(dev: &Device) -> victory_mem::Budget {
    let mut mb = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut mb);
    // SAFETY: a plain query on our physical device; `mb` outlives the call.
    unsafe {
        dev.instance
            .get_physical_device_memory_properties2(dev.pdev, &mut p2)
    };
    let mut out = victory_mem::Budget::default();
    for i in 0..dev.mem.memory_heap_count as usize {
        if dev.mem.memory_heaps[i]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            out.device_budget += mb.heap_budget[i];
            out.device_usage += mb.heap_usage[i];
        }
    }
    out.device_usage = out.device_usage.saturating_sub(wddm::hidden());
    let os = OS_BUDGET.load(std::sync::atomic::Ordering::Relaxed);
    if os > 0 {
        out.device_budget = if out.device_budget == 0 {
            os
        } else {
            out.device_budget.min(os)
        };
    }
    apply_sim_ballast(
        cap_budget(out, wddm::capacity()),
        SIM_BALLAST_BYTES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Bytes of the card's budget held back for memory a library is about to take
/// (DLSS's features: NGX allocates them itself, at WDDM's default priority of
/// 0.5, so on a full card they are demoted before any texture of ours).
static FEATURE_RESERVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Holds `bytes` of the budget back (0: none) until the next call: everything
/// that reads [`budget`] or [`budget_fast`] sees a smaller card, so textures,
/// kept mips, structures and the sparse pool make room as they do under any
/// other pressure, and nothing grows into it.
pub fn set_feature_reserve(bytes: u64) {
    FEATURE_RESERVE.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// `b` with `bytes` less device budget, but never under three quarters of it
/// (nor 0, which means "no figure").
fn hold_back(mut b: victory_mem::Budget, bytes: u64) -> victory_mem::Budget {
    b.device_budget -= bytes.min(b.device_budget / 4);
    b
}

#[cfg(test)]
mod sim_vram_tests {
    use super::*;

    #[test]
    fn vk_cpu_spill_the_budget_is_never_over_what_the_card_holds() {
        let b = victory_mem::Budget {
            device_usage: 14_904 << 20,
            device_budget: 14_983 << 20,
            ..Default::default()
        };
        assert_eq!(cap_budget(b, None), b);
        assert_eq!(cap_budget(b, Some(15_300 << 20)), b, "the smaller one");
        let c = cap_budget(b, Some(14_500 << 20));
        assert_eq!(c.device_budget, 14_500 << 20);
        assert_eq!(c.device_usage, b.device_usage);
        assert!(c.device_fill() > 1.0, "over by what is demoted");
        // No budget figure stays none; a figure never becomes none.
        assert_eq!(cap_budget(Default::default(), Some(5)).device_budget, 0);
        assert_eq!(cap_budget(b, Some(0)).device_budget, 1);
    }

    #[test]
    fn vk_cpu_a_feature_reserve_makes_pressure_and_never_takes_the_budget() {
        let marks = victory_mem::Watermarks::DEFAULT;
        // A 16 GB card just under the high line.
        let b = victory_mem::Budget {
            device_usage: 13_400 << 20,
            device_budget: 14_900 << 20,
            ..Default::default()
        };
        assert_eq!(hold_back(b, 0), b);
        assert_eq!(b.headroom(&marks).pressure, 0);
        let held = hold_back(b, 520 << 20);
        assert_eq!(held.device_usage, b.device_usage);
        assert!(held.headroom(&marks).pressure > 0);
        assert_eq!(held.headroom(&marks).room, 0);
        // A small card keeps most of its budget; no figure stays none.
        assert_eq!(hold_back(b, u64::MAX).device_budget, 11_175 << 20);
        assert_eq!(hold_back(Default::default(), 1 << 30).device_budget, 0);
    }

    #[test]
    fn apply_sim_ballast_subtracts_usage_and_budget() {
        let raw = victory_mem::Budget {
            device_usage: 5000 << 20,
            device_budget: 14900 << 20,
            host_usage: 500 << 20,
            host_budget: 16000 << 20,
        };
        let eff = apply_sim_ballast(raw, 4000 << 20);
        assert_eq!(eff.device_usage, 1000 << 20);
        assert_eq!(eff.device_budget, 10900 << 20);
        assert_eq!(eff.host_usage, raw.host_usage);
        assert_eq!(eff.host_budget, raw.host_budget);

        let clamped = apply_sim_ballast(raw, 20000 << 20);
        assert_eq!(clamped.device_usage, 0);
        assert_eq!(clamped.device_budget, 0);
    }

    #[test]
    fn tight_vram_detection_matches_12gb_and_16gb_cards() {
        assert!(!tight_vram_for(None, 0));
        assert!(tight_vram_for(None, 8192 << 20));
        assert!(tight_vram_for(None, 12288 << 20));
        assert!(tight_vram_for(None, 13312 << 20));
        assert!(!tight_vram_for(None, 15995 << 20));
        assert!(!tight_vram_for(None, 24576 << 20));
        assert!(tight_vram_for(Some("1"), 15995 << 20));
        assert!(!tight_vram_for(Some("0"), 12288 << 20));
    }

    #[test]
    fn mid_vram_is_for_16gb_cards_alone() {
        for (mb, mid) in [
            (0u64, false),
            (12288, false),
            (13312, false),
            (15995, true),
            (16384, true),
            (20480, false),
            (24576, false),
        ] {
            assert_eq!(mid_vram_for(None, false, mb << 20), mid, "{mb} MB");
        }
        assert!(!mid_vram_for(Some("0"), false, 15995 << 20));
        assert!(mid_vram_for(Some("1"), false, 24576 << 20));
        assert!(!mid_vram_for(Some("1"), true, 12288 << 20), "tight wins");
    }
}
