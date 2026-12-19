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
pub mod bar;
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
pub mod release;
pub mod residency;
pub mod sparse;
pub mod staging;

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

/// The budget now (`VK_EXT_memory_budget`, plus the WDDM figure on Windows).
///
/// Device = the DEVICE_LOCAL heaps, host = the others. On Windows the card's
/// budget is the smaller of the Vulkan figure and the WDDM local-segment
/// budget when both are there; usage always comes from Vulkan. Zero means
/// no figure (`Budget::reclaim` then does nothing).
pub fn budget(dev: &Device) -> victory_mem::Budget {
    // VK_EXT_memory_budget: left at zero if the extension was not enabled.
    let mut mb = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut mb);
    // SAFETY: a plain query on our physical device; `mb` outlives the call.
    unsafe {
        dev.instance
            .get_physical_device_memory_properties2(dev.pdev, &mut p2)
    };
    let mut out = victory_mem::Budget::default();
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
    // The WDDM figure, for the card's own LUID (None off Windows).
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut p2id = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: a plain query on our physical device; `id` outlives the call.
    unsafe {
        dev.instance
            .get_physical_device_properties2(dev.pdev, &mut p2id)
    };
    if id.device_luid_valid == vk::TRUE
        && let Some(os) = crate::platform::os_budget(id.device_luid)
        && os.budget > 0
    {
        out.device_budget = if out.device_budget == 0 {
            os.budget
        } else {
            out.device_budget.min(os.budget)
        };
        OS_BUDGET.store(os.budget, std::sync::atomic::Ordering::Relaxed);
    }
    note_fill(&out);
    out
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
    let permille = (u128::from(b.device_usage) * 1000 / u128::from(b.device_budget)) as u64;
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

/// The pressure at the last budget read ([`VramPressure`]); `Normal` with
/// no recent read. Two atomic loads: no Vulkan query.
pub fn vram_pressure() -> VramPressure {
    last_device_fill_permille().map_or(VramPressure::Normal, VramPressure::from_permille)
}

/// The WDDM budget [`budget`] last read (0: none yet), for
/// [`device_fill_fast`].
static OS_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
    let os = OS_BUDGET.load(std::sync::atomic::Ordering::Relaxed);
    if os > 0 {
        out.device_budget = if out.device_budget == 0 {
            os
        } else {
            out.device_budget.min(os)
        };
    }
    note_fill(&out);
    out
}
