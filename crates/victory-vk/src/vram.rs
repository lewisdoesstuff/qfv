//! Live card-memory bytes by allocator (main 12-03, run 1191: device use
//! 19.3 GB of a 16 GB budget with no breakdown). Diagnostics only: counts
//! what our allocators hold, not what the driver adds.

use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

/// Memory priorities (main 12-04, run 1306: the process holds 15.1 GB
/// dedicated + 6.0 GB shared; ~2.5 GB of device-local allocations were
/// demoted, and none had a priority): VK_EXT_memory_priority values per
/// allocator, so the driver demotes the sparse pool (title memory, much of
/// it cold) before image arenas and the class C BAR arena. `None`: off.
pub fn priority(site: Site) -> Option<f32> {
    // Always on since main 12-04 (runs 1312-1314: mean 259-297 ms vs
    // 325-335 without).
    Some(match site {
        Site::Sparse => 0.25,
        Site::Images => 0.75,
        // The upscaler's and the frame generator's images, the E5 targets'
        // twins and what every flip or release reads: written and read every
        // frame, a few hundred MB in all. They had no priority at all until
        // 12-23, which is 0.5: under every cold texture of the arena.
        Site::Scratch => 0.90,
        // Keep RT BLAS/TLAS slabs, RT build scratch, and descriptor buffers
        // above cold image arenas (0.75) so WDDM never demotes active RT
        // structures over PCIe near the VRAM budget.
        Site::Buffer => 0.90,
        Site::Bar => 1.0,
    })
}

/// `ai` with `site`'s priority, for an allocation made outside the counted
/// allocators (`prio` is the caller's, alive for the call). Every device-local
/// `vkAllocateMemory` needs one: without it WDDM takes 0.5, and demotes the
/// memory before anything the arena holds.
pub fn with_priority<'a>(
    dev: &crate::device::Device,
    ai: ash::vk::MemoryAllocateInfo<'a>,
    prio: &'a mut ash::vk::MemoryPriorityAllocateInfoEXT<'a>,
    site: Site,
) -> ash::vk::MemoryAllocateInfo<'a> {
    match priority(site).filter(|_| dev.feats.priority.memory_priority != 0) {
        Some(p) => {
            prio.priority = p;
            ai.push_next(prio)
        }
        None => ai,
    }
}

/// Who made the memory.
#[derive(Clone, Copy, Debug)]
pub enum Site {
    /// `Device::buffer` with memory that is not host-visible.
    Buffer = 0,
    /// The host-visible card memory (`mem::bar`).
    Bar = 1,
    /// Image arenas' blocks (`mem::image_arena`).
    Images = 2,
    /// The memory path's sparse pool blocks (`mem::sparse`).
    Sparse = 3,
    /// Dedicated upscaling and E5 images outside the arena.
    Scratch = 4,
}

const NAMES: [&str; 5] = ["buffers", "bar", "images", "sparse", "scratch"];
static LIVE: [AtomicI64; NAMES.len()] = [const { AtomicI64::new(0) }; NAMES.len()];

pub fn made(site: Site, bytes: u64) {
    LIVE[site as usize].fetch_add(bytes as i64, Relaxed);
}

pub fn freed(site: Site, bytes: u64) {
    LIVE[site as usize].fetch_sub(bytes as i64, Relaxed);
}

/// Bytes of live places in the image arenas (main 12-03, run 1215: 8.4 GB of
/// image blocks; held by live images or by part-empty blocks?).
static IMAGES_PLACED: AtomicI64 = AtomicI64::new(0);

pub fn placed(bytes: i64) {
    IMAGES_PLACED.fetch_add(bytes, Relaxed);
}

/// `buffers=… bar=… images=… sparse=…` in MB, then the driver's own report
/// when `VICTORY_VK_MEMREPORT=1` (`heap/object type=MB`, live).
pub fn report() -> String {
    let mut s = String::new();
    for (i, n) in NAMES.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{n}={}MB", LIVE[i].load(Relaxed) >> 20));
    }
    s.push_str(&format!(
        " images_placed={}MB allocs={} allocs_peak={}",
        IMAGES_PLACED.load(Relaxed) >> 20,
        live_allocs(),
        peak_allocs()
    ));
    let d = driver().lock().unwrap_or_else(|e| e.into_inner());
    if !d.live.is_empty() {
        // The driver's own count of live memory objects (VRAM reclaim 12-18:
        // the ground truth for `allocs=`, which leaves out one-off objects).
        let objs = d
            .live
            .values()
            .filter(|&&(_, ty, _)| ty == ash::vk::ObjectType::DEVICE_MEMORY.as_raw())
            .count();
        s.push_str(&format!(" driver_memory_objects={objs}"));
        let mut by: std::collections::BTreeMap<(u32, i32), u64> = Default::default();
        for &(heap, ty, size) in d.live.values() {
            *by.entry((heap, ty)).or_default() += size;
        }
        s.push_str(" | driver:");
        for ((heap, ty), b) in by {
            if b >= 1 << 20 {
                s.push_str(&format!(" h{heap}/{}={}MB", type_name(ty), b >> 20));
            }
        }
        // Heap 0 memory objects by size (main 12-04: 2.6 GB of heap 0 was
        // in none of our books): imports apart, then the sizes held most.
        let mut imp = 0u64;
        let mut sizes: std::collections::BTreeMap<u64, (u32, u64)> = Default::default();
        for (id, &(heap, ty, size)) in &d.live {
            if heap != 0 || ty != ash::vk::ObjectType::DEVICE_MEMORY.as_raw() {
                continue;
            }
            if d.imported.contains(id) {
                imp += size;
                continue;
            }
            let e = sizes.entry(size).or_default();
            e.0 += 1;
            e.1 += size;
        }
        let mut v: Vec<(u64, (u32, u64))> = sizes.into_iter().collect();
        v.sort_by_key(|b| std::cmp::Reverse(b.1.1));
        s.push_str(&format!(" | h0 imports={}MB, by size:", imp >> 20));
        for (size, (n, total)) in v.iter().take(10) {
            s.push_str(&format!(" {}KBx{n}={}MB", size >> 10, total >> 20));
        }
    }
    s
}

/// M9 (master plan T2.6(3)): where a GPU-visible allocation in system
/// memory was made. Named allocators, or the caller of `Device::buffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SysSite {
    Named(&'static str),
    At(&'static std::panic::Location<'static>),
}

impl std::fmt::Display for SysSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SysSite::Named(n) => f.write_str(n),
            SysSite::At(at) => {
                // The file's last two parts are enough to find it.
                let file = at.file().replace('\\', "/");
                let mut parts = file.rsplit('/');
                let name = parts.next().unwrap_or("");
                match parts.next() {
                    Some(dir) => write!(f, "{dir}/{name}:{}", at.line()),
                    None => write!(f, "{name}:{}", at.line()),
                }
            }
        }
    }
}

/// Live allocations in memory types without `DEVICE_LOCAL` (what WDDM shows
/// as the process's "shared" GPU memory, read by the card over PCIe), by
/// `VkDeviceMemory` handle: site and bytes.
static SYS: std::sync::Mutex<Option<std::collections::HashMap<u64, (SysSite, u64)>>> =
    std::sync::Mutex::new(None);

/// VRAM reclaim (12-18): what a live `VkDeviceMemory` of ours is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemKind {
    /// A buffer in a `DEVICE_LOCAL` type (split by site in
    /// [`buf_sites_report`]: the 12-18 playtest's +320 MB cutscene jump in
    /// `buffers=` had no breakdown).
    LocalBuffer,
    /// ReBAR shader input charged here because Device::free only deducts
    /// unmapped buffers from Site::Buffer.
    MappedInput,
    /// Anything else we count (image arena blocks, sparse pool blocks, BAR,
    /// system-memory buffers).
    Other,
}

/// Every live `VkDeviceMemory` the counted allocators hold, by handle: kind,
/// site and bytes. Its size is [`live_allocs`]: NVIDIA on Windows allows
/// 4,096 `vkAllocateMemory` objects (`maxMemoryAllocationCount`), and the
/// image arena's 1 MiB dedicated threshold makes many more of them.
static MEMS: std::sync::Mutex<Option<std::collections::HashMap<u64, (MemKind, SysSite, u64)>>> =
    std::sync::Mutex::new(None);
/// `MEMS.len()`, read without the lock.
static LIVE_ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The most [`LIVE_ALLOCS`] has been.
static PEAK_ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `memory` (`bytes`) was allocated by `site`: one more live allocation.
pub fn mem_made(memory: ash::vk::DeviceMemory, bytes: u64, kind: MemKind, site: SysSite) {
    let raw = ash::vk::Handle::as_raw(memory);
    if raw == 0 {
        return;
    }
    let mut m = MEMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if m.get_or_insert_with(Default::default)
        .insert(raw, (kind, site, bytes))
        .is_none()
    {
        let n = LIVE_ALLOCS.fetch_add(1, Relaxed) + 1;
        PEAK_ALLOCS.fetch_max(n, Relaxed);
    }
}

/// `memory` is being freed (a no-op unless [`mem_made`] counted it).
pub fn mem_freed(memory: ash::vk::DeviceMemory) {
    let mut m = MEMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(m) = m.as_mut()
        && let Some((kind, _, bytes)) = m.remove(&ash::vk::Handle::as_raw(memory))
    {
        if kind == MemKind::MappedInput {
            freed(Site::Buffer, bytes);
        }
        LIVE_ALLOCS.fetch_sub(1, Relaxed);
    }
}

pub(crate) fn mapped_input(memory: ash::vk::DeviceMemory, name: &'static str) {
    let mut g = MEMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((kind, site, bytes)) = g
        .as_mut()
        .and_then(|m| m.get_mut(&ash::vk::Handle::as_raw(memory)))
    {
        debug_assert_eq!(*kind, MemKind::LocalBuffer);
        *kind = MemKind::MappedInput;
        *site = SysSite::Named(name);
        made(Site::Buffer, *bytes);
    }
}

/// Names the site of a counted allocation after the fact (a module that
/// takes a `Device::buffer` and is the buffer's real owner).
pub fn mem_site(memory: ash::vk::DeviceMemory, name: &'static str) {
    let mut m = MEMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(e) = m
        .as_mut()
        .and_then(|m| m.get_mut(&ash::vk::Handle::as_raw(memory)))
    {
        e.1 = SysSite::Named(name);
    }
}

/// Wave D: [`mem_site`] for both books (the live allocations and, for a
/// system-memory one, the `sys=` report), so a pooled buffer shows by name
/// instead of by its `Device::buffer` caller's line.
pub fn sys_site(memory: ash::vk::DeviceMemory, name: &'static str) {
    mem_site(memory, name);
    let mut m = SYS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(e) = m
        .as_mut()
        .and_then(|m| m.get_mut(&ash::vk::Handle::as_raw(memory)))
    {
        e.0 = SysSite::Named(name);
    }
}

/// Live `vkAllocateMemory` objects the counted allocators hold (lock-free).
/// One-off startup allocations (pipelines' scratch, the magenta and
/// composite images, …) are not counted: a few dozen.
pub fn live_allocs() -> u64 {
    LIVE_ALLOCS.load(Relaxed)
}

/// The most [`live_allocs`] has been since the start.
pub fn peak_allocs() -> u64 {
    PEAK_ALLOCS.load(Relaxed)
}

/// `buf_local=MB/n top: site=MB/n ...`: the live device-local buffers by
/// site, largest first (what `buffers=` is made of).
pub fn buf_sites_report() -> String {
    let g = MEMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(m) = g.as_ref() else {
        return "buf_local=0MB/0".into();
    };
    let mut by: std::collections::HashMap<SysSite, (u64, u64)> = Default::default();
    let mut total = 0u64;
    for &(kind, site, bytes) in m.values() {
        if kind == MemKind::Other {
            continue;
        }
        let e = by.entry(site).or_default();
        e.0 += bytes;
        e.1 += 1;
        total += bytes;
    }
    drop(g);
    let n = by.values().map(|v| v.1).sum();
    sys_format(total, n, by).replacen("sys=", "buf_local=", 1)
}

/// Whether memory type `ty` of `mem` lives in system memory (no
/// `DEVICE_LOCAL`).
pub fn sys_type(mem: &ash::vk::PhysicalDeviceMemoryProperties, ty: u32) -> bool {
    mem.memory_types.get(ty as usize).is_some_and(|t| {
        !t.property_flags
            .contains(ash::vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })
}

/// `memory` (`bytes`, of type `ty`) was made by `site`: counted for M9 if
/// the type is in system memory.
pub fn sys_made(
    mem: &ash::vk::PhysicalDeviceMemoryProperties,
    ty: u32,
    memory: ash::vk::DeviceMemory,
    bytes: u64,
    site: SysSite,
) {
    if !sys_type(mem, ty) {
        mem_made(memory, bytes, MemKind::LocalBuffer, site);
        return;
    }
    mem_made(memory, bytes, MemKind::Other, site);
    let mut m = SYS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    m.get_or_insert_with(Default::default)
        .insert(ash::vk::Handle::as_raw(memory), (site, bytes));
}

/// `memory` is being freed (a no-op unless [`sys_made`] counted it).
pub fn sys_freed(memory: ash::vk::DeviceMemory) {
    mem_freed(memory);
    let mut m = SYS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(m) = m.as_mut() {
        m.remove(&ash::vk::Handle::as_raw(memory));
    }
}

/// `sys=MB/n top: site=MB/n ...`: the live system-memory allocations of
/// ours by site, largest first (M9: the GPU-read buffers to move to VRAM).
pub fn sys_report() -> String {
    let g = SYS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(m) = g.as_ref() else {
        return "sys=0MB/0".into();
    };
    let mut by: std::collections::HashMap<SysSite, (u64, u64)> = Default::default();
    let mut total = 0u64;
    for &(site, bytes) in m.values() {
        let e = by.entry(site).or_default();
        e.0 += bytes;
        e.1 += 1;
        total += bytes;
    }
    drop(g);
    sys_format(total, by.values().map(|v| v.1).sum(), by)
}

fn sys_format(total: u64, n: u64, by: std::collections::HashMap<SysSite, (u64, u64)>) -> String {
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by(|a, b| {
        b.1.0
            .cmp(&a.1.0)
            .then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    let mut s = format!("sys={}MB/{n} top:", total >> 20);
    for (site, (bytes, count)) in v.iter().take(8) {
        s.push_str(&format!(
            " {site}={:.1}MB/{count}",
            *bytes as f64 / f64::from(1u32 << 20)
        ));
    }
    // Wave D: the many-small sites the byte order hides (run 2420: ~490 of
    // the 691 system-memory objects sat under the top 8 by bytes), by count,
    // and what the two lists leave out.
    let mut by_n: Vec<_> = v.iter().skip(8).collect();
    by_n.sort_by(|a, b| {
        b.1.1
            .cmp(&a.1.1)
            .then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    let shown: Vec<_> = by_n.iter().take(4).filter(|e| e.1.1 > 1).collect();
    if !shown.is_empty() {
        s.push_str(" by_count:");
        for (site, (bytes, count)) in &shown {
            s.push_str(&format!(
                " {site}={:.1}MB/{count}",
                *bytes as f64 / f64::from(1u32 << 20)
            ));
        }
    }
    let rest = v.len().saturating_sub(8 + shown.len());
    if rest > 0 {
        let (rb, rn) = by_n
            .iter()
            .skip(shown.len())
            .fold((0u64, 0u64), |(b, c), e| (b + e.1.0, c + e.1.1));
        s.push_str(&format!(
            " rest={:.1}MB/{rn}@{rest}",
            rb as f64 / f64::from(1u32 << 20)
        ));
    }
    s
}

/// `VICTORY_VK_NAMED_SITES=1` (main 12-03, run 1215: the sparse pool held
/// 5.8 GB): the distinct 64 KiB title pages each naming site has named, in
/// MB, on the memory line. Diagnostic: a hash set per site.
pub fn named_sites_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NAMED_SITES").as_deref() == Ok("1"))
}

/// Per site: the pages named, and the exact ranges seen (a repeat is skipped).
type Sites = std::collections::BTreeMap<
    &'static str,
    (
        std::collections::HashSet<u64>,
        std::collections::HashSet<(u64, u64)>,
    ),
>;

fn sites() -> &'static std::sync::Mutex<Sites> {
    static S: std::sync::OnceLock<std::sync::Mutex<Sites>> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

/// Notes that `site` named `len` bytes at title address `at`.
pub fn note_named_site(at: u64, len: u64, site: &'static str) {
    if len == 0 {
        return;
    }
    let (first, last) = (at >> 16, (at + len - 1) >> 16);
    let mut s = sites().lock().unwrap_or_else(|e| e.into_inner());
    let (set, seen) = s.entry(site).or_default();
    if !seen.insert((at, len)) {
        return;
    }
    // A huge range (a root view to a buffer's end) is counted whole.
    for p in first..=last {
        set.insert(p);
    }
}

/// Of the 64 KiB title pages `pages` (`va >> 16`): per site, how many it
/// has named, and how many no site named. Diagnostic (`vk sparse dup`).
pub fn named_sites_split(pages: &[u64]) -> (Vec<(&'static str, u64)>, u64) {
    let s = sites().lock().unwrap_or_else(|e| e.into_inner());
    let mut per: Vec<(&'static str, u64)> = s.keys().map(|&k| (k, 0)).collect();
    let mut none = 0u64;
    for p in pages {
        let mut any = false;
        for (i, (_, (set, _))) in s.iter().enumerate() {
            if set.contains(p) {
                per[i].1 += 1;
                any = true;
            }
        }
        if !any {
            none += 1;
        }
    }
    per.retain(|e| e.1 > 0);
    (per, none)
}

/// `site=MB …` and the union, or empty when off.
pub fn named_sites_report() -> String {
    if !named_sites_on() {
        return String::new();
    }
    let s = sites().lock().unwrap_or_else(|e| e.into_inner());
    let mut all = std::collections::HashSet::new();
    let mut out = String::new();
    for (n, (set, _)) in s.iter() {
        out.push_str(&format!("{n}={}MB ", set.len() >> 4));
        all.extend(set.iter().copied());
    }
    out.push_str(&format!("union={}MB", all.len() >> 4));
    out
}

/// T3.2 Phase 0: `VICTORY_VK_NAMED_A=1` turns on the class A GPU-read meter
/// (`Engine::set_named_meter`): bytes of class A title memory the released
/// lists name, by 16 MiB bucket, printed as `named_a=` on the memory line.
/// Off by default (a pass over the named ranges per submission).
pub fn named_a_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NAMED_A").is_ok_and(|v| v.trim() == "1"))
}

/// `[0x…:MB/f …]`: the top 16 buckets of `(bucket start, named bytes)` over
/// `frames` frames, most first, MB a frame with one decimal; `[]` for none.
pub fn named_a_format(buckets: &[(u64, u64)], frames: u64) -> String {
    let mut v: Vec<(u64, u64)> = buckets.iter().copied().filter(|b| b.1 > 0).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let frames = frames.max(1) as f64;
    let mut s = String::from("[");
    for (i, (at, bytes)) in v.iter().take(16).enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!(
            "{at:#x}:{:.1}",
            *bytes as f64 / f64::from(1u32 << 20) / frames
        ));
    }
    s.push(']');
    s
}

/// T3.2 class C texture refresh (`VICTORY_VK_CLASS_C_TEX=copy`, default
/// off): the GPU detile of a class C texture source reads the BAR arena on
/// the card (no CPU read of write-combined memory), and a CPU-detiled
/// subresource reads only its own bytes. The engine side (which textures
/// are refreshed) is `Engine::set_class_c_refresh`.
pub fn class_c_tex_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_CLASS_C_TEX").is_ok_and(|v| v.trim().eq_ignore_ascii_case("copy"))
    })
}

/// Whether a class C texture upload reads its source on the card (a GPU
/// detile job reads the BAR arena's device address; a CPU job reads only its
/// own subresource's bytes) instead of copying the whole texture out of the
/// BAR on the CPU. On (`VICTORY_VK_CLASS_C_CARD_READ=0` off), and always with
/// [`class_c_tex_copy`]: the per-frame refresh of sampled class C textures
/// (the UI glyph cache, `victory-gpu`'s `vk_tex/class_c_refresh.rs`) relies on
/// it.
pub fn class_c_card_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        class_c_tex_copy() || std::env::var("VICTORY_VK_CLASS_C_CARD_READ").as_deref() != Ok("0")
    })
}

/// `VICTORY_VK_CLASS_C_TEX_MB` (default 64): the most class C texture bytes
/// refreshed in one release.
pub fn class_c_tex_cap() -> u64 {
    std::env::var("VICTORY_VK_CLASS_C_TEX_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(64)
        .saturating_mul(1 << 20)
}

/// Class C subresources the GPU detiled straight from the BAR arena, and
/// bytes read on the CPU for the class C subresources it could not take.
pub static CLASS_C_CARD_SUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CLASS_C_CPU_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Placed class C arenas (BAR homes): title start → (end, device address).
static BAR_HOMES: std::sync::Mutex<std::collections::BTreeMap<u64, (u64, u64, ash::vk::Buffer)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A BAR arena is placed at title `[at, at + len)`, `address` on the card,
/// its whole span bound to `buffer` (a title buffer: `TRANSFER_SRC`).
pub fn bar_home_add(at: u64, len: u64, address: u64, buffer: ash::vk::Buffer) {
    BAR_HOMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(at, (at.saturating_add(len), address, buffer));
}

/// The arena buffer holding title bytes `[start, end)` and the offset of
/// `start` in it, when the range lies whole in one placed BAR arena.
pub fn bar_home_buffer(start: u64, end: u64) -> Option<(ash::vk::Buffer, u64)> {
    let homes = BAR_HOMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (&at, &(home_end, _, buffer)) = homes.range(..=start).next_back()?;
    (end <= home_end && start < end).then_some((buffer, start - at))
}

/// The arena at `at` is going (call before its retire).
pub fn bar_home_remove(at: u64) {
    BAR_HOMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&at);
}

/// The device address of title byte `start` when `[start, end)` lies whole
/// in one placed BAR arena.
pub fn bar_home_address(start: u64, end: u64) -> Option<u64> {
    let homes = BAR_HOMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (&at, &(home_end, address, _)) = homes.range(..=start).next_back()?;
    (end <= home_end && start < end).then(|| address + (start - at))
}

#[derive(Default)]
struct Driver {
    /// memory object id → (heap, object type, bytes).
    live: std::collections::HashMap<u64, (u32, i32, u64)>,
    /// The ids that came in as imports (main 12-04: which heap they land in).
    imported: std::collections::HashSet<u64>,
}

fn driver() -> &'static std::sync::Mutex<Driver> {
    static D: std::sync::OnceLock<std::sync::Mutex<Driver>> = std::sync::OnceLock::new();
    D.get_or_init(Default::default)
}

fn type_name(ty: i32) -> String {
    use ash::vk::ObjectType as O;
    match O::from_raw(ty) {
        O::UNKNOWN => "unknown".into(),
        O::DEVICE => "device".into(),
        O::QUEUE => "queue".into(),
        O::COMMAND_BUFFER | O::COMMAND_POOL => "cmd".into(),
        O::DEVICE_MEMORY => "memory".into(),
        O::BUFFER => "buffer".into(),
        O::IMAGE => "image".into(),
        O::IMAGE_VIEW => "view".into(),
        O::SHADER_MODULE => "module".into(),
        O::PIPELINE_CACHE => "pcache".into(),
        O::PIPELINE => "pipeline".into(),
        O::PIPELINE_LAYOUT => "playout".into(),
        O::DESCRIPTOR_POOL | O::DESCRIPTOR_SET => "dset".into(),
        O::QUERY_POOL => "query".into(),
        O::SWAPCHAIN_KHR => "swapchain".into(),
        O::ACCELERATION_STRUCTURE_KHR => "accel".into(),
        O::SEMAPHORE | O::FENCE | O::EVENT => "sync".into(),
        O::SHADER_EXT => "shaderobj".into(),
        o => format!("{o:?}"),
    }
}

/// `VK_EXT_device_memory_report`'s callback.
///
/// # Safety
/// `data` must be null or a valid pointer to a Vulkan
/// `VkDeviceMemoryReportCallbackDataEXT` for the duration of this call.
pub unsafe extern "system" fn driver_report(
    data: *const ash::vk::DeviceMemoryReportCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) {
    use ash::vk::DeviceMemoryReportEventTypeEXT as E;
    // SAFETY: the driver passes a valid event for the call.
    let Some(e) = (unsafe { data.as_ref() }) else {
        return;
    };
    // A large allocation of the driver's own (not one of our memory objects)
    // on the card: said with the thread it came in on, which is the thread
    // whose call made the driver allocate (12-19: `h0/device` 527 -> 1039 MB
    // late in 4K city runs, cause unknown).
    if e.ty == E::ALLOCATE
        && e.heap_index == 0
        && e.object_type != ash::vk::ObjectType::DEVICE_MEMORY
        && e.size >= 64 << 20
    {
        let thread = std::thread::current();
        tracing::warn!(
            mb = e.size >> 20,
            object_type = e.object_type.as_raw(),
            object = format_args!("{:#x}", e.object_handle),
            thread = thread.name().unwrap_or("(no name)"),
            "vk: the driver allocated card memory of its own (run 12-19: the vk-pipeline workers, in vkCreateGraphicsPipelines; the pool doubles 64/128/256 MB at the warm-up, 512 MB after ~5 min)"
        );
    }
    let mut d = driver().lock().unwrap_or_else(|e| e.into_inner());
    match e.ty {
        E::ALLOCATE | E::IMPORT => {
            if e.ty == E::IMPORT {
                d.imported.insert(e.memory_object_id);
            }
            d.live.insert(
                e.memory_object_id,
                (e.heap_index, e.object_type.as_raw(), e.size),
            );
        }
        E::FREE | E::UNIMPORT => {
            d.live.remove(&e.memory_object_id);
            d.imported.remove(&e.memory_object_id);
        }
        _ => {}
    }
}

#[cfg(test)]
mod sys_tests {
    use super::*;

    /// What WDDM demotes first: title memory it can be given back, then the
    /// arena's textures, and what every frame uses last.
    #[test]
    fn vk_cpu_priorities_put_every_frames_memory_over_cold_textures() {
        let p = |s| priority(s).unwrap();
        assert!(p(Site::Sparse) < p(Site::Images));
        for hot in [Site::Scratch, Site::Buffer, Site::Bar] {
            assert!(p(hot) > p(Site::Images), "{hot:?}");
            assert!(p(hot) > 0.5, "{hot:?}: no better than none");
        }
    }

    #[test]
    fn vk_cpu_sys_report_orders_sites_by_bytes() {
        let mut by = std::collections::HashMap::new();
        by.insert(SysSite::Named("staging"), (64u64 << 20, 2u64));
        by.insert(SysSite::Named("host_import"), (512 << 20, 40));
        let s = sys_format(576 << 20, 42, by);
        assert_eq!(
            s,
            "sys=576MB/42 top: host_import=512.0MB/40 staging=64.0MB/2"
        );
    }

    #[test]
    fn vk_cpu_sys_report_names_the_many_small_sites_by_count() {
        let mut by = std::collections::HashMap::new();
        for (i, name) in ["a", "b", "c", "d", "e", "f", "g", "h"].iter().enumerate() {
            by.insert(SysSite::Named(name), ((100 + i as u64) << 20, 1u64));
        }
        // Small but many: hidden under the top 8 by bytes before Wave D.
        by.insert(SysSite::Named("tables"), (2 << 20, 490));
        by.insert(SysSite::Named("one"), (1 << 10, 1));
        by.insert(SysSite::Named("two"), (2 << 10, 2));
        let s = sys_format(0, 0, by);
        assert!(s.contains(" by_count: tables=2.0MB/490 two=0.0MB/2"), "{s}");
        assert!(s.ends_with(" rest=0.0MB/1@1"), "{s}");
    }

    #[test]
    fn vk_cpu_named_a_lists_top_buckets_in_mb_per_frame() {
        assert_eq!(named_a_format(&[], 10), "[]");
        let b = [
            (0x1_0000_0000u64, 20u64 << 20),
            (0x2_0000_0000, 40 << 20),
            (0x3_0000_0000, 0),
        ];
        assert_eq!(named_a_format(&b, 10), "[0x200000000:4.0 0x100000000:2.0]");
        let many: Vec<(u64, u64)> = (0..20u64).map(|i| (i << 24, (i + 1) << 20)).collect();
        let s = named_a_format(&many, 1);
        assert_eq!(s.matches(':').count(), 16, "{s}");
        assert!(s.starts_with("[0x13000000:20.0"), "{s}");
    }

    #[test]
    fn vk_cpu_bar_homes_resolve_whole_ranges_only() {
        // Made-up title addresses no other test uses.
        let at = 0x7f00_0000_0000u64;
        let buffer = <ash::vk::Buffer as ash::vk::Handle>::from_raw(0xb0f);
        bar_home_add(at, 64 << 20, 0xdead_0000, buffer);
        assert_eq!(bar_home_address(at + 0x100, at + 0x200), Some(0xdead_0100));
        assert_eq!(
            bar_home_buffer(at + 0x100, at + 0x200),
            Some((buffer, 0x100))
        );
        assert_eq!(bar_home_buffer(at + 0x100, at + (65 << 20)), None);
        assert_eq!(bar_home_address(at, at + (64 << 20)), Some(0xdead_0000));
        assert_eq!(
            bar_home_address(at + 0x100, at + (65 << 20)),
            None,
            "past the end"
        );
        assert_eq!(bar_home_address(at - 1, at + 1), None, "before the start");
        assert_eq!(bar_home_address(at + 8, at + 8), None, "empty");
        bar_home_remove(at);
        assert_eq!(bar_home_address(at + 0x100, at + 0x200), None);
        assert_eq!(bar_home_buffer(at + 0x100, at + 0x200), None);
    }

    #[test]
    fn vk_cpu_sys_only_counts_memory_without_device_local() {
        use ash::vk;
        let mut mem = vk::PhysicalDeviceMemoryProperties::default();
        mem.memory_type_count = 2;
        mem.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        mem.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert!(!sys_type(&mem, 0));
        assert!(sys_type(&mem, 1));
        // A made-up handle no other test uses: counted, then gone.
        let h = <vk::DeviceMemory as vk::Handle>::from_raw(0x5157_0000_0001);
        sys_made(&mem, 0, h, 1 << 20, SysSite::Named("local"));
        assert!(!sys_report().contains("local="));
        sys_made(&mem, 1, h, 3 << 20, SysSite::Named("sys_test_site"));
        assert!(
            sys_report().contains("sys_test_site=3.0MB/1"),
            "{}",
            sys_report()
        );
        sys_freed(h);
        assert!(!sys_report().contains("sys_test_site"));
    }
}
