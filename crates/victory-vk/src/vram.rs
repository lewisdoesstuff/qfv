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
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since main 12-04 (runs 1312-1314: mean 259-297 ms vs
    // 325-335 without); `VICTORY_VK_MEM_PRIO=0` turns it off.
    if !*ON.get_or_init(|| std::env::var("VICTORY_VK_MEM_PRIO").map_or(true, |v| v != "0")) {
        return None;
    }
    Some(match site {
        Site::Sparse => 0.25,
        Site::Images => 0.75,
        Site::Bar => 1.0,
        Site::Buffer => 0.75,
    })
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
}

const NAMES: [&str; 4] = ["buffers", "bar", "images", "sparse"];
static LIVE: [AtomicI64; 4] = [const { AtomicI64::new(0) }; 4];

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
    s.push_str(&format!(" images_placed={}MB", IMAGES_PLACED.load(Relaxed) >> 20));
    let d = driver().lock().unwrap_or_else(|e| e.into_inner());
    if !d.live.is_empty() {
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
        v.sort_by(|a, b| b.1.1.cmp(&a.1.1));
        s.push_str(&format!(" | h0 imports={}MB, by size:", imp >> 20));
        for (size, (n, total)) in v.iter().take(10) {
            s.push_str(&format!(" {}KBx{n}={}MB", size >> 10, total >> 20));
        }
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
    (std::collections::HashSet<u64>, std::collections::HashSet<(u64, u64)>),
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
pub unsafe extern "system" fn driver_report(
    data: *const ash::vk::DeviceMemoryReportCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) {
    use ash::vk::DeviceMemoryReportEventTypeEXT as E;
    // SAFETY: the driver passes a valid event for the call.
    let Some(e) = (unsafe { data.as_ref() }) else {
        return;
    };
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
