//! Live card-memory bytes by allocator (main 12-03, run 1191: device use
//! 19.3 GB of a 16 GB budget with no breakdown). Diagnostics only: counts
//! what our allocators hold, not what the driver adds.

use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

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
    }
    s
}

#[derive(Default)]
struct Driver {
    /// memory object id → (heap, object type, bytes).
    live: std::collections::HashMap<u64, (u32, i32, u64)>,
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
            d.live.insert(
                e.memory_object_id,
                (e.heap_index, e.object_type.as_raw(), e.size),
            );
        }
        E::FREE | E::UNIMPORT => {
            d.live.remove(&e.memory_object_id);
        }
        _ => {}
    }
}
