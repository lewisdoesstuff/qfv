//! The VRAM meter (`VICTORY_VRAM_METER=1`, diagnostics only): what of the
//! card's memory is ours, by kind and by the place in our image that made
//! it, against what the system says the process uses (main 11-28: 686's
//! 12.8 GB could not be accounted for by the lines that existed).
//!
//! How: the host device's creation methods are hooked in its method table
//! (one table for every interface version of the object). Each object
//! made is tagged with a small COM object of ours as private data
//! (`SetPrivateDataInterface`); it adds the object's bytes when tagged, and
//! the runtime releases it when the object is destroyed, which takes the
//! bytes away. So the counts are of what is alive, whoever let it go.
//!
//! Bytes: committed resources by `GetResourceAllocationInfo`, heaps by
//! their size, shader-visible descriptor heaps by descriptors times their
//! size. Placed resources count 0 (their heap counts), reserved ones 0
//! (their tiles' heaps count). On the card: default and GPU_UPLOAD heaps,
//! custom heaps preferring L1, and shader-visible descriptor heaps; the
//! rest is the PC's memory (upload, read-back, custom L0).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Kinds of what is counted.
const KINDS: usize = 7;
const KIND_NAMES: [&str; KINDS] = [
    "committed buffers",
    "committed textures",
    "heaps",
    "descriptor heaps",
    "placed resources",
    "reserved resources",
    "pipeline states",
];

/// The tag's private-data name.
const TAG: GUID = GUID::from_u128(0x5f1c_2a70_9b3e_4d61_a8c2_7e0d_4b19_c3a5);

/// Alive: (kind, on the card, site) -> (bytes, objects).
static ALIVE: Mutex<Option<HashMap<(u8, bool, usize), (u64, u64)>>> = Mutex::new(None);

/// Committed resources on the card: their nominal bytes (a buffer's width,
/// a texture's subresources as laid out for a copy), beside the allocation
/// the device gives them (ALIVE).
static NOMINAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reserved resources' tiles mapped to heap memory, net of unmaps (64 KiB
/// each): resource -> (a texture, tiles). A resource's go with it.
static TILES: Mutex<Option<HashMap<usize, (bool, i64)>>> = Mutex::new(None);

/// The card's bytes of objects destroyed lately (when, bytes): the driver
/// may hold their memory until the card is past them.
static RECENT: Mutex<std::collections::VecDeque<(std::time::Instant, u64)>> =
    Mutex::new(std::collections::VecDeque::new());

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_METER").as_deref() == Ok("1"))
}

fn count(key: (u8, bool, usize), bytes: u64, add: bool) {
    let mut g = ALIVE.lock().unwrap_or_else(|e| e.into_inner());
    let e = g.get_or_insert_with(HashMap::new).entry(key).or_default();
    if add {
        e.0 += bytes;
        e.1 += 1;
    } else {
        e.0 = e.0.saturating_sub(bytes);
        e.1 = e.1.saturating_sub(1);
    }
}

/// The tag: a bare COM object (IUnknown only).
#[repr(C)]
struct Tag {
    vtbl: *const TagVtbl,
    refs: AtomicU32,
    key: (u8, bool, usize),
    bytes: u64,
    /// For committed resources on the card: the nominal bytes.
    nominal: u64,
    /// For reserved resources: the object (its tiles' key).
    object: usize,
}

#[repr(C)]
struct TagVtbl {
    query: unsafe extern "system" fn(*mut Tag, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut Tag) -> u32,
    release: unsafe extern "system" fn(*mut Tag) -> u32,
}

static TAG_VTBL: TagVtbl = TagVtbl {
    query: tag_query,
    add_ref: tag_add_ref,
    release: tag_release,
};

unsafe extern "system" fn tag_query(
    this: *mut Tag,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: COM's contract: `out` is writable; `iid` readable.
    unsafe {
        if *iid == IUnknown::IID {
            tag_add_ref(this);
            *out = this.cast();
            HRESULT(0)
        } else {
            *out = std::ptr::null_mut();
            HRESULT(0x8000_4002u32 as i32)
        }
    }
}

unsafe extern "system" fn tag_add_ref(this: *mut Tag) -> u32 {
    // SAFETY: a live tag.
    unsafe { (*this).refs.fetch_add(1, Ordering::AcqRel) + 1 }
}

unsafe extern "system" fn tag_release(this: *mut Tag) -> u32 {
    // SAFETY: a live tag; the last release frees it.
    unsafe {
        let left = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let tag = Box::from_raw(this);
            count(tag.key, tag.bytes, false);
            if tag.nominal > 0 {
                NOMINAL.fetch_sub(tag.nominal, Ordering::Relaxed);
            }
            if tag.object != 0 {
                if let Some(m) = TILES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.remove(&tag.object);
                }
            }
            // Placed resources' bytes are their heap's: not freed with them.
            if tag.key.1 && tag.bytes > 0 && tag.key.0 != 4 {
                let mut r = RECENT.lock().unwrap_or_else(|e| e.into_inner());
                r.push_back((std::time::Instant::now(), tag.bytes));
                while r.front().is_some_and(|f| f.0.elapsed().as_secs() > 10) {
                    r.pop_front();
                }
            }
        }
        left
    }
}

/// Tags the object `ppv` points at (an ID3D12Object of some version).
///
/// # Safety
/// `ppv` holds a live object pointer the call just made.
unsafe fn tag(ppv: *mut *mut c_void, kind: u8, card: bool, bytes: u64, site: usize) {
    // SAFETY: the caller's.
    unsafe { tag_with(ppv, kind, card, bytes, site, 0, false) }
}

/// [`tag`], with a committed resource's nominal bytes, or (`reserved`) the
/// object noted for its tiles.
///
/// # Safety
/// As [`tag`].
unsafe fn tag_with(
    ppv: *mut *mut c_void,
    kind: u8,
    card: bool,
    bytes: u64,
    site: usize,
    nominal: u64,
    reserved: bool,
) {
    // SAFETY: the caller's.
    let raw = unsafe { *ppv };
    if raw.is_null() {
        return;
    }
    let key = (kind, card, site);
    count(key, bytes, true);
    if nominal > 0 {
        NOMINAL.fetch_add(nominal, Ordering::Relaxed);
    }
    let t = Box::into_raw(Box::new(Tag {
        vtbl: &TAG_VTBL,
        refs: AtomicU32::new(1),
        key,
        bytes,
        nominal,
        object: if reserved { raw as usize } else { 0 },
    }));
    // SAFETY: our tag, one reference handed over; the object is an
    // ID3D12Object (every created interface derives from it).
    unsafe {
        let unknown = IUnknown::from_raw(t.cast());
        if let Some(object) = ID3D12Object::from_raw_borrowed(&raw) {
            let _ = object.SetPrivateDataInterface(&TAG, &unknown);
        }
        // `unknown` drops here: the object holds the tag now (or, if the
        // call failed, the tag goes and its bytes with it).
    }
}

/// The place in our image that called (offset in it), or 0.
fn site() -> usize {
    let mut frames = [std::ptr::null_mut::<c_void>(); 3];
    // SAFETY: into our array.
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            2,
            3,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let (lo, hi) = image();
    frames[..n as usize]
        .iter()
        .map(|&f| f as usize)
        .find(|&f| f >= lo && f < hi)
        .map_or(0, |f| f - lo)
}

/// Our image's range.
fn image() -> (usize, usize) {
    static IMAGE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *IMAGE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleHandleExW,
        };
        let mut base = std::ptr::null_mut();
        // SAFETY: an address in our image; no reference taken.
        unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                (image as fn() -> (usize, usize)) as *const u16,
                &mut base,
            );
        }
        let base = base as usize;
        if base == 0 {
            return (0, 0);
        }
        // SAFETY: a loaded image's headers: SizeOfImage at optional header + 56.
        unsafe {
            let nt = base + *((base + 0x3c) as *const u32) as usize;
            let size = *((nt + 4 + 20 + 56) as *const u32) as usize;
            (base, base + size)
        }
    })
}

/// Whether memory of these properties is the card's own.
fn on_card(p: &D3D12_HEAP_PROPERTIES) -> bool {
    match p.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => true,
        D3D12_HEAP_TYPE_CUSTOM => p.MemoryPoolPreference == D3D12_MEMORY_POOL_L1,
        _ => false,
    }
}

type Committed = unsafe extern "system" fn(
    *mut c_void,
    *const D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_FLAGS,
    *const D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES,
    *const c_void,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;
type Heap = unsafe extern "system" fn(
    *mut c_void,
    *const D3D12_HEAP_DESC,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;
type Placed = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    u64,
    *const D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES,
    *const c_void,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;
type Reserved = unsafe extern "system" fn(
    *mut c_void,
    *const D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES,
    *const c_void,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;
type Made =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT;

static ORIGINAL: Mutex<[usize; 8]> = Mutex::new([0; 8]);

fn original(i: usize) -> usize {
    ORIGINAL.lock().unwrap_or_else(|e| e.into_inner())[i]
}

unsafe extern "system" fn committed(
    this: *mut c_void,
    props: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the original, with the caller's arguments.
    let hr = unsafe {
        std::mem::transmute::<usize, Committed>(original(0))(
            this, props, flags, desc, state, clear, riid, ppv,
        )
    };
    if hr.is_ok() && !ppv.is_null() && !desc.is_null() && !props.is_null() {
        // SAFETY: the caller's live arguments; the device is `this`.
        unsafe {
            let d = *desc;
            let dev = ID3D12Device::from_raw_borrowed(&this);
            let bytes = dev.map_or(0, |dev| dev.GetResourceAllocationInfo(0, &[d]).SizeInBytes);
            let card = on_card(&*props);
            let nominal = if !card {
                0
            } else if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                d.Width
            } else {
                dev.map_or(0, |dev| footprint(dev, &d))
            };
            let kind = u8::from(d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
            tag_with(ppv, kind, card, bytes, site(), nominal, false);
        }
    }
    hr
}

unsafe extern "system" fn heap(
    this: *mut c_void,
    desc: *const D3D12_HEAP_DESC,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: as above.
    let hr = unsafe { std::mem::transmute::<usize, Heap>(original(1))(this, desc, riid, ppv) };
    if hr.is_ok() && !ppv.is_null() && !desc.is_null() {
        // SAFETY: as above.
        unsafe {
            let d = &*desc;
            tag(ppv, 2, on_card(&d.Properties), d.SizeInBytes, site());
        }
    }
    hr
}

unsafe extern "system" fn placed(
    this: *mut c_void,
    on: *mut c_void,
    offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: as above.
    let hr = unsafe {
        std::mem::transmute::<usize, Placed>(original(2))(
            this, on, offset, desc, state, clear, riid, ppv,
        )
    };
    if hr.is_ok() && !ppv.is_null() {
        // SAFETY: as above; its bytes lie in its heap (counted there), so
        // they are kept apart: the heaps' bytes less these are slack.
        unsafe {
            let bytes = if desc.is_null() {
                0
            } else {
                ID3D12Device::from_raw_borrowed(&this).map_or(0, |dev| {
                    dev.GetResourceAllocationInfo(0, &[*desc]).SizeInBytes
                })
            };
            tag(ppv, 4, true, bytes, site());
        }
    }
    hr
}

/// A texture's subresources' bytes as laid out for a copy.
///
/// # Safety
/// A plain query on a live device.
unsafe fn footprint(dev: &ID3D12Device, d: &D3D12_RESOURCE_DESC) -> u64 {
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize.max(1))
    };
    let n = u32::from(d.MipLevels.max(1)) * layers;
    let mut total = 0u64;
    // SAFETY: the caller's; out only into `total`.
    unsafe { dev.GetCopyableFootprints(d, 0, n, 0, None, None, None, Some(&mut total)) };
    if total == u64::MAX { 0 } else { total }
}

unsafe extern "system" fn reserved(
    this: *mut c_void,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: as above.
    let hr = unsafe {
        std::mem::transmute::<usize, Reserved>(original(3))(this, desc, state, clear, riid, ppv)
    };
    if hr.is_ok() && !ppv.is_null() {
        // SAFETY: as above.
        unsafe {
            let texture = !desc.is_null() && (*desc).Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
            tag_with(ppv, 5, true, 0, site(), 0, true);
            TILES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .insert(*ppv as usize, (texture, 0));
        }
    }
    hr
}

unsafe extern "system" fn descriptor_heap(
    this: *mut c_void,
    desc: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: as above.
    let hr = unsafe { std::mem::transmute::<usize, Made>(original(4))(this, desc, riid, ppv) };
    if hr.is_ok() && !ppv.is_null() && !desc.is_null() {
        // SAFETY: as above; `desc` is a descriptor heap's description.
        unsafe {
            let d = &*desc.cast::<D3D12_DESCRIPTOR_HEAP_DESC>();
            let size = ID3D12Device::from_raw_borrowed(&this)
                .map_or(0, |dev| dev.GetDescriptorHandleIncrementSize(d.Type));
            let visible = d.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
            tag(
                ppv,
                3,
                visible,
                u64::from(d.NumDescriptors) * u64::from(size),
                site(),
            );
        }
    }
    hr
}

macro_rules! pipeline_hook {
    ($name:ident, $slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            desc: *const c_void,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT {
            // SAFETY: as above.
            let hr = unsafe {
                std::mem::transmute::<usize, Made>(original($slot))(this, desc, riid, ppv)
            };
            if hr.is_ok() && !ppv.is_null() {
                // SAFETY: as above.
                unsafe { tag(ppv, 6, true, 0, site()) };
            }
            hr
        }
    };
}
pipeline_hook!(graphics_pipeline, 5);
pipeline_hook!(compute_pipeline, 6);
pipeline_hook!(stream_pipeline, 7);

type TileMap = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    u32,
    *const c_void,
    *const D3D12_TILE_REGION_SIZE,
    *mut c_void,
    u32,
    *const D3D12_TILE_RANGE_FLAGS,
    *const u32,
    *const u32,
    D3D12_TILE_MAPPING_FLAGS,
) -> ();

static TILE_MAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `UpdateTileMappings`, counted: per resource, tiles given heap memory
/// less tiles set to null (a remap over mapped tiles counts again).
unsafe extern "system" fn tile_map(
    this: *mut c_void,
    resource: *mut c_void,
    regions: u32,
    starts: *const c_void,
    sizes: *const D3D12_TILE_REGION_SIZE,
    heap: *mut c_void,
    ranges: u32,
    flags: *const D3D12_TILE_RANGE_FLAGS,
    offsets: *const u32,
    counts: *const u32,
    mapping: D3D12_TILE_MAPPING_FLAGS,
) {
    // SAFETY: the original, with the caller's arguments.
    unsafe {
        std::mem::transmute::<usize, TileMap>(TILE_MAP.load(Ordering::Relaxed))(
            this, resource, regions, starts, sizes, heap, ranges, flags, offsets, counts, mapping,
        );
    }
    // SAFETY: the caller's arrays, of the lengths given (the API's rules:
    // no counts means one range over all the regions' tiles).
    let net = unsafe {
        let all_tiles = || -> i64 {
            if sizes.is_null() {
                1
            } else {
                (0..regions as usize)
                    .map(|i| i64::from((*sizes.add(i)).NumTiles))
                    .sum()
            }
        };
        let mut net = 0i64;
        for i in 0..ranges.max(1) as usize {
            let flag = if flags.is_null() {
                D3D12_TILE_RANGE_FLAG_NONE
            } else {
                *flags.add(i)
            };
            let n = if counts.is_null() {
                all_tiles()
            } else {
                i64::from(*counts.add(i))
            };
            if flag.0 & D3D12_TILE_RANGE_FLAG_NULL.0 != 0 {
                net -= n;
            } else if flag.0 & D3D12_TILE_RANGE_FLAG_SKIP.0 != 0 {
            } else if !heap.is_null() {
                net += n;
            }
        }
        net
    };
    let mut g = TILES.lock().unwrap_or_else(|e| e.into_inner());
    let e = g
        .get_or_insert_with(HashMap::new)
        .entry(resource as usize)
        .or_insert((false, 0));
    e.1 = (e.1 + net).max(0);
}

/// Hooks `device`'s creation methods (once).
pub(crate) fn install(device: &ID3D12Device) {
    if on() {
        hook(device);
    }
}

/// [`install`]'s work, switch or not.
fn hook(device: &ID3D12Device) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Ok(d2) = device.cast::<ID3D12Device2>() else {
            tracing::warn!("VRAM meter: no ID3D12Device2; not installed");
            return;
        };
        // SAFETY: the object's method table; written with its page made
        // writable for the moment. Every interface version of the object
        // uses this one table.
        unsafe {
            let vt = (Interface::vtable(&d2) as *const ID3D12Device2_Vtbl).cast_mut();
            let len = std::mem::size_of::<ID3D12Device2_Vtbl>();
            let mut old = 0;
            if windows_sys::Win32::System::Memory::VirtualProtect(
                vt.cast(),
                len,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
                &mut old,
            ) == 0
            {
                tracing::warn!("VRAM meter: the method table would not open; not installed");
                return;
            }
            let base = &mut (*vt).base__.base__;
            let mut o = ORIGINAL.lock().unwrap_or_else(|e| e.into_inner());
            o[0] = base.CreateCommittedResource as usize;
            o[1] = base.CreateHeap as usize;
            o[2] = base.CreatePlacedResource as usize;
            o[3] = base.CreateReservedResource as usize;
            o[4] = base.CreateDescriptorHeap as usize;
            o[5] = base.CreateGraphicsPipelineState as usize;
            o[6] = base.CreateComputePipelineState as usize;
            o[7] = (*vt).CreatePipelineState as usize;
            drop(o);
            base.CreateCommittedResource = std::mem::transmute(committed as Committed);
            base.CreateHeap = std::mem::transmute(heap as Heap);
            base.CreatePlacedResource = std::mem::transmute(placed as Placed);
            base.CreateReservedResource = std::mem::transmute(reserved as Reserved);
            base.CreateDescriptorHeap = std::mem::transmute(descriptor_heap as Made);
            base.CreateGraphicsPipelineState = std::mem::transmute(graphics_pipeline as Made);
            base.CreateComputePipelineState = std::mem::transmute(compute_pipeline as Made);
            (*vt).CreatePipelineState = std::mem::transmute(stream_pipeline as Made);
            let mut o2 = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(vt.cast(), len, old, &mut o2);
        }
        // The queue's tile mappings: one throwaway queue gives the table
        // every queue of the device shares.
        let q: windows::core::Result<ID3D12CommandQueue> =
            // SAFETY: plain creation.
            unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
            };
        if let Ok(q) = q {
            // SAFETY: as for the device's table above.
            unsafe {
                let vt = (Interface::vtable(&q) as *const ID3D12CommandQueue_Vtbl).cast_mut();
                let len = std::mem::size_of::<ID3D12CommandQueue_Vtbl>();
                let mut old = 0;
                if windows_sys::Win32::System::Memory::VirtualProtect(
                    vt.cast(),
                    len,
                    windows_sys::Win32::System::Memory::PAGE_READWRITE,
                    &mut old,
                ) != 0
                {
                    TILE_MAP.store((*vt).UpdateTileMappings as usize, Ordering::Relaxed);
                    (*vt).UpdateTileMappings = std::mem::transmute(tile_map as TileMap);
                    let mut o2 = 0;
                    windows_sys::Win32::System::Memory::VirtualProtect(vt.cast(), len, old, &mut o2);
                }
            }
        }
        tracing::info!("VRAM meter on (VICTORY_VRAM_METER=1): the host device's creation methods and the queues' tile mappings are counted");
    });
}

/// The line, with the system's count of the card's memory in use (`used`,
/// bytes) and the PC's shared memory in use (`shared`).
pub(crate) fn line(used: u64, shared: u64) {
    if !on() {
        return;
    }
    let g = ALIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else {
        return;
    };
    let mb = |v: u64| v as f64 / (1u64 << 20) as f64;
    let mut card = [(0u64, 0u64); KINDS];
    let mut pc = [(0u64, 0u64); KINDS];
    let mut sites: HashMap<(u8, usize), (u64, u64)> = HashMap::new();
    for (&(kind, on, site), &(bytes, n)) in m {
        let t = if on { &mut card } else { &mut pc };
        t[usize::from(kind)].0 += bytes;
        t[usize::from(kind)].1 += n;
        if on && bytes > 0 {
            let s = sites.entry((kind, site)).or_default();
            s.0 += bytes;
            s.1 += n;
        }
    }
    // Placed resources' bytes are inside heaps: not added.
    let ours: u64 = card
        .iter()
        .enumerate()
        .filter(|(k, _)| *k != 4)
        .map(|(_, c)| c.0)
        .sum();
    let (tex_tiles, buf_tiles) = TILES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or((0, 0), |m| {
            m.values().fold((0i64, 0i64), |a, &(tex, n)| {
                if tex { (a.0 + n, a.1) } else { (a.0, a.1 + n) }
            })
        });
    let tiles = ((tex_tiles + buf_tiles).max(0) as u64) << 16;
    let slack = card[2].0.saturating_sub(card[4].0 + tiles);
    let committed = card[0].0 + card[1].0;
    let padding = committed.saturating_sub(NOMINAL.load(Ordering::Relaxed));
    let (recent1, recent5) = {
        let r = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        r.iter().fold((0u64, 0u64), |a, (t, b)| {
            let s = t.elapsed().as_secs_f64();
            (
                a.0 + if s <= 1.0 { *b } else { 0 },
                a.1 + if s <= 5.0 { *b } else { 0 },
            )
        })
    };
    let ours_pc: u64 = pc.iter().map(|c| c.0).sum();
    let list = |t: &[(u64, u64); KINDS]| -> String {
        (0..KINDS)
            .filter(|&k| t[k].1 > 0)
            .map(|k| format!("{} {:.0} MB ({})", KIND_NAMES[k], mb(t[k].0), t[k].1))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut top: Vec<_> = sites.into_iter().collect();
    top.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let top: Vec<String> = top
        .iter()
        .take(16)
        .map(|((k, s), (b, n))| {
            format!(
                "+{s:#x} {} {:.0} MB ({n})",
                KIND_NAMES[usize::from(*k)],
                mb(*b)
            )
        })
        .collect();
    tracing::info!(
        "VRAM meter (VICTORY_VRAM_METER): the card's memory in use {:.0} MB by the system's count; ours alive {:.0} MB: {}; of the committed {:.0} MB, {:.0} MB over their nominal size (alignment, padding, mip tails); of the heaps {:.0} MB, {:.0} MB placed resources, {:.0} MB reserved resources' tiles mapped (textures {:.0}, buffers and the table {:.0}; net of unmaps), {:.0} MB slack; let go in the last 1 s {:.0} MB, 5 s {:.0} MB (the driver may still hold it); so not ours (the driver's and the runtime's, pipelines' code, page tables) {:.0} MB; in the PC's memory, ours {:.0} MB: {} (the system's shared in use {:.0} MB); the places in our image holding most of the card's: {}",
        mb(used),
        mb(ours),
        list(&card),
        mb(committed),
        mb(padding),
        mb(card[2].0),
        mb(card[4].0),
        mb(tiles),
        mb((tex_tiles.max(0) as u64) << 16),
        mb((buf_tiles.max(0) as u64) << 16),
        mb(slack),
        mb(recent1),
        mb(recent5),
        mb(used) - mb(ours),
        mb(ours_pc),
        list(&pc),
        mb(shared),
        top.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tag adds its bytes when it is made and takes them away when the
    /// object holding it lets it go.
    #[test]
    fn a_tag_counts_while_its_object_lives() {
        let key = (2u8, true, 0x7777_7777usize);
        let alive = || {
            ALIVE
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|m| m.get(&key).copied())
                .unwrap_or_default()
        };
        let before = alive();
        count(key, 4096, true);
        let t = Box::into_raw(Box::new(Tag {
            vtbl: &TAG_VTBL,
            refs: AtomicU32::new(1),
            key,
            bytes: 4096,
            nominal: 0,
            object: 0,
        }));
        // SAFETY: our tag, one reference.
        let unknown = unsafe { IUnknown::from_raw(t.cast()) };
        let held = unknown.clone();
        drop(unknown);
        assert_eq!(alive().0, before.0 + 4096);
        drop(held);
        assert_eq!(alive(), before);
    }

    fn card_total(kind: u8) -> (u64, u64) {
        ALIVE
            .lock()
            .unwrap()
            .as_ref()
            .map(|m| {
                m.iter()
                    .filter(|((k, on, _), _)| *k == kind && *on)
                    .fold((0, 0), |a, (_, v)| (a.0 + v.0, a.1 + v.1))
            })
            .unwrap_or_default()
    }

    /// On a device: a committed buffer on the card is counted by its
    /// allocation size while it lives, a heap by its size.
    #[test]
    fn gpu_the_hooked_device_counts_what_it_makes() {
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        hook(&gpu.device);
        let before = card_total(0);
        let b = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 3 << 20);
        let with = card_total(0);
        assert!(with.0 >= before.0 + (3 << 20), "{before:?} {with:?}");
        assert_eq!(with.1, before.1 + 1);
        drop(b);
        assert_eq!(card_total(0), before);
        let before = card_total(2);
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe {
            gpu.device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 4 << 20,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    },
                    &mut heap,
                )
                .unwrap();
        }
        assert_eq!(card_total(2).0, before.0 + (4 << 20));
        // A reserved buffer given 2 tiles of the heap, then 1 set to null.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1 << 20,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            gpu.device
                .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
                .unwrap();
        }
        let r = r.unwrap();
        let key = r.as_raw() as usize;
        let tiles = || {
            TILES
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|m| m.get(&key).copied())
        };
        assert_eq!(tiles(), Some((false, 0)));
        let map = |n: u32, flag: D3D12_TILE_RANGE_FLAGS| {
            let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
            let size = D3D12_TILE_REGION_SIZE {
                NumTiles: n,
                ..Default::default()
            };
            let offset = 0u32;
            // SAFETY: one region and one range, alive through the call.
            unsafe {
                gpu.queue().UpdateTileMappings(
                    &r,
                    1,
                    Some(&raw const coord),
                    Some(&raw const size),
                    heap.as_ref(),
                    1,
                    Some(&raw const flag),
                    Some(&raw const offset),
                    Some(&raw const n),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        };
        map(2, D3D12_TILE_RANGE_FLAG_NONE);
        assert_eq!(tiles(), Some((false, 2)));
        map(1, D3D12_TILE_RANGE_FLAG_NULL);
        assert_eq!(tiles(), Some((false, 1)));
        drop(r);
        assert_eq!(tiles(), None);
        drop(heap);
        assert_eq!(card_total(2), before);
    }
}
