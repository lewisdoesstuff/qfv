//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// `descriptor::placed_resource_words` zeroes the words on either side of
// these (1 and 13: padding).
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

impl ResourceDesc {
    /// The plain fields the decoders in `victory-decode` read.
    pub(crate) fn plain(&self) -> victory_decode::texture::Desc {
        victory_decode::texture::Desc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            layout: self.layout,
            flags: self.flags,
        }
    }
}

pub(crate) use victory_decode::format::{DEPTH_FORMATS, SRGB, family, pc_format};
pub(crate) use victory_decode::texture::{BUFFER, element};

/// A texture's layout in console memory ([`victory_decode::texture::layout`]).
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    victory_decode::texture::layout(&desc.plain())
}

/// Bytes and alignment a resource takes ([`victory_decode::texture::footprint`]).
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    let a = victory_decode::texture::footprint(&desc.plain())?;
    Some(AllocationInfo {
        size: a.size,
        alignment: a.alignment,
    })
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format` ([`victory_decode::format::target_format`],
/// which has the stand-in table and its reasons).
pub(crate) fn target_format(format: u32) -> u32 {
    if !victory_decode::format::STAND_INS
        .iter()
        .any(|&(f, _)| f == format)
    {
        return format;
    }
    // No host GPU refuses a stand-in target: nothing to ask.
    victory_decode::format::target_format(format, [false; 3])
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last
    /// ([`victory_decode::texture::placed_bytes`]).
    pub(crate) fn bytes(&self) -> Option<u64> {
        victory_decode::texture::placed_bytes(
            self.format,
            self.width,
            self.height,
            self.depth,
            self.row_pitch,
        )
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them, then the sizes
    /// ([`victory_decode::texture::host_rows`]).
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (row_pitch, sizes) = victory_decode::texture::host_rows(
            self.format,
            self.width,
            self.height,
            self.depth,
            self.row_pitch,
        )?;
        Some((
            PlacedFootprint {
                offset: 0,
                row_pitch,
                ..*self
            },
            sizes,
        ))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    let (one, rows, row_size) = victory_decode::texture::subresource(&desc.plain(), index)?;
    let footprint = PlacedFootprint {
        offset: 0,
        format: one.format,
        width: one.width,
        height: one.height,
        depth: one.depth,
        row_pitch: one.row_pitch,
    };
    Some((footprint, rows, row_size))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
    /// Set when the memory is a block of the vk title heap (WP-M18): it goes
    /// back there.
    #[allow(dead_code)]
    heap: bool,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32, buffer: bool) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        // Under vk the hook may fall through to `XMemAllocDefault`, which
        // takes the title heap's memory: for a buffer (the card names it) or
        // other memory (a texture's bytes), WP-M18.
        #[cfg(all(windows, feature = "vk"))]
        let vk = crate::vk_tex::active();
        #[cfg(all(windows, feature = "vk"))]
        let raw = if vk {
            let purpose = if buffer {
                crate::vk_heap::Purpose::Buffer
            } else {
                crate::vk_heap::Purpose::Other
            };
            crate::vk_heap::with_purpose(purpose, || alloc(layout.size(), attributes))
        } else {
            alloc(layout.size(), attributes)
        };
        #[cfg(not(all(windows, feature = "vk")))]
        let raw = {
            let _ = buffer;
            alloc(layout.size(), attributes)
        };
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // A block of the title heap that was never used is zero already:
        // touching all of it would make every page resident.
        #[cfg(all(windows, feature = "vk"))]
        let fresh = vk && {
            crate::vk_heap::note(
                crate::vk_heap::Probe::ForResource,
                layout.size() as u64,
                ptr.as_ptr() as u64,
                attributes,
                crate::vk_heap::owns(ptr.as_ptr() as u64),
            );
            crate::vk_heap::fresh_covers(ptr.as_ptr() as u64, layout.size() as u64)
        };
        #[cfg(not(all(windows, feature = "vk")))]
        let fresh = false;
        if !fresh {
            // SAFETY: the allocator handed out `size` bytes.
            unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
            heap: false,
        })
    }

    /// A heap's memory (`create_heap`): under vk a block of the title heap
    /// (the card names placed buffers in it), else `Memory::new`.
    fn for_heap(info: AllocationInfo) -> Result<Memory, HRESULT> {
        #[cfg(all(windows, feature = "vk"))]
        if crate::vk_tex::active() && info.size > 0 {
            let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
                .map_err(|_| E_INVALIDARG)?;
            if let Some(b) =
                crate::vk_heap::alloc(info.size, info.alignment, crate::vk_heap::Purpose::Buffer)
                && let Some(ptr) = NonNull::new(b.at as *mut u8)
            {
                if !b.fresh {
                    // SAFETY: the heap handed out `size` bytes.
                    unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
                }
                crate::vk_heap::note(crate::vk_heap::Probe::CreateHeap, info.size, b.at, 0, true);
                return Ok(Memory {
                    ptr,
                    layout,
                    attributes: None,
                    heap: true,
                });
            }
        }
        let memory = Memory::new(info)?;
        #[cfg(all(windows, feature = "vk"))]
        if crate::vk_tex::active() {
            crate::vk_heap::note(
                crate::vk_heap::Probe::CreateHeap,
                info.size,
                memory.address(),
                0,
                false,
            );
        }
        Ok(memory)
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
            heap: false,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            _ => {
                #[cfg(all(windows, feature = "vk"))]
                if self.heap && crate::vk_heap::free(self.ptr.as_ptr() as u64) {
                    return;
                }
                // SAFETY: allocated in `new` with this layout.
                unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
            }
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::active() {
        crate::vk_tex::note_heap(desc.size);
    }
    let memory = match Memory::for_heap(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
/// `crate::trace`: where a heap's memory is.
pub(crate) fn heap_address(this: This) -> u64 {
    // SAFETY: `this` is one of our heaps.
    unsafe { &*this.cast::<Heap>() }.memory.address()
}

pub(crate) extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    #[cfg(windows)]
    alias: Aliasing,
}

/// What [`alias_of`] keeps of a title texture.
#[cfg(windows)]
struct Aliasing {
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The [`TARGETS_AT`] change count of its memory's bucket when
    /// [`alias_of`] last found no texture the host writes to show through
    /// it: while the count is the same, it still finds none, without the
    /// table's lock (`VICTORY_ALIAS_QUICK=1`; 0: not looked for yet).
    no_target_seen: std::sync::atomic::AtomicU64,
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether [`alias_of`] knows a texture has no target to show without
/// [`TARGETS_AT`]' lock (`VICTORY_ALIAS_QUICK`; on by default since run 397,
/// `=0` off). After
/// upstream #3274, re-made for our table: every shader view of a placed
/// texture a draw reads asks, on all the recording threads at once.
#[cfg(windows)]
fn alias_quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_ALIAS_QUICK").as_deref())
    })
}

/// Changes to [`TARGETS_AT`], counted in buckets of memory addresses (made
/// under its lock): what [`alias_of`] found for a texture holds while its
/// memory's bucket has not changed since. Starts at 1 (a texture's 0 is
/// "not looked for").
#[cfg(windows)]
static TARGETS_AT_CHANGES: [std::sync::atomic::AtomicU64; 1024] =
    [const { std::sync::atomic::AtomicU64::new(1) }; 1024];

/// The change count of the bucket of memory `at`.
#[cfg(windows)]
fn targets_at_changes(at: u64) -> &'static std::sync::atomic::AtomicU64 {
    // Title memory is page aligned: the page number, spread over the buckets.
    let bucket = (at >> 12).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - 10);
    &TARGETS_AT_CHANGES[bucket as usize]
}

/// A title texture held alive by a reference of ours, let go on drop
/// ([`alias_of`]).
#[cfg(windows)]
pub(crate) struct Held(This);

#[cfg(windows)]
impl Held {
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
///
/// The texture comes held ([`Held`]): `draw` copies from it after the
/// table's lock is let go, and the title's recording threads may drop
/// their last reference to it meanwhile (fxceless a463dcb1, #1336: a copy
/// from a freed texture, or from the next one made at its address). One
/// whose last reference is already gone is not found.
pub(crate) fn alias_of(this: This) -> Option<Held> {
    alias_find(this, alias_quick())
}

/// [`alias_of`]; `quick`: with [`alias_quick`]'s known "none".
#[cfg(windows)]
fn alias_find(this: This, quick: bool) -> Option<Held> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.alias.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    use std::sync::atomic::Ordering::Acquire;
    let changes = targets_at_changes(r.data() as u64);
    if quick && r.alias.no_target_seen.load(Relaxed) == changes.load(Acquire) {
        return None;
    }
    // Only R9G9B9E5 views are counted (`alias_note`).
    let rgb = pc_format(r.desc.format) == RGB9E5;
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    // None found, or one not to show: so while the bucket does not change
    // (under the lock, its count is the table's).
    let none = |why: usize| {
        if quick {
            r.alias.no_target_seen.store(changes.load(Relaxed), Relaxed);
        }
        if rgb {
            alias_note(why);
        }
        None
    };
    let Some(at) = targets.get(&(r.data() as u64)).filter(|v| !v.is_empty()) else {
        return none(ALIAS_NONE_THERE);
    };
    const DEPTH: u32 = 0x2;
    let same = |o: &ResourceDesc| {
        one(o)
            && o.dimension == r.desc.dimension
            && o.width == r.desc.width
            && o.height == r.desc.height
            && o.mip_levels == r.desc.mip_levels
            && o.depth_or_array_size == r.desc.depth_or_array_size
            && o.flags & DEPTH == 0
            && target_format(o.format) == o.format
            && element(o.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format))
    };
    // The latest target made there first, then (`all_targets`) the older
    // ones still alive there.
    let latest = at.len() - 1;
    let looked = if all_targets() { at.len() } else { 1 };
    let mut matched = false;
    for (k, &other) in at.iter().rev().take(looked).enumerate() {
        let other = other as This;
        if !same(&resource(other).desc) {
            continue;
        }
        matched = true;
        // Pinned under the lock: once it is let go, the title can drop its
        // last reference, and the caller's alias copy still needs the texture.
        if crate::object::add_ref_alive(other) {
            if rgb {
                alias_note(if k == 0 { ALIAS_LATEST } else { ALIAS_OLDER });
            }
            return Some(Held(other));
        }
    }
    if matched {
        return None;
    }
    if rgb {
        alias_say_unmatched(this, &at[..=latest]);
    }
    none(ALIAS_NONE_MATCH)
}

/// Whether [`alias_of`] looks at every title target made in the memory, not
/// only the latest (`VICTORY_ALIAS_ALL_TARGETS`, launch time, on; `=0` the
/// latest only, as before). vk-submit-opt 12-07, runs 1605/1624: an
/// R9G9B9E5 view in the city (2560x1440, one level) read a texture of its
/// own, filled from title memory and uploaded again (14 MB) on every frame,
/// instead of the R32_UINT texture the title's shaders write there. The
/// title's transient heaps put several targets in one memory; the table
/// kept only the latest made there, so a view over an older one found a
/// target of another shape and none. (The lines of [`alias_note`] say which
/// it was.)
#[cfg(windows)]
fn all_targets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_ALL_TARGETS").is_none_or(|v| v != "0"))
}

/// R9G9B9E5 views' look-ups of [`alias_find`] since the last line: found
/// the latest target there, found an older one (`all_targets`), no target
/// in the memory, targets there but none of the view's shape.
#[cfg(windows)]
static ALIAS_LOOKS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
#[cfg(windows)]
const ALIAS_LATEST: usize = 0;
#[cfg(windows)]
const ALIAS_OLDER: usize = 1;
#[cfg(windows)]
const ALIAS_NONE_THERE: usize = 2;
#[cfg(windows)]
const ALIAS_NONE_MATCH: usize = 3;

/// Counts a look-up (see [`ALIAS_LOOKS`]); a line every ~10 s.
#[cfg(windows)]
fn alias_note(what: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    ALIAS_LOOKS[what].fetch_add(1, Relaxed);
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Ok(mut g) = LAST.try_lock() else {
        return;
    };
    let now = std::time::Instant::now();
    let Some(at) = *g else {
        *g = Some(now);
        return;
    };
    let secs = now.duration_since(at).as_secs_f64();
    if secs < 10.0 {
        return;
    }
    *g = Some(now);
    drop(g);
    let c: [u64; 4] = std::array::from_fn(|i| ALIAS_LOOKS[i].swap(0, Relaxed));
    tracing::info!(
        "R9G9B9E5 views over written textures (VICTORY_ALIAS_ALL_TARGETS) per second: {:.1} found the latest target there, {:.1} an older one, {:.1} found no target in the memory, {:.1} only targets of another shape",
        c[0] as f64 / secs,
        c[1] as f64 / secs,
        c[2] as f64 / secs,
        c[3] as f64 / secs,
    );
}

/// The first 16 distinct R9G9B9E5 views with targets in their memory but
/// none of their shape: the view and each target there (oldest first).
#[cfg(windows)]
fn alias_say_unmatched(view: This, at: &[usize]) {
    static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let address = resource(view).data() as u64;
    {
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() >= 16 || g.contains(&address) {
            return;
        }
        g.push(address);
    }
    let targets: Vec<String> = at.iter().map(|&o| cast_describe(o as This)).collect();
    tracing::info!(
        view = %cast_describe(view),
        targets = ?targets,
        "an R9G9B9E5 view over title targets of another shape reads a texture of its own (first 16)"
    );
}

/// Whether views placed in another format over textures the host writes
/// are read through the source's host copy cast to their format instead of
/// copied into a texture of their own (`VICTORY_ALIAS_CAST`, launch time,
/// on; `=0` off; card plan #2, GPU agent 12-01; on by default since the
/// house PGO pair 1025/1029: card queued 40.5 -> 37.9 ms, wall 48.9 -> 46.9,
/// picture clean; 1019's 15 captures clean). Run 999: all 91 alias copies a frame
/// at the house are `R32_UINT` written and read as `R9G9B9E5_SHAREDEXP`
/// (the packed light: sky, probes, bounce), 1.95 ms in timing mode, each
/// two copies through a buffer and three barriers. Host copies made as
/// `R32_UINT` then carry `R9G9B9E5_SHAREDEXP` among their castable formats
/// (relaxed format casting; `cast_probe_tests`).
#[cfg(windows)]
pub(crate) fn cast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_CAST").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
const R32_UINT: u32 = 42;
#[cfg(windows)]
const RGB9E5: u32 = 67;

/// Texture `this` as the title describes it, for the cast count's log.
#[cfg(windows)]
pub(crate) fn cast_describe(this: This) -> String {
    if this.is_null() {
        return "none".into();
    }
    let d = &resource(this).desc;
    format!(
        "{}x{}x{} levels {} format {} flags {:#x} at {:#x}",
        d.width,
        d.height,
        d.depth_or_array_size,
        d.mip_levels,
        d.format,
        d.flags,
        resource(this).data() as u64
    )
}

/// vk (main 12-03, run 1227: the sky tables were written but every reader
/// saw black): for a texture placed as `R9G9B9E5_SHAREDEXP` over one the
/// title writes ([`alias_of`]), that texture, held. vk reads its image
/// through a view in the placed texture's format (the image is made
/// mutable; R32 and R9G9B9E5 share a size class), as the console does.
#[cfg(windows)]
pub(crate) fn rgb9e5_alias(placed: This) -> Option<Held> {
    if !cast_on() || placed.is_null() || pc_format(resource(placed).desc.format) != RGB9E5 {
        return None;
    }
    alias_of(placed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// The physical pages a title range shows, from the kernel side (xmem's
/// page table; set by victory-hle): appends each page's key (section,
/// page) under `[address, address + len)`, in order, for those mapped.
/// The console aliases transient targets by mapping the same physical
/// pages at several addresses, so sharing is found by page, not address.
static PHYSICAL_OF: std::sync::OnceLock<fn(usize, usize, &mut Vec<(usize, usize)>)> =
    std::sync::OnceLock::new();

/// Set by victory-hle's xmem module (as `set_title_alias_writer`).
pub fn set_physical_pages_of(of: fn(usize, usize, &mut Vec<(usize, usize)>)) {
    let _ = PHYSICAL_OF.set(of);
}

/// The physical pages under `[start, start + len)`, a key each for those
/// mapped (none without the kernel side's hook).
#[cfg(windows)]
pub(crate) fn physical_pages(start: u64, len: u64) -> Vec<(usize, usize)> {
    let mut pages = Vec::new();
    if let Some(of) = PHYSICAL_OF.get() {
        of(start as usize, len as usize, &mut pages);
    }
    pages
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len() as u64
}

/// [`host_resource`] with the description its record keeps.
/// A title buffer of `bytes`, committed (tests).
#[cfg(all(test, windows))]
pub(crate) fn test_buffer(bytes: u64) -> This {
    let desc = ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: bytes,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let properties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let null = std::ptr::null();
    let mut out = null;
    let hr = create_committed(
        null,
        &properties,
        0,
        &desc,
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, 0);
    out
}

/// A title texture of `width` x `height` RGBA8 texels, committed (tests).
#[cfg(all(test, windows))]
pub(crate) fn test_texture(width: u64, height: u32) -> This {
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0,
    };
    let properties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let null = std::ptr::null();
    let mut out = null;
    let hr = create_committed(
        null,
        &properties,
        0,
        &desc,
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, 0);
    out
}

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
// SAFETY: as above.
/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // Under vk the vk texture is made lazily at its first use (see
    // `vk_tex`), not here; this `Create*` entry point retires what died
    // and advances residency (keeping `presence_backlog` drained during
    // heavy streaming; run 1600 showed skipping `residency_step` here let
    // VRAM rise +330 MB and triggered lap-1 re-streaming).
    // F2 (T3.3 §6; `VICTORY_VK_PLACED_LIGHT`, toggled!, on; `=0` off): a
    // resource we make for a placed view (`texture_at`, inside the title's
    // `CreateShaderResourceView` and under `PLACED_TEXTURES`) runs the light
    // steps only, not the residency step and its submitter lock (WPR 1684:
    // the render coordinator blocked 1 ms a frame there, holding
    // `PLACED_TEXTURES` against the render workers' views, and ran swaps).
    // The title's own `Create*` calls and every Execute still run it all.
    #[cfg(all(windows, feature = "vk"))]
    if INTERNAL_MAKE.get() && crate::toggled!("VICTORY_VK_PLACED_LIGHT", on) {
        crate::vk_tex::title_entry_light();
    } else {
        crate::vk_tex::title_entry();
    }
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        alias: Aliasing {
            placed: std::sync::atomic::AtomicBool::new(false),
            no_target_seen: std::sync::atomic::AtomicU64::new(0),
        },
    });
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
            // Every target made in the memory, the latest last
            // ([`all_targets`]).
            targets.entry(resource.data() as u64).or_default().push(at);
            targets_at_changes(resource.data() as u64)
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::title_buffers::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Resource {
    /// Takes a texture out of the table the draws look in (`TARGETS_AT`), as
    /// its release starts.
    fn forget_lookups(&self) {
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if let Some(v) = targets.get_mut(&at)
                    && let Some(i) = v.iter().position(|&o| o == address)
                {
                    v.remove(i);
                    if v.is_empty() {
                        targets.remove(&at);
                    }
                    targets_at_changes(at).fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }
        }
    }
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Under vk (R09, D4): the vk texture's release in D4's order, the
        // lookups first, the descriptor records after `submitted()`; the
        // title memory frees when the fields drop after this returns.
        #[cfg(feature = "vk")]
        if self.desc.dimension != BUFFER && crate::vk_tex::active() {
            let at = std::ptr::from_ref::<Resource>(self) as usize;
            crate::vk_tex::register();
            crate::vk_tex::global().release(
                &crate::vk_tex::TexKey::Resource(at),
                || self.forget_lookups(),
                || {
                    crate::descriptor::forget(at);
                    crate::vkdesc::forget_key(crate::vk_tex::TexKey::Resource(at));
                },
                || {},
            );
            // An object at a loaded handle of the engine hooks names it no
            // more (`vk_tex::mips::object_gone`; its texture is the
            // handle's).
            let data = self.data() as u64;
            if crate::vk_tex::mips::is_handle(data) {
                crate::vk_tex::mips::object_gone(data);
            }
            return;
        }
        let at = std::ptr::from_ref::<Resource>(self) as usize;
        self.forget_lookups();
        crate::descriptor::forget(at);
        if self.desc.dimension == BUFFER {
            crate::title_buffers::unregister(at, self.data() as u64);
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind, desc.dimension == BUFFER) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(desc, heap, heap_flags, Backing::Committed(memory), iid, out)
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    _clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    // The engine hooks' handles (`vk_tex::mips`): at a mip handle, success
    // with no object (its views are the handle's); at a loaded handle, an
    // object that names the handle until its last Release.
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::mips::is_handle(address) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe {
            std::ptr::from_ref(&desc)
                .cast::<[u32; 14]>()
                .read_unaligned()
        };
        if let crate::vk_tex::mips::AtHandle::Mip =
            crate::vk_tex::mips::object_asked(address, &words)
        {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics only: it
/// keeps every raw key ever asked for the run (the run of 12-01 that
/// Aspect's 2d2b60484 measured asked 11.5k new textures a minute), and a
/// release build took its lock and a set insert at each ask of the table.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1).then_some((
        r.desc.width,
        r.desc.height,
        r.desc.format,
    ))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(
    this: This,
) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map
        .get(&(address, key))
        .or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

#[cfg(windows)]
thread_local! {
    /// This thread makes a resource of ours for a placed view
    /// ([`texture_at_asked`]), not the title's `Create*` call (F2).
    static INTERNAL_MAKE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // The answer this thread had already (the table's entries are made
    // once and kept for the run).
    type Seen = std::collections::HashMap<
        (u64, [u32; 14]),
        usize,
        std::hash::BuildHasherDefault<QuickHash>,
    >;
    thread_local! {
        static SEEN: std::cell::RefCell<Seen> = std::cell::RefCell::new(Seen::default());
    }
    const SEEN_MOST: usize = 1 << 16;
    // A handle of the engine hooks (`vk_tex::mips`) is no memory to place a
    // resource at: its views name the handle's texture (vkdesc), and a
    // resource kept here for the run would hold a loaded handle for good.
    #[cfg(feature = "vk")]
    if crate::vk_tex::mips::is_handle(address) {
        return None;
    }
    if let Some(r) = SEEN.with(|seen| seen.borrow().get(&(address, *desc)).copied()) {
        return Some(r as This);
    }
    let found = texture_at_asked(address, desc)?;
    SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        if seen.len() >= SEEN_MOST {
            seen.clear();
        }
        seen.insert((address, *desc), found as usize);
    });
    Some(found)
}

/// A hasher for the memo above (words and pointers): a multiply and a
/// rotate per word. The default one costs as much as the lookup saved.
#[cfg(windows)]
#[derive(Default)]
struct QuickHash(u64);

#[cfg(windows)]
impl std::hash::Hasher for QuickHash {
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            let mut w = [0u8; 8];
            w.copy_from_slice(word);
            self.write_u64(u64::from_le_bytes(w));
        }
        for &b in words.remainder() {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// [`texture_at`], asked of the table.
#[cfg(windows)]
fn texture_at_asked(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`; diagnostics builds).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen
                .range((address, [0; 14])..=(address, [u32::MAX; 14]))
                .filter(|(_, r)| {
                    let mut blank = *r;
                    blank[1] = 0;
                    blank[13] = 0;
                    blank == key
                });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let was = INTERNAL_MAKE.replace(true);
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    INTERNAL_MAKE.set(was);
    // (Success with no object: an address that takes none.)
    if made != S_OK || out.is_null() {
        return None;
    }
    map.insert((address, *desc), out as usize);
    resource(out)
        .alias
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(desc, h.desc.properties, h.desc.flags, backing, iid, out)
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

pub(crate) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
pub(crate) static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
pub(crate) static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    /// With the known "none" (`VICTORY_ALIAS_QUICK`): a view placed where no
    /// texture the host writes lies finds none, and keeps that, until one
    /// is made in its memory; then that one; then none again once it goes.
    #[cfg(windows)]
    #[test]
    fn a_placed_view_finds_a_target_made_in_its_memory_later() {
        use std::sync::atomic::Ordering::Relaxed;
        let null = std::ptr::null();
        let h = heap(1 << 20);
        let place = |desc: &ResourceDesc| {
            let mut out = null;
            assert_eq!(
                create_placed(
                    null,
                    h,
                    0,
                    desc,
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut out
                ),
                S_OK
            );
            out
        };
        // R9G9B9E5 read through a view placed in an R32_UINT target's memory.
        let view = place(&texture(4, 4, 67, 1));
        resource(view).alias.placed.store(true, Relaxed);
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            None,
            "alone in its memory"
        );
        assert_ne!(resource(view).alias.no_target_seen.load(Relaxed), 0, "kept");
        assert_eq!(alias_find(view, true).map(|h| h.get()), None, "still alone");
        let target = place(&ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        });
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            Some(target),
            "the target made since"
        );
        assert_eq!(
            alias_find(view, false).map(|h| h.get()),
            Some(target),
            "as without"
        );
        assert_eq!(slot::<Release>(target, 0x10)(target), 0);
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            None,
            "the target released"
        );
        assert_eq!(slot::<Release>(view, 0x10)(view), 0);
        assert_eq!(slot::<Release>(h, 0x10)(h), 0);
    }

    /// `VICTORY_ALIAS_ALL_TARGETS` (vk-submit-opt 12-07, runs 1605/1624): a
    /// target of another shape made later in the same memory (the title's
    /// transient heaps) does not hide the R32_UINT target a placed
    /// R9G9B9E5 view reads; releasing the later one leaves the first found,
    /// and releasing the first leaves none.
    #[cfg(windows)]
    #[test]
    fn a_placed_view_finds_its_target_under_a_later_one_of_another_shape() {
        use std::sync::atomic::Ordering::Relaxed;
        let null = std::ptr::null();
        let h = heap(1 << 20);
        let place = |desc: &ResourceDesc| {
            let mut out = null;
            assert_eq!(
                create_placed(
                    null,
                    h,
                    0,
                    desc,
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut out
                ),
                S_OK
            );
            out
        };
        let view = place(&texture(4, 4, 67, 1));
        resource(view).alias.placed.store(true, Relaxed);
        let target = place(&ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        });
        // RGBA16F (8-byte texels) in the same memory, made after.
        let other = place(&ResourceDesc {
            flags: 1,
            ..texture(8, 8, 10, 1)
        });
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            Some(target),
            "the older target of the view's shape"
        );
        assert_eq!(slot::<Release>(other, 0x10)(other), 0);
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            Some(target),
            "the later one released"
        );
        assert_eq!(slot::<Release>(target, 0x10)(target), 0);
        assert_eq!(alias_find(view, true).map(|h| h.get()), None, "none left");
        assert_eq!(slot::<Release>(view, 0x10)(view), 0);
        assert_eq!(slot::<Release>(h, 0x10)(h), 0);
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }
}
