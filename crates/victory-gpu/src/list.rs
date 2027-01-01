//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto its Vulkan side (`crate::vklist`) as its methods
//! are called. Methods not written yet log once with their caller, so a run
//! lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
pub(crate) const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset.
    uploads: std::sync::Mutex<Vec<Upload>>,
    /// The list's recording (`crate::vklist`, P5); none when there is no
    /// Vulkan backend.
    #[cfg(windows)]
    vk: Option<ListVkSlot<crate::vklist::Side>>,
}

/// Whether `List::vk` skips per-call mutex locking (`VICTORY_LIST_VK_LOCKFREE`,
/// default ON; `=0` / `off` falls back to a `std::sync::Mutex`).
#[cfg(windows)]
pub(crate) fn list_vk_lockfree() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LIST_VK_LOCKFREE").is_none_or(|v| {
            let v = v.to_string_lossy();
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

/// Single-owner slot for [`List`]'s Vulkan recording state.
///
/// Per the D3D12 spec, recording on a single `ID3D12GraphicsCommandList` is
/// strictly single-threaded; `Close` -> `ExecuteCommandLists` -> `Reset`
/// happen sequentially. When `VICTORY_LIST_VK_LOCKFREE` is on (default),
/// every recording call takes zero atomics. Cross-thread handoff uses
/// `Release` on `close` and `Acquire` on `reset`/`take_for_execute`.
#[cfg(windows)]
pub(crate) struct ListVkSlot<T> {
    inner: std::cell::UnsafeCell<T>,
    fallback: Option<std::sync::Mutex<()>>,
    #[cfg(debug_assertions)]
    owner: std::sync::atomic::AtomicU32,
}

// SAFETY: Access is serialized either by the D3D12 single-list-per-thread
// recording contract (with Release/Acquire fences on Close/Execute/Reset) or
// by `fallback` when `VICTORY_LIST_VK_LOCKFREE=0`.
#[cfg(windows)]
unsafe impl<T: Send> Send for ListVkSlot<T> {}
#[cfg(windows)]
unsafe impl<T: Send> Sync for ListVkSlot<T> {}

#[cfg(windows)]
impl<T> ListVkSlot<T> {
    pub(crate) fn new(side: T) -> Self {
        Self::with_lockfree(side, list_vk_lockfree())
    }

    pub(crate) fn with_lockfree(side: T, lockfree: bool) -> Self {
        Self {
            inner: std::cell::UnsafeCell::new(side),
            fallback: (!lockfree).then(|| std::sync::Mutex::new(())),
            #[cfg(debug_assertions)]
            owner: std::sync::atomic::AtomicU32::new(0),
        }
    }

    #[inline]
    pub(crate) fn lock(&self) -> VkSideGuard<'_, T> {
        let fallback = self
            .fallback
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        #[cfg(debug_assertions)]
        {
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            let prev = self.owner.compare_exchange(
                0,
                tid,
                std::sync::atomic::Ordering::Acquire,
                std::sync::atomic::Ordering::Relaxed,
            );
            debug_assert!(
                prev.is_ok(),
                "ListVkSlot accessed concurrently by tid {tid} while owned by tid {}",
                prev.unwrap_err()
            );
        }
        // SAFETY: exclusive access guaranteed by D3D12 contract (or `fallback`).
        let side = unsafe { &mut *self.inner.get() };
        VkSideGuard {
            side,
            _fallback: fallback,
            #[cfg(debug_assertions)]
            owner: &self.owner,
        }
    }
}

#[cfg(windows)]
pub(crate) struct VkSideGuard<'a, T> {
    side: &'a mut T,
    _fallback: Option<std::sync::MutexGuard<'a, ()>>,
    #[cfg(debug_assertions)]
    owner: &'a std::sync::atomic::AtomicU32,
}

#[cfg(windows)]
impl<T> std::ops::Deref for VkSideGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.side
    }
}

#[cfg(windows)]
impl<T> std::ops::DerefMut for VkSideGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.side
    }
}

#[cfg(windows)]
impl<T> Drop for VkSideGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        self.owner.store(0, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(windows)]
pub type Rage9Apply = unsafe fn(*mut (), bool, &[(u32, u64)], usize, u32, &[u32]);

#[cfg(windows)]
pub type Rage9Drain = unsafe fn(usize, *mut (), Rage9Apply);

#[cfg(windows)]
static RAGE9_DRAIN: std::sync::OnceLock<Rage9Drain> = std::sync::OnceLock::new();

#[cfg(windows)]
std::thread_local! {
    static RAGE9_PENDING_LIST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Registers the RAGE9 native root-flush drain callback invoked from [`vk_side`].
#[cfg(windows)]
pub fn register_rage9_drain(drain: Rage9Drain) {
    let _ = RAGE9_DRAIN.set(drain);
}

/// Updates the current thread's pending RAGE9 batched root-flush list pointer
/// (`0` when no batch is pending). Keeps [`vk_side`]'s fast path to one TLS load.
#[cfg(windows)]
#[inline]
pub fn set_rage9_pending_list(list: usize) {
    RAGE9_PENDING_LIST.with(|c| c.set(list));
}

#[cfg(windows)]
unsafe fn rage9_apply_roots(
    side: *mut (),
    compute: bool,
    roots: &[(u32, u64)],
    tables: usize,
    slot: u32,
    values: &[u32],
) {
    // SAFETY: `vk_side` passes `&mut *guard` while holding `this`'s exclusive lock.
    unsafe {
        (&mut *side.cast::<crate::vklist::Side>()).rage9_roots(compute, roots, tables, slot, values)
    };
}

/// The vk recording of list `this`, when it has one: every list method begins
/// with this.
#[cfg(windows)]
#[inline]
pub(crate) fn vk_side<'a>(this: This) -> Option<VkSideGuard<'a, crate::vklist::Side>> {
    if this.is_null() {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::profile::seen(crate::profile::Seen::Record);
    let pending = RAGE9_PENDING_LIST.with(std::cell::Cell::get);
    if pending != 0
        && pending != this as usize
        && let Some(drain) = RAGE9_DRAIN.get()
    {
        // SAFETY: no list lock is held; drain replays the batch for `pending` first.
        unsafe { drain(0, std::ptr::null_mut(), rage9_apply_roots) };
    }
    // SAFETY: the title passes one of our lists, alive for the call.
    let list = unsafe { &*this.cast::<List>() };
    let mut guard = list.vk.as_ref().map(ListVkSlot::lock)?;
    if pending == this as usize
        && let Some(drain) = RAGE9_DRAIN.get()
    {
        // SAFETY: `guard` exclusively owns `Side` for `this`.
        unsafe { drain(this as usize, (&raw mut *guard).cast(), rage9_apply_roots) };
    }
    Some(guard)
}

/// Whether `this`, a pointer a title module handed us as a command list
/// (FidelityFX's dispatch), is one of our lists: its table is a list table
/// or the traced copy of one.
#[cfg(windows)]
pub(crate) fn is_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the first word of any of our objects is its table; the title
    // passes a command list it got from us.
    let table = unsafe { *this.cast::<*const *const ()>() };
    [&LIST_FUNCTIONS, &NEWER_LIST_FUNCTIONS].iter().any(|t| {
        let own = t.slots().0;
        table == own || (crate::trace::on() && crate::trace::methods::traced_of(own) == Some(table))
    })
}

/// A block of upload memory (`allocate_upload`), kept by its list until
/// its submission has run or its reset.
/// Under vk the block is the title heap's (`heap`: its address, WP-M18),
/// below 2^40 and homed for the card; it goes back there when dropped.
pub(crate) struct Upload {
    #[allow(dead_code)]
    block: Vec<u8>,
    #[allow(dead_code)]
    heap: Option<u64>,
}

impl Drop for Upload {
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(at) = self.heap {
            crate::vk_heap::free(at);
        }
    }
}

const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        vk: crate::vklist::new_side(pipeline, kind).map(ListVkSlot::new),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
pub(crate) extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
pub(crate) extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
pub(crate) extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
pub(crate) extern "system" fn close(this: This) -> HRESULT {
    // Under vk the recording is finished (P5); a failure stays on the list
    // and its Execute skips it.
    crate::title_timeline::recording(false);
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.close();
        drop(side);
        // Publish recording writes before another thread executes this list.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}
pub(crate) extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // The thread records the title's frame (`VICTORY_RECORD_PRIORITY`; a
    // test's threads keep theirs).
    #[cfg(all(windows, not(test)))]
    crate::record_priority::on_reset();
    crate::title_timeline::recording(true);
    // Under vk the old recording is dropped (its arena goes back) and a new
    // one begins (P5); the upload memory of the old one goes as it does
    // below.
    #[cfg(windows)]
    if let Some(mut side) = {
        // Observe any handoff writes from ExecuteCommandLists on another thread.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        vk_side(this)
    } {
        side.reset(pipeline);
        // SAFETY: the title passes one of our lists.
        let uploads = unsafe { &(*this.cast::<List>()).uploads };
        uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    #[cfg(not(windows))]
    let _ = (this, pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

#[cfg(windows)]
impl Barrier {
    /// The barrier with its resource as an address, for victory-decode.
    fn title(&self) -> victory_decode::barrier::Barrier {
        victory_decode::barrier::Barrier {
            kind: self.kind,
            flags: self.flags,
            first: self.first as usize as u64,
            second: self.second,
            last: self.last,
        }
    }
}

/// Returns the console's barrier "actions" (none).
pub(crate) extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        if !barriers.is_null() {
            // SAFETY: the title passes `count` barriers.
            let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
            // An aliasing barrier (kind 1) hands memory to another resource.
            side.held_clear_before_barriers(barriers.iter().filter(|b| b.kind == 1).map(|_| 0));
            side.resource_barriers(barriers.iter().map(Barrier::title));
        }
        return 0;
    }
    0
}

/// Buffer to buffer: both are host memory, copied at submission.
pub(crate) extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.copy_buffer_region(dst, dst_offset, src, src_offset, len);
    }
}

pub(crate) extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.copy_resource(dst, src);
    }
}

/// `CopyResourceX`: `flags` (`D3D12XBOX_COPY_FLAGS`) matter for a
/// resummarize of a depth texture onto itself (`vklist::held_clear`).
pub(crate) extern "system" fn copy_resource_x(this: This, dst: This, src: This, flags: u32) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.copy_resource_x(dst, src, flags);
        return;
    }
    let _ = flags;
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
pub(crate) extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        // SAFETY: the title passes both locations (null is tolerated) and a
        // box or null.
        let (dst, src, source_box) = unsafe { (dst.as_ref(), src.as_ref(), source_box.as_ref()) };
        if let (Some(&dst), Some(&src)) = (dst, src) {
            let location = |l: CopyLocation| crate::vklist::copies::Location {
                resource: l.resource,
                kind: l.kind,
                footprint: l.footprint,
            };
            side.copy_texture_region(location(dst), [x, y, z], location(src), source_box.copied());
        }
    }
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

pub(crate) extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.resolve_subresource(dst, dst_sub, src, src_sub, format);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// `count` of the title's rectangles at `rects` as `RECT`s (same layout);
/// none when there are none.
///
/// # Safety
/// `rects` is null or points to `count` rectangles, alive for `'a`.
#[cfg(windows)]
unsafe fn rect_slice<'a>(rects: *const Rect, count: u32) -> &'a [windows::Win32::Foundation::RECT] {
    if rects.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the caller's contract; the same layout as `RECT`.
    unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
}

pub(crate) extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        // SAFETY: the title passes four floats (null is tolerated) and
        // `count` rectangles, laid out as `RECT`s.
        let (color, rects) = unsafe { (color.as_ref(), rect_slice(rects, count)) };
        side.clear_rtv(handle, color, rects);
    }
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
pub(crate) extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        // SAFETY: the title passes `count` rectangles, laid out as `RECT`s.
        let rects = unsafe { rect_slice(rects, count) };
        side.clear_dsv(handle, flags, depth, stencil, rects);
    }
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
pub(crate) extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.copy_memory(dst, src, len);
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, which the
/// host has no use for (the ray-tracing builder dispatches this way).
pub(crate) extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    #[cfg(windows)]
    state::dispatch(this, x, y, z);
    #[cfg(not(windows))]
    {
        let _ = (this, x, y, z);
        count_dispatch();
    }
}

/// `EndQuery`: ends the query (an occlusion one) or writes the timestamp (P7).
pub(crate) extern "system" fn query_end(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.query_end(heap, kind, index);
    }
}

/// `BeginQuery`: [`query_end`] ends it.
pub(crate) extern "system" fn query_begin(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.query_begin(heap, kind, index);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
pub(crate) extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.resolve_queries(_heap, kind, _first, count, buffer, offset);
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
pub(crate) static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

pub(crate) extern "system" fn set_pipeline(this: This, pipeline: This) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.set_pipeline(pipeline);
    }
}

/// Pipeline syncs, `SyncBottomOfPipeX` / `SyncTopOfPipeX`: waits for earlier
/// work and cache flushes `(flags, control, address, size)`. The title orders
/// work with them as well as with barriers (main 12-12: the exposure
/// histogram's clear and fill have only a `CS_PARTIAL_FLUSH` between them), so
/// each is a barrier (`victory_vk::list::Recorder::console_sync`).
extern "system" fn sync(this: This, flags: u32, _control: u32, _address: u64, _size: u64) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.console_sync(flags);
    }
    #[cfg(not(windows))]
    let _ = (this, flags);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
pub(crate) extern "system" fn reset_x(
    this: This,
    allocator: This,
    pipeline: This,
    _flags: u32,
) -> HRESULT {
    reset(this, allocator, pipeline)
}

pub(crate) extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size)
        .ok()
        .and_then(|s| s.checked_add(align))
    else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    #[cfg(windows)]
    if crate::vk_tex::active() {
        crate::vk_tex::note_allocate_upload(size);
        // The title heap's memory, below 2^40 and homed (WP-M18); zero as
        // the vector would be.
        if let Some(b) = crate::vk_heap::alloc(size, align as u64, crate::vk_heap::Purpose::Buffer)
        {
            if !b.fresh {
                // SAFETY: the heap handed out `size` bytes at `b.at`.
                unsafe { (b.at as *mut u8).write_bytes(0, size as usize) };
            }
            crate::vk_heap::note(crate::vk_heap::Probe::AllocateUpload, size, b.at, 0, true);
            // SAFETY: the title passes one of our lists.
            let uploads = unsafe { &(*this.cast::<List>()).uploads };
            uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Upload {
                    block: Vec::new(),
                    heap: Some(b.at),
                });
            return b.at as *mut u8;
        }
    }
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    // Moving the vector keeps its heap block where it is.
    uploads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Upload { block, heap: None });
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
pub(crate) mod state {
    use super::This;
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(crate) extern "system" fn topology(this: This, topology: u32) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_topology(topology);
        }
    }
    pub(crate) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_viewports(items(viewports, count));
        }
    }
    pub(crate) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_scissors(items(rects, count));
        }
    }
    pub(crate) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            // SAFETY: the title passes four floats or null.
            side.set_blend_factor(unsafe { factor.as_ref() });
        }
    }
    pub(crate) extern "system" fn stencil_ref(this: This, reference: u32) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_stencil_ref(reference);
        }
    }
    pub(crate) extern "system" fn quad_mask(this: This, mask: u64) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_quad_mask(mask);
        }
    }
    pub(crate) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_depth_bounds(min, max);
        }
    }
    pub(crate) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_heaps(items(heaps, count));
        }
    }
    pub(crate) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_table(true, slot, handle);
        }
    }
    pub(crate) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_table(false, slot, handle);
        }
    }
    pub(crate) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(true, slot, &[value], offset);
        }
    }
    pub(crate) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(false, slot, &[value], offset);
        }
    }
    pub(crate) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(true, slot, items(values, count), offset);
        }
    }
    pub(crate) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(false, slot, items(values, count), offset);
        }
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(crate) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_view(true, slot, address);
        }
    }
    pub(crate) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            side.set_view(false, slot, address);
        }
    }
    pub(crate) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            // SAFETY: the title passes a view or null.
            side.set_index_buffer(unsafe { view.as_ref() });
        }
    }
    pub(crate) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            if views.is_null() {
                side.clear_vertex_buffers(start, count);
            } else {
                side.set_vertex_buffers(start, items(views, count));
            }
        }
    }
    /// The bytes of a render target view in its heap.
    const TARGET_VIEW: u64 = 128;
    /// The most render targets a set has (D3D12's limit; a set takes no more
    /// of a longer list).
    const MOST_TARGETS: usize = 8;

    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size.
    pub(crate) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            // SAFETY: the title passes a handle or null.
            let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
            if one_range != 0 && !handles.is_null() {
                // SAFETY: the title passes the first handle.
                let first = unsafe { *handles };
                let range: [u64; MOST_TARGETS] =
                    std::array::from_fn(|i| first.wrapping_add(TARGET_VIEW * i as u64));
                side.set_targets(&range[..(count as usize).min(MOST_TARGETS)], depth);
            } else {
                side.set_targets(items(handles, count), depth);
            }
        }
    }
    pub(crate) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            side.draw(crate::vklist::Draw::Plain {
                vertices,
                instances,
                first,
                first_instance,
            });
        }
    }
    pub(crate) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            super::count_dispatch();
            side.dispatch(x, y, z);
        }
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6).
    pub(crate) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            side.draw(crate::vklist::Draw::Mesh { x, y, z });
        }
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// When `indirect != 0`, `indirect` is the GPU address of the 1D mesh
    /// group count (`X`), clamped to `(X, 1, 1)` on Vulkan.
    pub(crate) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            if indirect != 0 {
                side.dispatch_mesh_indirect(indirect);
                return;
            }
            side.draw(crate::vklist::Draw::Mesh { x, y: 1, z: 1 });
        }
    }
    pub(crate) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(windows)]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            side.draw(crate::vklist::Draw::Indexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            });
        }
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    std::thread_local! {
        static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    count_batched(&DRAWS, &HERE);
}

/// Adds one to `sum` through this thread's `here`, 64 at a time (T2.7:
/// every draw, dispatch and ExecuteIndirect of the five render workers
/// added to one shared line, which bounced between them; the counts are
/// for the log line at power-of-two frames).
fn count_batched(
    sum: &'static std::sync::atomic::AtomicU64,
    here: &'static std::thread::LocalKey<std::cell::Cell<u64>>,
) {
    const EVERY: u64 = 64;
    let flush = here.try_with(|h| {
        let n = h.get() + 1;
        if n >= EVERY {
            h.set(0);
            n
        } else {
            h.set(n);
            0
        }
    });
    // A thread being torn down counts at once.
    let n = flush.unwrap_or(1);
    if n != 0 {
        sum.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
pub(crate) extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        count_draw();
        side.execute_indirect(signature, max, arguments, offset, count, count_offset);
    }
}

/// Native entry for verified RAGE9 emitters. Site 2 carries the mesh X
/// dimension in offset. The other sites issue one uncounted indirect command.
///
/// # Safety
/// The caller owns the live QFV list and its argument objects for this call.
#[cfg(windows)]
pub unsafe fn rage9_emit(
    site: usize,
    list: usize,
    sig: usize,
    buffer: usize,
    offset: u64,
    root_slot: u32,
    values: &[u32],
    roots: &[(u32, u64)],
    tables: usize,
) -> bool {
    if list == 0
        || crate::backend::vk_if_made().is_none()
        || (site != 2 && (sig == 0 || buffer == 0))
        || site > 3
    {
        return false;
    }
    // SAFETY: same ownership contract as vk_side, without a COM dispatch.
    let list = unsafe { &*(list as *const List) };
    let Some(slot) = list.vk.as_ref() else {
        return false;
    };
    let mut side = slot.lock();
    if site == 2 {
        side.rage9_roots(false, roots, tables, root_slot, values);
        side.draw(crate::vklist::Draw::Mesh {
            x: offset as u32,
            y: 1,
            z: 1,
        });
    } else if !side.rage9_indirect(
        sig as This,
        buffer as This,
        offset,
        site == 3,
        root_slot,
        values,
        roots,
        tables,
    ) {
        return false;
    }
    count_draw();
    true
}

fn count_dispatch() {
    std::thread_local! {
        static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    count_batched(&DISPATCHES, &HERE);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

pub(crate) extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.wait_value(address, comparison, reference, false);
    }
}
pub(crate) extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.wait_value(address, comparison, reference, true);
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
pub(crate) extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.barrier_groups(count, groups);
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
pub(crate) extern "system" fn write32(
    this: This,
    address: u64,
    value: u32,
    _flush: u32,
    _flags: u32,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.write32(address, value);
    }
}
pub(crate) extern "system" fn write64(
    this: This,
    address: u64,
    value: u64,
    _flush: u32,
    flags: u32,
) {
    #[cfg(windows)]
    if let Some(mut side) = vk_side(this) {
        side.write64(address, value, flags);
    }
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_begin as *const ()),            // 0xe0 BeginQuery
    (29, query_end as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`:
/// the samples drawn of each pixel of a 2x2 quad, sixteen bits a pixel, for
/// the pipeline set before it (another one draws them all again).
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, state::quad_mask as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
pub(crate) static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
pub(crate) static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Every method of the older layout is in its slot, no slot is named
    /// twice, and a newer list has the same methods two slots later from
    /// 0x1d8 on, with the newer ones in slots none of them took.
    #[test]
    fn a_list_has_each_method_in_its_slot_in_both_layouts() {
        let all: Vec<(usize, *const ())> = METHODS.iter().chain(&MORE_METHODS).copied().collect();
        let slots: std::collections::HashSet<usize> = all.iter().map(|m| m.0).collect();
        assert_eq!(slots.len(), all.len(), "a slot named twice");
        let (old, new) = (list_table(false), list_table(true));
        for &(slot, method) in &all {
            assert_eq!(old[slot], method, "slot {:#x}", slot * 8);
            let later = if slot * 8 < 0x1d8 { slot } else { slot + 2 };
            assert_eq!(new[later], method, "newer slot {:#x}", later * 8);
            assert!(NEWER_METHODS.iter().all(|m| m.0 != later));
        }
        for (slot, method) in NEWER_METHODS {
            assert_eq!(new[slot], method, "newer slot {:#x}", slot * 8);
        }
        // Everything else says it is missing rather than being null.
        assert!(old.iter().chain(&new).all(|f| !f.is_null()));
    }

    #[test]
    fn gpu_every_inline_command_falls_back_to_the_table() {
        if !crate::test_card::in_vk() {
            return;
        }
        // A list made with no backend has no Vulkan side to reset.
        crate::test_card::backend();
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(
            allocate_upload(list, 8, 0x30).is_null(),
            "not a power of two"
        );
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(
            unsafe { &(*list.cast::<List>()).uploads }
                .lock()
                .unwrap()
                .is_empty()
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }
}

#[cfg(all(test, windows))]
mod wave_i_a_tests {
    use super::ListVkSlot;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn list_vk_slot_single_owner_and_cross_thread_handoff() {
        for lockfree in [true, false] {
            let slot = Arc::new(ListVkSlot::with_lockfree(0u64, lockfree));
            let ready = Arc::new(AtomicBool::new(false));
            // Simulate sequential recording on thread 1, Close Release fence,
            // then ExecuteCommandLists Acquire fence on thread 2.
            {
                let mut g = slot.lock();
                for _ in 0..1000 {
                    *g += 1;
                }
            }
            std::sync::atomic::fence(Ordering::Release);
            ready.store(true, Ordering::Release);

            let slot2 = Arc::clone(&slot);
            let ready2 = Arc::clone(&ready);
            let seen = std::thread::spawn(move || {
                assert!(ready2.load(Ordering::Acquire));
                std::sync::atomic::fence(Ordering::Acquire);
                let mut g = slot2.lock();
                let v = *g;
                *g += 1;
                v
            })
            .join()
            .unwrap();
            assert_eq!(seen, 1000);
            assert_eq!(*slot.lock(), 1001);
        }
    }
}
