//! Descriptor heaps: how they are made and dropped, and which shader-visible
//! heap an address is in.
//!
//! Invariant: a thread's snapshot of the heap list is used only while the
//! list's version is the one it was taken at.

use super::*;

pub(crate) const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    pub(super) kind: u32,
    pub(super) count: u32,
    pub(super) flags: u32,
    pub(super) nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Placement {
    pub(super) address: u64,
    pub(super) size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    pub(super) object: Object,
    pub(super) desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    pub(super) memory: Option<Memory>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    pub(super) written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = if step.is_power_of_two() {
            at >> step.trailing_zeros()
        } else {
            at / step
        };
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The `[start, end)` byte range of valid descriptor handles in this heap
    /// (exact match to [`Self::index`]: `handle >= start && handle < end`).
    #[inline]
    pub(crate) fn byte_range(&self) -> (u64, u64) {
        let Some(step) = increment(self.desc.kind) else {
            return (0, 0);
        };
        let bytes = u64::from(step).saturating_mul(u64::from(self.desc.count));
        (self.start, self.start.saturating_add(bytes))
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
///
/// Read by every lookup and by [`sync_heaps`], written only when a heap is
/// made or dropped. It was a mutex, and [`sync_heaps`] holds it for its
/// whole pass (15 ms a frame on the submitting thread): the profile of run
/// 225 has the title's six recording threads waiting 48.5 ms a frame in
/// [`shader_slot`] for it, each lookup itself a few nanoseconds. Readers no
/// longer wait for each other. Nothing a holder calls takes it again.
#[cfg(windows)]
pub(super) static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> =
    std::sync::RwLock::new(Vec::new());

/// Lock-free bounding box `[SHADER_HEAPS_LO, SHADER_HEAPS_HI)` covering all
/// registered shader-visible heaps (empty: `(u64::MAX, 0)`). Updated under
/// `SHADER_HEAPS.write()` with `Release`; read with `Acquire` at the top of
/// [`shader_slot`] so handles outside all shader-visible heaps return `None`
/// without touching TLS or locks.
#[cfg(windows)]
pub(super) static SHADER_HEAPS_LO: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
#[cfg(windows)]
pub(super) static SHADER_HEAPS_HI: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_SHADER_SLOT_BOUNDS` (on by default; `=0` off): fast lock-free
/// bounding-box reject in [`shader_slot`].
#[cfg(windows)]
#[inline(always)]
fn shader_slot_bounds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_SLOT_BOUNDS").is_none_or(|v| v != "0"))
}

/// Computes `(lo, hi)` bounding all `(start, end, _)` entries, or
/// `(u64::MAX, 0)` when empty.
#[cfg(windows)]
pub(super) fn shader_heap_bounds(heaps: &[(u64, u64, usize)]) -> (u64, u64) {
    heaps
        .iter()
        .fold((u64::MAX, 0u64), |(lo, hi), &(start, end, _)| {
            (lo.min(start), hi.max(end))
        })
}

/// Publishes the exact bounding box of `heaps` (`Release`). Must be called
/// under `SHADER_HEAPS.write()`.
#[cfg(windows)]
pub(super) fn update_shader_heap_bounds(heaps: &[(u64, u64, usize)]) {
    use std::sync::atomic::Ordering::Release;
    let (lo, hi) = shader_heap_bounds(heaps);
    SHADER_HEAPS_LO.store(lo, Release);
    SHADER_HEAPS_HI.store(hi, Release);
}

/// The title memory of the shader-visible heaps: start, bytes (J2's read
/// probe samples it).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn shader_heap_ranges() -> Vec<(usize, usize)> {
    SHADER_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(start, end, _)| (start as usize, end.saturating_sub(start) as usize))
        .collect()
}

/// `VICTORY_HEAP_SNAP` (toggled!, on by default; `=0` off; reaudit 12-01,
/// Neon's data-layout audit #6): [`shader_slot`] looks in this thread's copy
/// of the shader-visible heaps' ranges, taken again only when a heap was made
/// or dropped (`HEAPS_GENERATION`), so neither a hit nor a miss takes
/// [`SHADER_HEAPS`]' lock. The P2 memo (`front_cache::heap_get`) kept one
/// heap and so missed every handle of a heap that is not shader-visible
/// (~80% of lookups at the house, 1040: FRONT_SMALL's second slot changed
/// nothing), each miss a read lock and a scan that found nothing. Run 1058
/// (in-run A/B at the house, 3 clean cycles): process thread-ms -3.4 +-3.3,
/// wall -0.1 +-0.5 (not worse); picture clean.
#[cfg(windows)]
pub(crate) fn heap_snap() -> bool {
    crate::toggled!("VICTORY_HEAP_SNAP", on)
}

/// Heaps a thread's snapshot holds; with more, [`snap_find`] reads the list.
#[cfg(windows)]
const SNAP: usize = 8;

#[cfg(windows)]
#[derive(Clone, Copy)]
struct SnapCache {
    generation: u64,
    /// Number of valid entries in `heaps`, or `usize::MAX` if there are more
    /// than `SNAP` shader-visible heaps (caller falls back to `SHADER_HEAPS`).
    len: usize,
    heaps: [(u64, u64, usize); SNAP],
}

#[cfg(windows)]
impl SnapCache {
    const EMPTY: Self = Self {
        generation: 0,
        len: 0,
        heaps: [(0, 0, 0); SNAP],
    };

    #[inline(always)]
    fn find(&self, handle: u64) -> Option<usize> {
        for &(start, end, at) in &self.heaps[..self.len] {
            if handle >= start && handle < end {
                return Some(at);
            }
        }
        None
    }
}

#[cfg(windows)]
thread_local! {
    /// Combined per-thread snapshot of shader-visible heaps and their list
    /// generation (single TLS lookup per [`snap_find`] call).
    /// Uses `UnsafeCell` instead of `RefCell` to eliminate borrow-flag
    /// inc/dec/panic overhead on the 5RT hot path; sound because access is
    /// strictly thread-local and no closure below can re-enter `snap_find`.
    static SNAP_CACHE: std::cell::UnsafeCell<SnapCache> =
        const { std::cell::UnsafeCell::new(SnapCache::EMPTY) };
}

/// The shader-visible heap holding `handle`, from this thread's snapshot.
#[cfg(windows)]
#[inline]
pub(super) fn snap_find(handle: u64) -> Option<usize> {
    use std::sync::atomic::Ordering::Acquire;
    let generation = crate::front_cache::HEAPS_GENERATION.load(Acquire);
    let hit = SNAP_CACHE.with(|c| {
        // SAFETY: `SNAP_CACHE` is thread-local and nothing inside this closure
        // mutates it or re-enters `snap_find`.
        let snap = unsafe { &*c.get() };
        if snap.generation != generation || snap.len == usize::MAX {
            return None;
        }
        Some(snap.find(handle))
    });
    if let Some(found) = hit {
        return found;
    }
    snap_find_reload(handle)
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn snap_find_reload(handle: u64) -> Option<usize> {
    use std::sync::atomic::Ordering::Acquire;
    let _up = lock_ceiling();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // Read under the lock: makers and droppers move it under the write lock,
    // so this matches the list copied.
    let generation = crate::front_cache::HEAPS_GENERATION.load(Acquire);
    if heaps.len() > SNAP {
        SNAP_CACHE.with(|c| {
            // SAFETY: `SNAP_CACHE` is thread-local and no other reference to
            // its contents exists while this closure executes.
            let snap = unsafe { &mut *c.get() };
            snap.generation = generation;
            snap.len = usize::MAX;
        });
        return heaps
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&handle))
            .map(|&(_, _, at)| at);
    }
    let mut local = [(0u64, 0u64, 0usize); SNAP];
    local[..heaps.len()].copy_from_slice(&heaps);
    let found = local[..heaps.len()]
        .iter()
        .find(|&&(start, end, _)| handle >= start && handle < end)
        .map(|&(_, _, at)| at);
    let len = heaps.len();
    drop(heaps);
    SNAP_CACHE.with(|c| {
        // SAFETY: `SNAP_CACHE` is thread-local and no other reference to its
        // contents exists while this closure executes.
        let snap = unsafe { &mut *c.get() };
        snap.generation = generation;
        snap.len = len;
        snap.heaps = local;
    });
    found
}

/// One [`sync_heaps`] at a time, as when the list above was a mutex.
#[cfg(windows)]
pub(super) static SYNCING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
pub(crate) fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    if shader_slot_bounds_on() {
        use std::sync::atomic::Ordering::Acquire;
        if handle < SHADER_HEAPS_LO.load(Acquire) || handle >= SHADER_HEAPS_HI.load(Acquire) {
            return None;
        }
    }
    // `VICTORY_FRONT_CACHE` (P2): the heap this thread found last, while no
    // heap was made or dropped since (as below, the heap is used after the
    // list's lock is let go).
    if heap_snap() {
        let at = snap_find(handle)?;
        // SAFETY: registered heaps are live (removed when dropped, which
        // moves the generation the snapshot is checked against).
        let heap = unsafe { &*(at as *const Heap) };
        return Some((heap, heap.index(handle)?));
    }
    let memo = crate::front_cache::on();
    if memo && let Some(at) = crate::front_cache::heap_get(handle) {
        // SAFETY: registered heaps are live (removed when dropped, which
        // moves the generation the memo is checked against).
        let heap = unsafe { &*(at as *const Heap) };
        return Some((heap, heap.index(handle)?));
    }
    let _up = lock_ceiling();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let generation =
        crate::front_cache::HEAPS_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    let &(start, end, at) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    if memo {
        crate::front_cache::heap_put(generation, start, end, at);
    }
    // SAFETY: registered heaps are live (removed when dropped).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let _up = lock_ceiling();
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        update_shader_heap_bounds(&heaps);
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
        if crate::vkdesc::selected() {
            crate::vkdesc::heap_gone(at);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
pub(super) fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let _up = lock_ceiling();
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
        update_shader_heap_bounds(&heaps);
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
        drop(heaps);
        // P3, vk-lead 12-02 (H01): the first shader-visible view heap and the
        // first sampler heap are victory-vk's heaps (title slot = vk slot).
        if crate::vkdesc::selected() {
            crate::vkdesc::heap_made(
                at,
                heap.samplers(),
                heap.desc.count,
                heap.written.is_some(),
                placed.then(|| victory_mem::Range::new(start, size)),
            );
            // The descriptor-table hooks follow the placed view heap's
            // pages (`crate::desc_ring_hook`; nothing with them off).
            if placed && desc.kind == VIEWS_KIND && heap.written.is_none() {
                crate::desc_ring_hook::heap_placed(start as usize, size as usize);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
pub(crate) extern "system" fn release(this: This) -> u32 {
    // Arch A Step 2 (`crate::create_pin`): a view heap that goes lets go of
    // its handles' Class B ranges (late). One relaxed load when off.
    #[cfg(windows)]
    if crate::create_pin::on() && heap(this).desc.kind == 0 {
        let (start, len) = heap_range(this);
        let left = object::release_boxed::<Heap>(this);
        if left == 0 {
            crate::create_pin::heap_gone(start, len);
        }
        return left;
    }
    object::release_boxed::<Heap>(this)
}
pub(super) extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
pub(crate) extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// `crate::trace`: a heap's first slot and its bytes.
pub(crate) fn heap_range(this: This) -> (u64, u64) {
    let h = heap(this);
    let len = increment(h.desc.kind).map_or(0, |i| u64::from(i) * u64::from(h.desc.count.max(1)));
    (h.start, len)
}

/// `crate::trace`: the bytes of a slot of `kind`'s heaps.
pub(crate) fn increment_of(kind: u32) -> Option<u32> {
    increment(kind)
}

/// `crate::trace`: whether record words hold a constant buffer view whole.
pub(crate) fn is_constant_words(generation: u32) -> bool {
    generation >> KIND_SHIFT == CONSTANT
}

/// `crate::trace`: writes `view`'s record at `handle`, as the create
/// methods do.
pub(crate) fn record_for_trace(handle: u64, view: View) {
    create_pinned(handle, &view);
    record(handle, view);
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::AcqRel;

    #[test]
    fn serial_snap_find_hit_miss_and_epoch_invalidation() {
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        let saved = heaps.clone();
        let start = 0x0000_2000_0000_0000u64;
        let end = start + 0x1000;
        let fake_heap = 0xdead_beefusize;
        heaps.push((start, end, fake_heap));
        let gen1 = crate::front_cache::HEAPS_GENERATION.fetch_add(1, AcqRel) + 1;
        drop(heaps);

        // Reload + hit + miss within the same generation.
        assert_eq!(snap_find(start), Some(fake_heap));
        assert_eq!(snap_find(start + 0x80), Some(fake_heap));
        assert_eq!(snap_find(end), None);
        assert_eq!(snap_find(start - 1), None);

        // Epoch invalidation: removing the heap and bumping generation must
        // force a snapshot reload so stale hits are never returned.
        {
            let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
            heaps.retain(|&(s, e, a)| !(s == start && e == end && a == fake_heap));
            let _ = crate::front_cache::HEAPS_GENERATION.fetch_add(1, AcqRel);
        }
        assert_eq!(snap_find(start), None);

        // Restore original list and generation bump.
        {
            let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
            *heaps = saved;
            let gen_restored = crate::front_cache::HEAPS_GENERATION.fetch_add(1, AcqRel) + 1;
            assert!(gen_restored > gen1);
        }
    }
}

/// IUnknown 3, object 4, device child 1, heap 3.
pub(crate) static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};
