//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod sync_thread;
// vk-sync-page-fast: the submit thread's sync as one pipeline.
#[cfg(all(windows, feature = "vk"))]
mod sync_pipe;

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
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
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

    /// The descriptors the title's heap holds.
    #[cfg(windows)]
    pub(crate) fn count(&self) -> u32 {
        self.desc.count
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        // P3, vk-lead 12-02: under vk the heaps are victory-vk's, never D3D12's.
        #[cfg(feature = "vk")]
        if crate::vkdesc::selected() {
            return None;
        }
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                // C2 (cpath/C2-RECORD-INDEX.md §1a): how many shader-visible
                // heaps get a host heap, and how big each is.
                static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                tracing::info!(
                    samplers = self.samplers(),
                    count = self.desc.count,
                    start = format_args!("{:#x}", self.start),
                    made = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
                    "a shader-visible heap gets its host heap"
                );
                for i in pending.drain(..) {
                    h.mirror_title(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// Where the record host slot `index` is made from is read: the title
    /// slot's handle, or with entries (`VICTORY_SLOT_VIEW=1`) the entry's
    /// own copy of its record. For the passes over host slots.
    #[cfg(windows)]
    pub(crate) fn record(&self, index: u32) -> Option<u64> {
        if let Some(Some(host)) = self.host.get()
            && host.has_entries()
        {
            return host.record_handle(index);
        }
        self.handle(index)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = if step.is_power_of_two() && crate::host::lean_lists() {
            at >> step.trailing_zeros()
        } else {
            at / step
        };
        (index < u64::from(self.desc.count)).then_some(index as u32)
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
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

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
thread_local! {
    /// (generation, ranges held or `usize::MAX` for "too many"), and the
    /// ranges: (start, end, heap).
    static SNAP_AT: std::cell::Cell<(u64, usize)> = const { std::cell::Cell::new((0, 0)) };
    static SNAP_HEAPS: [std::cell::Cell<(u64, u64, usize)>; SNAP] =
        const { [const { std::cell::Cell::new((0, 0, 0)) }; SNAP] };
}

/// The shader-visible heap holding `handle`, from this thread's snapshot.
#[cfg(windows)]
fn snap_find(handle: u64) -> Option<usize> {
    use std::sync::atomic::Ordering::Acquire;
    let generation = crate::front_cache::HEAPS_GENERATION.load(Acquire);
    let (held, n) = SNAP_AT.with(std::cell::Cell::get);
    let n = if held == generation {
        n
    } else {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        // Read under the lock: makers and droppers move it under the write
        // lock, so this matches the list copied.
        let generation = crate::front_cache::HEAPS_GENERATION.load(Acquire);
        let n = if heaps.len() > SNAP {
            usize::MAX
        } else {
            SNAP_HEAPS.with(|s| {
                for (slot, &h) in s.iter().zip(heaps.iter()) {
                    slot.set(h);
                }
            });
            heaps.len()
        };
        SNAP_AT.with(|s| s.set((generation, n)));
        n
    };
    if n == usize::MAX {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        return heaps
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&handle))
            .map(|&(_, _, at)| at);
    }
    SNAP_HEAPS.with(|s| {
        s[..n]
            .iter()
            .map(std::cell::Cell::get)
            .find(|&(start, end, _)| (start..end).contains(&handle))
            .map(|(_, _, at)| at)
    })
}

/// One [`sync_heaps`] at a time, as when the list above was a mutex.
#[cfg(windows)]
static SYNCING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
pub(crate) fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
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

/// `f` on the host heap of every shader-visible view heap that has one
/// (`crate::record_textures`: an entry is written in each). `f` must not
/// make or drop a heap.
#[cfg(windows)]
pub(crate) fn each_host_view_heap(mut f: impl FnMut(&host::HostHeap)) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if heap.samplers() {
            continue;
        }
        if let Some(Some(host)) = heap.host.get() {
            f(host);
        }
    }
}

/// `f` on the host heap of each shader-visible heap the title has, under
/// the heaps' registry lock (texture budget, `crate::resource`).
#[cfg(windows)]
pub(crate) fn each_host_heap(mut f: impl FnMut(&host::HostHeap)) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped), and the
        // registry's lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            f(host);
        }
    }
}

/// T2 (`crate::t2census`): the title buffer slots of every shader-visible
/// view heap, by their memory's host copy ([`host::HostHeap::buffer_slots_classes`]).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn buffer_slots_classes() -> [u64; 12] {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut all = [0u64; 12];
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped), and the
        // registry's lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            for (a, c) in all.iter_mut().zip(host.buffer_slots_classes()) {
                *a += c;
            }
        }
    }
    all
}

/// `VICTORY_EI_DIAG` (cpath, run 924's lead): per title range, how many
/// buffer slots of the shader-visible view heaps name memory in it. A
/// shader that picks buffers by a computed index reaches any of them, and
/// its stores there are writes the host cannot place.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn buffer_slots_reaching(ranges: &[(u64, u64)]) -> Vec<u64> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut all = vec![0u64; ranges.len()];
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped), and the
        // registry's lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            for (a, c) in all.iter_mut().zip(host.buffer_slots_reaching(ranges)) {
                *a += c;
            }
        }
    }
    all
}

/// Diagnostics (`crate::ei_diag`): the title memory every unordered-access
/// buffer view in a shader-visible heap reaches (start, end), unsorted.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn unordered_buffer_ranges() -> Vec<(u64, u64)> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut all = Vec::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped), and the
        // registry's lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            host.unordered_buffer_ranges(&mut all);
        }
    }
    all
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
#[cfg(windows)]
pub(crate) fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    // P3, vk-lead 12-02: under vk the record is decoded and written to
    // victory-vk's heaps; nothing D3D12 runs (no host heap, no pending list).
    #[cfg(feature = "vk")]
    if crate::vkdesc::selected() {
        crate::vkdesc::mirror(heap, index, handle);
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror_title(index, handle, false);
            }
        }
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    let _trace = crate::frame_trace::Timer::new(crate::frame_trace::G::SyncHeapsNs);
    #[cfg(feature = "diagnostics")]
    dump_heaps();
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0")) {
        return;
    }
    // P3, vk-lead 12-02 (H08): under vk the changed pages go to vkdesc, on this
    // thread; no sync thread, no D3D12 host heap.
    #[cfg(feature = "vk")]
    if crate::vkdesc::selected() {
        sync_heaps_vk();
        return;
    }
    // With `VICTORY_SYNC_THREAD` (on by default), a thread of its own looks at the
    // changed pages while the lists record; here, the ones it has not.
    if sync_thread::on() {
        sync_thread::catch_up();
        entries_ready_all(&SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()));
        return;
    }
    // Off after its thread ran (the switch flips with `VICTORY_AB`): under
    // its lock, so no page is looked at twice at once, and what it took and
    // has not looked at is looked at here first.
    let _thread = sync_thread::hold_if_started();
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored) = (0u64, 0u64, 0u64);
    let mut page_bytes: Vec<u8> = Vec::new();
    let _one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        for (range_from, range_end) in written.take(start as usize, end as usize) {
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < range_end {
                let from = page.max(range_from);
                let to = (page + crate::watch::PAGE).min(range_end);
                if let Some((seen, made)) =
                    look_at_page(heap, host, (start, step), (from, to), &mut page_bytes)
                {
                    pages += 1;
                    looked += seen;
                    mirrored += made;
                }
                page += crate::watch::PAGE;
            }
        }
    }
    entries_ready_all(&heaps);
    drop(heaps);
    for (count, n) in SYNCED.iter().zip([
        pages,
        looked,
        mirrored,
        started.elapsed().as_micros() as u64,
    ]) {
        count.fetch_add(n, Relaxed);
    }
}

/// [`sync_heaps`] under vk (P3, H08): the pages the title changed in the
/// placed shader-visible heaps victory-vk mirrors, their records read through
/// the kernel and handed to [`crate::vkdesc::sync_record`], which skips the
/// ones it last saw there. Heaps that are not write-watched (never tracked)
/// are not seen at all; [`crate::vkdesc::heap_made`] counts them.
/// Wave 45: non-blocking overlapped background descriptor sync threads for Vulkan
/// (`VICTORY_VK_SYNC_BG_THREADS`, default `2`, `0` disables).
/// Background workers drain `GetWriteWatch` dirty pages from the 27 MiB `0x8404`
/// ring overlap while the submit thread runs `release_before` + `qsub` + `present`,
/// NEVER holding `SYNCING` across `sync_pages` and NEVER touching `run_parallel`.
/// When `ExecuteCommandLists` arrives, it immediately joins any remaining work in
/// the active batch across `vk-par` threads, waits for `active == 0`, then runs a
/// tiny catch-up pass.
#[cfg(all(windows, feature = "vk"))]
fn vk_sync_bg_threads() -> usize {
    #[cfg(test)]
    {
        0
    }
    #[cfg(not(test))]
    {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            if std::env::var("VICTORY_VK_SYNC_THREAD").as_deref() == Ok("0")
                && std::env::var("VICTORY_VK_SYNC_BG_THREADS").is_err()
            {
                // Note: golden env has `VICTORY_VK_SYNC_THREAD=0` from pre-Wave-45;
                // use `VICTORY_VK_SYNC_BG_THREADS=0` to disable Wave 45 bg sync.
                return 2;
            }
            std::env::var("VICTORY_VK_SYNC_BG_THREADS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(2)
                .min(4)
        })
    }
}

#[cfg(all(windows, feature = "vk"))]
struct BgBatch {
    pages: Vec<SyncPage>,
    cursor: std::sync::atomic::AtomicUsize,
    active: std::sync::atomic::AtomicUsize,
    /// vk-xlat2-1200cyc: the batch's A/B variant (`vkdesc::ab_call`).
    call: Option<u8>,
}

#[cfg(all(windows, feature = "vk"))]
struct BgState {
    batch: Option<std::sync::Arc<BgBatch>>,
    submit_waiting: bool,
    taking: bool,
}

#[cfg(all(windows, feature = "vk"))]
struct BgSync {
    state: std::sync::Mutex<BgState>,
    wake_bg: std::sync::Condvar,
    done_cv: std::sync::Condvar,
    bg_pages: std::sync::atomic::AtomicU64,
}

#[cfg(all(windows, feature = "vk"))]
static BG_SYNC: std::sync::LazyLock<BgSync> = std::sync::LazyLock::new(|| BgSync {
    state: std::sync::Mutex::new(BgState {
        batch: None,
        submit_waiting: false,
        taking: false,
    }),
    wake_bg: std::sync::Condvar::new(),
    done_cv: std::sync::Condvar::new(),
    bg_pages: std::sync::atomic::AtomicU64::new(0),
});

#[cfg(all(windows, feature = "vk"))]
fn drain_bg_batch(batch: &std::sync::Arc<BgBatch>, is_bg: bool) {
    // vk-sync-contention-opt: the heap list's read lock before the batch
    // counts this thread as active. The submit thread may hold a read lock
    // (its own take, overlapped with the batch: `sync_heaps_vk`) while it
    // waits for `active` to reach 0; a writer queued in between holds new
    // readers off, so a thread counted before its read lock would wait on
    // the writer, the writer on the submit thread, and that on the count. A
    // thread held off finds the batch's cursor at its end when it comes in.
    let _heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    drain_bg_batch_held(batch, is_bg);
}

/// [`drain_bg_batch`] for a caller whose heaps are kept alive already (a
/// read lock of [`SHADER_HEAPS`] held by it or, inside `run_parallel`, by
/// the submit thread that called it).
#[cfg(all(windows, feature = "vk"))]
fn drain_bg_batch_held(batch: &std::sync::Arc<BgBatch>, is_bg: bool) {
    use std::sync::atomic::Ordering;
    batch.active.fetch_add(1, Ordering::AcqRel);
    let len = batch.pages.len();
    let mut done_here = 0u64;
    let t = std::time::Instant::now();
    let c0 = crate::sync_join::thread_cycles();
    // vk-xlat2-1200cyc: the chunk (`vkdesc::sync_chunk`) and the batch's
    // A/B variant for this thread's runs.
    let chunk = crate::vkdesc::sync_chunk(batch.call);
    let _ab = crate::vkdesc::ab_force(batch.call);
    loop {
        let lo = batch.cursor.fetch_add(chunk, Ordering::Relaxed);
        if lo >= len {
            break;
        }
        let hi = (lo + chunk).min(len);
        sync_pages(&batch.pages[lo..hi]);
        done_here += (hi - lo) as u64;
    }
    if done_here != 0 {
        let at = if is_bg { PS_BG } else { PS_HELP };
        PAR_SPLIT[at].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        PAR_SPLIT[at + 1].fetch_add(done_here, Ordering::Relaxed);
        let k = if is_bg { 1 } else { 2 };
        PAR_SPLIT[PS_CYC + k].fetch_add(
            crate::sync_join::thread_cycles().saturating_sub(c0),
            Ordering::Relaxed,
        );
    }
    if is_bg && done_here != 0 {
        BG_SYNC.bg_pages.fetch_add(done_here, Ordering::Relaxed);
    }
    if batch.active.fetch_sub(1, Ordering::AcqRel) == 1 {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .batch
            .as_ref()
            .is_some_and(|cur| std::sync::Arc::ptr_eq(cur, batch))
            && batch.cursor.load(Ordering::Relaxed) >= len
        {
            st.batch = None;
        }
        BG_SYNC.done_cv.notify_all();
    }
}

#[cfg(all(windows, feature = "vk"))]
fn take_ring_write_watch_pages() -> Vec<SyncPage> {
    let Some((r_start, r_end)) = crate::vram_home::vk_ring_bounds() else {
        return Vec::new();
    };
    let _one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut work: Vec<SyncPage> = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live while `heaps` is read-locked.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        if !crate::vkdesc::claimed(at, heap.samplers()) || heap.written.is_some() {
            continue;
        }
        let o_from = (start as usize).max(r_start);
        let o_to = (end as usize).min(r_end);
        if o_from >= o_to {
            continue;
        }
        let step = u64::from(step);
        query_ring_write_watch(o_from, o_to, false, |pf, pt, kind| {
            push_sync_pages(&mut work, at, start, end, step, pf, pt, kind);
        });
    }
    work
}

/// `VICTORY_VK_DESC_TAKE_NARROW` (default on; `0`: off). The submit
/// thread's own take asks the write watch about the descriptor heap's
/// overlap with the ring (27 MiB in run 1781) instead of draining the whole
/// 174 MiB ring for the ring's VRAM copy (`VICTORY_VK_RING_SINGLE_WW`).
/// `GetWriteWatch` costs by the range asked, not the pages written (offline,
/// 174 vs 27 MiB: 150-260 µs vs 27-41 µs a call); run 1781's ~1,800 own
/// takes a 10 s cost 707-846 ms of `take_ms` on the submit thread, while the
/// copy's drain (`vk-pipe-submit`'s release) did ~1,800 drains of its own
/// (`ww_ms` 300-480). The ring's other pages keep their write-watch bits for
/// the copy's own drain; the overlap's go to both bitmaps here, as before.
/// The 10 s line's `ring_ww` shows which drain the copy took.
#[cfg(all(windows, feature = "vk"))]
fn take_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_DESC_TAKE_NARROW").map_or(true, |v| v.trim() != "0")
    })
}

#[cfg(all(windows, feature = "vk"))]
fn query_ring_write_watch(
    o_from: usize,
    o_to: usize,
    drain_full: bool,
    on_range: impl FnMut(usize, usize, u8),
) {
    crate::vram_home::query_vk_ring_desc_dirty(o_from, o_to, drain_full, on_range);
}

/// Splits the written range `[pf, pt)` of the heap at `at` (`[start, end)`,
/// records of `step` bytes) into page-sized pieces for `sync_pages`. A range
/// the heap feed announced (`DESC_FED`) is first grown to whole records: it
/// may begin or end inside one.
#[cfg(all(windows, feature = "vk"))]
#[allow(clippy::too_many_arguments)]
fn push_sync_pages(
    work: &mut Vec<SyncPage>,
    at: usize,
    start: u64,
    end: u64,
    step: u64,
    pf: usize,
    pt: usize,
    kind: u8,
) {
    let (pf, pt) = if kind == crate::vram_home::DESC_FED {
        let r = victory_mem::Range {
            start: pf as u64,
            end: pt as u64,
        };
        match victory_mem::desc_feed::whole_records(r, start, step, end) {
            Some(r) => (r.start as usize, r.end as usize),
            None => return,
        }
    } else {
        (pf, pt)
    };
    let mut page = pf & !(crate::watch::PAGE - 1);
    while page < pt {
        let from = page.max(pf);
        let to = (page + crate::watch::PAGE).min(pt);
        page += crate::watch::PAGE;
        work.push(SyncPage {
            at,
            start,
            step,
            from,
            to,
            kind,
        });
    }
}

#[cfg(all(windows, feature = "vk"))]
fn ensure_vk_sync_thread() {
    let n = vk_sync_bg_threads();
    if n == 0 {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        for wid in 0..n {
            let _ = std::thread::Builder::new()
                .name(format!("vk-heap-sync-{wid}"))
                .spawn(move || {
                    loop {
                        let batch = {
                            let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(b) = st.batch.as_ref()
                                && b.cursor.load(std::sync::atomic::Ordering::Relaxed)
                                    < b.pages.len()
                            {
                                Some(b.clone())
                            } else if wid == 0
                                && !st.submit_waiting
                                && !st.taking
                                && st.batch.is_none()
                            {
                                if crate::vkdesc::selected()
                                    && crate::vram_home::vk_ring_bounds().is_some()
                                {
                                    st.taking = true;
                                    drop(st);
                                    let pages = take_ring_write_watch_pages();
                                    let mut st =
                                        BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
                                    st.taking = false;
                                    if !pages.is_empty() {
                                        let b = std::sync::Arc::new(BgBatch {
                                            pages,
                                            cursor: std::sync::atomic::AtomicUsize::new(0),
                                            active: std::sync::atomic::AtomicUsize::new(0),
                                            call: crate::vkdesc::ab_call(),
                                        });
                                        st.batch = Some(b.clone());
                                        BG_SYNC.wake_bg.notify_all();
                                        BG_SYNC.done_cv.notify_all();
                                        Some(b)
                                    } else {
                                        BG_SYNC.done_cv.notify_all();
                                        let poll_us: u64 = {
                                            static US: std::sync::OnceLock<u64> =
                                                std::sync::OnceLock::new();
                                            *US.get_or_init(|| {
                                                std::env::var("VICTORY_VK_SYNC_BG_POLL_US")
                                                    .ok()
                                                    .and_then(|v| v.trim().parse().ok())
                                                    .unwrap_or(1500)
                                            })
                                        };
                                        let _ = BG_SYNC.wake_bg.wait_timeout(
                                            st,
                                            std::time::Duration::from_micros(poll_us),
                                        );
                                        None
                                    }
                                } else {
                                    drop(st);
                                    std::thread::sleep(std::time::Duration::from_millis(2));
                                    None
                                }
                            } else {
                                let _ = BG_SYNC
                                    .wake_bg
                                    .wait_timeout(st, std::time::Duration::from_millis(2));
                                None
                            }
                        };
                        if let Some(b) = batch {
                            drain_bg_batch(&b, true);
                        }
                    }
                });
        }
    });
}

#[cfg(all(windows, feature = "vk"))]
static BG_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// vk-sync-contention-opt: `bg_wait`'s parts on the submit thread (10 s
/// line, ns): `[waiting for the bg take, helping drain the bg batch,
/// waiting for its last pages, syncs whose own take overlapped the batch]`.
#[cfg(all(windows, feature = "vk"))]
static BG_SPLIT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// vk-sync-page-fast: thread time inside the sync's pages (10 s line, ns
/// summed over threads): `[own take's pages, bg workers' ns, their pages,
/// the submit thread's helpers' ns, their pages]`. Against `pages_ms` and
/// `bg_split`'s drain (wall), how well the threads share the pages.
#[cfg(all(windows, feature = "vk"))]
static PAR_SPLIT: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
/// `PAR_SPLIT[PS_CYC + k]`: the executed cycles (`QueryThreadCycleTime`)
/// of own / bg / help (k = 0, 1, 2) in the same spans.
#[cfg(all(windows, feature = "vk"))]
const PS_CYC: usize = 5;
#[cfg(all(windows, feature = "vk"))]
const PS_OWN: usize = 0;
#[cfg(all(windows, feature = "vk"))]
const PS_BG: usize = 1;
#[cfg(all(windows, feature = "vk"))]
const PS_HELP: usize = 3;

/// vk-sync-page-fast: the own take's parts (10 s line, ns): `[waiting for
/// SYNCING and the heap list, the CPU watch's take, the ring's write-watch
/// query, the kernel write watch of other heaps, takes]`.
#[cfg(all(windows, feature = "vk"))]
static TAKE_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `VICTORY_VK_SYNC_EARLY` (default on; in-run A/B-able): with a bg batch in
/// flight, the own take's pages outside the ring are synced beside the
/// batch's help (`sync_heaps_vk`), not after the batch is done.
#[cfg(all(windows, feature = "vk"))]
fn early_pages_on() -> bool {
    crate::toggled!("VICTORY_VK_SYNC_EARLY", on)
}

/// vk-sync-page-fast: the own take's pages by source (10 s line): `[from
/// the CPU watch (or a kernel watch), from the ring's write watch, synced
/// early beside a bg batch]`.
#[cfg(all(windows, feature = "vk"))]
static OWN_SRC: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_VK_SYNC_BG_OVERLAP` (default on; `0`: off). With a bg batch in
/// flight when the submit thread syncs, the submit thread takes its own
/// pages (the write watch's drain, ~2.4 ms a frame in run 1762's `take_ms`)
/// while the bg workers go on draining the batch, and only then helps them;
/// before, it drained the batch first and took after.
#[cfg(all(windows, feature = "vk"))]
fn bg_overlap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_BG_OVERLAP").map_or(true, |v| v.trim() != "0")
    })
}

#[cfg(all(windows, feature = "vk"))]
fn sync_heaps_vk() {
    use std::sync::atomic::Ordering::Relaxed;
    ensure_vk_sync_thread();
    crate::sync_join::register_mem_runner();
    if vk_sync_bg_threads() == 0 {
        if sync_pipe::on() {
            sync_pipe::run(None, sync_threads());
        } else {
            sync_heaps_vk_with(sync_threads());
        }
        return;
    }
    let t_bg = std::time::Instant::now();
    let active_batch = {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        st.submit_waiting = true;
        while st.taking {
            st = BG_SYNC.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.batch.clone()
    };
    BG_SPLIT[0].fetch_add(t_bg.elapsed().as_nanos() as u64, Relaxed);
    let threads = sync_threads();
    if sync_pipe::on() {
        BG_WAIT_NS.fetch_add(t_bg.elapsed().as_nanos() as u64, Relaxed);
        if active_batch.is_some() {
            BG_SPLIT[3].fetch_add(1, Relaxed);
        }
        sync_pipe::run(active_batch, threads);
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        st.submit_waiting = false;
        BG_SYNC.wake_bg.notify_all();
        return;
    }
    // vk-sync-contention-opt: the own take first, while the bg workers drain.
    // The order every page is synced in stays: the batch's pages (taken
    // before) are all done before any page of the own take is looked at, and
    // a batch page done after the take reads the page as it is then.
    let mut own: Option<(OwnSync, u64)> = None;
    if let Some(b) = active_batch {
        if bg_overlap_on() {
            let o = OwnSync::take(false);
            let take_ns = o.started.elapsed().as_nanos() as u64;
            own = Some((o, take_ns));
        }
        // Holding the heap list's read lock (the own take): the helpers must
        // not take it again (a writer queued meanwhile would hold them off).
        let held = own.is_some();
        let drain = |b: &std::sync::Arc<BgBatch>| {
            if held {
                drain_bg_batch_held(b, false);
            } else {
                drain_bg_batch(b, false);
            }
        };
        // vk-sync-page-fast: the own pages outside the ring (the CPU
        // watch's) cannot be any of the batch's (the bg take asks the ring
        // only): they are synced beside the batch's help, not after its tail.
        let early: Vec<SyncPage> = match own.as_mut() {
            Some((o, _)) if early_pages_on() => o.take_outside_ring(),
            _ => Vec::new(),
        };
        let t_drain = std::time::Instant::now();
        let rem = b
            .pages
            .len()
            .saturating_sub(b.cursor.load(std::sync::atomic::Ordering::Relaxed));
        let early_cursor = std::sync::atomic::AtomicUsize::new(0);
        let help = || {
            drain(&b);
            if !early.is_empty() {
                let t = std::time::Instant::now();
                let c0 = crate::sync_join::thread_cycles();
                loop {
                    let lo = early_cursor.fetch_add(4, std::sync::atomic::Ordering::Relaxed);
                    if lo >= early.len() {
                        break;
                    }
                    sync_pages(&early[lo..(lo + 4).min(early.len())]);
                }
                PAR_SPLIT[PS_OWN].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                PAR_SPLIT[PS_CYC].fetch_add(
                    crate::sync_join::thread_cycles().saturating_sub(c0),
                    Relaxed,
                );
            }
        };
        if rem + early.len() >= SYNC_SPLIT_MIN {
            if crate::sync_join::on() {
                crate::sync_join::run(threads, help);
            } else {
                victory_vk::mem::release::run_parallel(threads, |_, _| help());
            }
        } else if rem + early.len() > 0 {
            help();
        }
        OWN_SRC[2].fetch_add(early.len() as u64, Relaxed);
        let t_tail = std::time::Instant::now();
        {
            let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
            while b.active.load(std::sync::atomic::Ordering::Acquire) > 0 {
                st = BG_SYNC.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st
                .batch
                .as_ref()
                .is_some_and(|cur| std::sync::Arc::ptr_eq(cur, &b))
            {
                st.batch = None;
            }
        }
        BG_SPLIT[1].fetch_add((t_tail - t_drain).as_nanos() as u64, Relaxed);
        BG_SPLIT[2].fetch_add(t_tail.elapsed().as_nanos() as u64, Relaxed);
    }
    match own {
        Some((mut o, take_ns)) => {
            // B1: what the batch's pages could not read comes back now.
            o.add_retries();
            let waited = (t_bg.elapsed().as_nanos() as u64).saturating_sub(take_ns);
            BG_WAIT_NS.fetch_add(waited, Relaxed);
            BG_SPLIT[3].fetch_add(1, Relaxed);
            o.run(threads, take_ns);
        }
        None => {
            BG_WAIT_NS.fetch_add(t_bg.elapsed().as_nanos() as u64, Relaxed);
            sync_heaps_vk_with(threads);
        }
    }
    {
        let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
        st.submit_waiting = false;
        BG_SYNC.wake_bg.notify_all();
    }
}

#[cfg(all(windows, feature = "vk"))]
fn sync_heaps_vk_with(threads: usize) {
    let o = OwnSync::take(true);
    let take_ns = o.started.elapsed().as_nanos() as u64;
    o.run(threads, take_ns);
}

/// The submit thread's own sync: the pages taken under [`SYNCING`] and the
/// heap list's read lock, both held until the pages are done (a heap is not
/// dropped meanwhile).
#[cfg(all(windows, feature = "vk"))]
struct OwnSync {
    started: std::time::Instant,
    _one: std::sync::MutexGuard<'static, ()>,
    heaps: std::sync::RwLockReadGuard<'static, Vec<(u64, u64, usize)>>,
    work: Vec<SyncPage>,
}

#[cfg(all(windows, feature = "vk"))]
impl OwnSync {
    /// The written pages of every claimed heap (`retries`: and the ranges
    /// kept for a retry; else [`Self::add_retries`] later).
    fn take(retries: bool) -> OwnSync {
        let started = std::time::Instant::now();
        let one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        TAKE_SPLIT[0].fetch_add(
            started.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        TAKE_SPLIT[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut work = take_own_pages(&heaps);
        if retries {
            push_retries(&heaps, &mut work);
        }
        OwnSync {
            started,
            _one: one,
            heaps,
            work,
        }
    }

    /// vk-sync-page-fast: the taken pages wholly outside the ring, taken out
    /// of the work (none without a ring).
    fn take_outside_ring(&mut self) -> Vec<SyncPage> {
        let Some((r_start, r_end)) = crate::vram_home::vk_ring_bounds() else {
            return Vec::new();
        };
        let (out, inside): (Vec<SyncPage>, Vec<SyncPage>) = std::mem::take(&mut self.work)
            .into_iter()
            .partition(|p| p.to <= r_start || p.from >= r_end);
        self.work = inside;
        out
    }

    /// The ranges a sync could not read (B1), kept since the take.
    fn add_retries(&mut self) {
        push_retries(&self.heaps, &mut self.work);
    }

    /// The pages, split over `threads`, and the 10 s line.
    fn run(self, threads: usize, take_ns: u64) {
        sync_own_pages(&self.work, threads, take_ns);
        drop(self);
    }
}

/// B1 (Neon 12-03): the ranges a sync could not read come back, as pages.
#[cfg(all(windows, feature = "vk"))]
fn push_retries(heaps: &[(u64, u64, usize)], work: &mut Vec<SyncPage>) {
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live while the list is read-locked.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        if !crate::vkdesc::claimed(at, heap.samplers()) {
            continue;
        }
        for (f, t) in heap_retries(at) {
            push_sync_pages(
                work,
                at,
                start,
                end,
                u64::from(step),
                f,
                t,
                crate::vram_home::DESC_PAGE,
            );
        }
    }
}

/// The written ranges of every claimed heap in `heaps`, as pages.
#[cfg(all(windows, feature = "vk"))]
fn take_own_pages(heaps: &[(u64, u64, usize)]) -> Vec<SyncPage> {
    take_own_pages_parts(heaps, true, true)
}

/// [`take_own_pages`]'s parts (vk-sync-page-fast's pipeline takes them
/// apart): `cpu`, the memory engine's CPU watches; `ring`, the ring's write
/// watch and the kernel write watches of the other heaps.
#[cfg(all(windows, feature = "vk"))]
fn take_own_pages_parts(heaps: &[(u64, u64, usize)], cpu: bool, ring: bool) -> Vec<SyncPage> {
    let mut work: Vec<SyncPage> = Vec::new();
    let mut cpu_writes: Vec<victory_mem::Range> = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        if !crate::vkdesc::claimed(at, heap.samplers()) {
            continue;
        }
        let step = u64::from(step);
        // The written ranges: the kernel's write watch, or (H08, run 1118:
        // the title's heaps sit in section views it cannot watch) the memory
        // engine's CPU watch (vk-mem WP-M19).
        let t_part = std::time::Instant::now();
        let ranges: Vec<(usize, usize, u8)> = match &heap.written {
            Some(_) if !ring => Vec::new(),
            Some(written) => {
                let r = written
                    .take(start as usize, end as usize)
                    .into_iter()
                    .map(|(f, t)| (f, t, crate::vram_home::DESC_PAGE))
                    .collect();
                TAKE_SPLIT[3].fetch_add(
                    t_part.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                r
            }
            None => {
                cpu_writes.clear();
                let took = cpu && crate::vkdesc::take_cpu_writes(at, &mut cpu_writes);
                if cpu {
                    TAKE_SPLIT[1].fetch_add(
                        t_part.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                let mut out: Vec<(usize, usize, u8)> = if !took {
                    Vec::new()
                } else {
                    cpu_writes
                        .iter()
                        .filter_map(|r| {
                            let (from, to) = (r.start.max(start), r.end.min(end));
                            (from < to).then_some((
                                from as usize,
                                to as usize,
                                crate::vram_home::DESC_PAGE,
                            ))
                        })
                        .collect()
                };
                // Wave 39: if a shader-visible heap straddles into the Vulkan
                // Class A `MEM_WRITE_WATCH` ring (`VICTORY_VK_RING_HOME=1`),
                // query hardware PTE dirty pages on the ring overlap via
                // `GetWriteWatch` so dynamic descriptor writes in the ring are
                // mirrored with zero SEH faults!
                if ring && let Some((r_start, r_end)) = crate::vram_home::vk_ring_bounds() {
                    let o_from = (start as usize).max(r_start);
                    let o_to = (end as usize).min(r_end);
                    if o_from < o_to {
                        static LOGGED: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::info!(
                                heap_start = format_args!("{start:#x}"),
                                heap_end = format_args!("{end:#x}"),
                                ring_start = format_args!("{r_start:#x}"),
                                ring_end = format_args!("{r_end:#x}"),
                                overlap_kb = (o_to - o_from) >> 10,
                                "vk sync_heaps_vk: watching descriptor heap ring overlap via GetWriteWatch"
                            );
                        }
                        // vk-take-pin-batch: only the heap's overlap is
                        // asked (`take_narrow_on`), not the whole ring.
                        let t_ring = std::time::Instant::now();
                        query_ring_write_watch(o_from, o_to, !take_narrow_on(), |pf, pt, kind| {
                            out.push((pf, pt, kind));
                        });
                        TAKE_SPLIT[2].fetch_add(
                            t_ring.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                out
            }
        };
        // (B1's retries: `push_retries`, by the caller.)
        let ring = crate::vram_home::vk_ring_bounds();
        for (range_from, range_end, kind) in ranges {
            let before = work.len();
            push_sync_pages(&mut work, at, start, end, step, range_from, range_end, kind);
            let in_ring = ring.is_some_and(|(rs, re)| range_from < re && range_end > rs);
            OWN_SRC[usize::from(in_ring)].fetch_add(
                (work.len() - before) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
    work
}

/// The own take's pages (the caller keeps the heaps read-locked until they
/// are done: a heap is not dropped meanwhile), and the 10 s line.
#[cfg(all(windows, feature = "vk"))]
fn sync_own_pages(work: &[SyncPage], threads: usize, take_ns: u64) {
    // Main 12-04 (ECL meter, runs 1323/1324): the title changes ~96k records
    // a frame (one table per draw), 60-70 ms a frame on the submit thread.
    // Pages are independent (disjoint slots; title threads write slots
    // concurrently anyway): with enough of them, split over threads.
    let t_pages = std::time::Instant::now();
    if threads > 1 && work.len() >= SYNC_SPLIT_MIN {
        let len = work.len();
        // A dynamic cursor (chunks of `vkdesc::sync_chunk` pages, as
        // `drain_bg_batch`): a thread that draws slow pages doesn't hold the
        // rest up.
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let call = crate::vkdesc::ab_call();
        let chunk = crate::vkdesc::sync_chunk(call);
        let chunks = || {
            let _ab = crate::vkdesc::ab_force(call);
            let t = std::time::Instant::now();
            let c0 = crate::sync_join::thread_cycles();
            loop {
                let lo = cursor.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
                if lo >= len {
                    break;
                }
                sync_pages(&work[lo..(lo + chunk).min(len)]);
            }
            PAR_SPLIT[PS_OWN].fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            PAR_SPLIT[PS_CYC].fetch_add(
                crate::sync_join::thread_cycles().saturating_sub(c0),
                std::sync::atomic::Ordering::Relaxed,
            );
        };
        if crate::sync_join::on() {
            crate::sync_join::run(threads, chunks);
        } else {
            victory_vk::mem::release::run_parallel(threads, |_tid, _nthreads| chunks());
        }
    } else {
        let t = std::time::Instant::now();
        let c0 = crate::sync_join::thread_cycles();
        sync_pages(work);
        PAR_SPLIT[PS_OWN].fetch_add(
            t.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        PAR_SPLIT[PS_CYC].fetch_add(
            crate::sync_join::thread_cycles().saturating_sub(c0),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    let pages_ns = t_pages.elapsed().as_nanos() as u64;
    sync_split_line(take_ns, pages_ns, work.len());
}

/// The sync's 10 s lines: a sync's take and pages (wall ns) and its page
/// count go into them.
#[cfg(all(windows, feature = "vk"))]
fn sync_split_line(take_ns: u64, pages_ns: u64, npages: usize) {
    {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static TAKE: AtomicU64 = AtomicU64::new(0);
        static PAGES: AtomicU64 = AtomicU64::new(0);
        static NPAGES: AtomicU64 = AtomicU64::new(0);
        static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        TAKE.fetch_add(take_ns, Relaxed);
        PAGES.fetch_add(pages_ns, Relaxed);
        NPAGES.fetch_add(npages as u64, Relaxed);
        if let Ok(mut g) = LAST.try_lock() {
            let now = std::time::Instant::now();
            if g.is_none_or(|t| now.duration_since(t).as_secs() >= 10)
                || victory_vk::stats_due(&SEEN)
            {
                *g = Some(now);
                let tk = TAKE.swap(0, Relaxed) as f64 / 1e6;
                let pg = PAGES.swap(0, Relaxed) as f64 / 1e6;
                let bgw = BG_WAIT_NS.swap(0, Relaxed) as f64 / 1e6;
                let np = NPAGES.swap(0, Relaxed);
                let bgp = BG_SYNC.bg_pages.swap(0, Relaxed);
                let rd = SYNC_PAGE_SPLIT[0].swap(0, Relaxed) as f64 / 1e6;
                let uc = SYNC_PAGE_SPLIT[1].swap(0, Relaxed) as f64 / 1e6;
                let ch = SYNC_PAGE_SPLIT[2].swap(0, Relaxed) as f64 / 1e6;
                let ucc = SYNC_PAGE_SPLIT[3].swap(0, Relaxed);
                let chc = SYNC_PAGE_SPLIT[4].swap(0, Relaxed);
                let xh = crate::vkdesc::XLAT_COUNTS[0].swap(0, Relaxed);
                let xf = crate::vkdesc::XLAT_COUNTS[1].swap(0, Relaxed);
                // M5 and M6 (counts only).
                let xo = crate::vkdesc::xlat::OWNER_CHANGES.swap(0, Relaxed);
                let paths = crate::vkdesc::chg_paths_line();
                let vs: [u64; 9] =
                    std::array::from_fn(|i| crate::vkdesc::VIEW_SPLIT[i].swap(0, Relaxed));
                let r_rst = crate::vklist::REC_CPU_NS[0].swap(0, Relaxed) as f64 / 1e6;
                let r_cls = crate::vklist::REC_CPU_NS[1].swap(0, Relaxed) as f64 / 1e6;
                let r_drw = crate::vklist::REC_CPU_NS[2].swap(0, Relaxed) as f64 / 1e6;
                let fs = victory_mem::Engine::take_fault_split();
                let flt_w = fs[0] as f64 / 1e6;
                let flt_f = fs[1] as f64 / 1e6;
                let bs: [u64; 4] = std::array::from_fn(|i| BG_SPLIT[i].swap(0, Relaxed));
                // vk-desc-fast-wave8: the pages' write-combined batches.
                let wc = victory_vk::desc::heap::wc_batch_counts();
                // vk-take-pin-batch: the ring's drains and key sets made `Big`.
                let ring_ww = crate::vram_home::ring_ww_line();
                let kb = crate::vkdesc::KEY_SETS_BIG.swap(0, Relaxed);
                // vk-sync-page-fast: the take's parts, the pages' thread
                // time, and the join pool's jobs.
                let ts: [u64; 5] = std::array::from_fn(|i| TAKE_SPLIT[i].swap(0, Relaxed));
                let ps: [u64; 8] = std::array::from_fn(|i| PAR_SPLIT[i].swap(0, Relaxed));
                let jn = crate::sync_join::counts();
                let pp = sync_pipe::counts();
                let cw = victory_mem::Engine::take_cpu_split();
                // vk-eliminate-11mb-cpu-watch: own stores past the watch.
                let ow = victory_mem::guard::take_own_counts();
                tracing::info!(
                    take_split = %format_args!(
                        "locks={:.0}ms cpu_watch={:.0}ms ring={:.0}ms written={:.0}ms takes={}",
                        ts[0] as f64 / 1e6,
                        ts[1] as f64 / 1e6,
                        ts[2] as f64 / 1e6,
                        ts[3] as f64 / 1e6,
                        ts[4]
                    ),
                    own_writes = %format_args!(
                        "on={} alias={}/{}KB title={} looks={}/{} resets={}/{} copy_chg={}",
                        u8::from(crate::vkdesc::own_writes_on()),
                        ow[0],
                        ow[1] >> 10,
                        ow[2],
                        ow[3],
                        ow[4],
                        ow[5],
                        ow[6],
                        crate::vkdesc::OWN_COPY_CHANGED.swap(0, Relaxed)
                    ),
                    cpu_watch_split = %format_args!(
                        "hash={:.0}ms begin={:.0}ms rearm={:.0}ms (lock={:.0}ms vp={:.0}ms all_shards={}) finish={:.0}ms protects={} hot_units={}",
                        cw[0] as f64 / 1e6,
                        cw[1] as f64 / 1e6,
                        cw[2] as f64 / 1e6,
                        cw[6] as f64 / 1e6,
                        cw[7] as f64 / 1e6,
                        cw[8],
                        cw[3] as f64 / 1e6,
                        cw[4],
                        cw[5]
                    ),
                    par_split = %format_args!(
                        "own={:.0}ms/{:.0}Mcyc bg={:.0}ms/{}/{:.0}Mcyc help={:.0}ms/{}/{:.0}Mcyc join={}/{}/{:.0}ms own_pages=cpu:{}/ring:{}/early:{} pipe={}/{:.0}ms/cpu_take={:.0}ms/idle={:.0}ms",
                        ps[PS_OWN] as f64 / 1e6,
                        ps[PS_CYC] as f64 / 1e6,
                        ps[PS_BG] as f64 / 1e6,
                        ps[PS_BG + 1],
                        ps[PS_CYC + 1] as f64 / 1e6,
                        ps[PS_HELP] as f64 / 1e6,
                        ps[PS_HELP + 1],
                        ps[PS_CYC + 2] as f64 / 1e6,
                        jn[0],
                        jn[1],
                        jn[2] as f64 / 1e6,
                        OWN_SRC[0].swap(0, Relaxed),
                        OWN_SRC[1].swap(0, Relaxed),
                        OWN_SRC[2].swap(0, Relaxed),
                        pp[0],
                        pp[1] as f64 / 1e6,
                        pp[2] as f64 / 1e6,
                        pp[3] as f64 / 1e6
                    ),
                    "vk sync_heaps_vk take/threads (10 s totals)"
                );
                tracing::info!(
                    bg_wait_ms = %format_args!("{bgw:.0}"),
                    take_ms = %format_args!("{tk:.0}"),
                    pages_ms = %format_args!("{pg:.0}"),
                    pages = np,
                    bg_pages = bgp,
                    read_cpu_ms = %format_args!("{rd:.0}"),
                    unch_cpu_ms = %format_args!("{uc:.0}"),
                    chg_cpu_ms = %format_args!("{ch:.0}"),
                    unch_slots = ucc,
                    chg_slots = chc,
                    xlat = %format_args!("{xh}/{xf}"),
                    xlat_owner_changes = xo,
                    chg_paths = %paths,
                    view_split = %format_args!(
                        "look={:.0}ms cbv={:.0}ms/{} buf={:.0}ms/{} tex={:.0}ms/{} null={:.0}ms/{}",
                        vs[0] as f64 / 1e6,
                        vs[1] as f64 / 1e6, vs[5],
                        vs[2] as f64 / 1e6, vs[6],
                        vs[3] as f64 / 1e6, vs[7],
                        vs[4] as f64 / 1e6, vs[8],
                    ),
                    outside_ecl_cpu = %format_args!(
                        "rec_reset={r_rst:.0}ms rec_close={r_cls:.0}ms rec_draw={r_drw:.0}ms flt_w={flt_w:.0}ms/{} flt_f={flt_f:.0}ms/{}",
                        fs[2], fs[3]
                    ),
                    // vk-sync-contention-opt: bg_wait's parts and the syncs
                    // whose own take overlapped a bg batch.
                    bg_split = %format_args!(
                        "taking={:.0}ms drain={:.0}ms tail={:.0}ms overlapped={}",
                        bs[0] as f64 / 1e6,
                        bs[1] as f64 / 1e6,
                        bs[2] as f64 / 1e6,
                        bs[3]
                    ),
                    // Settles, slots stored at them, and stored again by a
                    // recheck (another thread's write; 0 with the batch off).
                    wc_batch = %format_args!("{}/{}/{}", wc[0], wc[1], wc[2]),
                    ring_ww = %ring_ww,
                    key_big = kb,
                    "vk sync_heaps_vk split (10 s totals)"
                );
                // XLAT-2's line (`VICTORY_VK_XLAT2=1`; nothing while never on).
                if let Some(x2) = crate::vkdesc::xlat2_line() {
                    tracing::info!("xlat2: {x2} (10 s totals)");
                }
                // vk-desc-micro-opt's path meter (`VICTORY_VK_SYNC_PATH_CYC=1`).
                if let Some(c) = crate::vkdesc::sync_cyc_line() {
                    tracing::info!("vk sync_cyc (TSC cycles, 10 s): {c}");
                }
                if let Some(w) = crate::vkdesc::sync_why_line() {
                    tracing::info!("vk sync_why (slow-path records, 10 s): {w}");
                }
                // B4's line (`VICTORY_VK_GPU_DESC=1`; nothing with it off).
                crate::vkdesc::gpu_log_10s();
                // A6's line (`VICTORY_VK_HW_RT=1`; nothing with it off).
                crate::vkrt::log_10s();
            }
        }
    }
}

/// One page (or part) of a claimed heap to sync.
#[cfg(all(windows, feature = "vk"))]
struct SyncPage {
    at: usize,
    start: u64,
    step: u64,
    from: usize,
    to: usize,
    /// `vram_home::DESC_PAGE`, `DESC_FED` or `DESC_REST` (the verifier's
    /// rest: its changed records are reported).
    kind: u8,
}

/// Fewest pages a sync splits over threads.
#[cfg(all(windows, feature = "vk"))]
const SYNC_SPLIT_MIN: usize = 12;

/// `VICTORY_VK_SYNC_THREADS` (default 6; 1: on the submit thread only).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn sync_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n >= 1)
            .unwrap_or(6)
    })
}

/// Wave 7B: per-thread CPU-time split inside `sync_pages` (summed across
/// worker threads, 10 s totals): `[read_ns, unchanged_ns, changed_ns,
/// unchanged_slots, changed_slots]`.
#[cfg(all(windows, feature = "vk"))]
static SYNC_PAGE_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// The records of `pages` handed to [`crate::vkdesc::sync_record`].
#[cfg(all(windows, feature = "vk"))]
fn sync_pages(pages: &[SyncPage]) {
    // vk-desc-micro-opt: one write-combined batch over the run's pages
    // (`VICTORY_VK_DESC_WC_RUN`), settled when this returns.
    let _wc_run = crate::vkdesc::wc_run();
    let mut stack_buf = [0u8; crate::watch::PAGE];
    let mut heap_buf: Vec<u8> = Vec::new();
    let mut snap = crate::vkdesc::addr_snapshot();
    let (mut read_ns, mut unch_ns, mut chg_ns, mut unch_n, mut chg_n) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut mirrored = false;
    for p in pages {
        // SAFETY: registered heaps are live (removed when dropped); the
        // caller holds the list's read lock until every page is done.
        let heap = unsafe { &*(p.at as *const Heap) };
        let (from, to, start, step) = (p.from, p.to, p.start, p.step);
        let len = to - from;
        let page_bytes: &mut [u8] = if len <= stack_buf.len() {
            &mut stack_buf[..len]
        } else {
            heap_buf.resize(len, 0);
            &mut heap_buf[..]
        };
        let timed = {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("VICTORY_VK_SYNC_SPLIT").as_deref() == Ok("1"))
        };
        let t0 = timed.then(std::time::Instant::now);
        let ok = read_heap_bytes(from, page_bytes);
        if let Some(t) = t0 {
            read_ns += t.elapsed().as_nanos() as u64;
        }
        if !ok {
            // B1: the watch's dirty bits were taken already; dropping
            // the range here lost its records for good (a no-access,
            // card-claimed page: claimed=432 in runs 1133/1134).
            keep_for_retry(p.at, from, to);
            continue;
        }
        // T3.1: `t251`'s copy of the view heap gets the bytes just read
        // (nothing with the switch off or the heap in the ring's VRAM).
        mirrored |= crate::vkdesc::bindless::mirror_page(from, page_bytes);
        let range = changed_slots(from, to, start as usize, step, heap.desc.count);
        // VICTORY_VK_DESC_FEED_CHECK: a record that changed in the rest
        // (written bytes no held fed range covers) is a miss or a race; its
        // address goes to the next drain to tell (`heap_feed`).
        if p.kind == crate::vram_home::DESC_REST {
            let (mut u, mut c) = (0u64, 0u64);
            let mut changed_at: Vec<u64> = Vec::new();
            for index in range {
                let handle = start + index * step;
                let Some(off) = (handle as usize).checked_sub(from) else {
                    continue;
                };
                if let Some(record) = page_bytes.get(off..off + step as usize) {
                    let changed = crate::vkdesc::sync_record_with_snap(
                        heap,
                        index as u32,
                        record,
                        snap.as_mut(),
                    );
                    if changed {
                        c += 1;
                        changed_at.push(handle);
                    } else {
                        u += 1;
                    }
                }
            }
            unch_n += u;
            chg_n += c;
            use std::sync::atomic::Ordering::Relaxed;
            crate::heap_feed::DESC_SLOTS[2].fetch_add(u + c, Relaxed);
            crate::heap_feed::DESC_SLOTS[3].fetch_add(c, Relaxed);
            if !changed_at.is_empty() {
                let mut v = crate::heap_feed::DESC_REST_CHANGED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let room = crate::heap_feed::DESC_REST_CAP.saturating_sub(v.len());
                v.extend(changed_at.into_iter().take(room));
            }
            continue;
        }
        if !timed {
            let (u, c) = crate::vkdesc::sync_page_fast(
                heap,
                page_bytes,
                from,
                start,
                step,
                range,
                snap.as_mut(),
            );
            unch_n += u;
            chg_n += c;
            if p.kind == crate::vram_home::DESC_FED {
                use std::sync::atomic::Ordering::Relaxed;
                crate::heap_feed::DESC_SLOTS[0].fetch_add(u + c, Relaxed);
                crate::heap_feed::DESC_SLOTS[1].fetch_add(c, Relaxed);
            }
            continue;
        }
        for index in range {
            // A record that straddles the range's ends is left to
            // the range that holds its first byte.
            let handle = start + index * step;
            let Some(off) = (handle as usize).checked_sub(from) else {
                continue;
            };
            if let Some(record) = page_bytes.get(off..off + step as usize) {
                let ts = std::time::Instant::now();
                let changed =
                    crate::vkdesc::sync_record_with_snap(heap, index as u32, record, snap.as_mut());
                let dt = ts.elapsed().as_nanos() as u64;
                if changed {
                    chg_ns += dt;
                    chg_n += 1;
                } else {
                    unch_ns += dt;
                    unch_n += 1;
                }
            }
        }
    }
    if mirrored {
        // The copy is write-combined: drained before the submit reads it.
        victory_vk::desc::view_table::HeapCopy::fence();
    }
    use std::sync::atomic::Ordering::Relaxed;
    SYNC_PAGE_SPLIT[0].fetch_add(read_ns, Relaxed);
    SYNC_PAGE_SPLIT[1].fetch_add(unch_ns, Relaxed);
    SYNC_PAGE_SPLIT[2].fetch_add(chg_ns, Relaxed);
    SYNC_PAGE_SPLIT[3].fetch_add(unch_n, Relaxed);
    SYNC_PAGE_SPLIT[4].fetch_add(chg_n, Relaxed);
}

/// B1 (Neon 12-03): a heap range a sync could not read, kept for the next
/// sync (heap object, from, to). At most [`RETRY_KEPT`].
#[cfg(all(windows, feature = "vk"))]
static RETRY: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());
#[cfg(all(windows, feature = "vk"))]
const RETRY_KEPT: usize = 4096;

/// `[first reads failed, read through the engine instead, kept for a retry,
/// retries dropped because the list was full]` (the per-600 line).
#[cfg(all(windows, feature = "vk"))]
static HEAP_READS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// B1's counters: `[failed, through the engine, kept, dropped]`.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn heap_read_counts() -> [u64; 4] {
    std::array::from_fn(|i| HEAP_READS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The title's heap bytes at `from`: as the title sees them (a fault on a
/// card-claimed page fetches it back), else through the memory engine, which
/// reads class B through its page bytes and never faults.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn read_heap_bytes(from: usize, out: &mut [u8]) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::host::read_into(from as *const u8, out) {
        return true;
    }
    HEAP_READS[0].fetch_add(1, Relaxed);
    let engine_read = crate::backend::vk().is_some_and(|b| b.engine.read_bytes(from as u64, out));
    if engine_read {
        HEAP_READS[1].fetch_add(1, Relaxed);
    }
    engine_read
}

#[cfg(all(windows, feature = "vk"))]
fn keep_for_retry(heap: usize, from: usize, to: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut r = RETRY.lock().unwrap_or_else(|e| e.into_inner());
    if r.len() < RETRY_KEPT {
        r.push((heap, from, to));
        HEAP_READS[2].fetch_add(1, Relaxed);
    } else {
        HEAP_READS[3].fetch_add(1, Relaxed);
    }
}

/// The kept ranges of heap `heap`, taken.
#[cfg(all(windows, feature = "vk"))]
fn heap_retries(heap: usize) -> Vec<(usize, usize)> {
    let mut r = RETRY.lock().unwrap_or_else(|e| e.into_inner());
    if r.is_empty() {
        return Vec::new();
    }
    let mut mine = Vec::new();
    r.retain(|&(h, from, to)| {
        if h == heap {
            mine.push((from, to));
            false
        } else {
            true
        }
    });
    mine
}

/// [`sync_heaps`]' look at the changed range `[from, to)` (in one page) of
/// the placed heap `heap` at `start`, of `step` bytes a record, whose host
/// heap is `host`: its records read and those not last seen there mirrored.
/// The records looked at and mirrored; `None` if the page could not be read.
#[cfg(windows)]
fn look_at_page(
    heap: &Heap,
    host: &host::HostHeap,
    (start, step): (u64, u64),
    (from, to): (usize, usize),
    page_bytes: &mut Vec<u8>,
) -> Option<(u64, u64)> {
    // Capped host heaps have no counterparts for the title slots reserved
    // for per-draw tables; raw writes there must not be mirrored. With
    // entries every title slot is (`HostHeap::slots`).
    let mirrored_count = heap.desc.count.min(host.slots());
    // The page's records are read through the kernel, into a copy: a page
    // the title unmaps meanwhile fails the read where 2,048 reads in place
    // would fault.
    page_bytes.resize(to - from, 0);
    let read = {
        budget!(SyncRead);
        crate::host::read_into(from as *const u8, page_bytes)
    };
    if !read {
        return None;
    }
    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
    // The page's records in one go, under one lock
    // (`HostHeap::mirror_copied_page`); one by one below with
    // `VICTORY_HEAP_SYNC_PAGE=0`.
    if page_at_once() {
        return Some(host.mirror_copied_page(slots, (start, step), from, page_bytes));
    }
    let (mut looked, mut mirrored) = (0, 0);
    for index in slots {
        let handle = start + index * step;
        // A record that straddles the range's ends is left to the range
        // that holds its first byte.
        let Some(at) = (handle as usize).checked_sub(from) else {
            continue;
        };
        let Some(record) = page_bytes.get(at..at + step as usize) else {
            continue;
        };
        looked += 1;
        // Only a record that is not the one last seen there
        // (`HostHeap::mirror_copied`).
        if host.mirror_copied(index as u32, handle, record) {
            mirrored += 1;
        }
    }
    Some((looked, mirrored))
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen (mirrored), and the microseconds it took.
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With entries, once a submission (both ways [`sync_heaps`] runs, the
/// heap sync's own thread among them): slots waiting for a new entry shown
/// it, entries let go of made null and freed once their submissions ran.
/// Run 680: with `VICTORY_SYNC_THREAD` (on by default since 2b-1 was
/// written) this was skipped, no entry was ever freed, the entries ran out
/// a minute and a half into play, and 10-15k slots a frame showed the null:
/// black characters, bodies and boats missing.
#[cfg(windows)]
fn entries_ready_all(heaps: &[(u64, u64, usize)]) {
    if !host::entries::on() {
        return;
    }
    for &(_, _, at) in heaps {
        // SAFETY: registered heaps are live (removed when dropped).
        if let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() {
            host.entries_ready();
        }
    }
}

/// `VICTORY_HEAP_DUMP=<frame>` (diagnostics): at the first heap sync of
/// that frame, each shader-visible view heap's records as bytes, to
/// `F:/victory-dumps/heap-<slots>-f<frame>.bin` (or `VICTORY_HEAP_DUMP_DIR`):
/// real records for the entries' offline tests (`host::entries`). Read
/// through the kernel: a page the title unmapped reads as zeros.
#[cfg(feature = "diagnostics")]
fn dump_heaps() {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static AT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(at) = *AT.get_or_init(|| {
        std::env::var("VICTORY_HEAP_DUMP")
            .ok()
            .and_then(|v| v.parse().ok())
    }) else {
        return;
    };
    let frame = crate::frame::current();
    if frame < at || DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let dir = std::env::var("VICTORY_HEAP_DUMP_DIR").unwrap_or_else(|_| "F:/victory-dumps".into());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        let len = (end - start) as usize;
        let mut bytes = vec![0u8; len];
        const PAGE: usize = 4096;
        for off in (0..len).step_by(PAGE) {
            let n = PAGE.min(len - off);
            let mut done = 0;
            // SAFETY: the destination is ours; the kernel checks the source.
            unsafe {
                ReadProcessMemory(
                    GetCurrentProcess(),
                    (start as usize + off) as *const _,
                    bytes[off..].as_mut_ptr().cast(),
                    n,
                    &mut done,
                )
            };
        }
        let path = format!("{dir}/heap-{}-f{frame}.bin", len / 32);
        match std::fs::write(&path, &bytes) {
            Ok(()) => tracing::warn!(
                path,
                mb = len >> 20,
                "VICTORY_HEAP_DUMP: a view heap's records written"
            ),
            Err(error) => tracing::warn!(path, %error, "VICTORY_HEAP_DUMP: not written"),
        }
    }
    // The shapes of placed views (their records hold only a shape number
    // and an address): per shape, 1 dword (unordered access), then the
    // resource's 14 dwords and the view's 14, little-endian.
    let shapes: Vec<Shape> = views_read().shapes.clone();
    let mut bytes = Vec::with_capacity(shapes.len() * 29 * 4);
    for (unordered, resource, view) in &shapes {
        bytes.extend(u32::from(*unordered).to_le_bytes());
        for w in resource.iter().chain(view.iter()) {
            bytes.extend(w.to_le_bytes());
        }
    }
    let path = format!("{dir}/shapes-{}-f{frame}.bin", shapes.len());
    match std::fs::write(&path, &bytes) {
        Ok(()) => tracing::warn!(
            path,
            shapes = shapes.len(),
            "VICTORY_HEAP_DUMP: placed views' shapes written"
        ),
        Err(error) => tracing::warn!(path, %error, "VICTORY_HEAP_DUMP: shapes not written"),
    }
}

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    sync_thread::line(frames);
    #[cfg(feature = "diagnostics")]
    {
        let p: Vec<f64> = host::MIRROR_PATHS
            .iter()
            .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames)
            .collect();
        if p.iter().any(|&n| n > 0.0) {
            tracing::info!(
                "the heap sync's records mirrored, by way per frame: {:.0} not a view (null), {:.0} made already, {:.0} a texture waiting, {:.0} left to draws (not made), {:.0} an older view of the same texture kept, {:.0} made, {:.0} made and failed (null), {:.0} held to show later; {:.0} stale slots made null; {:.0} left to draws with their null there already (VICTORY_NULL_SAME={})",
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                p[5],
                p[6],
                p[7],
                p[8],
                p[9],
                u8::from(crate::toggled!("VICTORY_NULL_SAME", on))
            );
        }
    }
    host::table_views::line(frames);
    host::homes::line(frames);
    host::fill_index::line(frames);
    host::bits::line(frames);
    host::entries::line(frames);
    #[cfg(feature = "diagnostics")]
    host::mirror_meter::line(frames);
    #[cfg(feature = "diagnostics")]
    host::mirror_meter::table_line(frames);
    let [pages, looked, mirrored, micros] =
        [0, 1, 2, 3].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.0} left to the \n         draws that read them through tables (VICTORY_HEAP_SYNC_TABLES=1 mirrors those too), {:.2} ms",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        host::COPIED_TABLED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames,
        micros as f64 / 1000.0 / frames
    );
}

/// Whether [`sync_heaps`] hands a changed page's records to the host heap
/// in one go (`host::HostHeap::mirror_copied_page`). On by default: the
/// same records are mirrored either way. `VICTORY_HEAP_SYNC_PAGE=0`: one
/// by one, as before.
#[cfg(windows)]
fn page_at_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_PAGE").is_none_or(|v| v != "0"))
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(id, first, n);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
        #[cfg(feature = "vk")]
        if crate::vkdesc::selected() {
            crate::vkdesc::heap_gone(at);
        }
        if let Some(len) = self.records_len() {
            crate::c4push::unregister(self.start, len);
        }
    }
}

#[cfg(windows)]
impl Heap {
    /// `VICTORY_RECORD_INDEX=1`, a shader-visible view heap: the bytes of
    /// its records, which the card reads in place (`c4push`).
    pub(crate) fn records_len(&self) -> Option<u64> {
        ((victory_shader::emit::record_index_on()
            || host::record_views::on()
            || victory_shader::emit::record_buffers_on()
            || texture_records())
            && self.desc.kind == VIEWS_KIND
            && self.desc.flags & SHADER_VISIBLE != 0)
            .then(|| u64::from(self.desc.count) * 32)
    }

    /// `VICTORY_RECORD_INDEX=1`: the GPU address of this heap's records in
    /// title memory on the card, if the push holds them (`c4push::gpu_va`).
    pub(crate) fn records_gpu(&self) -> Option<u64> {
        crate::c4push::gpu_va(self.start, self.records_len()?)
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
pub(crate) const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// P5 (vk): the description words the title gave the view, with the
    /// format as the title wrote it (no stand-in); `None` when it gave none
    /// (a null description: the view is of the whole resource).
    #[cfg(feature = "vk")]
    pub(crate) fn words(&self) -> Option<[u32; 6]> {
        (self.described != 0).then_some(self.desc)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
pub(crate) const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it: the neutral type in
/// victory-decode, shared with the Vulkan path.
pub(crate) use victory_decode::view::View;

/// Whether `view` reads buffer memory (constant buffers, buffer views of
/// resources or of memory) or memory the title placed a texture in: such
/// views get host slots only for draws.
#[cfg(windows)]
pub(crate) fn is_buffer(view: &View) -> bool {
    match view {
        View::Constant(..) | View::Placed(..) => true,
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            crate::resource::buffer_bytes(*r as This).is_some()
        }
        View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line, which only
/// diagnostics builds have).
#[cfg(all(windows, feature = "diagnostics"))]
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts a view named whole (`kind` 0: a constant buffer view, 1: a
/// placed view) for [`NAMED_WHOLE`], from each thread's count every 256.
/// vk-render-words-opt (uProf 1761: `words_for` IPC 0.65, 9.3% L1 misses;
/// #1 on three of the five render workers in WPR 1763): a shared add on
/// every view bounced one line between the render workers. Nothing reads
/// it outside diagnostics builds, which alone count.
#[inline(always)]
fn named_whole(kind: usize) {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        std::thread_local! {
            static HERE: std::cell::Cell<([u32; 2], u32)> = const { std::cell::Cell::new(([0; 2], 0)) };
        }
        let _ = HERE.try_with(|c| {
            let (mut counts, mut n) = c.get();
            counts[kind] += 1;
            n += 1;
            if n >= 256 {
                for (sum, k) in NAMED_WHOLE.iter().zip(&mut counts) {
                    sum.fetch_add(
                        u64::from(std::mem::take(k)),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                n = 0;
            }
            c.set((counts, n));
        });
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
    let _ = kind;
}

/// Whether [`words_for`] finds a placed view's shape number in
/// [`SHAPE_FIND`] (`VICTORY_SHAPE_TABLE`, toggled!, on by default; `=0`:
/// this thread's memo, then the lock, as before).
///
/// vk-render-words-opt (run 1762: 14.5% of ~350k placed views a second
/// missed the per-thread memo and took [`VIEWS`]' read lock, whose reader
/// count every render worker writes, and a `BTreeMap` walk with 116-byte
/// key compares; the memo's 256 ways of 128 bytes are all of a core's L1).
/// One table for every thread, read without a lock: a shape is numbered
/// once and never removed, and a number found is checked against the shape
/// itself ([`SHAPES_SHARED`]), so a wrong or missing find only sends the
/// view down the locked path.
fn shape_table() -> bool {
    crate::toggled!("VICTORY_SHAPE_TABLE", on)
}

/// Slots of [`SHAPE_FIND`] (8 bytes each; untouched pages are never
/// committed), and how far a find or an insert probes.
const SHAPE_FIND_SLOTS: usize = 1 << 17;
const SHAPE_FIND_PROBES: usize = 32;

/// Open addressing by [`crate::front_cache::shape_hash`]: per slot, the
/// hash's top 32 bits and the shape's number + 1 (0: empty). Written under
/// [`VIEWS`]' write lock after [`publish_shape`], never cleared.
static SHAPE_FIND: [std::sync::atomic::AtomicU64; SHAPE_FIND_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; SHAPE_FIND_SLOTS];

/// The number of `shape` (of hash `h`) from [`SHAPE_FIND`], if it is there.
#[inline]
fn shape_find(shape: &Shape, h: u64) -> Option<u32> {
    use std::sync::atomic::Ordering::Acquire;
    let tag = h >> 32;
    let mut at = h as usize;
    for _ in 0..SHAPE_FIND_PROBES {
        at &= SHAPE_FIND_SLOTS - 1;
        let e = SHAPE_FIND[at].load(Acquire);
        if e == 0 {
            return None;
        }
        if e >> 32 == tag {
            let n = (e as u32).wrapping_sub(1);
            if shape_shared(u64::from(n)) == Some(shape) {
                return Some(n);
            }
        }
        at += 1;
    }
    None
}

/// Shape number `n` is `shape` in [`SHAPE_FIND`] (under [`VIEWS`]' write
/// lock, after [`publish_shape`]). Left out when its probes are full: its
/// finds then take the lock.
fn shape_index_put(shape: &Shape, n: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let h = crate::front_cache::shape_hash(shape);
    let mut at = h as usize;
    for _ in 0..SHAPE_FIND_PROBES {
        at &= SHAPE_FIND_SLOTS - 1;
        if SHAPE_FIND[at].load(Relaxed) == 0 {
            SHAPE_FIND[at].store((h >> 32) << 32 | u64::from(n + 1), Release);
            return;
        }
        at += 1;
    }
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(
            shape = n,
            "descriptor: the shape table is full where a shape hashes (said once); its views take the lock"
        );
    }
}

/// Whether [`words_for`] finds a table entry's words in this thread's
/// [`ENTRY_MEMO`] (`VICTORY_ENTRY_MEMO`, toggled!, on by default; `=0`:
/// under [`VIEWS`]' read lock each time, as before).
///
/// Entry `i` holds one view under one generation from [`Views::entry`] until
/// [`forget`] frees it and moves its generation on (and [`LIVE`] to 0), so
/// words once found for a view are still its words while [`LIVE`] says
/// entry `i` holds that generation; the memo keeps the view itself and
/// compares it whole.
fn entry_memo() -> bool {
    crate::toggled!("VICTORY_ENTRY_MEMO", on)
}

/// Ways of each thread's [`ENTRY_MEMO`] (direct mapped).
const ENTRY_WAYS: usize = 256;

/// A thread's memo of table entries: per way the view's hash (0: none),
/// and the view with its entry and generation.
#[derive(Default)]
struct EntryMemo {
    tags: Vec<u64>,
    ways: Vec<(View, u32, u32)>,
}

std::thread_local! {
    static ENTRY_MEMO: std::cell::RefCell<EntryMemo> = std::cell::RefCell::new(EntryMemo::default());
}

/// A view's hash for [`ENTRY_MEMO`] (never 0).
fn view_hash(view: &View) -> u64 {
    use std::hash::{Hash, Hasher};
    /// Multiply-rotate, a word at a time (FxHash's).
    struct Fx(u64);
    impl Hasher for Fx {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.write_u64(u64::from(b));
            }
        }
        fn write_u8(&mut self, i: u8) {
            self.write_u64(u64::from(i));
        }
        fn write_u32(&mut self, i: u32) {
            self.write_u64(u64::from(i));
        }
        fn write_usize(&mut self, i: usize) {
            self.write_u64(i as u64);
        }
        fn write_isize(&mut self, i: isize) {
            self.write_u64(i as u64);
        }
        fn write_u64(&mut self, i: u64) {
            self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    let mut h = Fx(0);
    view.hash(&mut h);
    // Spread the low bits (the way) over the whole product.
    (h.0 ^ h.0 >> 29) | 1
}

/// The record words of `view` as a table entry, from this thread's memo
/// while its entry still holds it.
fn entry_memo_get(view: &View, h: u64) -> Option<[u32; 2]> {
    let way = h as usize % ENTRY_WAYS;
    let found = ENTRY_MEMO
        .try_with(|m| {
            let m = m.try_borrow().ok()?;
            if *m.tags.get(way)? != h {
                return None;
            }
            let (v, i, generation) = &m.ways[way];
            (v == view).then_some([*i, *generation])
        })
        .ok()
        .flatten();
    let hit = found.filter(|&[i, generation]| live(i) == Some(generation));
    crate::front_cache::count(if hit.is_some() {
        crate::front_cache::ENTRY_HIT
    } else {
        crate::front_cache::ENTRY_MISS
    });
    hit
}

/// `view` is entry `words` (kept only where [`LIVE`] can tell it went).
fn entry_memo_put(view: &View, h: u64, words: [u32; 2]) {
    let [i, generation] = words;
    if live(i).is_none() {
        return;
    }
    let way = h as usize % ENTRY_WAYS;
    let _ = ENTRY_MEMO.try_with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            if m.tags.is_empty() {
                m.tags = vec![0; ENTRY_WAYS];
                m.ways = vec![(View::Constant(0, 0), 0, 0); ENTRY_WAYS];
            }
            m.tags[way] = h;
            m.ways[way] = (view.clone(), i, generation);
        }
    });
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
pub(crate) fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(
        CONSTANT,
        code << CONSTANT_ADDRESS_BITS | address,
    ))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 {
        code
    } else {
        (code & 0x3fff) << 8
    };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        // Under the write lock, before any record names the number.
        publish_shape(at, shape);
        // After it: a find in the table checks the published shape. Put
        // whatever the switch, so the table is whole if it flips on.
        shape_index_put(&shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let n = payload(i, generation) >> PLACED_ADDRESS_BITS;
        let &shape = self.shapes.get(n as usize)?;
        Some(placed_view(&shape, i, generation))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                set_live(i, self.list[i as usize].1);
                // T3.1: noted only (under this lock nothing is translated);
                // `record` or the next sync makes the view table's entry.
                bindless::made(i, self.list[i as usize].1);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    named_whole(0);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    let table = shape_table();
                    // `VICTORY_FRONT_CACHE` (P1): this thread's memo of shape
                    // numbers (shapes are never removed); with the shared
                    // table, that instead.
                    let memo = !table && crate::front_cache::on();
                    let found = if table {
                        let found = shape_find(&shape, crate::front_cache::shape_hash(&shape));
                        crate::front_cache::count(if found.is_some() {
                            crate::front_cache::SHAPE_HIT
                        } else {
                            crate::front_cache::SHAPE_MISS
                        });
                        found
                    } else if memo {
                        crate::front_cache::shape_get(&shape)
                    } else {
                        None
                    };
                    if let Some(number) = found {
                        named_whole(1);
                        return placed_words(number, address);
                    }
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let number = known.or_else(|| views_write().shape(shape));
                    if let Some(number) = number {
                        if memo {
                            crate::front_cache::shape_put(&shape, number);
                        }
                        named_whole(1);
                        return placed_words(number, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    let memo = entry_memo().then(|| view_hash(&view));
    if let Some(h) = memo
        && let Some(words) = entry_memo_get(&view, h)
    {
        return words;
    }
    let words = views_read().entry_of(&view);
    let words = match words {
        Some(words) => words,
        None => views_write().entry(view.clone()),
    };
    if let Some(h) = memo {
        entry_memo_put(&view, h, words);
    }
    words
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether draws find the views their tables name without [`VIEWS`]' lock
/// (`VICTORY_VIEWS_QUICK`; on by default since run 397, `=0` off: recording
/// list calls 242 ms a frame summed against 274 in 387, and `view_at` no
/// longer waits on the lock in its WPR stacks). After upstream #3275, re-made
/// for our records.
///
/// Every slot a draw reads is looked up in [`VIEWS`] (`view_at`: 1.5 ms a
/// busy recording thread in run 363). Its read lock is shared, but taking
/// it writes its reader count, one cache line every recording thread
/// writes for every slot. Two facts make a lookup without it safe:
///
/// - Entry `i` holds one view under one generation from when [`Views::entry`]
///   gives it out until [`forget`] frees it and moves its generation on;
///   records are made only with an entry's generation of the time. So a view
///   once found for `(i, generation)` is the one there while [`LIVE`] says
///   `generation` is still entry `i`'s.
/// - Shapes of placed views are only ever added: shape `n` is the same
///   from when it is made.
///
/// Each thread keeps what it looked up lately ([`QUICK`]) and checks an
/// entry's [`LIVE`] generation before using it; anything else is looked up
/// under the lock as before.
fn views_quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_VIEWS_QUICK").as_deref())
    })
}

/// Entries of [`LIVE`] a chunk holds: chunks are made as the entries grow.
const LIVE_CHUNK: usize = 4096;

/// For each entry of [`Views::list`]: the generation of the view it holds,
/// 0 while it is free. Written under [`VIEWS`]' write lock, read without
/// it. Entries past `LIVE_CHUNK * 1024` are not kept here (looked up under
/// the lock).
static LIVE: [std::sync::atomic::AtomicPtr<[std::sync::atomic::AtomicU32; LIVE_CHUNK]>; 1024] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 1024];

/// Entry `i`'s [`LIVE`] generation (`None`: not kept).
fn live(i: u32) -> Option<u32> {
    use std::sync::atomic::Ordering::Acquire;
    let chunk = LIVE.get(i as usize / LIVE_CHUNK)?.load(Acquire);
    // SAFETY: a chunk, once made, is never freed.
    (!chunk.is_null()).then(|| unsafe { &(*chunk)[i as usize % LIVE_CHUNK] }.load(Acquire))
}

/// vk-desc-micro-opt: a hint that entry `i`'s [`LIVE`] word is read soon
/// (the sync's look-ahead): its line is prefetched. Never faults.
#[cfg(all(windows, feature = "vk"))]
#[inline(always)]
pub(crate) fn prefetch_live(i: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(at) = LIVE.get(i as usize / LIVE_CHUNK) else {
        return;
    };
    let chunk = at.load(Relaxed);
    if chunk.is_null() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` only hints the cache; the address is inside a
    // chunk that is never freed.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
            chunk
                .cast::<std::sync::atomic::AtomicU32>()
                .add(i as usize % LIVE_CHUNK)
                .cast::<i8>(),
        );
    }
}

/// Entry `i` holds a view under `generation` (0: it is free). Called under
/// [`VIEWS`]' write lock (so no two threads make a chunk).
fn set_live(i: u32, generation: u32) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let Some(at) = LIVE.get(i as usize / LIVE_CHUNK) else {
        return;
    };
    let mut chunk = at.load(Acquire);
    if chunk.is_null() {
        chunk = Box::into_raw(Box::new(
            [const { std::sync::atomic::AtomicU32::new(0) }; LIVE_CHUNK],
        ));
        at.store(chunk, Release);
    }
    // SAFETY: as in `live`.
    unsafe { &(*chunk)[i as usize % LIVE_CHUNK] }.store(generation, Release);
}

/// Slots of each thread's [`QUICK`]: entries and shapes, by number.
const QUICK_SLOTS: usize = 1024;

/// Slots of the tagged halves of [`QUICK`] ([`view_tags`]).
const TAG_SLOTS: usize = 4096;

/// Whether a thread's [`QUICK`] keeps what it looked up as tags apart from
/// the views, four times the slots (on by default since run 616: view
/// lookups under the lock 16.2k -> 4.1k a frame, wall within noise;
/// `VICTORY_VIEW_TAGS=0` turns it off; in-run A/B). Run 609: `view_at` 11.5 ms a frame of the recording
/// threads, all its own time, in 1,024 slots of some 140 bytes each, the
/// tag beside the view: whether a slot holds the entry asked read its
/// line of a 140 KB table. Tags alone are 32 KB.
fn view_tags() -> bool {
    crate::toggled!("VICTORY_VIEW_TAGS", on)
}

/// What a thread looked up lately: views of entries (entry, generation,
/// view) and shapes of placed views (number, shape), by number.
#[derive(Default)]
struct Quick {
    entries: Vec<Option<(u32, u32, View)>>,
    shapes: Vec<Option<(u32, Shape)>>,
    /// With [`view_tags`]: per slot, `generation << 32 | entry` (0: none;
    /// generations start at 1), and the view.
    entry_tags: Vec<u64>,
    entry_views: Vec<View>,
    /// With [`view_tags`]: per slot, the shape's number + 1 (0: none), and
    /// the shape.
    shape_tags: Vec<u32>,
    shape_views: Vec<Shape>,
}

impl Quick {
    fn tagged(&mut self) {
        if self.entry_tags.is_empty() {
            self.entry_tags = vec![0; TAG_SLOTS];
            self.entry_views = vec![View::Constant(0, 0); TAG_SLOTS];
            self.shape_tags = vec![0; TAG_SLOTS];
            self.shape_views = vec![(false, [0; 14], [0; 14]); TAG_SLOTS];
        }
    }
}

std::thread_local! {
    static QUICK: std::cell::RefCell<Quick> = std::cell::RefCell::new(Quick::default());
}

/// [`view_at`] of an entry (kind 0), with [`views_quick`].
fn entry_quick(i: u32, generation: u32) -> Option<View> {
    if view_tags() {
        return entry_tagged(i, generation);
    }
    let slot = i as usize % QUICK_SLOTS;
    let live = live(i);
    if live == Some(generation)
        && let Ok(Some(view)) = QUICK.try_with(|q| match q.borrow().entries.get(slot) {
            Some(Some((at, g, view))) if *at == i && *g == generation => Some(view.clone()),
            _ => None,
        })
    {
        count_view_at(At::EntryKept);
        return Some(view);
    }
    count_view_at(At::Locked);
    let view = view_at_locked(i, generation)?;
    // Kept only where `LIVE` can tell it went (the entry is kept there and
    // holds this generation: a free entry has moved on, `forget` sets 0).
    if live.is_some() {
        let _ = QUICK.try_with(|q| {
            if let Ok(mut q) = q.try_borrow_mut() {
                if q.entries.is_empty() {
                    q.entries.resize(QUICK_SLOTS, None);
                }
                q.entries[slot] = Some((i, generation, view.clone()));
            }
        });
    }
    Some(view)
}

/// [`entry_quick`] with [`view_tags`].
fn entry_tagged(i: u32, generation: u32) -> Option<View> {
    let slot = i as usize % TAG_SLOTS;
    let tag = u64::from(generation) << 32 | u64::from(i);
    let live = live(i);
    if live == Some(generation)
        && let Ok(Some(view)) = QUICK.try_with(|q| {
            let q = q.borrow();
            (q.entry_tags.get(slot) == Some(&tag)).then(|| q.entry_views[slot].clone())
        })
    {
        count_view_at(At::EntryKept);
        return Some(view);
    }
    count_view_at(At::Locked);
    let view = view_at_locked(i, generation)?;
    if live.is_some() {
        let _ = QUICK.try_with(|q| {
            if let Ok(mut q) = q.try_borrow_mut() {
                q.tagged();
                q.entry_tags[slot] = tag;
                q.entry_views[slot] = view.clone();
            }
        });
    }
    Some(view)
}

/// [`placed_quick`] with [`view_tags`].
fn placed_tagged(i: u32, generation: u32) -> Option<View> {
    let n = (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32;
    let slot = n as usize % TAG_SLOTS;
    let shape = QUICK
        .try_with(|q| {
            let q = q.borrow();
            (q.shape_tags.get(slot) == Some(&(n + 1))).then(|| q.shape_views[slot])
        })
        .ok()
        .flatten();
    let shape = match shape {
        Some(shape) => {
            count_view_at(At::ShapeKept);
            shape
        }
        None => {
            count_view_at(At::ShapeLocked);
            let shape = *views_read().shapes.get(n as usize)?;
            let _ = QUICK.try_with(|q| {
                if let Ok(mut q) = q.try_borrow_mut() {
                    q.tagged();
                    q.shape_tags[slot] = n + 1;
                    q.shape_views[slot] = shape;
                }
            });
            shape
        }
    };
    Some(placed_view(&shape, i, generation))
}

/// [`Views::placed_of`] with [`views_quick`]: the shape from this thread's
/// [`QUICK`] if it has it (a shape never changes).
fn placed_quick(i: u32, generation: u32) -> Option<View> {
    // The shared shapes first (no thread-local, no lock). Every numbered
    // shape is there; the paths below stay for one that is not.
    if let Some(shape) = shape_shared(payload(i, generation) >> PLACED_ADDRESS_BITS) {
        count_view_at(At::ShapeKept);
        return Some(placed_view(shape, i, generation));
    }
    if view_tags() {
        return placed_tagged(i, generation);
    }
    let n = (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32;
    let slot = n as usize % QUICK_SLOTS;
    let shape = QUICK
        .try_with(|q| match q.borrow().shapes.get(slot) {
            Some(Some((at, shape))) if *at == n => Some(*shape),
            _ => None,
        })
        .ok()
        .flatten();
    let shape = match shape {
        Some(shape) => {
            count_view_at(At::ShapeKept);
            shape
        }
        None => {
            count_view_at(At::ShapeLocked);
            let shape = *views_read().shapes.get(n as usize)?;
            let _ = QUICK.try_with(|q| {
                if let Ok(mut q) = q.try_borrow_mut() {
                    if q.shapes.is_empty() {
                        q.shapes.resize(QUICK_SLOTS, None);
                    }
                    q.shapes[slot] = Some((n, shape));
                }
            });
            shape
        }
    };
    Some(placed_view(&shape, i, generation))
}

/// Shapes a chunk of [`SHAPES_SHARED`] holds.
const SHAPE_CHUNK: usize = 1024;

/// vk-desc-sync-opt (uProf 1737: `view_at` IPC 0.59): every shape of
/// [`Views::shapes`], by number, readable without the lock or a thread's
/// [`QUICK`]: a shape is never changed or removed once numbered, so each
/// cell is set once ([`publish_shape`], under the write lock, before a
/// record can name it) and read through its `OnceLock`'s `Acquire`. One
/// table for every thread (the per-thread copies were ~475 KB each); chunks
/// are made as shapes are numbered and never freed.
static SHAPES_SHARED: [std::sync::atomic::AtomicPtr<[std::sync::OnceLock<Shape>; SHAPE_CHUNK]>;
    SHAPES / SHAPE_CHUNK] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPES / SHAPE_CHUNK];

/// Shape `n` in [`SHAPES_SHARED`] (none: not numbered yet).
#[inline]
fn shape_shared(n: u64) -> Option<&'static Shape> {
    use std::sync::atomic::Ordering::Acquire;
    let n = usize::try_from(n).ok()?;
    let chunk = SHAPES_SHARED.get(n / SHAPE_CHUNK)?.load(Acquire);
    // SAFETY: a chunk, once made, is never freed.
    (!chunk.is_null())
        .then(|| unsafe { &*chunk }[n % SHAPE_CHUNK].get())
        .flatten()
}

/// Shape number `at` is `shape` (under [`VIEWS`]' write lock, so no two
/// threads make a chunk).
fn publish_shape(at: u32, shape: Shape) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let at = at as usize;
    let Some(cell) = SHAPES_SHARED.get(at / SHAPE_CHUNK) else {
        return;
    };
    let mut chunk = cell.load(Acquire);
    if chunk.is_null() {
        // Made on the heap (~120 KB: not through the stack of a title
        // thread).
        let cells: Box<[std::sync::OnceLock<Shape>]> = (0..SHAPE_CHUNK)
            .map(|_| std::sync::OnceLock::new())
            .collect();
        let Ok(cells) = <Box<[std::sync::OnceLock<Shape>; SHAPE_CHUNK]>>::try_from(cells) else {
            return;
        };
        chunk = Box::into_raw(cells);
        cell.store(chunk, Release);
    }
    // SAFETY: as in `shape_shared`. A number is given once, so the cell is
    // empty (a set that finds it full would keep the same shape).
    let _ = unsafe { &*chunk }[at % SHAPE_CHUNK].set(shape);
}

/// The view of placed memory of `shape` that the record words name.
fn placed_view(shape: &Shape, i: u32, generation: u32) -> View {
    let address = payload(i, generation) & ((1 << PLACED_ADDRESS_BITS) - 1);
    let &(unordered, resource, rest) = shape;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

/// The texture object `view` is of, if that texture has no host copy yet
/// (`crate::resource::host_waits`): a slot written with such a view is left
/// null until the texture is first used.
#[cfg(windows)]
pub(crate) fn waiting_texture(view: &View) -> Option<usize> {
    match *view {
        View::Shader(r, _) | View::Unordered(r, _, _) if crate::resource::host_waits(r as This) => {
            Some(r)
        }
        _ => None,
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    // A small texture written through unordered access alone may be taken
    // from the heap by index only, by the programs that write it and those
    // that read it: no list would ever name it, and the slot would wait for
    // ever (`crate::resource::made_with_its_view`).
    static UNORDERED_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = !many && crate::resource::made_with_its_view(resource as This);
    if now {
        let n = UNORDERED_NOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                "host copies made for small unordered-access textures when their views were written into the view heap, since the start (VICTORY_UNORDERED_NOW_KB)"
            );
        }
    }
    if many || now {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    budget!(MakeWaiting);
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    // `VICTORY_RECORD_TEXTURES`: entries that waited for these copies, and
    // those of textures whose first shown level moved.
    crate::record_textures::at_submission(&made);
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                entry_waited(handle, resource);
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror_title(index, handle, true);
            }
        }
    }
}

/// [`make_waiting`] for a handle in no title heap: with entries
/// (`VICTORY_SLOT_VIEW=1`) a host slot is an entry, made from the entry's
/// own copy of its record, so that copy is what waited. Made as the title
/// slot was, if it is an entry's still and still views `resource`.
#[cfg(windows)]
fn entry_waited(handle: u64, resource: usize) {
    let hosts: Vec<usize> = SHADER_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(_, _, at)| at)
        .collect();
    for at in hosts {
        // SAFETY: registered heaps are live (removed when dropped), as
        // `shader_slot` has it.
        let heap = unsafe { &*(at as *const Heap) };
        let Some(Some(host)) = heap.host.get() else {
            continue;
        };
        // The handle is read only once it is known to be this heap's.
        let Some(e) = host.entry_at(handle) else {
            continue;
        };
        let same = match view(handle) {
            Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
            _ => false,
        };
        if same {
            host.mirror(e, handle, true);
        }
        return;
    }
}

/// Whether records are written whole for `VICTORY_RECORD_TEXTURES`
/// (`crate::record_textures`), and its heaps keep an image on the card.
fn texture_records() -> bool {
    #[cfg(windows)]
    {
        crate::record_textures::on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Stores a record's words at descriptor slot `handle`. vk-eliminate-11mb-
/// cpu-watch: into a CPU-watched heap past the watch (`record` mirrors the
/// slot from these bytes itself, so the watch need not hear of them).
///
/// # Safety
/// `handle` is a descriptor slot of at least `4 * N` bytes.
unsafe fn store_record<const N: usize>(handle: u64, words: [u32; N]) {
    #[cfg(all(windows, feature = "vk"))]
    {
        let mut bytes = [0u8; 32];
        if N <= 8 {
            for (k, w) in words.iter().enumerate() {
                bytes[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            if crate::vkdesc::own_write(handle, &bytes[..N * 4]) {
                return;
            }
        }
    }
    // SAFETY: the caller's.
    unsafe { (handle as *mut [u32; N]).write_unaligned(words) };
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::t2census::noted(handle, 1, crate::t2census::CREATE);
    let sampler = matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    // `VICTORY_RECORD_BUFFERS=1`: a buffer view's bytes and stride, inline.
    let inline = (victory_shader::emit::record_buffers_on() && !sampler)
        .then(|| host::buffer_range(&view).map(|r| (r, host::buffer_stride(&view).unwrap_or(0))))
        .flatten();
    // `VICTORY_RECORD_TEXTURES=1` (stage 2b): a texture view's host heap
    // entry, its index in dword 3 (0: none, null).
    #[cfg(windows)]
    let texture = if sampler {
        0
    } else {
        crate::record_textures::index_for(&view)
    };
    #[cfg(not(windows))]
    let texture = 0u32;
    // T3.1 (`VICTORY_VK_BINDLESS_VIEWS=1`): the view, kept for its view
    // table entry (nothing kept with the switch off).
    let for_table = (!sampler && bindless::on()).then(|| view.clone());
    let [i, generation] = words_for(view);
    // A table entry's view is translated into the view table now, outside
    // the view lock and before the title can submit anything naming it.
    if let Some(v) = for_table
        && generation >> KIND_SHIFT == 0
    {
        bindless::recorded(i, generation, &v);
    }
    // `VICTORY_FILL_INDEX`: the view the entry's records name.
    #[cfg(windows)]
    if texture != 0 && host::fill_index::launch_on() {
        host::fill_index::owned(texture, i, generation);
    }
    // `VICTORY_RECORD_INDEX=1`: a view's record is written whole, dwords
    // 3-7 zero, so a record made over another never carries the old one's
    // host index, and the heap sync stamps dword 3 only into bytes that are
    // all a record of ours (`host::entries::stamp_guard`: the title reuses
    // heap memory for its own data, a stale tag left in front of it, run
    // 677). Sampler records are 16 bytes: as before.
    // `VICTORY_RECORD_TEXTURES` (with or without 2a): the same whole
    // record, with the entry in dword 3.
    let whole = (victory_shader::emit::record_buffers_on()
        || victory_shader::emit::record_index_on()
        || texture_records())
        && !sampler;
    if victory_shader::emit::record_buffers_on() && !sampler {
        // `VICTORY_RECORD_BUFFERS=1` (stage 2a): a buffer view's record
        // holds the view inline in its upper half (`RECORD_BUFFER_TAG`'s
        // layout: dwords 4-5 the title address of its first byte and its
        // structure stride, 6 its bytes, 7 the check of dwords 0-2), which
        // translated shaders read on the card; any other view's dwords 3-7
        // are zero. Written whole here, inside the title's own call, and
        // never later.
        let mut words = [VIEW_TAG, i, generation, texture, 0, 0, 0, 0];
        if let Some(((address, len), stride)) = inline {
            words[4] = address as u32;
            words[5] = (address >> 32) as u32 & 0xFF | stride << 8;
            words[6] = len.min(u64::from(u32::MAX)) as u32;
            words[7] = victory_shader::emit::record_buffer_check(VIEW_TAG, i, generation);
        }
        // SAFETY: as below; a view descriptor is 32 bytes.
        unsafe { store_record(handle, words) };
    } else if whole {
        // SAFETY: as below; a view descriptor is 32 bytes.
        unsafe { store_record(handle, [VIEW_TAG, i, generation, texture, 0, 0, 0, 0]) };
    } else {
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        unsafe { store_record(handle, [VIEW_TAG, i, generation]) };
    }
    // A known write of ours (`crate::known_writes`; `VICTORY_S32` pushes
    // its page).
    #[cfg(windows)]
    crate::known_writes::note(
        handle as usize,
        if whole { 32 } else { 12 },
        crate::known_writes::Kind::Record,
    );
    // `VICTORY_RECORD_TEXTURES` (with R1's push): the heap image on the card
    // holds the record from the next push (run 842: the image was the
    // empty heap of its first push, as nothing marked it after).
    #[cfg(windows)]
    if crate::record_textures::cards() || victory_shader::emit::record_buffers_on() {
        crate::c4push::mark(handle, 32);
    }
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    crate::record_textures::released(resource);
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        set_live(i, 0);
        // T3.1: the view table's entry names nothing from now (lock-free:
        // this runs under the view lock).
        bindless::forgot(i, generation);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 if views_quick() => entry_quick(i, generation),
        0 => {
            count_view_at(At::Locked);
            view_at_locked(i, generation)
        }
        CONSTANT => {
            count_view_at(At::Constant);
            Some(constant_of(i, generation))
        }
        PLACED if views_quick() => placed_quick(i, generation),
        PLACED => {
            count_view_at(At::Locked);
            views_read().placed_of(i, generation)
        }
        _ => {
            count_view_at(At::Other);
            None
        }
    }
}

/// What a [`view_at`] call found its view by (counted for its frame line).
#[derive(Clone, Copy)]
enum At {
    /// An entry from this thread's [`QUICK`].
    EntryKept,
    /// An entry looked up under the lock (and kept, with [`views_quick`]).
    Locked,
    /// A constant buffer view, from its record words.
    Constant,
    /// A placed view's shape from [`QUICK`].
    ShapeKept,
    /// A placed view's shape looked up under the lock.
    ShapeLocked,
    /// No view: another kind, or an entry gone.
    Other,
}

/// [`view_at`] calls by [`At`], summed from each thread's counts every
/// 1024 calls (so the counting writes no line other threads share).
static VIEW_AT: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

std::thread_local! {
    static VIEW_AT_HERE: std::cell::Cell<([u32; 6], u32)> = const { std::cell::Cell::new(([0; 6], 0)) };
}

#[cfg(feature = "diagnostics")]
fn count_view_at(at: At) {
    let _ = VIEW_AT_HERE.try_with(|c| {
        let (mut counts, mut n) = c.get();
        counts[at as usize] += 1;
        n += 1;
        if n >= 1024 {
            for (sum, k) in VIEW_AT.iter().zip(&mut counts) {
                sum.fetch_add(
                    u64::from(std::mem::take(k)),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            n = 0;
        }
        c.set((counts, n));
    });
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn count_view_at(_at: At) {}

/// The frame line of [`view_at`]: calls by how they found the view.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn view_at_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c = VIEW_AT
        .each_ref()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "view lookups per frame (VICTORY_VIEW_TAGS={}): {:.0} entries kept by the thread, {:.0} under the lock, {:.0} constant buffer views, \
         {:.0} placed with the shape kept, {:.0} placed with the shape under the lock, {:.0} no view",
        u8::from(view_tags()),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5]
    );
}

/// T3.1's hooks into the view table (`crate::vkdesc::bindless`): nothing in
/// a build without vk, nothing with `VICTORY_VK_BINDLESS_VIEWS` off.
mod bindless {
    #[cfg(all(windows, feature = "vk"))]
    const _: () = assert!(
        super::GENERATIONS == victory_vk::desc::view_table::abi::GEN_MASK,
        "the view table's generation bits are the records'"
    );

    #[inline]
    pub(super) fn on() -> bool {
        #[cfg(all(windows, feature = "vk"))]
        {
            crate::vkdesc::bindless::on()
        }
        #[cfg(not(all(windows, feature = "vk")))]
        {
            false
        }
    }

    /// `Views::entry` made entry `i` (under the view lock: noted only).
    #[inline]
    pub(super) fn made(i: u32, generation: u32) {
        #[cfg(all(windows, feature = "vk"))]
        crate::vkdesc::bindless::made(i, generation);
        #[cfg(not(all(windows, feature = "vk")))]
        let _ = (i, generation);
    }

    /// `forget` let entry `i` at `generation` go (under the view lock).
    #[inline]
    pub(super) fn forgot(i: u32, generation: u32) {
        #[cfg(all(windows, feature = "vk"))]
        crate::vkdesc::bindless::forgot(i, generation);
        #[cfg(not(all(windows, feature = "vk")))]
        let _ = (i, generation);
    }

    /// `record` wrote a record naming entry `i` (no lock held).
    #[inline]
    pub(super) fn recorded(i: u32, generation: u32, view: &super::View) {
        #[cfg(all(windows, feature = "vk"))]
        crate::vkdesc::bindless::recorded(i, generation, view);
        #[cfg(not(all(windows, feature = "vk")))]
        let _ = (i, generation, view);
    }
}

/// Entry `i`'s generation while it holds a view, from [`LIVE`] without
/// the lock (0: free or not kept). The view table's publish check, which
/// may run under a lock `forget` takes, so it must take none.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn entry_live(i: u32) -> u32 {
    live(i).unwrap_or(0)
}

/// Entry `i`'s view if `generation` is still its own (the view table's
/// rewrites; takes the view lock to read).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn entry_view(i: u32, generation: u32) -> Option<View> {
    view_at_locked(i, generation)
}

/// Every entry below `cap` that holds a view now, with its generation (the
/// view table's first sweep).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn live_entries(cap: u32) -> Vec<(u32, u32)> {
    let views = views_read();
    views
        .index
        .values()
        .filter(|&&i| i < cap)
        .filter_map(|&i| views.list.get(i as usize).map(|&(_, g)| (i, g)))
        .collect()
}

/// The view of entry `i` if `generation` is still its own, under the lock.
fn view_at_locked(i: u32, generation: u32) -> Option<View> {
    let views = views_read();
    let (view, current) = views.list.get(i as usize)?;
    (*current == generation).then(|| view.clone())
}

/// Whether [`view_at`] would find a view (its resource alive), without
/// making it.
pub(crate) fn view_alive(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        // `LIVE` holds the entry's generation while it holds a view (and
        // no record names a free entry's next one).
        0 if views_quick()
            && let Some(live) = live(i) =>
        {
            live == generation
        }
        0 => views_read()
            .list
            .get(i as usize)
            .is_some_and(|(_, current)| *current == generation),
        _ => view_at(i, generation).is_some(),
    }
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// The view the record words `words` name, if they name a live one (what
/// [`view`] finds at a slot holding them; P3's sync reads its records from
/// page copies).
#[cfg(feature = "vk")]
pub(crate) fn view_of_words(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()
}

/// The 8 bytes that name the view of record words `words` exactly:
/// `generation << 32 | i`. Every view record is `[VIEW_TAG, i, generation]`
/// (an entry's index and generation, or a constant's or a placed view's
/// payload under its kind in the generation word's top bits), so two
/// records of ours with the same key are the same view. Only for words
/// whose tag is [`VIEW_TAG`].
pub(crate) fn record_key(words: [u32; 3]) -> u64 {
    u64::from(words[2]) << 32 | u64::from(words[1])
}

/// [`view`] with the view's [`record_key`], from the one read of the slot.
pub(crate) fn view_keyed(handle: u64) -> Option<(u64, View)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if words[0] != VIEW_TAG {
        return None;
    }
    Some((record_key(words), view_at(words[1], words[2])?))
}

/// The constant buffer view record words `words` hold, if they hold one: as
/// [`view`] decodes them, a constant view being held whole in its words
/// (`VICTORY_AGAIN_RECORDS`: `draw::table_again` reads them from the records
/// the bind read already).
#[inline]
pub(crate) fn constant_addr_size(words: [u32; 3]) -> Option<(u64, u32)> {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG || generation >> KIND_SHIFT != CONSTANT {
        return None;
    }
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 {
        code
    } else {
        (code & 0x3fff) << 8
    };
    Some((payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size))
}

pub(crate) fn constant_in(words: [u32; 3]) -> Option<View> {
    let [tag, i, generation] = words;
    (tag == VIEW_TAG && generation >> KIND_SHIFT == CONSTANT).then(|| constant_of(i, generation))
}

/// What kind of view record words `words` hold (only for words whose tag
/// is [`VIEW_TAG`]): a table entry, a constant buffer view or a placed view.
#[cfg(all(windows, feature = "vk"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordKind {
    Entry,
    Constant,
    Placed,
    Other,
}

#[cfg(all(windows, feature = "vk"))]
pub(crate) fn record_kind(words: [u32; 3]) -> RecordKind {
    match words[2] >> KIND_SHIFT {
        0 => RecordKind::Entry,
        CONSTANT => RecordKind::Constant,
        PLACED => RecordKind::Placed,
        _ => RecordKind::Other,
    }
}

/// The record words at `handle` (tag, entry or address word, generation
/// word), as [`view`] reads them.
pub(crate) fn record_words(handle: u64) -> [u32; 3] {
    // SAFETY: as in `view`.
    unsafe { (handle as *const [u32; 3]).read_unaligned() }
}

/// Whether record words `words` still name the view they named when it
/// was looked up, without the lock (`crate::replay_cache`): a constant
/// buffer view or a placed view is held whole in its words (shapes are
/// never removed); an entry while [`LIVE`] says its generation is the
/// entry's. `false` when that cannot be told without the lock.
pub(crate) fn record_still_names(words: [u32; 3]) -> bool {
    let [tag, i, generation] = words;
    if tag != VIEW_TAG {
        return false;
    }
    match generation >> KIND_SHIFT {
        CONSTANT | PLACED => true,
        0 => live(i) == Some(generation),
        _ => false,
    }
}

/// The view recorded at `handle`, and what says which record that is
/// (`host::HostHeap::publish`).
#[cfg(windows)]
pub(crate) fn view_and_key(handle: u64) -> Option<(View, u64)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: as in `view`.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    Some((
        view_at(i, generation)?,
        u64::from(generation) << 32 | u64::from(i),
    ))
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Whether placed views are recorded with the words the title may leave
/// unwritten set to zero ([`placed_resource_words`], [`placed_view_words`];
/// on unless `VICTORY_PLACED_NORMALIZE=0`). Each such word that came in
/// with other bytes made the same view a new shape: run 598 kept ~740 new
/// shapes a second (733,000 after 14 minutes), toward the
/// 2^(62 - PLACED_ADDRESS_BITS) cap past which every placed view is a table
/// entry kept for the run (upstream: 34.9 million entries, 16.7 GB after
/// 70 minutes, at half the frame rate).
///
/// After trustno1-coder/VIctory-NVIDIA 4eead678b (the resource
/// description's padding; from JMAN730/project-flamingo b1e0cd1d) and
/// 144aca0fa (the view description's unused words), GPL-3.0, audited
/// (descriptor words only) and re-made here, with their tests.
fn placed_normalize() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_NORMALIZE").is_none_or(|v| v != "0"))
}

/// A placed resource description's named fields, its padding zero: words
/// 1 (after Dimension, before the 8-byte Alignment) and 13 (after Flags, to
/// 56 bytes) may be left unwritten by the title.
fn placed_resource_words(desc: *const [u32; 14]) -> Option<[u32; 14]> {
    Some(victory_decode::view::placed_resource_words(
        words(desc)?,
        placed_normalize(),
    ))
}

/// A placed view description with the words its kind does not use set to
/// zero. Words 0-9 are the PC's view description: for a shader resource
/// view the format, the dimension, the component mapping, a word of
/// padding (the union starts on 8 bytes) and the union's six words; for an
/// unordered access view the format, the dimension and the union's eight
/// words. Each dimension uses only the head of the union (D3D12_BUFFER_SRV,
/// D3D12_TEX2D_SRV and the like). Words 10 on (the address, the console's
/// own) are kept, and so is all of an unknown dimension.
fn placed_view_words(desc: *const [u32; 16], unordered: bool) -> Option<[u32; 16]> {
    Some(victory_decode::view::placed_view_words(
        words(desc)?,
        unordered,
        placed_normalize(),
    ))
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, false),
    ) {
        record(handle, View::Placed(false, resource, desc));
    }
}

/// Wave 11B (`VICTORY_VK_MIPS_SAME_VIEW`, the mip layer's view of a handle,
/// `vk_tex::mips::view`): whether a placed shader view of `(resource, desc)`
/// at `handle` is the record the slot holds already, with vk's slot still
/// showing texture `texture_id`, the handle's live one
/// ([`crate::vkdesc::same_record_holds`], which stamps the texture's use).
/// Then [`create_placed_srv`] would store the same words
/// and translate them again on the title's thread (run 2034: the title's
/// `rewrite_view` -> `view` -> here, ~7 us a call, 97k calls / 10 s). False
/// whenever records are written whole or kept for the view table (those
/// write more than the three words), or the slot is in no claimed heap.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn placed_srv_unchanged(
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
    texture_id: u64,
) -> bool {
    if handle == 0
        || texture_id == 0
        || !crate::vkdesc::selected()
        || bindless::on()
        || victory_shader::emit::record_buffers_on()
        || victory_shader::emit::record_index_on()
        || texture_records()
    {
        return false;
    }
    let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, false),
    ) else {
        return false;
    };
    let [i, generation] = words_for(View::Placed(false, resource, desc));
    if record_words(handle) != [VIEW_TAG, i, generation] {
        return false;
    }
    let Some((heap, index)) = shader_slot(handle) else {
        return false;
    };
    crate::vkdesc::same_record_holds(heap, index, texture_id)
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (
        placed_resource_words(resource),
        placed_view_words(desc, true),
    ) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // vk-eliminate-11mb-cpu-watch: into a CPU-watched heap, our copy goes
        // past the watch (no fault, no walk of the page); what the walk would
        // have done for these slots is done below.
        #[cfg(all(windows, feature = "vk"))]
        let copied = crate::vkdesc::own_copy(dst, src, len as usize);
        #[cfg(not(all(windows, feature = "vk")))]
        let copied: Option<bool> = None;
        if copied.is_none() {
            // SAFETY: both ranges are descriptor slots the title owns.
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        }
        #[cfg(all(windows, feature = "vk"))]
        let own = copied == Some(true);
        #[cfg(all(windows, feature = "diagnostics"))]
        if kind == VIEWS_KIND {
            crate::t2census::noted(dst, count as usize, crate::t2census::COPY);
        }
        // P3, vk-lead 12-02 (H07): under vk, copies inside the view heap are
        // slot copies of victory-vk's heap; the rest are decoded slot by slot
        // by `mirror`'s vk branch (samplers have no slot copy).
        #[cfg(all(windows, feature = "vk"))]
        let handled = crate::vkdesc::copy_views(kind, dst, src, count);
        // A slot copy carries the source's last-seen record: checked against
        // the bytes copied (the walk's check), as no fault sends it there.
        #[cfg(all(windows, feature = "vk"))]
        if own && handled {
            crate::vkdesc::own_copied(dst, count, step);
        }
        #[cfg(all(windows, not(feature = "vk")))]
        let handled = false;
        #[cfg(windows)]
        if !handled {
            for i in 0..u64::from(count) {
                mirror(dst + i * step);
            }
        }
        // `VICTORY_RECORD_TEXTURES` or stage 2a (with R1's push): copies into
        // the heap reach its image on the card at the next push (gpu's run
        // 852: the walk's reads the card missed were all slots of the heap's
        // fixed part, filled by these copies, which no table hook and no
        // create call marked; gpu's ddb6d9102).
        #[cfg(windows)]
        if (texture_records() || victory_shader::emit::record_buffers_on()) && kind == VIEWS_KIND {
            crate::c4push::mark(dst, len);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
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
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
        crate::front_cache::HEAPS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
        drop(heaps);
        // P3, vk-lead 12-02 (H01): the first shader-visible view heap and the
        // first sampler heap are victory-vk's heaps (title slot = vk slot).
        #[cfg(feature = "vk")]
        if crate::vkdesc::selected() {
            crate::vkdesc::heap_made(
                at,
                heap.samplers(),
                heap.desc.count,
                heap.written.is_some(),
                placed.then(|| victory_mem::Range::new(start, size)),
            );
        }
        if let Some(len) = heap.records_len() {
            crate::c4push::register(start, len, crate::c4push::Class::Descriptors);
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
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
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
    record(handle, view);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// B1 (Neon 12-03): a heap range the vk sync could not read (its dirty
    /// bits already taken) comes back at that heap's next sync, once, and
    /// not at another heap's. The old code dropped it.
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn vk_cpu_a_heap_range_a_sync_could_not_read_comes_back_next_time() {
        let (a, b) = (0xA11C_0000_usize, 0xB11C_0000_usize);
        keep_for_retry(a, 0x1000, 0x1100);
        keep_for_retry(b, 0x2000, 0x2040);
        keep_for_retry(a, 0x3000, 0x3020);
        assert_eq!(heap_retries(a), [(0x1000, 0x1100), (0x3000, 0x3020)]);
        assert!(heap_retries(a).is_empty(), "once");
        assert_eq!(heap_retries(b), [(0x2000, 0x2040)]);
        assert!(heap_read_counts()[2] >= 3, "kept ones are counted");
    }

    /// `VICTORY_AGAIN_RECORDS`: a constant view decoded from record words
    /// is the one [`view`] finds at a slot holding them; other words hold
    /// none.
    #[test]
    fn constants_in_record_words_are_what_view_finds() {
        for (address, size) in [
            (0x1000u64, 256u32),
            (0x7fff_0000_0040, 16_384),
            (0x2_0000_0100, 64),
        ] {
            let [i, generation] = constant_words(address, size).expect("encodable");
            let words = [VIEW_TAG, i, generation];
            let found = view(std::ptr::from_ref(&words) as u64);
            assert!(matches!(found, Some(View::Constant(a, s)) if a == address && s == size));
            assert!(
                matches!(constant_in(words), Some(View::Constant(a, s)) if a == address && s == size)
            );
        }
        assert!(constant_in([0, 1, 1]).is_none());
        assert!(constant_in([VIEW_TAG, 5, 3]).is_none());
    }

    /// `crate::replay_cache` keeps a looked-up view while its record words
    /// still name it: an entry's words stop doing so when its resource is
    /// released (the entry freed, its generation moved on), and a reused
    /// entry's new words are not the old ones; words holding the view whole
    /// always do.
    #[test]
    fn record_words_stop_naming_a_released_entry() {
        let resource = 0x5eed_0000_usize;
        let [i, generation] = views_write().entry(View::Shader(resource, None));
        let words = [VIEW_TAG, i, generation];
        assert!(record_still_names(words));
        forget(resource);
        assert!(!record_still_names(words));
        // The entry given out again holds another generation.
        let [j, again] = views_write().entry(View::Shader(resource + 1, None));
        if j == i {
            assert_ne!(again, generation);
        }
        assert!(!record_still_names(words));
        assert!(record_still_names([VIEW_TAG, j, again]));
        forget(resource + 1);
        // Not ours: never.
        assert!(!record_still_names([0, i, generation]));
    }

    /// Placed views alike but for the resource description's padding are
    /// one record; a named field still tells them apart.
    #[test]
    fn gpu_placed_views_share_resources_across_description_padding() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let null = std::ptr::null();
        let mut resource = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
        let expected = resource;
        for (unordered, create) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _)),
            (true, create_placed_uav),
        ] {
            create(null, &expected, &view_desc, handle);
            let first = slot;
            resource[1] = 0xaaaa_aaaa;
            resource[13] = 0xbbbb_bbbb;
            create(null, &resource, &view_desc, handle);
            assert_eq!(slot, first);
            assert_eq!(
                view(handle),
                Some(View::Placed(unordered, expected, view_desc))
            );
            let mut other = resource;
            other[12] = 4;
            create(null, &other, &view_desc, handle);
            assert_ne!(slot, first);
        }
    }

    /// Two placed views alike but for the words their kind does not use
    /// (the padding after the component mapping, the union's unused tail)
    /// are one record; a used word still tells them apart.
    #[test]
    fn placed_views_ignore_unused_view_words() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        // A structured buffer view: words 4-5 first element, 6 count, 7
        // stride, 8 flags; 3 and 9 are not used.
        let srv = [
            0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0,
        ];
        // An unordered buffer view: words 2-3 first element, 4 count, 5
        // stride, 6-7 counter offset, 8 flags; 9 is not used.
        let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        for (unordered, create, desc, unused, used) in [
            (
                false,
                create_placed_srv as extern "system" fn(_, _, _, _),
                srv,
                [3usize, 9],
                6usize,
            ),
            (true, create_placed_uav, uav, [9, 9], 4),
        ] {
            create(null, &resource, &desc, handle);
            let first = slot;
            assert_eq!(view(handle), Some(View::Placed(unordered, resource, desc)));
            let mut noisy = desc;
            for w in unused {
                noisy[w] = 0xdead_beef;
            }
            create(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "unused words left out");
            let mut other = desc;
            other[used] += 1;
            create(null, &resource, &other, handle);
            assert_ne!(slot, first, "a used word counts");
        }
        // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
        let mut tex = [
            28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0,
        ];
        create_placed_srv(null, &resource, &tex, handle);
        tex[3] = 0;
        (tex[8], tex[9]) = (0, 0);
        assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
    }
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// With the heap sync's thread (`sync_thread`): a record the thread
    /// took from the watch and did not look at yet, and one written after
    /// its pass, are both made by the worker's catch-up before the
    /// submission; one written before its pass, by the pass.
    #[cfg(windows)]
    #[test]
    fn gpu_the_catch_up_makes_what_the_sync_thread_did_not() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            let write = |slot: usize| {
                // SAFETY: the heap slot and source both hold 16 descriptor bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source as *const u8,
                        memory.cast::<u8>().add(slot * 16),
                        16,
                    )
                }
            };
            // Taken by the thread, not looked at: the catch-up makes it.
            write(5);
            sync_thread::take_now();
            assert!(!host.made(5));
            sync_thread::catch_up();
            assert!(host.made(5));
            // Written before a pass: the pass makes it.
            write(6);
            sync_thread::pass_now();
            assert!(host.made(6));
            // Written after the pass: the catch-up makes it.
            write(7);
            assert!(!host.made(7));
            sync_thread::catch_up();
            assert!(host.made(7));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// `VICTORY_SYNC_THREAD` flipped off (the in-run A/B) after its thread
    /// took a page and before it looked at it: the worker's sync makes the
    /// record (the page is not lost). A page the thread looked at and the
    /// worker's catch-up looks at again for the same submission is counted.
    #[cfg(windows)]
    #[test]
    fn the_worker_makes_what_the_sync_thread_took_after_a_flip() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        if sync_thread::on() {
            eprintln!("sync thread flip: the switch is on in this process; not looked at");
            return;
        }
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            let write = |slot: usize| {
                // SAFETY: the heap slot and source both hold 16 descriptor bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source as *const u8,
                        memory.cast::<u8>().add(slot * 16),
                        16,
                    )
                }
            };
            // Taken by the thread, then the switch is off: the worker's
            // own sync makes it.
            write(9);
            sync_thread::take_now();
            assert!(!host.made(9));
            sync_heaps();
            assert!(host.made(9));
            // Looked at by a pass, written again, looked at by the
            // catch-up for the same submission: counted once.
            sync_thread::catch_up();
            write(10);
            sync_thread::pass_now();
            assert!(host.made(10));
            let before = sync_thread::again_now();
            write(11);
            sync_thread::catch_up();
            assert!(host.made(11));
            assert_eq!(sync_thread::again_now(), before + 1);
            // VICTORY_SYNC_SHARE's ways: a pass, and the worker's catch-up
            // (pages the thread took and those changed since).
            write(12);
            sync_thread::pass_shared_now();
            assert!(host.made(12));
            write(13);
            sync_thread::take_now();
            write(14);
            sync_thread::catch_up_shared_now();
            assert!(host.made(13) && host.made(14));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// With entries (`VICTORY_SLOT_VIEW=1`), through `sync_heaps` itself
    /// and its own thread (`VICTORY_SYNC_THREAD`, as in a run): an entry a
    /// title slot let go of (the slot written over as bytes) is made null
    /// and freed once the submissions begun while it was named have run.
    /// Run 680: `sync_heaps` returned after the thread's catch-up before
    /// the pass that frees them, no entry was ever freed, and the entries ran
    /// out; the tests of the entries called that pass themselves.
    #[cfg(windows)]
    #[test]
    fn entries_let_go_of_are_freed_by_the_heap_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        if !host::entries::on() {
            return;
        }
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host().filter(|host| host.has_entries()) {
            let saved = crate::host::set_submissions(20, 20);
            // A constant buffer view copied into slot 5 as bytes (as the
            // title copies records), seen by the heap sync: its entry.
            let mut elsewhere = [0u64; 4];
            let source = elsewhere.as_mut_ptr() as u64;
            create_cbv(std::ptr::null(), &[0x1000, 0x7, 256, 0], source);
            let slot5 = memory as u64 + 5 * 32;
            // SAFETY: the heap slot and source both hold 32 descriptor bytes.
            unsafe { std::ptr::copy_nonoverlapping(source as *const u8, slot5 as *mut u8, 32) };
            sync_heaps();
            let e = host.entry_of(5);
            assert_ne!(e, 0, "slot 5 names an entry");
            let freed = host::entries::COUNTS[3].load(std::sync::atomic::Ordering::Relaxed);
            // The title copies an empty record over it as bytes while
            // submission 21 runs: the entry is let go of, not yet freed.
            crate::host::set_submissions(21, 20);
            // SAFETY: the slot is the test's memory.
            unsafe { std::ptr::write_bytes(slot5 as *mut u8, 0, 32) };
            sync_heaps();
            assert_ne!(host.entry_of(5), e, "slot 5 lets its entry go");
            assert_eq!(
                host::entries::COUNTS[3].load(std::sync::atomic::Ordering::Relaxed),
                freed,
                "not freed while submission 21 may read it"
            );
            // Submission 21 has run, and 22, begun after the let-go (a
            // list recorded before it may be submitted then): the next sync
            // frees it.
            crate::host::set_submissions(22, 22);
            sync_heaps();
            assert!(
                host::entries::COUNTS[3].load(std::sync::atomic::Ordering::Relaxed) > freed,
                "the heap sync freed the entry let go of (VICTORY_SYNC_THREAD on: {})",
                sync_thread::on()
            );
            crate::host::set_submissions(saved.0, saved.1);
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// With entries (`VICTORY_SLOT_VIEW=1`) and `VICTORY_SLOT_VIEW_PAST_CAP=1`,
    /// a heap the size of the title's (1,245,184 views) on a host that caps view heaps (NVIDIA:
    /// 1,000,000): a record copied as bytes into a title slot past the host
    /// heap's own slots is mirrored by `sync_heaps` all the same, its entry
    /// a host slot below the cap and the host's table naming it there. Run
    /// 683: 4,700 tables a frame lay past the cap and were made afresh.
    #[cfg(windows)]
    #[test]
    fn title_slots_past_the_hosts_cap_are_mirrored_with_entries() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const TITLE: u32 = 1_245_184;
        if !host::entries::on() {
            return;
        }
        let bytes = (u64::from(TITLE) * 32).next_multiple_of(crate::watch::PAGE as u64);
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes as usize,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: TITLE,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: u64::from(TITLE) * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host().filter(|host| host.has_entries())
            && host::entries::past_cap()
        {
            assert_eq!(host.slots(), TITLE, "every title slot is mirrored");
            // Past the host heap's own slots where it has fewer (a capped
            // host), else near the end.
            let past = (host.count() + 5).min(TITLE - 1);
            let mut elsewhere = [0u64; 4];
            let source = elsewhere.as_mut_ptr() as u64;
            create_cbv(std::ptr::null(), &[0x1000, 0x7, 256, 0], source);
            let at = memory as u64 + u64::from(past) * 32;
            // SAFETY: the heap slot and source both hold 32 descriptor bytes.
            unsafe { std::ptr::copy_nonoverlapping(source as *const u8, at as *mut u8, 32) };
            sync_heaps();
            let e = host.entry_of(past);
            assert_ne!(e, 0, "title slot {past} names an entry");
            assert!(e < host.count(), "its entry is a host slot");
            assert_eq!(host.slot_view_dword(past), e, "the host's table names it");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn gpu_records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// `made_as` (the pass over buffer views passing over slots that hold
    /// the record they held): a slot made from its record is, one written
    /// since is not until it is made again, an empty slot not made is.
    #[cfg(windows)]
    #[test]
    fn gpu_slots_are_made_as_their_records_say_until_written_again() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        let at = |i: u64| memory as u64 + 32 * i;
        // SAFETY: slot `i` of the heap's 64 slots of 32 bytes.
        let record = |i: u64| Some(unsafe { (at(i) as *const [u32; 3]).read_unaligned() });
        if let Some(host) = heap(h).host() {
            let null = std::ptr::null();
            create_cbv(null, &[0x1000, 1, 256, 0], at(5));
            assert_eq!(host.made_as(&[5], &[record(5)]), [false]);
            host.mirror(5, at(5), true);
            assert_eq!(host.made_as(&[5, 6], &[record(5), record(6)]), [true, true]);
            create_cbv(null, &[0x2000, 1, 256, 0], at(5));
            assert_eq!(host.made_as(&[5], &[record(5)]), [false]);
            host.mirror(5, at(5), true);
            assert_eq!(host.made_as(&[5], &[record(5)]), [true]);
            assert_eq!(host.made_as(&[5, 64], &[None, record(5)]), [false, false]);
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// `VICTORY_SLOT_LOCKS`'s path: threads making the same slots while
    /// the title rewrites them leave every slot made as its record says.
    #[cfg(windows)]
    #[test]
    fn gpu_slots_made_by_threads_at_once_agree_with_their_records() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        let base = memory as u64;
        let at = move |i: u64| base + 32 * i;
        // SAFETY: slot `i` of the heap's 64 slots of 32 bytes.
        let record = move |i: u64| Some(unsafe { (at(i) as *const [u32; 3]).read_unaligned() });
        if let Some(host) = heap(h).host() {
            let null = std::ptr::null();
            for i in 0..64 {
                create_cbv(null, &[0x1000 + 0x100 * i as u32, 1, 256, 0], at(i));
            }
            std::thread::scope(|s| {
                for t in 0..4u64 {
                    s.spawn(move || {
                        for round in 0..200u64 {
                            for i in 0..64 {
                                let i = (i + t * 16 + round) % 64;
                                host.mirror_locked(i as u32, at(i), true);
                            }
                        }
                    });
                }
                s.spawn(move || {
                    let null = std::ptr::null();
                    for round in 0..200u32 {
                        let i = u64::from(round % 64);
                        create_cbv(null, &[0x8000 + 0x100 * round, 1, 256, 0], at(i));
                    }
                });
            });
            let slots: Vec<u32> = (0..64).collect();
            for i in 0..64 {
                host.mirror_locked(i as u32, at(i), true);
            }
            let records: Vec<_> = (0..64).map(record).collect();
            assert!(host.made_as(&slots, &records).iter().all(|&m| m));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// `VICTORY_HEAP_WIDE`: slots made in pieces on the kept threads come
    /// back in the order asked, each made from its record, as one by one.
    #[test]
    fn gpu_heap_slots_made_wide_come_back_in_order_and_made() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const N: u64 = 1024;
        // SAFETY: a fresh allocation for the heap's slots.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: N as u32,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: N * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        let base = memory as u64;
        let at = move |i: u64| base + 32 * i;
        // SAFETY: slot `i` of the heap's slots of 32 bytes.
        let record = move |i: u64| Some(unsafe { (at(i) as *const [u32; 3]).read_unaligned() });
        if let Some(host) = heap(h).host() {
            let null = std::ptr::null();
            for i in 0..N {
                create_cbv(null, &[0x1000 + 0x100 * i as u32, 1, 256, 0], at(i));
            }
            // Every third slot, backwards: not in slot order.
            let todo: Vec<(usize, u32, u64)> = (0..N)
                .rev()
                .filter(|i| i % 3 != 1)
                .enumerate()
                .map(|(n, i)| (n, i as u32, at(i)))
                .collect();
            let made = crate::draw::make_heap_slots(host, &todo, false);
            assert_eq!(made.len(), todo.len());
            assert!(made.iter().all(|m| m.viewed));
            let slots: Vec<u32> = todo.iter().map(|t| t.1).collect();
            let records: Vec<_> = slots.iter().map(|&i| record(u64::from(i))).collect();
            assert!(host.made_as(&slots, &records).iter().all(|&m| m));
            let others: Vec<u32> = (0..N as u32).filter(|i| i % 3 == 1).collect();
            let records: Vec<_> = others.iter().map(|&i| record(u64::from(i))).collect();
            assert!(host.made_as(&others, &records).iter().all(|&m| !m));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// `VICTORY_SHOW_NEW_LATER`: a slot that comes to show a texture made
    /// while a submission begun before it runs is held (shows nothing) and
    /// made once that submission has finished.
    #[cfg(windows)]
    #[test]
    fn gpu_a_slot_shows_a_new_texture_once_earlier_submissions_ran() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        // `VICTORY_SHOW_NEW_LATER` (off by default) is not kept under D1 or
        // D1-lite: the sync makes a new texture's entry for draws at once.
        if host::record_views::sync_makes() {
            return;
        }
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        let at = |i: u64| memory as u64 + 32 * i;
        // SAFETY: slot `i` of the heap's 64 slots of 32 bytes.
        let record = |i: u64| Some(unsafe { (at(i) as *const [u32; 3]).read_unaligned() });
        let host = heap(h).host().expect("a host heap");
        let texture = crate::resource::test_texture(4, 4);
        create_srv(std::ptr::null(), texture, std::ptr::null(), at(7));
        use std::sync::atomic::Ordering::Relaxed;
        host::FORCE_LATER.store(true, Relaxed);
        // A submission begun and not finished when the texture's host copy is made.
        let (started, finished) = crate::host::set_submissions(1_000_001, 1_000_000);
        host.mirror_locked(7, at(7), true);
        let held = host.made_as(&[7], &[record(7)]);
        host.show_ready();
        let still = host.made_as(&[7], &[record(7)]);
        crate::host::set_submissions(1_000_001, 1_000_001);
        host.show_ready();
        let shown = host.made_as(&[7], &[record(7)]);
        crate::host::set_submissions(started, finished);
        host::FORCE_LATER.store(false, Relaxed);
        assert_eq!((held, still, shown), (vec![false], vec![false], vec![true]));
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// `VICTORY_FILL_INDEX` (T1): a texture view's record carries its
    /// entry, made in the processor-only heap at the create call; a copy
    /// of the record (the title's memcpy into its tables) fills from it;
    /// the title releasing the texture leaves the entry for no fill.
    #[cfg(windows)]
    #[test]
    fn gpu_a_texture_view_fills_from_its_entry() {
        use std::sync::atomic::Ordering::Relaxed;
        if crate::host::host().is_none() || victory_shader::emit::slot_view_on() {
            return; // no host GPU here; or entries of the slot view's
        }
        host::fill_index::FORCE.store(true, Relaxed);
        let mut slots = vec![0u64; 4 * 16];
        let base = slots.as_mut_ptr() as u64;
        let at = |i: usize| base + 32 * i as u64;
        let texture = crate::resource::test_texture(4, 4);
        // Made as a first use would make it.
        assert!(crate::resource::host_copy(texture).is_some());
        create_srv(std::ptr::null(), texture, std::ptr::null(), at(1));
        // The entry holds no reference on the host copy: the sweep can let
        // it go (run 927: entries kept ~4.6 GB alive).
        assert_eq!(
            crate::host::references(&crate::resource::host_copy(texture).expect("made").texture),
            1
        );
        // SAFETY: slot 1 of the test's slots.
        let words = unsafe { (at(1) as *const [u32; 4]).read_unaligned() };
        assert_eq!(words[0], VIEW_TAG);
        assert!(
            words[3] >= victory_shader::emit::RECORD_TEXTURE_NULLS,
            "{words:?}"
        );
        let view1 = view(at(1)).expect("the view");
        let (src, made) = host::fill_index::source(&view1, at(1)).expect("an entry to copy");
        // The title's own copy of the record, into another slot.
        // SAFETY: slots 1 and 2 of the test's slots, 32 bytes each.
        unsafe { std::ptr::copy_nonoverlapping(at(1) as *const u8, at(2) as *mut u8, 32) };
        let (src2, _) = host::fill_index::source(&view1, at(2)).expect("the copy's entry");
        assert_eq!(src.ptr, src2.ptr);
        assert_eq!(
            Some(windows::core::Interface::as_raw(&made)),
            crate::resource::host_copy(texture)
                .map(|h| windows::core::Interface::as_raw(&h.texture))
        );
        // Another view of the same texture names the same entry.
        create_srv(std::ptr::null(), texture, std::ptr::null(), at(3));
        // SAFETY: slot 3 of the test's slots.
        let words3 = unsafe { (at(3) as *const [u32; 4]).read_unaligned() };
        assert_eq!(words3[3], words[3]);
        // Released: no entry to copy.
        forget(texture as usize);
        assert!(host::fill_index::source(&view1, at(2)).is_none());
        host::fill_index::FORCE.store(false, Relaxed);
    }

    /// T1 (`VICTORY_FILL_BUFFERS`): a shader view of a title buffer gets an
    /// entry in the create call; a fill copies it, keeping the host copy
    /// the view is made on; the same view names the same entry, another
    /// range another; the title releasing the buffer leaves it for no fill.
    #[cfg(windows)]
    #[test]
    fn gpu_a_buffer_view_fills_from_its_entry() {
        use std::sync::atomic::Ordering::Relaxed;
        if crate::host::host().is_none() || victory_shader::emit::slot_view_on() {
            return; // no host GPU here; or entries of the slot view's
        }
        host::fill_index::FORCE.store(true, Relaxed);
        let mut slots = vec![0u64; 4 * 16];
        let base = slots.as_mut_ptr() as u64;
        let at = |i: usize| base + 32 * i as u64;
        let index = |i: usize| {
            // SAFETY: a slot of the test's slots.
            let words = unsafe { (at(i) as *const [u32; 4]).read_unaligned() };
            words[3]
        };
        let buffer = crate::resource::test_buffer(65536);
        // A structured view of its first 4 KiB (no format, BUFFER, the
        // default mapping, 1,024 elements of 4 bytes).
        let desc: [u32; 10] = [0, 1, 0x1688, 0, 0, 0, 1024, 4, 0, 0];
        create_srv(std::ptr::null(), buffer, &desc, at(1));
        let view1 = view(at(1)).expect("the view");
        assert!(
            index(1) >= victory_shader::emit::RECORD_TEXTURE_NULLS,
            "index {} of {view1:?}: entry {}, buffers on {}, home {}",
            index(1),
            host::fill_index::is_buffer_entry(&view1),
            host::fill_index::buffers_on(),
            host::srv_buffer_home(&view1).is_some()
        );
        assert!(host::fill_index::is_buffer_entry(&view1));
        // The host copy, made as a first use makes it: the entry is made at
        // the next fill (the copies' tables changed).
        assert!(host::buffer_copy(&view1).is_some());
        let (src, kept) = host::fill_index::source(&view1, at(1)).expect("an entry to copy");
        let home = host::srv_buffer_home(&view1).expect("the view's host copy");
        assert_eq!(
            windows::core::Interface::as_raw(&kept),
            windows::core::Interface::as_raw(&home)
        );
        // The same view again: the same entry and slot.
        create_srv(std::ptr::null(), buffer, &desc, at(2));
        assert_eq!(index(2), index(1));
        let view2 = view(at(2)).expect("the view");
        let (src2, _) = host::fill_index::source(&view2, at(2)).expect("the same entry");
        assert_eq!(src.ptr, src2.ptr);
        // Another range of the same buffer: another entry.
        let half: [u32; 10] = [0, 1, 0x1688, 0, 0, 0, 256, 4, 0, 0];
        create_srv(std::ptr::null(), buffer, &half, at(3));
        assert_ne!(index(3), index(1));
        assert!(host::fill_index::source(&view(at(3)).expect("the view"), at(3)).is_some());
        // Released: no entry to copy.
        forget(buffer as usize);
        assert!(host::fill_index::source(&view1, at(1)).is_none());
        host::fill_index::FORCE.store(false, Relaxed);
    }

    /// T1 step 2 for buffer entries (`VICTORY_FILL_CURRENT`): a list that
    /// copied a buffer entry and made it readable (stamped) copies it again
    /// with nothing asked; after the copies' tables change it does not
    /// (the whole way, which asks again and stamps anew).
    #[cfg(windows)]
    #[test]
    fn gpu_a_buffer_entry_stamped_in_a_list_is_copied_with_nothing_asked() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(h) = crate::host::host() else {
            return; // no host GPU here
        };
        if victory_shader::emit::slot_view_on() {
            return;
        }
        host::fill_index::FORCE.store(true, Relaxed);
        let mut slots = vec![0u64; 4 * 16];
        let base = slots.as_mut_ptr() as u64;
        let at = |i: usize| base + 32 * i as u64;
        let buffer = crate::resource::test_buffer(65536);
        let desc: [u32; 10] = [0, 1, 0x1688, 0, 0, 0, 1024, 4, 0, 0];
        create_srv(std::ptr::null(), buffer, &desc, at(1));
        let view1 = view(at(1)).expect("the view");
        assert!(host::buffer_copy(&view1).is_some());
        let heap = host::HostHeap::new(false, 64).expect("a host heap");
        let list = h.new_list().expect("a host list");
        let mut batch = heap.table_batch().expect("a table batch");
        // Not stamped yet: the whole way.
        assert!(!heap.index_current(&mut batch, &list, 0, at(1), 0));
        let (e, state) = heap
            .index_copy(&mut batch, &list, 0, &view1, at(1))
            .expect("copied from its entry");
        // As the fill does once `readable` says the list made it readable.
        host::fill_index::stamp(&list, e, state);
        assert!(heap.index_current(&mut batch, &list, 1, at(1), 0));
        // The copies' tables changed: not until asked again.
        crate::shadow::tables_changed_for_test();
        assert!(!heap.index_current(&mut batch, &list, 2, at(1), 0));
        let (e2, state2) = heap
            .index_copy(&mut batch, &list, 2, &view1, at(1))
            .expect("asked again, the same copy");
        assert_eq!((e2, state2), (e, state));
        host::fill_index::stamp(&list, e2, state2);
        assert!(heap.index_current(&mut batch, &list, 3, at(1), 0));
        drop(batch);
        list.close();
        forget(buffer as usize);
        host::fill_index::FORCE.store(false, Relaxed);
    }

    #[test]
    fn gpu_views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [
            0u64,
            0x100,
            0x2602_0000,
            0xd_6b60_0000,
            0x7ffd_a34f_0000,
            top,
        ] {
            for size in [
                0u32,
                1,
                255,
                256,
                4000,
                (1 << 14) - 1,
                1 << 14,
                65536,
                (1 << 22) - 256,
            ] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(
                    view_at(i, generation),
                    Some(View::Constant(address, size)),
                    "{address:#x} {size}"
                );
            }
        }
        assert_eq!(
            constant_words(top + 1, 256),
            None,
            "an address past 47 bits"
        );
        assert_eq!(
            constant_words(0x1000, (1 << 14) + 1),
            None,
            "16 KiB or more, no multiple of 256"
        );
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        // (Padding words 1 and 13 zero, as placed views record them.)
        let resource: [u32; 14] = std::array::from_fn(|k| {
            if k == 1 || k == 13 {
                0
            } else {
                0x5ee0_0000 + k as u32
            }
        });
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || {
            VIEWS
                .read()
                .unwrap()
                .list
                .iter()
                .filter(|(v, _)| mine(v))
                .count()
        };
        let shapes = || {
            VIEWS
                .read()
                .unwrap()
                .shapes
                .iter()
                .filter(|s| s.1 == resource)
                .count()
        };
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// Lookups without the lock (`VICTORY_VIEWS_QUICK`, called directly
    /// here) by a thread that looked the views up before find a slot's new
    /// view once the title rewrites it, and none for a released resource's,
    /// also when its entry holds another view since; `LIVE` answers as the
    /// table does.
    #[test]
    fn quick_lookups_see_views_rewritten_and_released() {
        quick_lookups_by(entry_quick, 0x7788_0000);
    }

    /// The same with the tags apart from the views (`VICTORY_VIEW_TAGS`).
    #[test]
    fn tagged_lookups_see_views_rewritten_and_released() {
        quick_lookups_by(entry_tagged, 0x7798_0000);
    }

    fn quick_lookups_by(find: fn(u32, u32) -> Option<View>, base: usize) {
        // Made-up resources: entries (`VICTORY_RECORD_TEXTURES`,
        // `VICTORY_FILL_INDEX`) look into the resource a view names.
        #[cfg(windows)]
        if crate::record_textures::on() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 3 * 4];
        let a = slots.as_ptr() as u64;
        let (b, c) = (a + 32, a + 64);
        let (first, second, third) = (base, base + 0x1_0000, base + 0x2_0000);
        // SAFETY: slots of `slots`.
        let words = |at: u64| unsafe { *(at as *const [u32; 3]) };
        let (ask, asked) = std::sync::mpsc::channel::<[u32; 3]>();
        let (answer, answers) = std::sync::mpsc::channel::<(Option<View>, bool)>();
        std::thread::scope(|s| {
            s.spawn(move || {
                for [_, i, generation] in asked {
                    let alive = live(i).map(|l| l == generation);
                    let locked = view_at_locked(i, generation).is_some();
                    assert_eq!(alive, Some(locked), "LIVE as the table");
                    answer.send((find(i, generation), locked)).unwrap();
                }
            });
            let look = |at: u64| {
                ask.send(words(at)).unwrap();
                answers.recv().unwrap().0
            };
            create_srv(null, first as This, std::ptr::null(), a);
            assert_eq!(look(a), Some(View::Shader(first, None)));
            assert_eq!(look(a), Some(View::Shader(first, None)), "again, kept");
            create_srv(null, second as This, std::ptr::null(), a);
            assert_eq!(look(a), Some(View::Shader(second, None)), "rewritten");
            create_srv(null, first as This, std::ptr::null(), b);
            assert_eq!(look(b), Some(View::Shader(first, None)));
            let old = words(b);
            forget(first);
            assert_eq!(look(b), None, "released");
            create_srv(null, third as This, std::ptr::null(), c);
            assert_eq!(look(c), Some(View::Shader(third, None)));
            // The old record, whether or not its entry holds the new view.
            ask.send(old).unwrap();
            assert_eq!(
                answers.recv().unwrap(),
                (None, false),
                "released, its entry reused or free"
            );
            drop(ask);
        });
        forget(second);
        forget(third);
    }

    /// A view of placed memory found without the lock (its shape kept by the
    /// thread) is the one found under it.
    #[test]
    fn quick_placed_views_are_the_same() {
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        let mut desc = [0u32; 16];
        desc[0] = 41; // a format
        desc[10] = 0x5000; // the address
        // (Padding words 1 and 13 zero, as placed views record them.)
        let mut resource = [0x51u32; 14];
        (resource[1], resource[13]) = (0, 0);
        create_placed_srv(null, &resource, &desc, at);
        // SAFETY: a slot of `slots`.
        let [_, i, generation] = unsafe { *(at as *const [u32; 3]) };
        if generation >> KIND_SHIFT != PLACED {
            return; // `VICTORY_VIEW_INLINE=0`: an entry
        }
        let locked = views_read().placed_of(i, generation);
        for find in [placed_quick as fn(u32, u32) -> Option<View>, placed_tagged] {
            assert_eq!(find(i, generation), locked);
            assert_eq!(find(i, generation), locked, "from the thread's shapes");
        }
        assert_eq!(locked, Some(View::Placed(false, resource, desc)));
    }

    /// vk-desc-sync-opt: every numbered shape is in the shared table, the
    /// same as under the lock, from any thread, and a placed view found
    /// through it is the one found under the lock (two shapes, several
    /// addresses each).
    #[test]
    fn shared_shapes_are_the_locked_ones() {
        let null = std::ptr::null();
        let slots = [0u64; 4 * 4];
        let base = slots.as_ptr() as u64;
        let mut resource = [0x63u32; 14];
        (resource[1], resource[13]) = (0, 0);
        let mut records = Vec::new();
        for (n, format) in [(0u64, 29u32), (1, 2), (2, 29), (3, 2)] {
            let mut desc = [0u32; 16];
            desc[0] = format;
            desc[10] = 0x9000 + n as u32 * 0x100; // the address
            let at = base + n * 32;
            create_placed_srv(null, &resource, &desc, at);
            // SAFETY: a slot of `slots`.
            let words = unsafe { *(at as *const [u32; 3]) };
            if words[2] >> KIND_SHIFT != PLACED {
                return; // `VICTORY_VIEW_INLINE=0`: entries
            }
            records.push((words, View::Placed(false, resource, desc)));
        }
        let shapes = views_read().shapes.clone();
        assert!(!shapes.is_empty());
        for (n, shape) in shapes.iter().enumerate() {
            assert_eq!(shape_shared(n as u64), Some(shape), "shape {n}");
        }
        assert_eq!(shape_shared(shapes.len() as u64 + (1 << 20)), None);
        std::thread::scope(|s| {
            s.spawn(|| {
                for (words, view) in &records {
                    let [_, i, generation] = *words;
                    let n = payload(i, generation) >> PLACED_ADDRESS_BITS;
                    assert!(shape_shared(n).is_some(), "published before the record");
                    assert_eq!(placed_quick(i, generation).as_ref(), Some(view));
                    assert_eq!(views_read().placed_of(i, generation).as_ref(), Some(view));
                    assert_eq!(view_at(i, generation).as_ref(), Some(view));
                }
            });
        });
    }

    /// A released resource's views go stale; the same view of a new
    /// vk-render-words-opt: the shape table finds every numbered shape as
    /// the lock does, from any thread, and a shape never numbered not at all.
    #[test]
    fn the_shape_table_finds_what_the_lock_does() {
        let mut resource = [0x71u32; 14];
        (resource[1], resource[13]) = (0, 0);
        for format in [10u32, 11, 12, 13] {
            let mut desc = [0u32; 16];
            desc[0] = format;
            desc[10] = 0xa000 + format * 0x100; // the address
            let [_, generation] = words_for(View::Placed(false, resource, desc));
            if generation >> KIND_SHIFT != PLACED {
                return; // `VICTORY_VIEW_INLINE=0`: entries
            }
        }
        let shapes: Vec<(Shape, u32)> = views_read()
            .shape_index
            .iter()
            .map(|(s, &n)| (*s, n))
            .collect();
        assert!(shapes.len() >= 4);
        std::thread::scope(|s| {
            s.spawn(|| {
                for (shape, n) in &shapes {
                    let h = crate::front_cache::shape_hash(shape);
                    assert_eq!(shape_find(shape, h), Some(*n), "shape {n}");
                }
            });
        });
        let never: Shape = (true, [0x5a5a_5a5a; 14], [0xa5a5_a5a5; 14]);
        let h = crate::front_cache::shape_hash(&never);
        assert_eq!(shape_find(&never, h), None);
        // Placed views named again come back with the same words.
        let mut desc = [0u32; 16];
        desc[0] = 12;
        desc[10] = 0xb000;
        let view = View::Placed(false, resource, desc);
        assert_eq!(words_for(view.clone()), words_for(view));
    }

    /// vk-render-words-opt: a view named again gets its entry's words from
    /// the thread's memo, the same as under the lock; once its resource is
    /// released, the memo never gives the old words, here or on another
    /// thread.
    #[test]
    fn memoed_entries_are_the_locked_ones() {
        let resource = 0x6e6d_0000_usize;
        let view = View::Shader(resource, Some([7; 10]));
        let first = words_for(view.clone());
        assert_eq!(words_for(view.clone()), first);
        assert_eq!(views_read().entry_of(&view), Some(first));
        let sampler = View::Sampler([3; 13]);
        let s = words_for(sampler.clone());
        assert_eq!(words_for(sampler.clone()), s);
        forget(resource);
        let again = words_for(view.clone());
        assert_ne!(again, first, "a new entry or generation");
        assert_eq!(views_read().entry_of(&view), Some(again));
        assert_eq!(words_for(view.clone()), again);
        std::thread::scope(|t| {
            t.spawn(|| assert_eq!(words_for(view.clone()), again));
        });
        forget(resource);
        let third = words_for(view.clone());
        assert_ne!(third, again);
        assert_eq!(words_for(sampler), s);
        forget(resource);
    }

    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        // A made-up resource (see `quick_lookups_by`).
        #[cfg(windows)]
        if crate::record_textures::on() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}

#[cfg(all(windows, test))]
mod snap_tests {
    use super::{SHADER_HEAPS, snap_find};
    use std::sync::atomic::Ordering::Release;

    /// `VICTORY_HEAP_SNAP`: a thread's snapshot finds a registered range,
    /// finds nothing outside every range without a lock, and follows a heap
    /// made or dropped (the generation moves).
    #[test]
    fn the_snapshot_follows_heaps_made_and_dropped() {
        // Far from any real heap's handles; our own fake heap addresses.
        let (a, b) = (0x7e00_0000_0000u64, 0x7e00_1000_0000u64);
        let bump = || crate::front_cache::HEAPS_GENERATION.fetch_add(1, Release);
        {
            let mut heaps = SHADER_HEAPS.write().unwrap();
            heaps.push((a, a + 0x1000, 0x1111));
            bump();
        }
        assert_eq!(snap_find(a + 0x10), Some(0x1111));
        assert_eq!(snap_find(b + 0x10), None, "outside every range");
        {
            let mut heaps = SHADER_HEAPS.write().unwrap();
            heaps.push((b, b + 0x1000, 0x2222));
            bump();
        }
        assert_eq!(snap_find(b + 0x10), Some(0x2222), "a heap made later");
        {
            let mut heaps = SHADER_HEAPS.write().unwrap();
            heaps.retain(|&(_, _, at)| at != 0x1111 && at != 0x2222);
            bump();
        }
        assert_eq!(snap_find(a + 0x10), None, "a dropped heap");
        assert_eq!(snap_find(b + 0x10), None);
    }
}
