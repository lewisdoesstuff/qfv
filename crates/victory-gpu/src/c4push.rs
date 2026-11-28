//! R1's first slice (`inplace/R1.md`; review2-cleanslate §4 R1, and R2's
//! fallback, agreed with cpath): title ranges *registered* to be pushed
//! into the title-VA table (`crate::c4table`) at each submission's start,
//! whole, with no shadow and no compare. With `VICTORY_R1_PUSH=1` (launch
//! time; needs `VICTORY_C4_TABLE=1 VICTORY_C4_READ=1`), a registered range
//! gets tiles of C4-3's pool in the table at its title pages
//! (`crate::c4read::card_buffer`). victory-submit then copies the range's
//! title bytes into an upload ring and from there into those tiles, in a
//! list of its own ahead of the submission's lists on the direct queue.
//! Shaders read the range at [`gpu_va`]: table address = title address.
//!
//! - **Ordering:** a snapshot at the submission's start, the same contract
//!   as `watch::ask_once`. A title write after it lands in the next push.
//!   Other queues wait on [`pushed_fence`].
//! - **Our own writes:** ours to title memory in a registered range go
//!   through the title's bytes, so they're pushed the same way.
//! - **Off** (the default): [`register`] does nothing and [`gpu_va`] says
//!   `None` for registered ranges, so callers keep today's path.
//!
//! shortcut: the push sends each registered range whole at every
//! submission. Sending only the pages written (trackers drained once per
//! submission) is R1 proper.
//! shortcut: a range whose title pages another copy already holds in the
//! table isn't taken (`refused` on the line). [`gpu_va`] still answers for
//! it if that copy covers it, because that copy's tiles are kept up to
//! date by today's refresh.

// The callers are R2's (cpath: heap registration beside SHADER_HEAPS).
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::c4table::TILE;

/// What a registered range holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// A shader-visible descriptor heap's records (R2).
    Descriptors,
}

/// Tests: 0 as the environment says, 1 on, 2 off.
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `VICTORY_R1_PUSH=1` with the table and C4-3.
pub(crate) fn on() -> bool {
    if !crate::c4read::on() {
        return false;
    }
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_R1_PUSH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "R1 push on (VICTORY_R1_PUSH=1): registered title ranges pushed whole into the title-VA table at each submission's start"
            );
        }
        on
    })
}

struct Range {
    len: u64,
    class: Class,
    buffer: ID3D12Resource,
    /// Pushed whole at the next push (set at register).
    whole: bool,
    /// Pages (offsets / 64 KiB) [`mark`]ed since the last push.
    marked: std::collections::BTreeSet<u64>,
    /// Held for its tiles; dropping it gives them back (C4-3).
    _backing: crate::c4read::Backing,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Range {}

/// Registered ranges by title start (64 KiB-aligned).
static RANGES: Mutex<BTreeMap<u64, Range>> = Mutex::new(BTreeMap::new());

/// `[start, start + len)` widened to whole 64 KiB pages.
fn pages(start: u64, len: u64) -> (u64, u64) {
    let a = start / TILE * TILE;
    let b = (start + len.max(1)).div_ceil(TILE) * TILE;
    (a, b - a)
}

/// Title memory `[start, start + len)` is to be pushed at each submission
/// (rounded out to whole 64 KiB pages). Does nothing while off.
pub(crate) fn register(start: u64, len: u64, class: Class) {
    if !on() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    register_on(&host.device, host.queue(), start, len, class);
}

/// [`register`] on a device and its queue.
pub(crate) fn register_on(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    start: u64,
    len: u64,
    class: Class,
) {
    if !on() {
        return;
    }
    let (a, n) = pages(start, len);
    if RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&a)
    {
        STATS[S_TWICE].fetch_add(1, Relaxed);
        return;
    }
    let Some((buffer, backing)) = crate::c4read::card_buffer_on(device, queue, a, n) else {
        STATS[S_REFUSED].fetch_add(1, Relaxed);
        return;
    };
    if !backing.in_table() {
        // Another copy holds these title pages in the table.
        STATS[S_REFUSED].fetch_add(1, Relaxed);
        return;
    }
    crate::host::name(&buffer, || format!("R1 push {class:?} {a:#x}+{n:#x}"));
    STATS[S_REGISTERED].fetch_add(1, Relaxed);
    RANGES.lock().unwrap_or_else(|e| e.into_inner()).insert(
        a,
        Range {
            len: n,
            class,
            buffer,
            whole: true,
            marked: std::collections::BTreeSet::new(),
            _backing: backing,
        },
    );
}

/// Title memory `[address, address + len)` in a registered range was
/// written (by the title or by us): its pages go at the next push. A range
/// is pushed whole once, at its first push after [`register`]; after that,
/// only the pages marked. Marks that miss every registered range are
/// dropped (counted). Any thread.
pub(crate) fn mark(address: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    let end = address.saturating_add(len);
    let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut at = address;
    while at < end {
        let Some((&start, r)) = ranges.range_mut(..=at).next_back() else {
            STATS[S_MARK_MISSED].fetch_add(1, Relaxed);
            return;
        };
        let stop = start + r.len;
        if at >= stop {
            STATS[S_MARK_MISSED].fetch_add(1, Relaxed);
            return;
        }
        let b = end.min(stop);
        for page in (at - start) / TILE..(b - start).div_ceil(TILE) {
            r.marked.insert(page);
        }
        at = b;
    }
    STATS[S_MARKS].fetch_add(1, Relaxed);
}

/// The range registered at `start` goes (its table pages are null from the
/// next flush; C4-3 gives its tiles back once the card is past them).
pub(crate) fn unregister(start: u64, len: u64) {
    let (a, _) = pages(start, len);
    let gone = RANGES.lock().unwrap_or_else(|e| e.into_inner()).remove(&a);
    if gone.is_some() {
        STATS[S_UNREGISTERED].fetch_add(1, Relaxed);
    }
}

/// The GPU address of title memory `[address, address + len)` through the
/// table: table address = title address. `None` unless the push is on and
/// every page of the range is in the table, held by a registered range
/// (pushed) or by a C4-3 copy (refreshed).
pub(crate) fn gpu_va(address: u64, len: u64) -> Option<u64> {
    if !on() {
        return None;
    }
    crate::c4read::table_covers(address, len)
}

/// The fence the push signals on the direct queue, and the value of the
/// last push: queues other than the direct queue wait on it before reading
/// registered ranges. `None` before the first push.
pub(crate) fn pushed_fence() -> Option<(ID3D12Fence, u64)> {
    let p = PUSH.lock().unwrap_or_else(|e| e.into_inner());
    let p = p.as_ref()?;
    (p.value > 0).then(|| (p.fence.clone(), p.value))
}

/// An upload ring slot: its buffer, mapping, size, allocator and list, and
/// the fence value its last push signalled.
struct Slot {
    ring: ID3D12Resource,
    data: *mut u8,
    size: u64,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    value: u64,
    /// Buffers the slot's last push copied into, held until it ran.
    held: Vec<ID3D12Resource>,
}

/// R1 (`crate::shadow`, `VICTORY_R1`): an upload chunk that title bytes are
/// read into as refreshes find them written, and the fence value of the
/// last push that copied from it (0: never).
struct Chunk {
    ring: ID3D12Resource,
    data: *mut u8,
    size: u64,
    used: u64,
    value: u64,
}

/// R1: bytes read into a chunk at `at`, for `dst` at `dst_at`.
struct Job {
    chunk: usize,
    at: u64,
    dst: ID3D12Resource,
    dst_at: u64,
    len: u64,
}

struct Push {
    fence: ID3D12Fence,
    value: u64,
    slots: Vec<Slot>,
    chunks: Vec<Chunk>,
    /// Chunks taking bytes for the next push, the last one first to fill.
    open: Vec<usize>,
    jobs: Vec<Job>,
}

impl Push {
    fn made(device: &ID3D12Device) -> Option<Push> {
        // SAFETY: plain creation.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Push {
            fence,
            value: 0,
            slots: Vec::new(),
            chunks: Vec::new(),
            open: Vec::new(),
            jobs: Vec::new(),
        })
    }
}

/// R1's chunks: 32 MiB, or one as big as a bigger stretch.
const CHUNK: u64 = 32 << 20;

// SAFETY: D3D12 objects are free-threaded; the mappings are only used under
// the lock.
unsafe impl Send for Push {}

static PUSH: Mutex<Option<Push>> = Mutex::new(None);

/// R1 (`crate::shadow`'s refresh of a copy in the table under
/// `VICTORY_R1`): title memory `[src, src + len)` goes to `dst` at `dst_at`
/// at the next push, as it is now. The bytes are read here, into an upload
/// chunk (no CPU side, no compare); the push copies them ahead of the
/// submission's lists. False if nothing could take them (the caller copies
/// the old way).
pub(crate) fn stage(
    device: &ID3D12Device,
    dst: &ID3D12Resource,
    dst_at: u64,
    src: usize,
    len: usize,
) -> bool {
    if len == 0 {
        return true;
    }
    let started = std::time::Instant::now();
    let len64 = len as u64;
    let mut guard = PUSH.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Push::made(device);
    }
    let Some(p) = guard.as_mut() else {
        STATS[S_FAILED].fetch_add(1, Relaxed);
        return false;
    };
    // The open chunk with room, else a done one big enough, else a new one.
    let room = p
        .open
        .last()
        .copied()
        .filter(|&c| p.chunks[c].size - p.chunks[c].used >= len64);
    let chunk = match room {
        Some(c) => c,
        None => {
            // SAFETY: a plain query.
            let done = unsafe { p.fence.GetCompletedValue() };
            let free = (0..p.chunks.len()).find(|&c| {
                p.chunks[c].value <= done && !p.open.contains(&c) && p.chunks[c].size >= len64
            });
            let c = match free {
                Some(c) => c,
                None => {
                    let size = len64.max(CHUNK).div_ceil(TILE) * TILE;
                    let Some((ring, data)) = upload(device, size, "R1 push chunk") else {
                        STATS[S_FAILED].fetch_add(1, Relaxed);
                        return false;
                    };
                    p.chunks.push(Chunk {
                        ring,
                        data,
                        size,
                        used: 0,
                        value: 0,
                    });
                    STATS[S_CHUNKS].fetch_add(1, Relaxed);
                    p.chunks.len() - 1
                }
            };
            p.chunks[c].used = 0;
            p.open.push(c);
            c
        }
    };
    let ch = &mut p.chunks[chunk];
    let at = ch.used;
    ch.used += len64;
    // SAFETY: inside the chunk's mapping (room checked above). Title memory
    // is read as the old way reads it into a copy's CPU side.
    unsafe {
        crate::host::copy_mapped(ch.data.add(at as usize), src as *const u8, len, false);
    }
    p.jobs.push(Job {
        chunk,
        at,
        dst: dst.clone(),
        dst_at,
        len: len64,
    });
    STATS[S_STAGED].fetch_add(1, Relaxed);
    STATS[S_STAGED_BYTES].fetch_add(len64, Relaxed);
    STAGED_EVER.fetch_add(len64, Relaxed);
    STATS[S_STAGE_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    true
}

/// victory-submit, ahead of a submission's lists on the direct queue (from
/// `crate::c4table::flush`, after the table is up to date): every
/// registered range's title bytes go to its tiles.
pub(crate) fn push(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    // What goes of the registered ranges: (title address, buffer, offset,
    // bytes), whole the first time, then the pages marked.
    let mut work: Vec<(u64, ID3D12Resource, u64, u64)> = Vec::new();
    if on() {
        let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        for (&start, r) in ranges.iter_mut() {
            let marked = std::mem::take(&mut r.marked);
            if std::mem::take(&mut r.whole) {
                work.push((start, r.buffer.clone(), 0, r.len));
                continue;
            }
            let mut it = marked.into_iter().peekable();
            while let Some(first) = it.next() {
                let mut last = first;
                while it.peek() == Some(&(last + 1)) {
                    last += 1;
                    it.next();
                }
                let off = first * TILE;
                let n = ((last + 1) * TILE).min(r.len) - off;
                work.push((start + off, r.buffer.clone(), off, n));
            }
        }
    }
    let mut guard = PUSH.lock().unwrap_or_else(|e| e.into_inner());
    let staged = guard.as_ref().is_some_and(|p| !p.jobs.is_empty());
    if work.is_empty() && !staged {
        return;
    }
    let started = std::time::Instant::now();
    // At least a byte: a slot for staged jobs alone.
    let total: u64 = work.iter().map(|w| w.3).sum::<u64>().max(1);
    if guard.is_none() {
        *guard = Push::made(device);
    }
    let Some(p) = guard.as_mut() else {
        STATS[S_FAILED].fetch_add(1, Relaxed);
        return;
    };
    // SAFETY: a plain query.
    let done = unsafe { p.fence.GetCompletedValue() };
    let slot = match p
        .slots
        .iter()
        .position(|s| s.value <= done && s.size >= total)
    {
        Some(i) => i,
        None => {
            let size = total.div_ceil(16 << 20) * (16 << 20);
            let Some(s) = slot(device, size) else {
                STATS[S_FAILED].fetch_add(1, Relaxed);
                return;
            };
            // Slots too small for today's ranges, and done, go.
            p.slots.retain(|s| s.size >= total || s.value > done);
            p.slots.push(s);
            STATS[S_SLOTS].fetch_add(1, Relaxed);
            p.slots.len() - 1
        }
    };
    let s = &mut p.slots[slot];
    s.held.clear();
    // SAFETY: the slot's allocator is past its last push (its fence value
    // is done); the list is ours.
    if unsafe {
        s.allocator
            .Reset()
            .and_then(|()| s.list.Reset(&s.allocator, None))
    }
    .is_err()
    {
        STATS[S_FAILED].fetch_add(1, Relaxed);
        return;
    }
    let mut at = 0u64;
    let mut sent = 0u64;
    for (title, buffer, off, n) in work {
        // SAFETY: inside the slot's mapping (`total <= size`).
        let into = unsafe { std::slice::from_raw_parts_mut(s.data.add(at as usize), n as usize) };
        // A page the title unmapped fails the read: it is marked again.
        if !crate::host::read_into(title as *const u8, into) {
            STATS[S_UNREAD].fetch_add(1, Relaxed);
            mark(title, n);
            continue;
        }
        // SAFETY: an open list; the range's buffer and the ring live
        // (the ring until the fence passes this push).
        unsafe { s.list.CopyBufferRegion(&buffer, off, &s.ring, at, n) };
        s.held.push(buffer);
        at += n;
        sent += n;
    }
    // R1's staged bytes, from their chunks.
    let jobs = std::mem::take(&mut p.jobs);
    let mut staged_bytes = 0;
    for j in &jobs {
        // SAFETY: an open list; the chunk lives (until the fence passes
        // this push) and so does the destination (held by the slot).
        unsafe {
            s.list
                .CopyBufferRegion(&j.dst, j.dst_at, &p.chunks[j.chunk].ring, j.at, j.len)
        };
        staged_bytes += j.len;
    }
    s.held.extend(jobs.into_iter().map(|j| j.dst));
    // What went to the tiles through the range's buffer is seen through
    // the table.
    crate::c4read::alias_barrier(&s.list);
    // SAFETY: a recording list of ours.
    if unsafe { s.list.Close() }.is_err() {
        STATS[S_FAILED].fetch_add(1, Relaxed);
        return;
    }
    p.value += 1;
    s.value = p.value;
    for c in std::mem::take(&mut p.open) {
        p.chunks[c].value = p.value;
    }
    let list: Option<ID3D12CommandList> = windows::core::Interface::cast(&s.list).ok();
    // SAFETY: a closed list; the fence is ours.
    unsafe {
        queue.ExecuteCommandLists(&[list]);
        let _ = queue.Signal(&p.fence, p.value);
    }
    STATS[S_PUSHES].fetch_add(1, Relaxed);
    STATS[S_BYTES].fetch_add(sent, Relaxed);
    STATS[S_PUSHED_STAGED].fetch_add(staged_bytes, Relaxed);
    STATS[S_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

/// A mapped upload buffer of `size` bytes.
fn upload(
    device: &ID3D12Device,
    size: u64,
    name: &'static str,
) -> Option<(ID3D12Resource, *mut u8)> {
    let mut ring: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: plain creation and mapping of an upload buffer.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut ring,
            )
            .ok()?;
        let ring = ring?;
        ring.Map(0, None, Some(&mut data)).ok()?;
        crate::host::name(&ring, || name.into());
        Some((ring, data.cast()))
    }
}

fn slot(device: &ID3D12Device, size: u64) -> Option<Slot> {
    let (ring, data) = upload(device, size, "R1 push ring")?;
    // SAFETY: a list of ours.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .ok()?;
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .ok()?;
        list.Close().ok()?;
        Some(Slot {
            ring,
            data,
            size,
            allocator,
            list,
            value: 0,
            held: Vec::new(),
        })
    }
}

const S_REGISTERED: usize = 0;
const S_UNREGISTERED: usize = 1;
const S_REFUSED: usize = 2;
const S_TWICE: usize = 3;
const S_PUSHES: usize = 4;
const S_BYTES: usize = 5;
const S_US: usize = 6;
const S_UNREAD: usize = 7;
const S_FAILED: usize = 8;
const S_SLOTS: usize = 9;
const S_STAGED: usize = 10;
const S_STAGED_BYTES: usize = 11;
const S_STAGE_NS: usize = 12;
const S_PUSHED_STAGED: usize = 13;
const S_CHUNKS: usize = 14;
const S_MARKS: usize = 15;
const S_MARK_MISSED: usize = 16;
static STATS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
/// Bytes staged since the start (tests).
pub(crate) static STAGED_EVER: AtomicU64 = AtomicU64::new(0);

/// The frame line.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c: Vec<u64> = (0..STATS.len())
        .map(|i| STATS[i].swap(0, Relaxed))
        .collect();
    let moves: Vec<u64> = crate::shadow::R1_MOVES
        .iter()
        .map(|m| m.swap(0, Relaxed))
        .collect();
    if c[S_STAGED] > 0 || c[S_PUSHED_STAGED] > 0 || moves.iter().any(|&m| m > 0) {
        tracing::info!(
            "R1 per frame (VICTORY_R1): {:.0} stretches staged, {:.1} MB, {:.2} ms reading them in (summed over threads); {:.1} MB pushed;              of them unwatched copies (asking refused, whole every refresh) {:.0} refreshes, {:.1} MB;              since the last line: {} copies went into R1, {} left it, {:.1} MB copied whole to bring CPU sides back; {} chunks made",
            c[S_STAGED] as f64 / frames,
            c[S_STAGED_BYTES] as f64 / frames / 1048576.0,
            c[S_STAGE_NS] as f64 / frames / 1e6,
            c[S_PUSHED_STAGED] as f64 / frames / 1048576.0,
            moves[3] as f64 / frames,
            moves[4] as f64 / frames / 1048576.0,
            moves[0],
            moves[1],
            moves[2] as f64 / 1048576.0,
            c[S_CHUNKS],
        );
    }
    if !on() {
        return;
    }
    let (held, bytes, by_class) = {
        let r = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let descriptors = r.values().filter(|x| x.class == Class::Descriptors).count();
        (r.len(), r.values().map(|x| x.len).sum::<u64>(), descriptors)
    };
    tracing::info!(
        "R1 push per frame: {:.1} pushes, {:.1} MB sent, {:.2} ms on victory-submit; ranges registered {} ({:.1} MB; {} descriptor heaps), \
         since the last line: {} registered, {} unregistered, {} refused, {} twice, {} reads failed, {} failures, {} ring slots made; \
         {:.0} marks a frame ({:.0} missed every range)",
        c[S_PUSHES] as f64 / frames,
        c[S_BYTES] as f64 / frames / 1048576.0,
        c[S_US] as f64 / frames / 1000.0,
        held,
        bytes as f64 / 1048576.0,
        by_class,
        c[S_REGISTERED],
        c[S_UNREGISTERED],
        c[S_REFUSED],
        c[S_TWICE],
        c[S_UNREAD],
        c[S_FAILED],
        c[S_SLOTS],
        c[S_MARKS] as f64 / frames,
        c[S_MARK_MISSED] as f64 / frames,
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::card_compare_tests::Gpu;

    /// A registered range is pushed whole at each flush and reads through
    /// the table at its title address; a write lands at the next push;
    /// unregistered, it is no longer covered. From the table's test, on
    /// its device (the table and C4-3's pool are made once, on the first).
    pub(crate) fn registered_ranges_are_pushed_into_the_table(gpu: &mut Gpu) {
        let gpu = &mut *gpu;
        crate::c4table::FORCE.store(true, Relaxed);
        crate::c4read::FORCE.store(1, Relaxed);
        FORCE.store(1, Relaxed);
        let device = gpu.device.clone();
        let queue = gpu.queue().clone();
        // Title-like memory of ours: 2 pages on a 64 KiB line, under 2^37.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a fresh allocation of ours.
        // At a chosen address under 2^37 (the process's own picks may be
        // anywhere up to 2^47).
        let mem = (0..64u64)
            .map(|k| (1u64 << 34) + k * (1 << 30))
            .find_map(|at| {
                // SAFETY: a fresh allocation of ours where the range is free.
                let p = unsafe {
                    VirtualAlloc(
                        at as *const _,
                        (2 * TILE) as usize,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    )
                };
                (!p.is_null()).then_some(p)
            })
            .unwrap_or(std::ptr::null_mut())
            .cast::<u32>();
        assert!(!mem.is_null());
        let start = mem as u64;
        if start + 2 * TILE > crate::c4table::SPAN {
            println!("c4push test: memory above the table; skipped");
            // SAFETY: ours.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
            return;
        }
        let words = (2 * TILE / 4) as usize;
        // SAFETY: ours, `words` long.
        let w = unsafe { std::slice::from_raw_parts_mut(mem, words) };
        for (k, x) in w.iter_mut().enumerate() {
            *x = 0xD000_0000 | k as u32;
        }
        assert_eq!(gpu_va(start, 8), None, "nothing registered yet");
        register_on(&device, &queue, start, 2 * TILE, Class::Descriptors);
        let va = gpu_va(start, 2 * TILE).expect("registered: covered");
        crate::c4table::flush(&device, &queue);
        push(&device, &queue);
        let reader = crate::c4table::variants::shader_reader(&gpu);
        let sink = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 256);
        let sink_back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 256);
        let read = |gpu: &mut Gpu, va: u64| -> u32 {
            let (root, pso) = (reader.0.clone(), reader.1.clone());
            let (s, sb) = (sink.clone(), sink_back.clone());
            // SAFETY: a recording list; everything it names lives.
            gpu.run(move |l| unsafe {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootShaderResourceView(0, va);
                l.SetComputeRootUnorderedAccessView(1, s.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                crate::c4table::variants::to_copy_source(l, &s);
                l.CopyBufferRegion(&sb, 0, &s, 0, 256);
            });
            let mut m = std::ptr::null_mut();
            // SAFETY: the read-back's mapping.
            unsafe {
                sink_back.Map(0, None, Some(&mut m)).unwrap();
                let v = *m.cast::<u32>();
                sink_back.Unmap(0, None);
                v
            }
        };
        let last = words - 1;
        assert_eq!(read(gpu, va), 0xD000_0000, "the first dword, pushed");
        assert_eq!(
            read(gpu, va + 4 * last as u64),
            0xD000_0000 | last as u32,
            "the last dword of the second page, pushed"
        );
        let (fence, value) = pushed_fence().expect("a push was signalled");
        assert!(value >= 1);
        // SAFETY: a plain query.
        assert!(unsafe { fence.GetCompletedValue() } >= value);
        // A title write lands at the next push once marked; unmarked, it
        // does not go (dirty-only after the first, whole push).
        w[(TILE / 4) as usize + 3] = 0x0123_4567;
        w[5] = 0x0765_4321;
        assert_ne!(
            read(gpu, va + TILE + 12),
            0x0123_4567,
            "not before the push"
        );
        mark(start + TILE + 12, 4);
        crate::c4table::flush(&device, &queue);
        push(&device, &queue);
        assert_eq!(
            read(gpu, va + TILE + 12),
            0x0123_4567,
            "marked: after the push"
        );
        assert_eq!(read(gpu, va + 20), 0xD000_0005, "unmarked: not pushed");
        mark(start + 20, 4);
        crate::c4table::flush(&device, &queue);
        push(&device, &queue);
        assert_eq!(read(gpu, va + 20), 0x0765_4321, "marked later: pushed");
        // Partly outside: not covered.
        assert_eq!(gpu_va(start + TILE, 2 * TILE), None, "past the range");
        unregister(start, 2 * TILE);
        assert_eq!(gpu_va(start, 8), None, "unregistered");
        crate::c4table::flush(&device, &queue);
        // SAFETY: a plain query; ours.
        unsafe {
            assert!(device.GetDeviceRemovedReason().is_ok());
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
        FORCE.store(0, Relaxed);
    }
}
