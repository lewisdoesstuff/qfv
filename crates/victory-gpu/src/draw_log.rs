//! Stage 2b-1 piece 3 (`VICTORY_DRAW_LOG=1`, with `VICTORY_RECORD_BUFFERS=1`;
//! gpu/stage2b-design.md §11): what the card reads, said by the card.
//!
//! Each draw or dispatch appends the title heap indices of the records its
//! shaders read through tables (the pipeline's table sites, as the walk
//! knows them) to its list's log; a draw that repeats the one logged before
//! it on the list (same pipeline, same tables) adds nothing. At the end of
//! each submission, on its queue, one compute pass reads those records from
//! the heap's image on the card (pushed at the submission's start: what
//! the lists saw) and lists:
//! - **texture entries used** (`crate::record_textures`; dword 3 at or past
//!   the nulls), once each a submission, by a word per entry holding the
//!   submission that marked it last;
//! - **title pages used** by buffer views (2a's inline address and bytes,
//!   when dword 7 checks), once each a submission, by a bit per 64 KiB page
//!   cleared at the pass's start: stage 3's eviction signal.
//!
//! The lists come back through a read-back buffer once the submission's
//! fence has passed, and go to their users ([`taken`]).
//!
//! shortcut: an indirect draw the card culls (count 0) still marks what its
//! tables hold; such draws are counted ([`ListLog::indirect`]) to say
//! whether the count check is worth it.
//! shortcut: sites a shader picks from the heap by index (bindless) are not
//! logged; pipelines with them are counted.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use victory_shader::emit::RECORD_TEXTURE_NULLS;

/// Whether draws are logged and the pass runs (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DRAW_LOG").is_some_and(|v| v != "0")
            && (victory_shader::emit::record_buffers_on() || crate::record_textures::cards())
    })
}

/// Entries the marks cover (`record_textures::RANGE`).
const ENTRIES: u32 = crate::record_textures::RANGE;
/// Title pages the page bits cover: 40-bit addresses, 64 KiB pages.
const PAGES: u32 = 1 << 24;
/// The most entries and pages one submission lists (more are counted).
const ENTRIES_MOST: u32 = 1 << 16;
const PAGES_MOST: u32 = 1 << 18;
/// A buffer view's pages marked at most (2a's windows are 512 MiB; the
/// rest of a bigger view is not marked, counted).
const VIEW_PAGES_MOST: u32 = 4096;
/// The out buffer: entry count, page count, pages cut, records of ours,
/// records with dword 0 zero, ours with no entry (dword 3 a null), then
/// the lists.
const OUT_HEAD: u32 = 32;
pub(crate) const OUT_BYTES: u64 = (OUT_HEAD + 4 * (ENTRIES_MOST + PAGES_MOST)) as u64;
/// Submissions in flight with a pass of their own; past them a
/// submission goes without (counted).
const SLOTS: usize = 8;

/// The pass. Root: constants (first word, words, epoch), the heap's
/// records, the log, the entry marks, the page bits, the out lists.
pub(crate) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Log : register(b0) {
    uint first;
    uint count;
    uint epoch;
    uint pad;
};
ByteAddressBuffer records : register(t0);
ByteAddressBuffer words : register(t1);
RWByteAddressBuffer marks : register(u0);
RWByteAddressBuffer pages : register(u1);
RWByteAddressBuffer outs : register(u2);
// `victory_shader::emit::record_buffer_check`.
uint check(uint d0, uint d1, uint d2) {
    uint h = d0 + d1 * 0x9E3779B1u + d2 * 0x85EBCA77u;
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    return h ^ (h >> 16);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint at = words.Load((first + id.x) * 4u) * 32u;
    uint4 lo = records.Load4(at);
    uint4 hi = records.Load4(at + 16u);
    if (lo.x != VIEW) {
        if (lo.x == 0u) outs.InterlockedAdd(16, 1u);
        return;
    }
    outs.InterlockedAdd(12, 1u);
    uint e = lo.w;
    if (e < NULLS) outs.InterlockedAdd(20, 1u);
    if (e >= NULLS && e < ENTRIES) {
        uint old;
        marks.InterlockedExchange(e * 4u, epoch, old);
        if (old != epoch) {
            uint n;
            outs.InterlockedAdd(0, 1u, n);
            if (n < ENTRIES_MOST) outs.Store(HEAD + n * 4u, e);
        }
    }
    if (hi.w != check(lo.x, lo.y, lo.z) || hi.z == 0u) return;
    uint top = hi.y & 0xFFu;
    uint end = hi.x + (hi.z - 1u);
    uint carry = end < hi.x ? 1u : 0u;
    uint p = (hi.x >> 16) | (top << 16);
    uint last = (end >> 16) | (((top + carry) & 0xFFu) << 16);
    if (last < p) return;
    if (last - p >= VIEW_PAGES) {
        outs.InterlockedAdd(8, 1u);
        last = p + VIEW_PAGES - 1u;
    }
    [loop]
    for (; p <= last; p++) {
        uint bit = 1u << (p & 31u);
        uint was;
        pages.InterlockedOr((p >> 5) * 4u, bit, was);
        if ((was & bit) == 0u) {
            uint n;
            outs.InterlockedAdd(4, 1u, n);
            if (n < PAGES_MOST) outs.Store(HEAD + ENTRIES_MOST * 4u + n * 4u, p);
        }
    }
}
"#;

/// [`SOURCE`] with its constants filled in.
pub(crate) fn source() -> String {
    let defines = format!(
        "#define VIEW {}u\n#define NULLS {}u\n#define ENTRIES {}u\n#define ENTRIES_MOST {}u\n#define PAGES_MOST {}u\n#define VIEW_PAGES {}u\n#define HEAD {}u\n",
        crate::descriptor::VIEW_TAG,
        RECORD_TEXTURE_NULLS,
        ENTRIES,
        ENTRIES_MOST,
        PAGES_MOST,
        VIEW_PAGES_MOST,
        OUT_HEAD,
    );
    defines + SOURCE
}

/// One list's log since its reset.
#[derive(Default)]
pub(crate) struct ListLog {
    /// Runs of [`ListLog::words`] by the heap image they index: its
    /// records' GPU address and the run's first word.
    segments: Vec<(u64, u32)>,
    words: Vec<u32>,
    /// What the last logged draw was (pipeline and tables, hashed).
    last: u64,
    /// Draws logged, draws that repeated the last, indirect ones logged,
    /// ones whose shaders pick views from the heap by index.
    pub(crate) counts: [u32; 4],
}

impl ListLog {
    pub(crate) fn clear(&mut self) {
        self.segments.clear();
        self.words.clear();
        self.last = 0;
        self.counts = [0; 4];
    }

    /// A draw whose pipeline and tables hash to `key` reads `indices` of
    /// the heap whose records are at `records`. False if it repeated the
    /// last one (nothing added).
    pub(crate) fn draw(&mut self, key: u64, records: u64, indices: &[u32]) -> bool {
        if key == self.last {
            self.counts[1] += 1;
            return false;
        }
        self.last = key;
        self.counts[0] += 1;
        if indices.is_empty() {
            return true;
        }
        if self.segments.last().is_none_or(|s| s.0 != records) {
            self.segments.push((records, self.words.len() as u32));
        }
        self.words.extend_from_slice(indices);
        true
    }

    /// Its runs: (records, words).
    pub(crate) fn runs(&self) -> impl Iterator<Item = (u64, &[u32])> {
        let ends = self
            .segments
            .iter()
            .skip(1)
            .map(|s| s.1 as usize)
            .chain([self.words.len()]);
        self.segments
            .iter()
            .zip(ends)
            .map(|(&(va, start), end)| (va, &self.words[start as usize..end]))
    }
}

/// The pass's objects.
pub(crate) struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    marks: ID3D12Resource,
    pages: ID3D12Resource,
    outs: ID3D12Resource,
    /// Zeros, for clearing the page bits and the out heads.
    zero: ID3D12Resource,
}

// SAFETY: free-threaded D3D12 objects.
unsafe impl Send for Pass {}

fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    size: u64,
) -> windows::core::Result<ID3D12Resource> {
    let (state, flags) = match kind {
        D3D12_HEAP_TYPE_UPLOAD => (D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE),
        D3D12_HEAP_TYPE_READBACK => (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE),
        _ => (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// Bytes of the page bits.
const PAGE_BYTES: u64 = (PAGES / 8) as u64;

impl Pass {
    pub(crate) fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let source = source();
        let (root, pso) =
            crate::card_scatter::compute(device, &source, windows::core::s!("draw log pass"))?;
        let zero = buffer(device, D3D12_HEAP_TYPE_UPLOAD, PAGE_BYTES)?;
        // SAFETY: the buffer's own mapping, `PAGE_BYTES` long.
        unsafe {
            let mut p = std::ptr::null_mut();
            zero.Map(0, None, Some(&mut p))?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, PAGE_BYTES as usize);
            zero.Unmap(0, None);
        }
        Ok(Pass {
            root,
            pso,
            marks: buffer(device, D3D12_HEAP_TYPE_DEFAULT, u64::from(ENTRIES) * 4)?,
            pages: buffer(device, D3D12_HEAP_TYPE_DEFAULT, PAGE_BYTES)?,
            outs: buffer(device, D3D12_HEAP_TYPE_DEFAULT, OUT_BYTES)?,
            zero,
        })
    }

    /// Records the pass over `runs` (records' GPU address, the log's
    /// words there, already in `log` at the given first word) into `list`,
    /// then the out lists' copy into `back` (a read-back buffer of
    /// [`OUT_BYTES`]). `epoch` is not 0 and not the last pass's.
    ///
    /// # Safety
    /// `list` is open; `log` holds the words and lives until the list ran.
    /// The pass's buffers are in the common state (as at a list's start).
    pub(crate) unsafe fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        runs: &[(u64, u32, u32)],
        log: &ID3D12Resource,
        epoch: u32,
        back: &ID3D12Resource,
    ) {
        // SAFETY: as the caller says.
        unsafe {
            list.CopyBufferRegion(&self.pages, 0, &self.zero, 0, PAGE_BYTES);
            list.CopyBufferRegion(&self.outs, 0, &self.zero, 0, u64::from(OUT_HEAD));
            list.ResourceBarrier(&[
                crate::host::transition(
                    &self.pages,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                crate::host::transition(
                    &self.outs,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootShaderResourceView(2, log.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, self.marks.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, self.pages.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(5, self.outs.GetGPUVirtualAddress());
            for &(records, first, count) in runs {
                if count == 0 {
                    continue;
                }
                let constants = [first, count, epoch, 0];
                list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, records);
                list.Dispatch(count.div_ceil(64), 1, 1);
            }
            list.ResourceBarrier(&[crate::host::transition(
                &self.outs,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(back, 0, &self.outs, 0, OUT_BYTES);
        }
    }
}

/// What a pass listed: entries used, pages used, views whose pages were
/// cut, and entries and pages past the lists' room.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Listed {
    pub(crate) entries: Vec<u32>,
    pub(crate) pages: Vec<u32>,
    pub(crate) cut: u32,
    pub(crate) over: [u32; 2],
    /// Records read that were ours, that were zero in dword 0, and ours
    /// with no entry.
    pub(crate) read: [u32; 3],
}

/// The out lists in read-back memory at `data` ([`OUT_BYTES`]).
///
/// # Safety
/// `data` is the mapping of a read-back buffer the pass's copy reached.
pub(crate) unsafe fn listed(data: *const u8) -> Listed {
    // SAFETY: as the caller says; the head and lists lie in OUT_BYTES.
    unsafe {
        let words = data.cast::<u32>();
        let entries = words.read_unaligned();
        let pages = words.add(1).read_unaligned();
        let cut = words.add(2).read_unaligned();
        let list = |at: u32, n: u32| -> Vec<u32> {
            (0..n)
                .map(|i| words.add((at / 4 + i) as usize).read_unaligned())
                .collect()
        };
        Listed {
            entries: list(OUT_HEAD, entries.min(ENTRIES_MOST)),
            pages: list(OUT_HEAD + ENTRIES_MOST * 4, pages.min(PAGES_MOST)),
            cut,
            over: [
                entries.saturating_sub(ENTRIES_MOST),
                pages.saturating_sub(PAGES_MOST),
            ],
            read: [3, 4, 5].map(|k| words.add(k).read_unaligned()),
        }
    }
}

/// A submission's pass in flight: its list, the log's upload buffer, the
/// read-back, and the fence value it ends at once sent.
struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    log: Option<(ID3D12Resource, u64)>,
    back: ID3D12Resource,
    back_data: *const u8,
    /// None: free; Some(None): recorded, not sent; Some(Some(v)): sent,
    /// ends at fence value `v`.
    flight: Option<Option<u64>>,
}

struct Ring {
    pass: Pass,
    slots: Vec<Slot>,
    epoch: u32,
}

// SAFETY: free-threaded D3D12 objects; the mappings are touched only under
// the ring's lock.
unsafe impl Send for Ring {}

static RING: Mutex<Option<Option<Ring>>> = Mutex::new(None);

/// Since the start: passes run, submissions without one (no free slot or
/// no heap image), draws logged, repeats skipped, indirect logged, heap
/// picked; words logged; entries and pages listed; pages cut, lists full;
/// records the pass read that were ours, zero, ours with no entry.
pub(crate) static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

fn ring_make(device: &ID3D12Device) -> windows::core::Result<Ring> {
    let pass = Pass::make(device)?;
    let mut slots = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        // SAFETY: plain object creation.
        let (allocator, list): (ID3D12CommandAllocator, ID3D12GraphicsCommandList) = unsafe {
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            (allocator, list)
        };
        let back = buffer(device, D3D12_HEAP_TYPE_READBACK, OUT_BYTES)?;
        let mut p = std::ptr::null_mut();
        // SAFETY: the read-back buffer's own mapping, kept for its life.
        unsafe { back.Map(0, None, Some(&mut p))? };
        slots.push(Slot {
            allocator,
            list,
            log: None,
            back,
            back_data: p.cast::<u8>().cast_const(),
            flight: None,
        });
    }
    Ok(Ring {
        pass,
        slots,
        epoch: 0,
    })
}

/// The lists of passes whose submission has run (fence `done`), to
/// their users.
fn take_done(ring: &mut Ring, done: u64) {
    for slot in &mut ring.slots {
        let Some(Some(value)) = slot.flight else {
            continue;
        };
        if value > done {
            continue;
        }
        // SAFETY: the copy into it ran (its fence passed); read-back memory
        // stays mapped for the buffer's life.
        let listed = unsafe { listed(slot.back_data) };
        slot.flight = None;
        taken(&listed, value);
    }
}

/// A pass's lists to their users: texture entries to
/// `crate::record_textures`, pages to stage 3's eviction (`s31::card_used`).
fn taken(listed: &Listed, submission: u64) {
    COUNTS[7].fetch_add(listed.entries.len() as u64, Relaxed);
    COUNTS[8].fetch_add(listed.pages.len() as u64, Relaxed);
    COUNTS[9].fetch_add(u64::from(listed.cut), Relaxed);
    COUNTS[10].fetch_add(u64::from(listed.over[0] + listed.over[1]), Relaxed);
    for k in 0..3 {
        COUNTS[11 + k].fetch_add(u64::from(listed.read[k]), Relaxed);
    }
    crate::record_textures::used(&listed.entries, submission);
    crate::s31::card_used(&listed.pages, submission);
}

/// The pass for a submission of `runs`: a closed list to run after them
/// on the same queue, or none (nothing logged, or no room). `done` is the
/// queue fence's completed value. [`sent`] follows once it is signalled.
pub(crate) fn pass(
    device: &ID3D12Device,
    runs: &[&crate::host::HostList],
    done: u64,
) -> Option<ID3D12CommandList> {
    if !on() {
        return None;
    }
    let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = guard
        .get_or_insert_with(|| match ring_make(device) {
            Ok(r) => Some(r),
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_DRAW_LOG: the pass could not be made; off");
                None
            }
        })
        .as_mut()?;
    take_done(ring, done);
    line();
    // The logs, gathered by heap image.
    let mut words: Vec<u32> = Vec::new();
    let mut by_heap: Vec<(u64, u32, u32)> = Vec::new();
    for list in runs {
        let log = list.draw_log();
        for (i, c) in log.counts.iter().enumerate() {
            COUNTS[2 + i].fetch_add(u64::from(*c), Relaxed);
        }
        for (va, w) in log.runs() {
            by_heap.push((va, words.len() as u32, w.len() as u32));
            words.extend_from_slice(w);
        }
    }
    COUNTS[6].fetch_add(words.len() as u64, Relaxed);
    if words.is_empty() {
        return None;
    }
    let Some(slot) = ring.slots.iter_mut().find(|s| s.flight.is_none()) else {
        COUNTS[1].fetch_add(1, Relaxed);
        return None;
    };
    let bytes = (words.len() * 4) as u64;
    if slot.log.as_ref().is_none_or(|l| l.1 < bytes) {
        let size = bytes.next_power_of_two().max(256 << 10);
        slot.log = buffer(device, D3D12_HEAP_TYPE_UPLOAD, size)
            .ok()
            .map(|b| (b, size));
    }
    let (log, _) = slot.log.as_ref()?;
    // SAFETY: the upload buffer's own mapping, at least `bytes` long; no
    // pass reading it is in flight (the slot is free).
    unsafe {
        let mut p = std::ptr::null_mut();
        log.Map(0, None, Some(&mut p)).ok()?;
        std::ptr::copy_nonoverlapping(words.as_ptr(), p.cast::<u32>(), words.len());
        log.Unmap(0, None);
    }
    ring.epoch = ring.epoch.wrapping_add(1).max(1);
    // SAFETY: the slot's allocator is idle (its last pass ran); the
    // pass's buffers decayed to common when that submission ended.
    unsafe {
        slot.allocator.Reset().ok()?;
        slot.list.Reset(&slot.allocator, None).ok()?;
        ring.pass
            .record(&slot.list, &by_heap, log, ring.epoch, &slot.back);
        slot.list.Close().ok()?;
    }
    slot.flight = Some(None);
    COUNTS[0].fetch_add(1, Relaxed);
    slot.list.cast().ok()
}

/// Every ten seconds: the log's and the entries' counts since the start
/// ([`COUNTS`], `record_textures::counts`, `record_textures::USE_COUNTS`).
fn line() {
    static AT_MS: AtomicU64 = AtomicU64::new(0);
    let ms = crate::host::now_ms();
    if ms < AT_MS.load(Relaxed) + 10_000 {
        return;
    }
    AT_MS.store(ms, Relaxed);
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let e = crate::record_textures::counts();
    let u: Vec<u64> = crate::record_textures::USE_COUNTS
        .iter()
        .map(|c| c.load(Relaxed))
        .collect();
    tracing::info!(
        passes = c[0],
        without = c[1],
        draws = c[2],
        repeats = c[3],
        indirect = c[4],
        heap_picked = c[5],
        words = c[6],
        entries_listed = c[7],
        pages_listed = c[8],
        pages_cut = c[9],
        lists_full = c[10],
        read_ours = c[11],
        read_zero = c[12],
        read_ours_no_entry = c[13],
        live = e[0],
        waiting_remap = e[1],
        made = e[2],
        found = e[3],
        retired = e[4],
        refused = e[5],
        not_texture = e[6],
        marked = u[0],
        walked = u[1],
        missed = u[2],
        copies_by_mark = u[3],
        pass_only = u[4],
        hook_only = u[5],
        fill_runs = crate::fill_marks::COUNTS[0].load(Relaxed),
        fill_records = crate::fill_marks::COUNTS[1].load(Relaxed),
        fill_heap_pages_pushed = crate::fill_marks::COUNTS[5].load(Relaxed),
        placed_beside = crate::record_textures::BESIDE.load(Relaxed),
        replaced = crate::record_textures::replaced_counts()[0],
        replaced_retired = crate::record_textures::replaced_counts()[1],
        placed_beside_most = crate::record_textures::BESIDE_MOST.load(Relaxed),
        "VICTORY_DRAW_LOG: since the start"
    );
}

/// The submission with the pass [`pass`] gave last ends at fence `value`.
pub(crate) fn sent(value: u64) {
    if !on() {
        return;
    }
    let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(ring)) = guard.as_mut() else {
        return;
    };
    for slot in &mut ring.slots {
        if slot.flight == Some(None) {
            slot.flight = Some(Some(value));
        }
    }
}
