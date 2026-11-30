//! C4-3 (`inplace/C4-3.md`): the first reader. With `VICTORY_C4_READ=1`
//! (launch time; needs the table, `VICTORY_C4_TABLE=1`), a host copy in the
//! card's memory whose title range starts on a 64 KiB line gets, in place of
//! its committed buffer, a reserved buffer on 64 KiB tiles of our own heaps;
//! the table (`crate::c4table`) maps the same tiles at the copy's title pages.
//! The bytes are one memory seen at two addresses. Everything that uses the
//! copy's buffer and offsets (views, copies, the card's sends and merges)
//! stays as it was, at offsets under 1 GiB (no 4 GiB copy limit,
//! C4-PROBE.md); only the copy's GPU addresses (`Shadow::gpu`: root views,
//! constant buffers and vertex or index buffers by address) are the table's
//! (title address = table offset) while `VICTORY_C4_READ_VA` is on
//! (`toggled!`, on: the in-run A/B reads both ways, the same bytes).
//!
//! - A copy is made and mapped on the thread that makes the copy, straight
//!   on the queue (it precedes, in the queue's order, the submission that
//!   first uses it): ~115 us a copy (`c4_per_copy_cost`), kept off
//!   victory-submit.
//! - The table's mappings are batched at victory-submit's flush.
//! - A copy whose title tiles another copy holds in the table already (bytes
//!   that overlap) keeps its own tiles but stays out of the table: its
//!   addresses stay its own buffer's.
//! - A copy let go: its table tiles are nulled at the next flush; its heap
//!   tiles and buffer wait until the card finished the submission after it,
//!   then the tiles go back to the pool and the buffer is let go on a thread
//!   of its own (~73 us each).
//!
//! shortcut: heaps (64 MiB, or one for a copy bigger than that) are kept once
//! made, not let go when empty: VRAM stays at the most tiles held at once.
//! shortcut: tiles a copy gets from the pool are not cleared (a committed
//! buffer's start zeroed): the card's sides only ever read what a refresh
//! sent, as before.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::c4table::{SPAN, TILE};

/// Tiles in one of the pool's heaps (64 MiB).
const HEAP_TILES: u32 = 1024;

/// Tests: 0 as the environment says, 1 on, 2 off.
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `VICTORY_C4_READ=1` with the table.
pub(crate) fn on() -> bool {
    if !crate::c4table::on() {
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
        // On by default (stage 3's landing, runs 824-830); `=0` turns it off.
        let on = !std::env::var_os("VICTORY_C4_READ").is_some_and(|v| v == "0");
        if on {
            tracing::info!(
                "C4-3 first reader on (VICTORY_C4_READ, =0 off): copies in the card's memory on tiles the page table maps; their GPU addresses the table's while VICTORY_C4_READ_VA is on"
            );
        }
        on
    })
}

fn read_va() -> bool {
    crate::toggled!("VICTORY_C4_READ_VA", on)
}

struct PoolHeap {
    /// None once let go (all its tiles free, the card done with them): the
    /// slot is reused by the next heap made.
    heap: Option<ID3D12Heap>,
    /// A buffer placed over all of the heap (S3.1's pushes), made on first
    /// use.
    whole: Option<ID3D12Resource>,
    tiles: u32,
    /// Free runs of tiles (first, count), in order and apart.
    free: Vec<(u32, u32)>,
}

impl PoolHeap {
    fn free_tiles(&self) -> u32 {
        self.free.iter().map(|r| r.1).sum()
    }

    /// `n` tiles: the first run that holds them all, else runs in order.
    fn take(&mut self, n: u32) -> Vec<(u32, u32)> {
        if let Some(i) = self.free.iter().position(|r| r.1 >= n) {
            let (first, count) = self.free[i];
            if count == n {
                self.free.remove(i);
            } else {
                self.free[i] = (first + n, count - n);
            }
            return vec![(first, n)];
        }
        let mut runs = Vec::new();
        let mut left = n;
        while left > 0 {
            let (first, count) = self.free[0];
            if count <= left {
                self.free.remove(0);
                runs.push((first, count));
                left -= count;
            } else {
                self.free[0] = (first + left, count - left);
                runs.push((first, left));
                left = 0;
            }
        }
        runs
    }

    fn give(&mut self, runs: &[(u32, u32)]) {
        self.free.extend_from_slice(runs);
        self.free.sort_unstable();
        let mut joined: Vec<(u32, u32)> = Vec::with_capacity(self.free.len());
        for &(first, count) in &self.free {
            match joined.last_mut() {
                Some(last) if last.0 + last.1 == first => last.1 += count,
                _ => joined.push((first, count)),
            }
        }
        self.free = joined;
    }
}

/// The heaps' tiles. Locked alone (never with another lock of this module).
static POOL: Mutex<Vec<PoolHeap>> = Mutex::new(Vec::new());

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PoolHeap {}

/// `n` tiles of one heap: the heap's index and its runs.
fn allocate(device: &ID3D12Device, n: u32) -> Option<(u32, ID3D12Heap, Vec<(u32, u32)>)> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if n <= HEAP_TILES
        && let Some(i) = pool
            .iter()
            .position(|h| h.heap.is_some() && h.tiles == HEAP_TILES && h.free_tiles() >= n)
    {
        let runs = pool[i].take(n);
        return Some((i as u32, pool[i].heap.clone()?, runs));
    }
    let tiles = n.max(HEAP_TILES);
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe {
        device.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: u64::from(tiles) * TILE,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            },
            &mut heap,
        )
    };
    let heap = match (made, heap) {
        (Ok(()), Some(heap)) => heap,
        (made, _) => {
            tracing::warn!(?made, tiles, "C4-3: a heap for copies' tiles not made");
            return None;
        }
    };
    crate::host::name(&heap, || format!("C4-3 tiles ({tiles})"));
    STATS[S_HEAP_TILES].fetch_add(u64::from(tiles), Relaxed);
    let mut h = PoolHeap {
        heap: Some(heap.clone()),
        whole: None,
        tiles,
        free: vec![(0, tiles)],
    };
    let runs = h.take(n);
    let at = match pool.iter().position(|h| h.heap.is_none()) {
        Some(i) => {
            pool[i] = h;
            i
        }
        None => {
            pool.push(h);
            pool.len() - 1
        }
    };
    Some((at as u32, heap, runs))
}

/// Lets go of heaps whose tiles are all free (the card is done with them:
/// tiles come back only after it is), keeping one empty heap of the usual
/// size for the next tiles.
fn let_go_empty(pool: &mut [PoolHeap]) {
    let mut kept_one = false;
    for h in pool.iter_mut() {
        if h.heap.is_none() || h.free_tiles() != h.tiles {
            continue;
        }
        if !kept_one && h.tiles == HEAP_TILES {
            kept_one = true;
            continue;
        }
        h.heap = None;
        h.whole = None;
        h.free.clear();
        STATS[S_HEAP_TILES].fetch_sub(u64::from(h.tiles), Relaxed);
        STATS[S_HEAPS_GONE].fetch_add(1, Relaxed);
    }
}

/// The pool's free tiles (tests).
#[cfg(test)]
pub(crate) fn pool_free() -> u64 {
    POOL.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|h| u64::from(h.free_tiles()))
        .sum()
}

/// Title tiles held in the table: first tile, count.
static OWNED: Mutex<BTreeMap<u32, u32>> = Mutex::new(BTreeMap::new());

/// The table's GPU address of title memory `[address, address + len)` if
/// every page of it is held in the table by a copy on tiles of ours
/// (`crate::c4push::gpu_va`), whatever `VICTORY_C4_READ_VA` says. A range
/// across a 4 GiB line (two of the table's parts) has no one address: none
/// (counted).
pub(crate) fn table_covers(address: u64, len: u64) -> Option<u64> {
    if !on() {
        return None;
    }
    let end = address.checked_add(len.max(1))?;
    if end > SPAN {
        return None;
    }
    let va = crate::c4table::part_va(address)?;
    if !crate::c4table::one_part(address, len) {
        STATS[S_COVERS_ACROSS].fetch_add(1, Relaxed);
        return None;
    }
    let (mut t, last) = ((address / TILE) as u32, end.div_ceil(TILE) as u32);
    let owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    while t < last {
        let (&first, &n) = owned.range(..=t).next_back()?;
        if first + n <= t {
            return None;
        }
        t = first + n;
    }
    Some(va)
}

/// Diagnostics (`crate::r1probe`): the title tiles held in the table now
/// (first tile = title address / 64 KiB, count).
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_tiles() -> Vec<(u32, u32)> {
    OWNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&f, &c)| (f, c))
        .collect()
}

/// Whether `[first, first + n)` is free in the table; if so it is taken.
fn own(first: u32, n: u32) -> bool {
    let mut owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    let end = first + n;
    if owned
        .range(..end)
        .next_back()
        .is_some_and(|(&f, &c)| f + c > first)
    {
        return false;
    }
    owned.insert(first, n);
    true
}

/// S3.1 (`crate::s31`): title tile `t` alone, if no copy holds it.
pub(crate) fn own_tile(t: u32) -> bool {
    own(t, 1)
}

/// S3.1: title tile `t`, taken with [`own_tile`], is let go.
pub(crate) fn disown_tile(t: u32) {
    let mut owned = OWNED.lock().unwrap_or_else(|e| e.into_inner());
    if owned.get(&t) == Some(&1) {
        owned.remove(&t);
    }
}

/// S3.1: title tile `t` maps to the pool's tile (heap index, tile) at the
/// next flush, or to nothing.
pub(crate) fn queue_map(t: u32, to: Option<(u32, u32)>) {
    queue_change(t, 1, to.map(|(heap, tile)| (heap, vec![(tile, 1)])));
}

/// Title tiles `[first, first + n)` map to heap `to.0`'s runs `to.1` (`n`
/// tiles in all, in order), or to nothing, at the next flush: queued cut
/// at the table's parts, so that each change is of one part.
fn queue_change(first: u32, n: u32, to: Option<(u32, Vec<(u32, u32)>)>) {
    // Stage 2a's held pages: as the table will be after this flush.
    crate::record_windows::held_change(first, n, to.is_some());
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if crate::c4table::one_part(u64::from(first) * TILE, u64::from(n) * TILE) {
        pending.push((first, n, to));
        return;
    }
    for (_, _, count, before) in crate::c4table::pieces(first, n) {
        let runs = to
            .as_ref()
            .map(|(heap, runs)| (*heap, runs_slice(runs, before, count)));
        pending.push((first + before, count, runs));
    }
}

/// Tiles `[skip, skip + n)` of `runs` (runs of a heap's tiles, in order) as
/// runs.
fn runs_slice(runs: &[(u32, u32)], skip: u32, n: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let (mut skip, mut left) = (skip, n);
    for &(first, count) in runs {
        if left == 0 {
            break;
        }
        if skip >= count {
            skip -= count;
            continue;
        }
        let take = (count - skip).min(left);
        out.push((first + skip, take));
        left -= take;
        skip = 0;
    }
    out
}

/// S3.1: one tile of the pool: the heap's index and the tile in it.
pub(crate) fn one_tile(device: &ID3D12Device) -> Option<(u32, u32)> {
    let (heap, _, runs) = allocate(device, 1)?;
    Some((heap, runs.first()?.0))
}

/// S3.1: a tile from [`one_tile`] goes back once the card is done with it.
pub(crate) fn give_tile_later(heap: u32, tile: u32) {
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Retired(FLUSHES.load(Relaxed), heap, vec![(tile, 1)], None));
}

/// S3.1: a buffer placed over all of pool heap `heap` (its offset: tile ×
/// 64 KiB), made on first use.
pub(crate) fn heap_buffer(device: &ID3D12Device, heap: u32) -> Option<ID3D12Resource> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let h = pool.get_mut(heap as usize)?;
    if let Some(b) = &h.whole {
        return Some(b.clone());
    }
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation over all of our heap.
    unsafe {
        device
            .CreatePlacedResource(
                h.heap.as_ref()?,
                0,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(h.tiles) * TILE,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
    }
    let made = made?;
    crate::host::name(&made, || format!("S3.1 push target over C4-3 heap {heap}"));
    h.whole = Some(made.clone());
    Some(made)
}

/// S3.1: a reserved buffer of `tiles` tiles, none mapped: a copy's own
/// buffer for views and barriers (views on the table itself are refused
/// past 2^32 elements; and one resource for all copies would be one state).
pub(crate) fn reserved_buffer(device: &ID3D12Device, tiles: u32) -> Option<ID3D12Resource> {
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device
            .CreateReservedResource(
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(tiles) * TILE,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
            .ok()?;
    }
    buffer
}

/// S3.1: changes of copies' own buffers not yet applied: the buffer, its
/// tile, and the pool's tile (heap index, tile) or nothing.
type CopyChange = (ID3D12Resource, u32, Option<(u32, u32)>);
struct CopyChanges(Vec<CopyChange>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for CopyChanges {}
static COPY_PENDING: Mutex<CopyChanges> = Mutex::new(CopyChanges(Vec::new()));

/// S3.1: tile `at` of copy buffer `buffer` maps to the pool's tile, or to
/// nothing, at the next flush (ahead of the table's changes).
pub(crate) fn queue_map_on(buffer: &ID3D12Resource, at: u32, to: Option<(u32, u32)>) {
    COPY_PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .push((buffer.clone(), at, to));
}

/// Applies [`queue_map_on`]'s changes: one call per run of one buffer.
fn on_copies(queue: &ID3D12CommandQueue) {
    let changes = std::mem::take(&mut COPY_PENDING.lock().unwrap_or_else(|e| e.into_inner()).0);
    if changes.is_empty() {
        return;
    }
    let heaps: Vec<Option<ID3D12Heap>> = POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|h| h.heap.clone())
        .collect();
    use windows::core::Interface;
    // Runs of one buffer and one kind (null, or one heap), in order.
    let mut i = 0;
    while i < changes.len() {
        let raw = changes[i].0.as_raw();
        let kind = changes[i].2.map(|t| t.0);
        let mut j = i;
        while j < changes.len()
            && changes[j].0.as_raw() == raw
            && changes[j].2.map(|t| t.0) == kind
            && j - i < crate::c4table::PER_CALL
        {
            j += 1;
        }
        let batch = &changes[i..j];
        i = j;
        let heap = match kind {
            Some(h) => match heaps.get(h as usize).and_then(Option::as_ref) {
                Some(heap) => Some(heap),
                None => continue,
            },
            None => None,
        };
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = batch
            .iter()
            .map(|c| D3D12_TILED_RESOURCE_COORDINATE {
                X: c.1,
                Y: 0,
                Z: 0,
                Subresource: 0,
            })
            .collect();
        let sizes = vec![
            D3D12_TILE_REGION_SIZE {
                NumTiles: 1,
                UseBox: false.into(),
                Width: 1,
                Height: 1,
                Depth: 1,
            };
            batch.len()
        ];
        let flag = if kind.is_some() {
            D3D12_TILE_RANGE_FLAG_NONE
        } else {
            D3D12_TILE_RANGE_FLAG_NULL
        };
        let flags = vec![flag; batch.len()];
        let starts: Vec<u32> = batch.iter().map(|c| c.2.map_or(0, |t| t.1)).collect();
        let counts = vec![1u32; batch.len()];
        // SAFETY: arrays of `batch.len()` entries, alive through the call;
        // our buffer and heap.
        unsafe {
            queue.UpdateTileMappings(
                &batch[0].0,
                batch.len() as u32,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                heap,
                batch.len() as u32,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        STATS[S_CALLS].fetch_add(1, Relaxed);
    }
}

/// S3.1: the table's GPU address of title address `address` (in its part;
/// the table made on first use).
pub(crate) fn table_va_of(device: &ID3D12Device, address: u64) -> Option<u64> {
    crate::c4table::table_buffers(device)?;
    crate::c4table::part_va(address)
}

/// S3.1: a copy of title memory `[start, start + len)` refused a place on
/// the table because it crosses a 4 GiB line (no one table address).
pub(crate) fn tabled_across() {
    STATS[S_TABLED_ACROSS].fetch_add(1, Relaxed);
}

/// A table change not yet applied: first title tile, count, and the heap's
/// index and tiles to map there (none: null).
type Change = (u32, u32, Option<(u32, Vec<(u32, u32)>)>);
static PENDING: Mutex<Vec<Change>> = Mutex::new(Vec::new());

/// A copy's tiles and buffer let go, waiting for the card: the flush number
/// it was let go after, the heap's index, its runs, and the buffer.
struct Retired(u64, u32, Vec<(u32, u32)>, Option<ID3D12Resource>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Retired {}
static RETIRED: Mutex<Vec<Retired>> = Mutex::new(Vec::new());

/// Flushes so far (each signals it on `FENCE` before its submission).
static FLUSHES: AtomicU64 = AtomicU64::new(0);

struct Fence(ID3D12Fence);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Fence {}
// SAFETY: as above.
unsafe impl Sync for Fence {}
static FENCE: std::sync::OnceLock<Option<Fence>> = std::sync::OnceLock::new();

/// Buffers to let go, on a thread of their own (held only to be dropped).
struct Gone(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Gone {}
static REAPER: Mutex<Option<std::sync::mpsc::Sender<Vec<Gone>>>> = Mutex::new(None);

fn reap(gone: Vec<Gone>) {
    if gone.is_empty() {
        return;
    }
    let mut r = REAPER.lock().unwrap_or_else(|e| e.into_inner());
    let sender = r.get_or_insert_with(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<Gone>>();
        let spawned = std::thread::Builder::new()
            .name("victory-c4-reaper".into())
            .spawn(move || {
                for batch in rx {
                    let n = batch.len() as u64;
                    let started = std::time::Instant::now();
                    drop(batch);
                    STATS[S_REAP_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                    STATS[S_REAPED].fetch_add(n, Relaxed);
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(%e, "C4-3: no thread to let buffers go on");
        }
        tx
    });
    if let Err(std::sync::mpsc::SendError(back)) = sender.send(gone) {
        // No thread: here, then.
        drop(back);
    }
}

/// What a copy in the card's memory has with C4-3: its tiles, and its place
/// in the table if it has one.
pub(crate) struct Backing {
    heap: u32,
    runs: Vec<(u32, u32)>,
    /// First title tile, if the copy is in the table.
    table_at: Option<u32>,
    /// Whether its tiles lie in one of the table's parts: one table
    /// address for all of it. A copy across a 4 GiB line is in the table
    /// (each tile in its own part) but its addresses stay its own buffer's.
    one_part: bool,
    tiles: u32,
    buffer: ID3D12Resource,
    /// Who asked for it ([`BY_MAKER`]).
    maker: u8,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Backing {}
// SAFETY: as above.
unsafe impl Sync for Backing {}

impl Backing {
    /// Whether the copy holds its title pages in the table.
    pub(crate) fn in_table(&self) -> bool {
        self.table_at.is_some()
    }

    /// The table's address of title address `address` in the copy (in the
    /// part the copy lies in), while shaders read through the table
    /// (`VICTORY_C4_READ_VA`). None for a copy across a 4 GiB line.
    pub(crate) fn table_va(&self, address: u64) -> Option<u64> {
        if self.table_at.is_none() || !self.one_part || !read_va() {
            return None;
        }
        crate::c4table::part_va(address)
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        BY_MAKER[usize::from(self.maker)].fetch_sub(u64::from(self.tiles), Relaxed);
        if let Some(first) = self.table_at {
            OWNED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&first);
            queue_change(first, self.tiles, None);
        }
        STATS[S_GONE].fetch_add(1, Relaxed);
        RETIRED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Retired(
                FLUSHES.load(Relaxed),
                self.heap,
                std::mem::take(&mut self.runs),
                Some(self.buffer.clone()),
            ));
    }
}

/// A buffer of `size` bytes on tiles of ours for the copy of title memory
/// from `start`, in the table if its tiles are free there; `None` if C4-3
/// is off or cannot have it (the caller makes a committed buffer as
/// before).
pub(crate) fn card_buffer(start: u64, size: u64, maker: u8) -> Option<(ID3D12Resource, Backing)> {
    if !on() {
        return None;
    }
    let host = crate::host::host()?;
    let (buffer, mut backing) = card_buffer_on(&host.device, host.queue(), start, size)?;
    // Tagged by who asked for it, for the line's split of the pool.
    BY_MAKER[usize::from(backing.maker)].fetch_sub(u64::from(backing.tiles), Relaxed);
    backing.maker = maker.min(MAKERS as u8 - 1);
    BY_MAKER[usize::from(backing.maker)].fetch_add(u64::from(backing.tiles), Relaxed);
    Some((buffer, backing))
}

/// Who a card copy's tiles are held for: title buffers' copies, windows
/// outside buffers, R1's ranges (and tests).
const MAKERS: usize = 3;
static BY_MAKER: [AtomicU64; MAKERS] = [const { AtomicU64::new(0) }; MAKERS];

/// [`card_buffer`] on a device and its queue.
pub(crate) fn card_buffer_on(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    start: u64,
    size: u64,
) -> Option<(ID3D12Resource, Backing)> {
    if !on() {
        return None;
    }
    if !start.is_multiple_of(TILE) || !size.is_multiple_of(TILE) || size == 0 {
        STATS[S_UNALIGNED].fetch_add(1, Relaxed);
        return None;
    }
    let started = std::time::Instant::now();
    crate::c4table::table_buffers(device)?;
    let n = (size / TILE) as u32;
    let (heap_index, heap, runs) = allocate(device, n)?;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    let made = unsafe {
        device.CreateReservedResource(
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
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    };
    let buffer = match (made, buffer) {
        (Ok(()), Some(b)) => b,
        (made, _) => {
            tracing::warn!(?made, size, "C4-3: a copy's reserved buffer not made");
            POOL.lock().unwrap_or_else(|e| e.into_inner())[heap_index as usize].give(&runs);
            return None;
        }
    };
    // Its own mapping: one region, the runs as ranges.
    let coord = D3D12_TILED_RESOURCE_COORDINATE {
        X: 0,
        Y: 0,
        Z: 0,
        Subresource: 0,
    };
    let region = D3D12_TILE_REGION_SIZE {
        NumTiles: n,
        UseBox: false.into(),
        Width: n,
        Height: 1,
        Depth: 1,
    };
    let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
    let starts: Vec<u32> = runs.iter().map(|r| r.0).collect();
    let counts: Vec<u32> = runs.iter().map(|r| r.1).collect();
    // SAFETY: arrays of `runs.len()` entries, alive through the call; our
    // buffer and heap. On the queue the lists run on, ahead of any
    // submission that uses the copy (made after this returns).
    unsafe {
        queue.UpdateTileMappings(
            &buffer,
            1,
            Some(&raw const coord),
            Some(&raw const region),
            &heap,
            runs.len() as u32,
            Some(flags.as_ptr()),
            Some(starts.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    let first = (start / TILE) as u32;
    let table_at = if start + size > SPAN {
        STATS[S_ABOVE].fetch_add(1, Relaxed);
        None
    } else if own(first, n) {
        queue_change(first, n, Some((heap_index, runs.clone())));
        Some(first)
    } else {
        STATS[S_OVERLAP].fetch_add(1, Relaxed);
        None
    };
    let one_part = crate::c4table::one_part(start, size);
    if table_at.is_some() && !one_part {
        STATS[S_COPY_ACROSS].fetch_add(1, Relaxed);
    }
    STATS[S_MADE].fetch_add(1, Relaxed);
    STATS[S_MADE_TILES].fetch_add(u64::from(n), Relaxed);
    STATS[S_MAKE_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    let backing = Backing {
        heap: heap_index,
        runs,
        table_at,
        one_part,
        tiles: n,
        buffer: buffer.clone(),
        maker: 2,
    };
    BY_MAKER[2].fetch_add(u64::from(n), Relaxed);
    Some((buffer, backing))
}

/// victory-submit, ahead of a submission's lists (from
/// `crate::c4table::flush`): numbers the flush on our fence, gives back
/// the tiles of copies the card is done with, and brings the table up to
/// date.
pub(crate) fn flush(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if !on() {
        return;
    }
    let started = std::time::Instant::now();
    let Some(fence) = FENCE
        .get_or_init(|| {
            // SAFETY: plain creation.
            unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }
                .ok()
                .map(Fence)
        })
        .as_ref()
    else {
        return;
    };
    let number = FLUSHES.fetch_add(1, Relaxed) + 1;
    // SAFETY: our fence, on the queue ahead of this submission: reached once
    // every earlier submission is done.
    let _ = unsafe { queue.Signal(&fence.0, number) };
    // SAFETY: a plain query.
    let done = unsafe { fence.0.GetCompletedValue() };
    // Let go after flush k: lists that may hold the copy run in submissions
    // up to k + 1, done once flush k + 2's number is reached.
    let ready: Vec<Retired> = {
        let mut r = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, wait): (Vec<Retired>, Vec<Retired>) = std::mem::take(&mut *r)
            .into_iter()
            .partition(|x| x.0 + 2 <= done);
        *r = wait;
        STATS[S_WAITING].store(r.len() as u64, Relaxed);
        ready
    };
    if !ready.is_empty() {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::with_capacity(ready.len());
        for Retired(_, heap, runs, buffer) in ready {
            let freed: u32 = runs.iter().map(|r| r.1).sum();
            STATS[S_GONE_TILES].fetch_add(u64::from(freed), Relaxed);
            pool[heap as usize].give(&runs);
            gone.extend(buffer.map(Gone));
        }
        let_go_empty(&mut pool);
        drop(pool);
        reap(gone);
    }
    on_copies(queue);
    let changes = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    if changes.is_empty() {
        STATS[S_FLUSH_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        return;
    }
    let Some(parts) = crate::c4table::table_buffers(device) else {
        return;
    };
    // In order: neighbours of one kind (null, or one heap) in one part go
    // in one call (each change is of one part: `queue_change`).
    let heaps: Vec<Option<ID3D12Heap>> = POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|h| h.heap.clone())
        .collect();
    let part = |c: &Change| crate::c4table::part_of(c.0).0;
    let mut i = 0;
    while i < changes.len() {
        let kind = changes[i].2.as_ref().map(|m| m.0);
        let k = part(&changes[i]);
        let mut j = i;
        while j < changes.len()
            && changes[j].2.as_ref().map(|m| m.0) == kind
            && part(&changes[j]) == k
            && j - i < crate::c4table::PER_CALL
        {
            j += 1;
        }
        let batch = &changes[i..j];
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = batch
            .iter()
            .map(|c| D3D12_TILED_RESOURCE_COORDINATE {
                X: crate::c4table::part_of(c.0).1,
                Y: 0,
                Z: 0,
                Subresource: 0,
            })
            .collect();
        let sizes: Vec<D3D12_TILE_REGION_SIZE> = batch
            .iter()
            .map(|c| D3D12_TILE_REGION_SIZE {
                NumTiles: c.1,
                UseBox: false.into(),
                Width: c.1,
                Height: 1,
                Depth: 1,
            })
            .collect();
        let (flags, starts, counts): (Vec<D3D12_TILE_RANGE_FLAGS>, Vec<u32>, Vec<u32>) = match kind
        {
            None => (
                vec![D3D12_TILE_RANGE_FLAG_NULL; batch.len()],
                vec![0; batch.len()],
                batch.iter().map(|c| c.1).collect(),
            ),
            Some(_) => {
                let runs: Vec<(u32, u32)> = batch
                    .iter()
                    .flat_map(|c| c.2.as_ref().map_or(&[][..], |m| &m.1[..]).iter().copied())
                    .collect();
                (
                    vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()],
                    runs.iter().map(|r| r.0).collect(),
                    runs.iter().map(|r| r.1).collect(),
                )
            }
        };
        let heap = kind.and_then(|h| heaps.get(h as usize).and_then(Option::as_ref));
        // SAFETY: arrays alive through the call (regions: `batch.len()`;
        // ranges: `flags.len()`); our table's part and heap.
        unsafe {
            queue.UpdateTileMappings(
                &parts[k],
                batch.len() as u32,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                heap,
                flags.len() as u32,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        STATS[S_CALLS].fetch_add(1, Relaxed);
        STATS[S_REGIONS].fetch_add(batch.len() as u64, Relaxed);
        i = j;
    }
    STATS[S_FLUSH_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

/// A null aliasing barrier: what went to a copy's tiles through its own
/// buffer is seen through the table, and the other way about. At the ends
/// of the card's send lists and the starts of its compare and copy lists.
pub(crate) fn alias_barrier(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

const S_MADE: usize = 0;
const S_MADE_TILES: usize = 1;
const S_MAKE_US: usize = 2;
const S_GONE: usize = 3;
const S_GONE_TILES: usize = 4;
const S_UNALIGNED: usize = 5;
const S_OVERLAP: usize = 6;
const S_ABOVE: usize = 7;
const S_CALLS: usize = 8;
const S_REGIONS: usize = 9;
const S_FLUSH_US: usize = 10;
const S_REAPED: usize = 11;
const S_REAP_US: usize = 12;
/// Not per frame: now.
const S_WAITING: usize = 13;
/// Not per frame: since the start.
const S_HEAP_TILES: usize = 14;
/// Empty heaps let go.
const S_HEAPS_GONE: usize = 15;
/// Copies in the table across a 4 GiB line (their addresses their own
/// buffer's: no one table address).
const S_COPY_ACROSS: usize = 16;
/// `table_covers` asked of a range across a 4 GiB line (none given).
const S_COVERS_ACROSS: usize = 17;
/// S3.1 copies across a 4 GiB line kept off the table ([`tabled_across`]).
const S_TABLED_ACROSS: usize = 18;
static STATS: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];

/// The frame line.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    crate::r1probe::line(frames);
    #[cfg(feature = "diagnostics")]
    crate::shadow::class_line(frames);
    #[cfg(feature = "diagnostics")]
    crate::hints::line(frames);
    crate::c4push::line(frames);
    if !on() || frames <= 0.0 {
        return;
    }
    let s: Vec<u64> = (0..STATS.len())
        .map(|i| {
            if i == S_WAITING || i == S_HEAP_TILES {
                STATS[i].load(Relaxed)
            } else {
                STATS[i].swap(0, Relaxed)
            }
        })
        .collect();
    let per = |i: usize| s[i] as f64 / frames;
    let owned: u64 = OWNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|&n| u64::from(n))
        .sum();
    let (heaps, free): (usize, u64) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (
            pool.iter().filter(|h| h.heap.is_some()).count(),
            pool.iter().map(|h| u64::from(h.free_tiles())).sum(),
        )
    };
    let mb = |tiles: u64| (tiles * TILE) >> 20;
    tracing::info!(
        "C4-3 first reader per frame: {:.2} copies made ({:.0} tiles, {:.1} us each on the making threads), {:.2} let go ({:.0} tiles back to the pool; {:.2} buffers let go on the reaper, {:.0} us each); not in the table: {:.2} unaligned, {:.2} overlapping, {:.2} above it; across a 4 GiB line: {:.2} copies in the table at their own addresses, {:.1} table ranges refused, {:.2} S3.1 copies kept off; table flush {:.1} calls, {:.0} regions, {:.3} ms; now: {} MB in the table, {} heaps of {} MB with {} MB free (held: S3.1 {} MB, card copies of title buffers {} MB, of windows {} MB, R1's {} MB; {} empty heaps let go), {} copies waiting for the card",
        per(S_MADE),
        per(S_MADE_TILES),
        if s[S_MADE] != 0 {
            s[S_MAKE_US] as f64 / s[S_MADE] as f64
        } else {
            0.0
        },
        per(S_GONE),
        per(S_GONE_TILES),
        per(S_REAPED),
        if s[S_REAPED] != 0 {
            s[S_REAP_US] as f64 / s[S_REAPED] as f64
        } else {
            0.0
        },
        per(S_UNALIGNED),
        per(S_OVERLAP),
        per(S_ABOVE),
        per(S_COPY_ACROSS),
        per(S_COVERS_ACROSS),
        per(S_TABLED_ACROSS),
        per(S_CALLS),
        per(S_REGIONS),
        s[S_FLUSH_US] as f64 / 1000.0 / frames,
        mb(owned),
        heaps,
        mb(s[S_HEAP_TILES]),
        mb(free),
        mb(crate::s31::tiles_live()),
        mb(BY_MAKER[0].load(Relaxed)),
        mb(BY_MAKER[1].load(Relaxed)),
        mb(BY_MAKER[2].load(Relaxed)),
        s[S_HEAPS_GONE],
        s[S_WAITING],
    );
}
