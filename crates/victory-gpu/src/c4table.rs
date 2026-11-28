//! C4-2a (`inplace/C4-2.md`): one reserved buffer of 2^37 bytes kept in step
//! with the title's mappings, its tile `a >> 16` the title's 64 KiB page at
//! address `a`. Nothing reads it yet: every tracked tile is mapped to one
//! shared 64 KiB dummy tile (aliasing is legal, and costs no VRAM), so the
//! calls, regions, batching, queue order and the driver's page tables are
//! those C4 proper will have, without the VRAM.
//!
//! `VICTORY_C4_TABLE=1` (launch time; off by default) makes the table;
//! `VICTORY_C4_TABLE_LIVE` (`toggled!`, on) lets each submission bring it up
//! to date (off: changes wait). Tracked: the pages of every host copy of
//! title memory (`crate::shadow::Shadow`), counted per tile. Changes come
//! from copies made and dropped, and from the runtime's page changes
//! (`title_memory_remap_counted`); they are only recorded where they happen
//! and applied by victory-submit before a submission's lists run, one
//! `UpdateTileMappings` per 4,096 regions (the probe: 1.85 us a tile
//! batched, 181 us a call for one).
//!
//! Never more than 2^39: on the 5070 Ti a buffer near 2^40 removes the
//! device though the card reports 40 bits (C4-PROBE.md (a)).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// The table's bytes, and the title addresses it can stand for.
pub(crate) const SPAN: u64 = 1 << BITS;
/// The table's size in bits: 2^37 (128 GiB). The title's highest address in
/// run 632 is 2^36.0. Not 2^39: once mapped, the driver's private bytes
/// follow the table's size, not the tiles (`c4_per_copy_cost`: 2^35 +15 MB,
/// 2^37 +58 MB, 2^39 +202 MB for the same 49k tiles; C4-2.md). xmem caps
/// GPU-visible reservations below it while the table is on.
pub const BITS: u32 = 37;
pub(crate) const TILE: u64 = 64 << 10;
/// Regions in one `UpdateTileMappings`.
pub(crate) const PER_CALL: usize = 4096;

/// `VICTORY_C4_TABLE=1`.
pub fn on() -> bool {
    #[cfg(test)]
    if FORCE.load(Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_C4_TABLE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "C4-2a page table on (VICTORY_C4_TABLE=1): one reserved buffer of 2^37 bytes kept in step with title mappings, dummy-backed"
            );
        }
        on
    })
}

fn live() -> bool {
    crate::toggled!("VICTORY_C4_TABLE_LIVE", on)
}

struct Table {
    buffer: ID3D12Resource,
    dummy: ID3D12Heap,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Table {}
// SAFETY: as above.
unsafe impl Sync for Table {}

static TABLE: std::sync::OnceLock<Option<Table>> = std::sync::OnceLock::new();

fn table(device: &ID3D12Device) -> Option<&'static Table> {
    TABLE
        .get_or_init(|| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SPAN,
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
            };
            let started = std::time::Instant::now();
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation, 2^37 (never more than 2^39: see the module).
            let made = unsafe {
                device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
            };
            let mut dummy: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            let heap = unsafe {
                device.CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: TILE,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    },
                    &mut dummy,
                )
            };
            match (made, heap, buffer, dummy) {
                (Ok(()), Ok(()), Some(buffer), Some(dummy)) => {
                    crate::host::name(&buffer, || "C4 page table (2^37)".into());
                    tracing::info!(
                        us = started.elapsed().as_micros() as u64,
                        "C4-2a page table made"
                    );
                    Some(Table { buffer, dummy })
                }
                (made, heap, _, _) => {
                    tracing::warn!(?made, ?heap, "C4-2a page table not made");
                    None
                }
            }
        })
        .as_ref()
}

/// The table's buffer (made on first use), for C4-3 (`crate::c4read`).
pub(crate) fn table_buffer(device: &ID3D12Device) -> Option<&'static ID3D12Resource> {
    table(device).map(|t| &t.buffer)
}

/// Tracked tiles, with how many copies cover each.
static TRACKED: Mutex<BTreeMap<u32, u32>> = Mutex::new(BTreeMap::new());
/// Changes not yet applied: tile, mapped (true) or not.
static PENDING: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());

/// Since the last line: changes queued, applied (after merging), calls,
/// regions, microseconds of the calls, flushes, the largest flush in
/// regions, changes from page changes ignored as untracked, tiles above
/// the table.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Since the start: GPU-visible reservations that found no room under the
/// cap and were made above it (out of the table), their bytes, and those
/// that failed above it too.
static OVER_CAP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// xmem: a reservation found no room under [`BITS`] and was asked again
/// uncapped (`made`: whether that worked). Its range stays out of the table.
pub fn over_cap(size: usize, made: bool) {
    OVER_CAP[0].fetch_add(1, Relaxed);
    OVER_CAP[1].fetch_add(size as u64, Relaxed);
    if !made {
        OVER_CAP[2].fetch_add(1, Relaxed);
    }
    tracing::warn!(
        size,
        made,
        "C4 page table: a GPU-visible reservation found no room under 2^{BITS}; asked again uncapped, it stays out of the table"
    );
}

fn tiles(start: u64, len: u64) -> Option<std::ops::Range<u32>> {
    let end = start.checked_add(len.max(1))?;
    if end > SPAN {
        STATS[8].fetch_add(1, Relaxed);
        return None;
    }
    Some((start / TILE) as u32..end.div_ceil(TILE) as u32)
}

/// A host copy of title memory `[start, start + len)` is made.
pub(crate) fn track(start: u64, len: u64) {
    if !on() || crate::c4read::on() {
        return;
    }
    let Some(range) = tiles(start, len) else {
        return;
    };
    let mut new = Vec::new();
    {
        let mut t = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        for tile in range {
            let n = t.entry(tile).or_insert(0);
            *n += 1;
            if *n == 1 {
                new.push((tile, true));
            }
        }
    }
    queue(new);
}

/// That copy goes.
pub(crate) fn untrack(start: u64, len: u64) {
    if !on() || crate::c4read::on() {
        return;
    }
    let Some(range) = tiles(start, len) else {
        return;
    };
    let mut gone = Vec::new();
    {
        let mut t = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        for tile in range {
            if let Some(n) = t.get_mut(&tile) {
                *n -= 1;
                if *n == 0 {
                    t.remove(&tile);
                    gone.push((tile, false));
                }
            }
        }
    }
    queue(gone);
}

/// The runtime changed `pages` 64 KiB pages at title address `at`: mapped
/// (`mapped`) or unmapped. Tracked tiles there follow.
pub(crate) fn remapped(at: usize, pages: usize, mapped: bool) {
    if !on() || crate::c4read::on() {
        return;
    }
    let Some(range) = tiles(at as u64, (pages as u64) * TILE) else {
        return;
    };
    let changes: Vec<(u32, bool)> = {
        let t = TRACKED.lock().unwrap_or_else(|e| e.into_inner());
        t.range(range.clone())
            .map(|(&tile, _)| (tile, mapped))
            .collect()
    };
    STATS[7].fetch_add((range.len() - changes.len()) as u64, Relaxed);
    queue(changes);
}

fn queue(changes: Vec<(u32, bool)>) {
    if changes.is_empty() {
        return;
    }
    STATS[0].fetch_add(changes.len() as u64, Relaxed);
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(changes);
}

/// Brings the table up to date on `queue`, before a submission's lists run
/// there (victory-submit).
pub(crate) fn flush(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    // C4-3's copies on real tiles: not gated by C4-2a's bit (their table
    // tiles must be there before shaders read through them).
    crate::c4read::flush(device, queue);
    if !on() || !live() {
        return;
    }
    let taken = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    if taken.is_empty() {
        return;
    }
    let Some(table) = table(device) else {
        return;
    };
    // The last change of each tile, in order; then runs of neighbours with
    // the same state.
    let last: BTreeMap<u32, bool> = taken.into_iter().collect();
    STATS[1].fetch_add(last.len() as u64, Relaxed);
    let mut runs: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
    let mut it = last.into_iter().peekable();
    while let Some((first, mapped)) = it.next() {
        let mut n = 1u32;
        while let Some(&(t, m)) = it.peek() {
            if t != first + n || m != mapped {
                break;
            }
            n += 1;
            it.next();
        }
        runs[usize::from(mapped)].push((first, n));
    }
    let started = std::time::Instant::now();
    let mut regions_total = 0;
    for (mapped, runs) in [(false, &runs[0]), (true, &runs[1])] {
        for chunk in runs.chunks(PER_CALL) {
            let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = chunk
                .iter()
                .map(|&(t, _)| D3D12_TILED_RESOURCE_COORDINATE {
                    X: t,
                    Y: 0,
                    Z: 0,
                    Subresource: 0,
                })
                .collect();
            let sizes: Vec<D3D12_TILE_REGION_SIZE> = chunk
                .iter()
                .map(|&(_, n)| D3D12_TILE_REGION_SIZE {
                    NumTiles: n,
                    UseBox: false.into(),
                    Width: n,
                    Height: 1,
                    Depth: 1,
                })
                .collect();
            // One range a region: the dummy tile used for all of the
            // region's tiles, or null.
            let flags = vec![
                if mapped {
                    D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE
                } else {
                    D3D12_TILE_RANGE_FLAG_NULL
                };
                chunk.len()
            ];
            let starts = vec![0u32; chunk.len()];
            let counts: Vec<u32> = chunk.iter().map(|&(_, n)| n).collect();
            // SAFETY: arrays of `chunk.len()` entries, alive through the call;
            // our table and heap.
            unsafe {
                queue.UpdateTileMappings(
                    &table.buffer,
                    chunk.len() as u32,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    if mapped { Some(&table.dummy) } else { None },
                    chunk.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            STATS[2].fetch_add(1, Relaxed);
            regions_total += chunk.len();
        }
    }
    STATS[3].fetch_add(regions_total as u64, Relaxed);
    STATS[4].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    STATS[5].fetch_add(1, Relaxed);
    STATS[6].fetch_max(regions_total as u64, Relaxed);
}

/// The frame line.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    if crate::c4read::on() {
        crate::c4read::line(frames);
        return;
    }
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed));
    let tracked = TRACKED.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    tracing::info!(
        "C4-2a page table per frame: {:.1} flushes, {:.0} changes queued, {:.0} applied, {:.1} UpdateTileMappings calls, {:.0} regions, {:.3} ms of calls; the largest flush {} regions; untracked page changes left {:.0}; above the table {}; reservations over the cap {} ({} MB, {} failed); tracked now {} tiles ({:.0} MB C4 would hold)",
        s[5] as f64 / frames,
        s[0] as f64 / frames,
        s[1] as f64 / frames,
        s[2] as f64 / frames,
        s[3] as f64 / frames,
        s[4] as f64 / 1000.0 / frames,
        s[6],
        s[7] as f64 / frames,
        s[8],
        OVER_CAP[0].load(Relaxed),
        OVER_CAP[1].load(Relaxed) >> 20,
        OVER_CAP[2].load(Relaxed),
        tracked,
        (tracked * TILE) as f64 / 1048576.0
    );
}

#[cfg(test)]
static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card_compare_tests::Gpu;

    /// Tracked tiles read the dummy tile's bytes through the table, a tile
    /// the title unmapped reads zeros, and tiles of a copy that went read
    /// zeros; nothing above 2^39 is taken.
    #[test]
    fn the_table_follows_copies_and_page_changes() {
        // The runtime's word on the calls (with the SDK layers installed).
        if std::env::var_os("C4_TABLE_DEBUG").is_some() {
            let mut debug: Option<ID3D12Debug> = None;
            // SAFETY: plain query; before the device is made.
            unsafe {
                if D3D12GetDebugInterface(&mut debug).is_ok()
                    && let Some(d) = debug
                {
                    d.EnableDebugLayer();
                }
            }
        }
        let Some(mut gpu) = Gpu::new() else {
            return;
        };
        let messages = |device: &ID3D12Device| {
            use windows::core::Interface;
            let Ok(q) = device.cast::<ID3D12InfoQueue>() else {
                return;
            };
            // SAFETY: the queue's own messages, read into buffers we size.
            unsafe {
                for i in 0..q.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = q.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u8; len];
                    let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if q.GetMessage(i, Some(m), &mut len).is_ok() {
                        let text = std::ffi::CStr::from_ptr((*m).pDescription.cast());
                        println!("c4 debug: {}", text.to_string_lossy());
                    }
                }
                q.ClearStoredMessages();
            }
        };
        FORCE.store(true, Relaxed);
        // C4-2a's dummy tracking first: C4-3 off, whatever the environment.
        crate::c4read::FORCE.store(2, Relaxed);
        let device = gpu.device.clone();
        let queue = gpu.queue().clone();
        let table = table(&device).expect("the table");
        // A marker in the dummy tile, through a buffer placed over it.
        let mut over: Option<ID3D12Resource> = None;
        // SAFETY: a buffer over the dummy heap, ours.
        unsafe {
            device
                .CreatePlacedResource(
                    &table.dummy,
                    0,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: TILE,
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
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut over,
                )
                .unwrap();
        }
        let over = over.unwrap();
        let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, TILE);
        let mut p = std::ptr::null_mut();
        // SAFETY: the upload buffer's own mapping.
        unsafe {
            upload.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p.cast::<u8>(), 0xA5, TILE as usize);
        }
        let (o, u) = (over.clone(), upload.clone());
        gpu.run(move |l| unsafe { l.CopyBufferRegion(&o, 0, &u, 0, TILE) });

        let base = 1u64 << 36;
        // Read through a shader: CopyBufferRegion reads zeros from a
        // source offset of 4 GiB or more on this driver (c4_map_variants),
        // while shaders reach the tiles there.
        let shader = super::variants::shader_reader(&gpu);
        let sink = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 256);
        let sink_back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 256);
        let read = |gpu: &mut Gpu| -> [u8; 3] {
            let mut firsts = [0u8; 3];
            for (k, f) in firsts.iter_mut().enumerate() {
                let (root, pso) = (shader.0.clone(), shader.1.clone());
                let (s, sb) = (sink.clone(), sink_back.clone());
                // SAFETY: a plain query.
                let va = unsafe { table.buffer.GetGPUVirtualAddress() } + base + k as u64 * TILE;
                gpu.run(move |l| unsafe {
                    l.SetComputeRootSignature(&root);
                    l.SetPipelineState(&pso);
                    l.SetComputeRootShaderResourceView(0, va);
                    l.SetComputeRootUnorderedAccessView(1, s.GetGPUVirtualAddress());
                    l.Dispatch(1, 1, 1);
                    super::variants::to_copy_source(l, &s);
                    l.CopyBufferRegion(&sb, 0, &s, 0, 256);
                });
                let mut m = std::ptr::null_mut();
                // SAFETY: the read-back's mapping.
                unsafe {
                    sink_back.Map(0, None, Some(&mut m)).unwrap();
                    *f = *m.cast::<u8>();
                    sink_back.Unmap(0, None);
                }
            }
            firsts
        };
        // The marker is in the dummy tile.
        {
            let b1 = gpu.buffer(D3D12_HEAP_TYPE_READBACK, TILE);
            let (b, o) = (b1.clone(), over.clone());
            gpu.run(move |l| unsafe { l.CopyBufferRegion(&b, 0, &o, 0, TILE) });
            let mut r = std::ptr::null_mut();
            // SAFETY: the read-back's mapping.
            let first = unsafe {
                b1.Map(0, None, Some(&mut r)).unwrap();
                *r.cast::<u8>()
            };
            assert_eq!(first, 0xA5, "the dummy tile holds the marker");
        }
        track(base, 3 * TILE);
        let calls = STATS[2].load(Relaxed);
        flush(&device, &queue);
        assert!(STATS[2].load(Relaxed) > calls, "the flush made a call");
        messages(&device);
        assert_eq!(read(&mut gpu), [0xA5; 3], "a copy's tiles are mapped");
        remapped((base + TILE) as usize, 1, false);
        flush(&device, &queue);
        assert_eq!(
            read(&mut gpu),
            [0xA5, 0, 0xA5],
            "an unmapped page reads zeros"
        );
        remapped((base + TILE) as usize, 1, true);
        // An untracked page's change takes nothing.
        remapped((base + 8 * TILE) as usize, 1, true);
        flush(&device, &queue);
        assert_eq!(read(&mut gpu), [0xA5; 3], "mapped again");
        untrack(base, 3 * TILE);
        flush(&device, &queue);
        assert_eq!(read(&mut gpu), [0; 3], "a copy that went: null");
        track(SPAN - TILE, 2 * TILE);
        assert!(
            PENDING.lock().unwrap().is_empty(),
            "nothing above the table"
        );

        // C4-3 (`crate::c4read`): copies on tiles of ours, read through the
        // table, on the same device (the table is made once).
        crate::c4read::FORCE.store(1, Relaxed);
        let at = 1u64 << 35;
        let table_at = |x: u64| unsafe { table.buffer.GetGPUVirtualAddress() } + x;
        let read_one = |gpu: &mut Gpu, va: u64| -> u32 {
            let (root, pso) = (shader.0.clone(), shader.1.clone());
            let (s, sb) = (sink.clone(), sink_back.clone());
            gpu.run(move |l| unsafe {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootShaderResourceView(0, va);
                l.SetComputeRootUnorderedAccessView(1, s.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                super::variants::to_copy_source(l, &s);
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
        let put = |gpu: &mut Gpu, into: &ID3D12Resource, offset: u64, v: u32| {
            let mut p = std::ptr::null_mut();
            // SAFETY: the upload buffer's own mapping.
            unsafe {
                upload.Map(0, None, Some(&mut p)).unwrap();
                *p.cast::<u32>() = v;
            }
            let (b, u) = (into.clone(), upload.clone());
            gpu.run(move |l| unsafe { l.CopyBufferRegion(&b, offset, &u, 0, 4) });
        };
        let (a, a_backing) = crate::c4read::card_buffer_on(&device, &queue, at, 3 * TILE)
            .expect("a copy on tiles of ours");
        let a_byte = at + 2 * TILE + 8;
        put(&mut gpu, &a, 2 * TILE + 8, 0x1234_5678);
        flush(&device, &queue);
        assert_eq!(a_backing.table_va(a_byte), Some(table_at(a_byte)));
        assert_eq!(
            read_one(&mut gpu, table_at(a_byte)),
            0x1234_5678,
            "bytes sent through a copy's buffer read through the table"
        );
        // Bytes that overlap: tiles of its own, out of the table.
        let (b, b_backing) = crate::c4read::card_buffer_on(&device, &queue, at + TILE, 2 * TILE)
            .expect("an overlapping copy on tiles of ours");
        assert_eq!(b_backing.table_va(at + TILE), None, "kept out of the table");
        put(&mut gpu, &b, 8, 0x0bad_0bad);
        flush(&device, &queue);
        // SAFETY: a plain query.
        let b_va = unsafe { b.GetGPUVirtualAddress() };
        assert_eq!(read_one(&mut gpu, b_va + 8), 0x0bad_0bad, "its own buffer");
        assert_ne!(
            read_one(&mut gpu, table_at(at + TILE + 8)),
            0x0bad_0bad,
            "the table keeps the first copy's tiles"
        );
        assert!(
            crate::c4read::card_buffer_on(&device, &queue, at + 0x100, TILE).is_none(),
            "an unaligned start is not for C4-3"
        );
        // Let go: null in the table at the next flush; the tiles back in the
        // pool once the card is past the submission after.
        let free = crate::c4read::pool_free();
        drop(a_backing);
        drop(a);
        flush(&device, &queue);
        assert_eq!(read_one(&mut gpu, table_at(a_byte)), 0, "null once let go");
        for _ in 0..3 {
            gpu.run(|_| {});
            flush(&device, &queue);
        }
        assert_eq!(crate::c4read::pool_free(), free + 3, "the tiles are back");
        // Reused: a new copy takes them.
        let (c, c_backing) =
            crate::c4read::card_buffer_on(&device, &queue, at + 16 * TILE, 3 * TILE)
                .expect("a copy on reused tiles");
        put(&mut gpu, &c, 4, 0x00c0_ffee);
        flush(&device, &queue);
        assert_eq!(
            read_one(&mut gpu, table_at(at + 16 * TILE + 4)),
            0x00c0_ffee
        );
        assert_eq!(crate::c4read::pool_free(), free, "the same tiles again");
        drop((b_backing, b, c_backing, c));
        crate::c4read::FORCE.store(0, Relaxed);

        // SAFETY: a plain query.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
        FORCE.store(false, Relaxed);
    }
}

#[cfg(test)]
mod variants {
    use super::*;
    use crate::card_compare_tests::Gpu;

    fn reserved(device: &ID3D12Device, width: u64) -> ID3D12Resource {
        let mut b: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateReservedResource(
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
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
                    &mut b,
                )
                .unwrap();
        }
        b.unwrap()
    }

    const READ1: &str = r#"
#define RS "SRV(t0), UAV(u0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { dst.Store(0, src.Load(0)); }
"#;

    /// The sink the read shader wrote (unordered access) made a copy
    /// source; without it the copy may read the previous dispatch's value.
    pub(super) fn to_copy_source(l: &ID3D12GraphicsCommandList, sink: &ID3D12Resource) {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: borrowed for the call; not released by us.
                    pResource: unsafe { std::mem::transmute_copy(sink) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        };
        // SAFETY: a recording list; the barrier's resource lives.
        unsafe { l.ResourceBarrier(&[barrier]) };
    }

    pub(super) fn shader_reader(gpu: &Gpu) -> (ID3D12RootSignature, ID3D12PipelineState) {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source lives through the call; the blob's own bytes.
        unsafe {
            D3DCompile(
                READ1.as_ptr().cast(),
                READ1.len(),
                windows::core::s!("c4 read1"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )
            .unwrap();
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, bytes).unwrap();
            let pso: ID3D12PipelineState = gpu
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.GetBufferPointer(),
                        BytecodeLength: code.GetBufferSize(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pso)
        }
    }

    /// Which way of mapping shows a heap tile's bytes through a reserved
    /// buffer (prints; for the table test's failure).
    #[test]
    #[ignore]
    fn c4_map_variants() {
        let Some(mut gpu) = Gpu::new() else {
            return;
        };
        let device = gpu.device.clone();
        let queue = gpu.queue().clone();
        // A heap of 2 tiles with a marker in tile 0 (through a placed buffer).
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 2 * TILE,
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
        let heap = heap.unwrap();
        let mut over: Option<ID3D12Resource> = None;
        // SAFETY: a buffer over the heap.
        unsafe {
            device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 2 * TILE,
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
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut over,
                )
                .unwrap();
        }
        let over = over.unwrap();
        let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, 2 * TILE);
        let mut p = std::ptr::null_mut();
        // SAFETY: the upload mapping.
        unsafe {
            upload.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p.cast::<u8>(), 0xA5, TILE as usize);
            std::ptr::write_bytes(p.cast::<u8>().add(TILE as usize), 0x5A, TILE as usize);
        }
        let (o, u) = (over.clone(), upload.clone());
        gpu.run(move |l| unsafe { l.CopyBufferRegion(&o, 0, &u, 0, 2 * TILE) });
        let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, TILE);
        let first = |gpu: &mut Gpu, res: &ID3D12Resource, at: u64| -> u8 {
            let (b, r) = (back.clone(), res.clone());
            gpu.run(move |l| unsafe { l.CopyBufferRegion(&b, 0, &r, at, TILE) });
            let mut m = std::ptr::null_mut();
            // SAFETY: the read-back's mapping.
            unsafe {
                back.Map(0, None, Some(&mut m)).unwrap();
                let v = *m.cast::<u8>();
                back.Unmap(0, None);
                v
            }
        };
        let shader = shader_reader(&gpu);
        let sink = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 256);
        let sink_back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 256);
        let by_shader = |gpu: &mut Gpu, res: &ID3D12Resource, at: u64| -> u8 {
            let (root, pso) = (shader.0.clone(), shader.1.clone());
            let (s, sb) = (sink.clone(), sink_back.clone());
            // SAFETY: a plain query.
            let va = unsafe { res.GetGPUVirtualAddress() } + at;
            gpu.run(move |l| unsafe {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootShaderResourceView(0, va);
                l.SetComputeRootUnorderedAccessView(1, s.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                to_copy_source(l, &s);
                l.CopyBufferRegion(&sb, 0, &s, 0, 256);
            });
            let mut m = std::ptr::null_mut();
            // SAFETY: the read-back's mapping.
            unsafe {
                sink_back.Map(0, None, Some(&mut m)).unwrap();
                let v = *m.cast::<u8>();
                sink_back.Unmap(0, None);
                v
            }
        };
        for (bits, at_tile) in [
            (39u32, 3u32),
            (39, (1 << 14) - 1),
            (39, 1 << 14),
            (39, (1 << 15) - 1),
            (39, 1 << 15),
            (39, (1 << 16) - 1),
            (39, 1 << 16),
            (39, 1 << 17),
            (39, 1 << 20),
            (39, 1 << 22),
            (36, (1 << 16) - 1),
            (36, 1 << 16),
        ] {
            let res = reserved(&device, 1u64 << bits);
            for (name, flag, count) in [
                ("NONE 1 tile", D3D12_TILE_RANGE_FLAG_NONE, 1u32),
                (
                    "REUSE_SINGLE 1 tile",
                    D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE,
                    1,
                ),
                (
                    "REUSE_SINGLE 3 tiles",
                    D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE,
                    3,
                ),
            ] {
                let coord = D3D12_TILED_RESOURCE_COORDINATE {
                    X: at_tile,
                    Y: 0,
                    Z: 0,
                    Subresource: 0,
                };
                let size = D3D12_TILE_REGION_SIZE {
                    NumTiles: count,
                    UseBox: false.into(),
                    Width: 0,
                    Height: 0,
                    Depth: 0,
                };
                let start = 0u32;
                // SAFETY: one region and one range, alive through the call.
                unsafe {
                    queue.UpdateTileMappings(
                        &res,
                        1,
                        Some(&raw const coord),
                        Some(&raw const size),
                        &heap,
                        1,
                        Some(&raw const flag),
                        Some(&raw const start),
                        Some(&raw const count),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                let at = u64::from(at_tile) * TILE;
                let v: Vec<u8> = (0..count)
                    .map(|k| first(&mut gpu, &res, at + u64::from(k) * TILE))
                    .collect();
                let sh = by_shader(&mut gpu, &res, at);
                println!(
                    "c4 variant: 2^{bits} at tile {at_tile:#x}, {name}: copy read {v:02x?}, shader read {sh:02x} (want a5)"
                );
                // Null again.
                let null = D3D12_TILE_RANGE_FLAG_NULL;
                // SAFETY: as above.
                unsafe {
                    queue.UpdateTileMappings(
                        &res,
                        1,
                        Some(&raw const coord),
                        Some(&raw const size),
                        None,
                        1,
                        Some(&raw const null),
                        Some(&raw const start),
                        Some(&raw const count),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
            }
        }
    }

    /// The process's private bytes.
    fn private_now() -> u64 {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS {
            cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process and a sized structure.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        c.PagefileUsage as u64
    }

    /// C4-3's cost question (`inplace/C4-3.md`): a reserved buffer for each
    /// card copy, mapped onto heap tiles that the table maps too. Times, for
    /// 4,096 copies of in-game sizes, the making of the reserved buffers,
    /// their own mapping (one `UpdateTileMappings` each: one resource a
    /// call), the table's mapping of the same tiles (batched), the queue's
    /// time, private bytes, and the letting go; then checks that a marker
    /// sent through a copy's own buffer reads back through the table.
    #[test]
    #[ignore]
    fn c4_per_copy_cost() {
        let Some(mut gpu) = Gpu::new() else {
            return;
        };
        let device = gpu.device.clone();
        let queue = gpu.queue().clone();
        // 256 MiB; copies alias it round-robin.
        const HEAP_TILES: u32 = 4096;
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: u64::from(HEAP_TILES) * TILE,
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
        let heap = heap.unwrap();
        // C4_PROBE_TABLE_BITS (35-39; 39 by default): the table's size, to
        // see whether its private cost a tile follows the size.
        let bits: u32 = std::env::var("C4_PROBE_TABLE_BITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|b| (35..=39).contains(b))
            .unwrap_or(39);
        let span = 1u64 << bits;
        println!("c4 per-copy: table of 2^{bits}");
        let table = reserved(&device, span);
        // Sizes in tiles: 632 has 3,834 card copies of 2,832 MB (~12 tiles
        // on average). 40% of 1 tile, 40% of 2-16, 20% of 17-64.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const COPIES: usize = 4096;
        let sizes: Vec<u32> = (0..COPIES)
            .map(|_| match next() % 10 {
                0..=3 => 1,
                4..=7 => 2 + (next() % 15) as u32,
                _ => 17 + (next() % 48) as u32,
            })
            .collect();
        let total: u64 = sizes.iter().map(|&n| u64::from(n)).sum();
        // Title addresses: packed from 2^34 with a gap of 0-3 tiles.
        let mut at = (1u64 << 34) / TILE;
        let places: Vec<u32> = sizes
            .iter()
            .map(|&n| {
                let here = at as u32;
                at += u64::from(n) + next() % 4;
                here
            })
            .collect();
        let private0 = private_now();
        // 1. Make the reserved buffers.
        let t = std::time::Instant::now();
        let bufs: Vec<ID3D12Resource> = sizes
            .iter()
            .map(|&n| reserved(&device, u64::from(n) * TILE))
            .collect();
        let made = t.elapsed();
        let private1 = private_now();
        // 2. Map each onto its heap tiles: one call a buffer, one region.
        let mut heap_at = 0u32;
        let firsts: Vec<u32> = sizes
            .iter()
            .map(|&n| {
                if heap_at + n > HEAP_TILES {
                    heap_at = 0;
                }
                let f = heap_at;
                heap_at += n;
                f
            })
            .collect();
        let map_one = |res: &ID3D12Resource, n: u32, first: u32| {
            let coord = D3D12_TILED_RESOURCE_COORDINATE {
                X: 0,
                Y: 0,
                Z: 0,
                Subresource: 0,
            };
            let size = D3D12_TILE_REGION_SIZE {
                NumTiles: n,
                UseBox: false.into(),
                Width: n,
                Height: 1,
                Depth: 1,
            };
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            // SAFETY: one region and one range, alive through the call.
            unsafe {
                queue.UpdateTileMappings(
                    res,
                    1,
                    Some(&raw const coord),
                    Some(&raw const size),
                    &heap,
                    1,
                    Some(&raw const flag),
                    Some(&raw const first),
                    Some(&raw const n),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        };
        let t = std::time::Instant::now();
        for (i, b) in bufs.iter().enumerate() {
            map_one(b, sizes[i], firsts[i]);
        }
        let own_calls = t.elapsed();
        let t = std::time::Instant::now();
        gpu.run(|_| {});
        let own_queue = t.elapsed();
        let private2 = private_now();
        // 3. The table: the same tiles at the title pages, in one call.
        let t = std::time::Instant::now();
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = places
            .iter()
            .map(|&x| D3D12_TILED_RESOURCE_COORDINATE {
                X: x,
                Y: 0,
                Z: 0,
                Subresource: 0,
            })
            .collect();
        let rsizes: Vec<D3D12_TILE_REGION_SIZE> = sizes
            .iter()
            .map(|&n| D3D12_TILE_REGION_SIZE {
                NumTiles: n,
                UseBox: false.into(),
                Width: n,
                Height: 1,
                Depth: 1,
            })
            .collect();
        let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; COPIES];
        // SAFETY: arrays of COPIES entries, alive through the call.
        unsafe {
            queue.UpdateTileMappings(
                &table,
                COPIES as u32,
                Some(coords.as_ptr()),
                Some(rsizes.as_ptr()),
                &heap,
                COPIES as u32,
                Some(flags.as_ptr()),
                Some(firsts.as_ptr()),
                Some(sizes.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        let table_call = t.elapsed();
        let t = std::time::Instant::now();
        gpu.run(|_| {});
        let table_queue = t.elapsed();
        let private3 = private_now();
        // 4. A marker through a copy's own buffer reads back through the
        // table, at title offsets of 2^34 on (>= 4 GiB). One at a time, so
        // round-robin aliasing can't overwrite a marker before it is read.
        let shader = shader_reader(&gpu);
        let sink = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 256);
        let sink_back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 256);
        let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, 256);
        let mut bad = 0;
        for (k, i) in [0usize, 1, 7, 100, 1000, COPIES - 1]
            .into_iter()
            .enumerate()
        {
            let marker = 0x1000_0000u32 + k as u32;
            let mut p = std::ptr::null_mut();
            // SAFETY: the upload mapping.
            unsafe {
                upload.Map(0, None, Some(&mut p)).unwrap();
                *p.cast::<u32>() = marker;
                upload.Unmap(0, None);
            }
            let last_tile = u64::from(sizes[i] - 1);
            let (b, u) = (bufs[i].clone(), upload.clone());
            gpu.run(move |l| unsafe { l.CopyBufferRegion(&b, last_tile * TILE, &u, 0, 4) });
            let (root, pso) = (shader.0.clone(), shader.1.clone());
            let (s, sb) = (sink.clone(), sink_back.clone());
            // SAFETY: a plain query.
            let va =
                unsafe { table.GetGPUVirtualAddress() } + (u64::from(places[i]) + last_tile) * TILE;
            gpu.run(move |l| unsafe {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootShaderResourceView(0, va);
                l.SetComputeRootUnorderedAccessView(1, s.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                to_copy_source(l, &s);
                l.CopyBufferRegion(&sb, 0, &s, 0, 256);
            });
            let mut m = std::ptr::null_mut();
            // SAFETY: the read-back's mapping.
            let got = unsafe {
                sink_back.Map(0, None, Some(&mut m)).unwrap();
                let v = *m.cast::<u32>();
                sink_back.Unmap(0, None);
                v
            };
            if got != marker {
                bad += 1;
                println!("c4 per-copy: copy {i}: table read {got:#x}, want {marker:#x}");
            }
        }
        // 4b. C4-3's pool as in run 638: 44 heaps of 64 MiB, and a
        // reserved buffer on each tile of them in copies of in-game sizes.
        // Private bytes of each part (638/639 settled +0.3-0.7 GB).
        let p_heaps0 = private_now();
        let pool: Vec<ID3D12Heap> = (0..44)
            .map(|_| {
                let mut h: Option<ID3D12Heap> = None;
                // SAFETY: plain creation.
                unsafe {
                    device
                        .CreateHeap(
                            &D3D12_HEAP_DESC {
                                SizeInBytes: 1024 * TILE,
                                Properties: D3D12_HEAP_PROPERTIES {
                                    Type: D3D12_HEAP_TYPE_DEFAULT,
                                    ..Default::default()
                                },
                                Alignment: 0,
                                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                            },
                            &mut h,
                        )
                        .unwrap();
                }
                h.unwrap()
            })
            .collect();
        let p_heaps1 = private_now();
        let mut pooled = Vec::new();
        let (mut heap_i, mut heap_at) = (0usize, 0u32);
        for &n in sizes.iter().take(3900) {
            if heap_at + n > 1024 {
                heap_i += 1;
                heap_at = 0;
            }
            if heap_i >= pool.len() {
                break;
            }
            let b = reserved(&device, u64::from(n) * TILE);
            let coord = D3D12_TILED_RESOURCE_COORDINATE {
                X: 0,
                Y: 0,
                Z: 0,
                Subresource: 0,
            };
            let size = D3D12_TILE_REGION_SIZE {
                NumTiles: n,
                UseBox: false.into(),
                Width: n,
                Height: 1,
                Depth: 1,
            };
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            // SAFETY: one region and range, alive through the call.
            unsafe {
                queue.UpdateTileMappings(
                    &b,
                    1,
                    Some(&raw const coord),
                    Some(&raw const size),
                    &pool[heap_i],
                    1,
                    Some(&raw const flag),
                    Some(&raw const heap_at),
                    Some(&raw const n),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            heap_at += n;
            pooled.push(b);
        }
        gpu.run(|_| {});
        let p_heaps2 = private_now();
        println!(
            "c4 per-copy: 44 heaps of 64 MiB: private +{:.1} MB; {} reserved buffers mapped on them: +{:.1} MB",
            (p_heaps1.saturating_sub(p_heaps0)) as f64 / 1048576.0,
            pooled.len(),
            (p_heaps2.saturating_sub(p_heaps1)) as f64 / 1048576.0
        );
        drop(pooled);
        drop(pool);
        // 4c. The same bytes as committed buffers, as card copies were
        // before C4-3 (`Host::uav_buffer`): 44 of 64 MiB, and 3,725 of the
        // copies' sizes.
        let p_c0 = private_now();
        let big: Vec<ID3D12Resource> = (0..44)
            .map(|_| gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 1024 * TILE))
            .collect();
        let p_c1 = private_now();
        drop(big);
        let p_c2 = private_now();
        let small: Vec<ID3D12Resource> = sizes
            .iter()
            .take(3725)
            .map(|&n| gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, u64::from(n) * TILE))
            .collect();
        let p_c3 = private_now();
        let small_mb: u64 =
            sizes.iter().take(3725).map(|&n| u64::from(n)).sum::<u64>() * TILE >> 20;
        println!(
            "c4 per-copy: committed DEFAULT buffers: 44 of 64 MiB private +{:.1} MB; 3725 of the copies' sizes ({small_mb} MB) +{:.1} MB",
            (p_c1.saturating_sub(p_c0)) as f64 / 1048576.0,
            (p_c3.saturating_sub(p_c2)) as f64 / 1048576.0
        );
        drop(small);
        // 5. Let go.
        let t = std::time::Instant::now();
        drop(bufs);
        let dropped = t.elapsed();
        // 3b. C4-2a's way (run 632): a second table, the same regions all on
        // one dummy tile (REUSE_SINGLE_TILE). Its private cost is what 632
        // could not tell from noise.
        // Only once the real table is let go: a second 2^39 reserved buffer
        // beside it fails to be made on the 5070 Ti.
        drop(table);
        let private3z = private_now();
        let dummy_table = reserved(&device, span);
        let reuse = vec![D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE; COPIES];
        let zeros = vec![0u32; COPIES];
        let private3a = private_now();
        // SAFETY: arrays of COPIES entries, alive through the call.
        unsafe {
            queue.UpdateTileMappings(
                &dummy_table,
                COPIES as u32,
                Some(coords.as_ptr()),
                Some(rsizes.as_ptr()),
                &heap,
                COPIES as u32,
                Some(reuse.as_ptr()),
                Some(zeros.as_ptr()),
                Some(sizes.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        gpu.run(|_| {});
        let private3b = private_now();
        drop(dummy_table);
        let private3c = private_now();
        let us = |d: std::time::Duration| d.as_secs_f64() * 1e6;
        let mb = |b: u64| b as f64 / 1048576.0;
        println!(
            "c4 per-copy cost, {COPIES} copies, {total} tiles ({} MB):\n  \
             reserved buffers made: {:.1} ms ({:.1} us a copy), private +{:.1} MB\n  \
             own mappings: {:.1} ms of calls ({:.1} us a copy), queue {:.1} ms after, private +{:.1} MB\n  \
             table mapping: {:.2} ms in 1 call of {COPIES} regions ({:.2} us a tile), queue {:.1} ms after, private +{:.1} MB\n  \
             the table let go (after the copies): private -{:.1} MB\n  \
             C4-2a's dummy table, the same regions: private +{:.1} MB mapped, -{:.1} MB when let go\n  \
             let go: {:.1} ms ({:.1} us a copy)\n  \
             reads through the table: {} of 6 wrong",
            (total * TILE) >> 20,
            us(made) / 1e3,
            us(made) / COPIES as f64,
            mb(private1.saturating_sub(private0)),
            us(own_calls) / 1e3,
            us(own_calls) / COPIES as f64,
            us(own_queue) / 1e3,
            mb(private2.saturating_sub(private1)),
            us(table_call) / 1e3,
            us(table_call) / total as f64,
            us(table_queue) / 1e3,
            mb(private3.saturating_sub(private2)),
            mb(private3.saturating_sub(private3z)),
            mb(private3b.saturating_sub(private3a)),
            mb(private3b.saturating_sub(private3c)),
            us(dropped) / 1e3,
            us(dropped) / COPIES as f64,
            bad
        );
        assert_eq!(
            bad, 0,
            "a marker sent through a copy's buffer is not where the table reads"
        );
    }
}
