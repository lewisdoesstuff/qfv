//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

/// `$e`, its time added to the S6 survey's `$what` in diagnostics builds
/// (`crate::texture_survey`).
macro_rules! survey {
    ($what:ident, $e:expr) => {{
        #[cfg(feature = "diagnostics")]
        let out = crate::texture_survey::timed(crate::texture_survey::Spent::$what, || $e);
        #[cfg(not(feature = "diagnostics"))]
        let out = $e;
        out
    }};
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    buffer: ID3D12Resource,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// What was last detiled, for `VICTORY_VIDEO_STALE_DIAG` ([`stale`]).
    #[cfg(feature = "diagnostics")]
    seen: Mutex<stale::Seen>,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// The size of the buffer if it came from the pool of spare staging
    /// buffers and goes back to it ([`staging_buffer`]); 0: a buffer of its
    /// own, released when this is dropped.
    pooled: u64,
    /// The levels a detiling wrote (`crate::lod_staging`, levels on demand).
    written: crate::lod_staging::Written,
    /// `VICTORY_TEX_BY_WRITE` (`crate::tex_by_write`): the known-write
    /// number taken at the last refresh (0: none yet), and detilings since
    /// the start.
    by_write: std::sync::atomic::AtomicU64,
    detiles: std::sync::atomic::AtomicU64,
    /// A writer we do not know of changed it: it stays on the asking.
    asks: std::sync::atomic::AtomicBool,
    /// Its memory's physical runs, for the feed (taken on first ask).
    runs: Mutex<Option<Vec<(usize, usize, usize)>>>,
    /// The console description's width, height and format (words 4, 6,
    /// 8), for the lines that name such textures.
    shape: [u32; 3],
}

/// A staging buffer nothing holds: the buffer and where it is mapped.
struct Spare(ID3D12Resource, usize);

// SAFETY: a D3D12 buffer and its mapping, touched by nobody while it is
// spare.
unsafe impl Send for Spare {}

/// Spare staging buffers by size (a power of two), and their bytes in all.
static SPARE: Mutex<(std::collections::BTreeMap<u64, Vec<Spare>>, u64)> =
    Mutex::new((std::collections::BTreeMap::new(), 0));
/// The most bytes kept spare, and the largest buffer that is pooled.
const SPARE_MOST: (u64, u64) = (256 << 20, 8 << 20);
/// Staging buffers taken from the spare ones, and made, since the start.
pub(crate) static SPARE_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether pooled staging buffers made because none of their size was
/// spare are placed in upload heaps of one buffer size each
/// (on unless `VICTORY_STAGING_SLABS=0`: each made alone, a committed
/// buffer). Runs 420 (off) / 425 (on), mission1 with the texture heaps,
/// same exe: p90 164 -> 136 ms, share over 125 ms 13.9 -> 11.3 %, wall
/// 88.6 -> 78.3 ms, no hang.
///
/// Why (Nsight Systems, run 383, mission1): in the long frames our threads
/// wait in the kernel inside D3D12 creation and release. Letting go of
/// staging buffers kept victory-submit 117 ms of a 305 ms frame in kernel
/// waits, and victory-late-wait 73 to 160 ms; each committed buffer is an
/// allocation of the graphics kernel's to make and to free. A buffer placed
/// in a heap that is already there takes none (from ccs03 50066a81 and
/// 1a2d1804, `VICTORY_STAGING_SLABS`).
pub(crate) fn slabs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_STAGING_SLABS").is_none_or(|v| v != "0");
        if !on {
            tracing::info!("pooled staging buffers are made one by one (VICTORY_STAGING_SLABS=0)");
        }
        on
    })
}

/// An upload heap that staging buffers of one size are placed in.
struct Slab {
    heap: ID3D12Heap,
    size: u64,
    /// Free slots, and whether each was used before (its bytes are then not
    /// zeros).
    free: Vec<(u32, bool)>,
    /// Slots in use.
    used: u32,
}

// SAFETY: a D3D12 heap is free-threaded; the rest is plain data.
unsafe impl Send for Slab {}

/// The bytes of the smallest slab heap, and of the largest.
const SLAB_LEAST: u64 = 16 << 20;
const SLAB_MOST: u64 = 64 << 20;

/// The bytes of a slab heap for buffers of `size`: room for sixteen, but
/// 16 MB at least and 64 MB at most (so two buffers of 32 MiB, the largest
/// placed).
fn slab_bytes(size: u64) -> u64 {
    (size * 16).clamp(SLAB_LEAST, SLAB_MOST)
}

/// Whether a buffer of `size` bytes is placed in a slab heap.
fn slab_size(size: u64) -> bool {
    size.is_power_of_two() && size <= SLAB_MOST / 2
}

/// The slabs (a slab whose heap was let go is `None`), and the slot of each
/// buffer placed in them, by the buffer's interface pointer.
static SLABS: Mutex<(Vec<Option<Slab>>, Option<HashMap<usize, (usize, u32)>>)> =
    Mutex::new((Vec::new(), None));
/// Bytes of the slab heaps there now.
static SLAB_BYTES_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes of the slab heaps there now.
pub(crate) fn slab_heap_bytes() -> u64 {
    SLAB_BYTES_NOW.load(std::sync::atomic::Ordering::Relaxed)
}

/// A mapped buffer of `size` bytes placed in a slab heap, and whether its
/// bytes are still all zeros (a slot not used before, of a heap the system
/// made zeros: no `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`).
fn slab_buffer(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    use crate::lod_staging::{Count, add};
    if !slabs_on() || !slab_size(size) {
        return None;
    }
    let (index, slot, fresh, heap) = {
        let mut all = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let found = all.0.iter().position(|s| {
            s.as_ref()
                .is_some_and(|s| s.size == size && !s.free.is_empty())
        });
        let index = match found {
            Some(index) => index,
            None => {
                let bytes = slab_bytes(size);
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: bytes,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                };
                let mut made: Option<ID3D12Heap> = None;
                // SAFETY: plain creation; the out pointer is ours.
                if let Err(e) = unsafe {
                    host.device
                        .CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made)
                } {
                    once!(error = %e, "no upload heap for staging buffers: they are made one by one");
                    return None;
                }
                add(Count::SlabHeaps, 1);
                SLAB_BYTES_NOW.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                let slots = (bytes / size) as u32;
                let slab = Slab {
                    heap: made?,
                    size,
                    free: (0..slots).rev().map(|i| (i, false)).collect(),
                    used: 0,
                };
                match all.0.iter().position(Option::is_none) {
                    Some(empty) => {
                        all.0[empty] = Some(slab);
                        empty
                    }
                    None => {
                        all.0.push(Some(slab));
                        all.0.len() - 1
                    }
                }
            }
        };
        let slab = all.0[index].as_mut()?;
        let (slot, used_before) = slab.free.pop()?;
        slab.used += 1;
        (index, slot, !used_before, slab.heap.clone())
    };
    let desc = D3D12_RESOURCE_DESC {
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
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: a buffer placed at its own slot of the heap, which nothing
    // else uses (the slot's last buffer was let go after its lists were
    // reset); mapped for writing only.
    let made = unsafe {
        host.device
            .CreatePlacedResource(
                &heap,
                u64::from(slot) * size,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            )
            .and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                b.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut data))
            })
    };
    let mut all = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    match (made, buffer) {
        (Ok(()), Some(buffer)) if !data.is_null() => {
            all.1.get_or_insert_with(HashMap::new).insert(
                windows::core::Interface::as_raw(&buffer) as usize,
                (index, slot),
            );
            add(Count::SlabPlaced, 1);
            Some((buffer, data.cast(), fresh))
        }
        (made, _) => {
            once!(error = ?made.err(), "a staging buffer could not be placed in an upload heap; made alone");
            if let Some(slab) = all.0[index].as_mut() {
                slab.free.push((slot, !fresh));
                slab.used -= 1;
            }
            None
        }
    }
}

/// Of the slabs, as (size, slots in use, every slot used before), the ones
/// to let go: those with no slot in use and every slot used before (a slab
/// with a slot never used is the next one taken of its size), but one of
/// each size kept.
fn slabs_to_let_go(slabs: &[Option<(u64, u32, bool)>]) -> Vec<usize> {
    let mut kept: Vec<u64> = Vec::new();
    let mut out = Vec::new();
    for (i, s) in slabs.iter().enumerate() {
        if let Some((size, 0, true)) = *s {
            if kept.contains(&size) {
                out.push(i);
            } else {
                kept.push(size);
            }
        }
    }
    out
}

/// `buffer` is let go for good: if it was placed in a slab, its slot is free
/// again (the buffer itself is released after this returns, by its
/// holder). Slabs left empty by earlier calls are let go here, after the
/// lock (their buffers are released by now; each buffer holds its heap
/// anyway).
fn slab_release(buffer: &ID3D12Resource) {
    if !slabs_on() {
        return;
    }
    let mut gone: Vec<Slab> = Vec::new();
    {
        let mut all = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let all = &mut *all;
        let shape: Vec<Option<(u64, u32, bool)>> = all
            .0
            .iter()
            .map(|s| {
                s.as_ref()
                    .map(|s| (s.size, s.used, s.free.iter().all(|&(_, before)| before)))
            })
            .collect();
        for i in slabs_to_let_go(&shape) {
            if let Some(slab) = all.0[i].take() {
                gone.push(slab);
            }
        }
        if let Some((index, slot)) = all
            .1
            .as_mut()
            .and_then(|m| m.remove(&(windows::core::Interface::as_raw(buffer) as usize)))
            && let Some(Some(slab)) = all.0.get_mut(index)
        {
            slab.free.push((slot, true));
            slab.used -= 1;
        }
    }
    for slab in &gone {
        crate::lod_staging::add(crate::lod_staging::Count::SlabHeapsGone, 1);
        SLAB_BYTES_NOW.fetch_sub(slab_bytes(slab.size), std::sync::atomic::Ordering::Relaxed);
    }
    drop(gone);
}

/// A mapped upload buffer of `total` bytes for a texture's staging, all
/// zeros, and its pool size (0: not pooled).
///
/// Every texture the title streams in got a buffer of its own from the
/// host and gave it back when its staging went: about a quarter of a
/// millisecond to make (run 213's profile: 25 ms a frame on the recording
/// threads for some 100 uploads, most of it the graphics kernel waiting)
/// and more to free on the thread that submits. A streaming burst is 200
/// to 500 uploads in a frame (run 222), and those are the frames that
/// dip. Buffers of up to 8 MiB are now kept by size and used again,
/// zeroed as a new one is (levels not there yet must read as zeros).
/// `VICTORY_STAGING_POOL=0`: made and freed each time, as before.
/// `VICTORY_STAGING_POOL=alt`: twenty seconds with the pool, twenty
/// without, in turn, each change said in the log: a buffer made without
/// is freed as before, and the spare ones wait for the next turn.
/// `VICTORY_STAGING_POOL_MB`: the most kept spare (256 unless said).
/// Whether a full pool makes room for a released buffer by letting go of
/// spare ones of the sizes asked for least lately (on unless
/// `VICTORY_STAGING_EVICT=0`; off: the released buffer is let go).
///
/// Runs 389 (off) and 395 (on), mission1, same exe: the pool sat at its
/// cap with 52 asks a frame finding none of their size and 49 released
/// buffers a frame let go as it was full (the spare memory was of sizes
/// nobody asked for). With it: 33 misses and 34 buffers let go a frame,
/// p90 295 -> 246 ms, wall 140 -> 119 ms, no hang. Each buffer made or let
/// go is a wait in the graphics kernel (Nsight Systems, run 383).
pub(crate) fn evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_STAGING_EVICT").is_none_or(|v| v != "0");
        if !on {
            tracing::info!("a full pool of spare staging buffers lets the released one go (VICTORY_STAGING_EVICT=0)");
        }
        on
    })
}

/// The ask count, and the count at the last ask of each size (with
/// [`evict_on`]).
static ASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASKED: Mutex<std::collections::BTreeMap<u64, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// An ask for a pooled buffer of `size` bytes.
fn asked(size: u64) {
    if evict_on() {
        let n = ASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        ASKED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(size, n);
    }
}

/// Of the spare buffers, the ones to let go so that `size` more fits under
/// `cap`: those of the sizes asked for less lately than `size` (by
/// `asked`, the ask count at each size's last ask), least lately first.
/// `None` if letting go of all of those is not room enough (then nothing
/// is let go).
fn victims(
    spare: &(std::collections::BTreeMap<u64, Vec<Spare>>, u64),
    size: u64,
    cap: u64,
    asked: &std::collections::BTreeMap<u64, u64>,
) -> Option<Vec<(u64, usize)>> {
    let counts = spare.0.iter().map(|(&s, v)| (s, v.len())).collect();
    victims_of(&counts, spare.1, size, cap, asked)
}

/// [`victims`] over the counts of spare buffers by size (`total` bytes).
fn victims_of(
    counts: &std::collections::BTreeMap<u64, usize>,
    total: u64,
    size: u64,
    cap: u64,
    asked: &std::collections::BTreeMap<u64, u64>,
) -> Option<Vec<(u64, usize)>> {
    let need = (total + size).saturating_sub(cap);
    if need == 0 {
        return Some(Vec::new());
    }
    let mine = asked.get(&size).copied().unwrap_or(0);
    let mut sizes: Vec<(u64, u64)> = counts
        .iter()
        .filter(|&(&s, &n)| s != size && n > 0)
        .map(|(&s, _)| (asked.get(&s).copied().unwrap_or(0), s))
        .filter(|&(at, _)| at < mine)
        .collect();
    sizes.sort_unstable();
    let (mut freed, mut out) = (0, Vec::new());
    for (_, s) in sizes {
        let take = ((need - freed).div_ceil(s) as usize).min(counts[&s]);
        out.push((s, take));
        freed += take as u64 * s;
        if freed >= need {
            return Some(out);
        }
    }
    None
}

fn staging_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    use crate::lod_staging::{Count, add};
    let size = total.max(64 << 10).next_power_of_two();
    let too_large = size > crate::lod_staging::pooled_most(SPARE_MOST.1);
    if too_large || !staging_pool() {
        // (Counted as made: the frame log's "staging N made" is then the
        // buffers of a run without the pool too.)
        SPARE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        add(
            if too_large {
                Count::MadeTooLarge
            } else {
                Count::MadeNoneSpare
            },
            1,
        );
        add(Count::MadeBytes, total);
        return host
            .upload_buffer(total)
            .map(|(buffer, data)| (buffer, data, 0));
    }
    asked(size);
    let spare = {
        let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = all.0.get_mut(&size).and_then(Vec::pop);
        if taken.is_some() {
            all.1 -= size;
        }
        taken
    };
    if let Some(Spare(buffer, data)) = spare {
        SPARE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        add(Count::Reused, 1);
        // SAFETY: the buffer's own mapping, `size` bytes, which nothing
        // else holds.
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, total as usize) };
        return Some((buffer, data as *mut u8, size));
    }
    SPARE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    add(Count::MadeNoneSpare, 1);
    add(Count::MadeBytes, size);
    crate::staging_prefill::missed(size);
    if let Some((buffer, data, fresh)) = slab_buffer(host, size) {
        if !fresh {
            // SAFETY: the slot's own mapping, `size` bytes, which nothing
            // else holds.
            unsafe { std::ptr::write_bytes(data, 0, total as usize) };
        }
        return Some((buffer, data, size));
    }
    host.upload_buffer(size)
        .map(|(buffer, data)| (buffer, data, size))
}

/// Spare staging buffers of `size` bytes ([`crate::staging_prefill`]).
pub(crate) fn spare_count(size: u64) -> usize {
    SPARE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .get(&size)
        .map_or(0, Vec::len)
}

/// Whether the pool keeps one more spare buffer of `size` bytes.
pub(crate) fn spare_room(size: u64) -> bool {
    staging_pool()
        && size <= crate::lod_staging::pooled_most(SPARE_MOST.1)
        && SPARE.lock().unwrap_or_else(|e| e.into_inner()).1 + size <= spare_most()
}

/// Puts a new upload buffer of `size` bytes (all zeros, mapped at `data`)
/// among the spare ones; false if the pool has no room for it (it is
/// released).
pub(crate) fn spare_put(size: u64, buffer: ID3D12Resource, data: *mut u8) -> bool {
    let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if all.1 + size > spare_most() {
        return false;
    }
    all.1 += size;
    all.0
        .entry(size)
        .or_default()
        .push(Spare(buffer, data as usize));
    true
}

/// Whether staging buffers are taken from and returned to the spare ones
/// now (`VICTORY_STAGING_POOL`).
fn staging_pool() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_STAGING_POOL").as_deref() {
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => 1,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "texture staging buffers are taken from the spare ones from now (VICTORY_STAGING_POOL=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, made and freed each time"
                    }
                );
            }
            on
        }
    }
}

/// The most bytes of staging buffers kept spare (`VICTORY_STAGING_POOL_MB`).
fn spare_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_STAGING_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(crate::lod_staging::spare_most(SPARE_MOST.0), |mb| mb << 20)
    })
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched; `crate::bytes::content_hash`), or the write-watch
/// asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<u128>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// With [`partial_quiet`]: the remap generation taken before that read
    /// (`crate::texture_present::stamp`), and whether a write was found
    /// since it.
    partial_stamp: Option<u64>,
    partial_written: bool,
    /// The remap generation at which all of the memory was last found
    /// there (`crate::texture_present`); `None`: not known.
    present: Option<u64>,
    /// The frame it was read in ahead of its submission
    /// ([`Staging::refresh_ahead`]).
    ahead: Option<u64>,
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                let (of_from, of_to) = (
                    crate::desc_cache::resource_desc!(&from),
                    crate::desc_cache::resource_desc!(&to),
                );
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    // An upload from title memory can have already used this view. Only
    // a copy from the same GPU source can satisfy this read.
    list.first_use(placed as usize);
    let new_source = list.alias_source_changed(to, from);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list
        .transition(source, COPY_SOURCE)
        .map(|(texture, before, state)| {
            let barrier = crate::host::transition(
                texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(state as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
            before
        });
    if !new_source && before.is_none() {
        return true;
    }
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. It never shows partly read.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there.
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let us = started.elapsed().as_micros() as u64;
    REFRESH_WAITS[slot].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    if slot == 2 {
        crate::framelog::add(crate::framelog::T::RefreshStillUs, us);
    }
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
        // Nothing holds the staging any more (lists keep it until they are
        // reset, after their submission has run): its buffer is spare.
        if self.pooled != 0 {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            // Let go of spare ones of sizes asked for less lately, if that
            // makes room (released after the pool's lock).
            let mut gone: Vec<Spare> = Vec::new();
            if evict_on() && all.1 + self.pooled > spare_most() {
                let order = victims(
                    &all,
                    self.pooled,
                    spare_most(),
                    &ASKED.lock().unwrap_or_else(|e| e.into_inner()),
                );
                for (size, n) in order.unwrap_or_default() {
                    let list = all.0.entry(size).or_default();
                    for _ in 0..n {
                        if let Some(spare) = list.pop() {
                            gone.push(spare);
                        }
                    }
                    all.1 -= n as u64 * size;
                    crate::lod_staging::add(crate::lod_staging::Count::Evicted, n as u64);
                    crate::lod_staging::add(
                        crate::lod_staging::Count::EvictedBytes,
                        n as u64 * size,
                    );
                }
            }
            let kept = all.1 + self.pooled <= spare_most();
            if kept {
                all.1 += self.pooled;
                all.0
                    .entry(self.pooled)
                    .or_default()
                    .push(Spare(self.buffer.clone(), self.data as usize));
            } else {
                crate::lod_staging::add(crate::lod_staging::Count::ThrownAway, 1);
                crate::lod_staging::add(crate::lod_staging::Count::ThrownBytes, self.pooled);
            }
            drop(all);
            // Buffers let go for good free their slab slots first.
            if !kept {
                slab_release(&self.buffer);
            }
            for spare in &gone {
                slab_release(&spare.0);
            }
            drop(gone);
        }
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} staging buffers of textures let go ({} KiB), held by no list",
                bytes >> 10
            )
        });
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default)
            .insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe {
            std::ptr::from_ref(&desc)
                .cast::<[u32; 14]>()
                .read_unaligned()
        };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    at as u64,
                    (
                        bytes,
                        words[4],
                        words[6],
                        words[7],
                        words[8],
                        resource as usize,
                    ),
                );
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
/// `stored`: the description its record keeps, if the caller has it.
pub(crate) fn title_written(
    texture: &ID3D12Resource,
    stored: Option<&windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>,
) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    crate::desc_cache::resource_desc!(&texture, stored).Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    // `VICTORY_TEX_BY_WRITE`: this call's thread-µs, by the feed's trust.
    struct Timed(Option<std::time::Instant>);
    impl Drop for Timed {
        fn drop(&mut self) {
            if let Some(t) = self.0 {
                crate::tex_by_write::spent(1, t.elapsed().as_micros() as u64);
            }
        }
    }
    let _timed = Timed((crate::tex_by_write::mode() != 0).then(std::time::Instant::now));
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.first_use(resource as usize) {
        return;
    }
    let Some(staging) = staging(resource, texture) else {
        // A placed texture with nothing to upload is not left with what its
        // slot's last texture left (`crate::texheap`).
        if crate::texheap::unwritten(texture) {
            const COPY_DEST: u32 = 0x400;
            crate::list::ensure_state(list, resource, COPY_DEST);
            crate::texheap::fill(list, texture, crate::texheap::mark_on());
        }
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check).
    if staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    crate::framelog::add(crate::framelog::T::Uploads, 1);
    const COPY_DEST: u32 = 0x400;
    crate::list::ensure_state(list, resource, COPY_DEST);
    // A placed texture's first upload writes every subresource below; with
    // `VICTORY_PLACED_MARK=1` it is filled orange first, so that what the
    // upload does not cover shows (`crate::texheap`).
    let placed_first = crate::texheap::unwritten(texture);
    // Every subresource: the upload below writes the placed texture whole.
    // If it ever copied fewer subresources than the texture has (multi-plane
    // formats are not placed), the rest get zeros (or the mark) first.
    let short = placed_first
        && staging.footprints.len() as u32
            != crate::texheap::subresources(&crate::desc_cache::resource_desc!(&texture));
    if short {
        once!(
            footprints = staging.footprints.len(),
            "a placed texture's first upload copies fewer subresources than it has: filled first"
        );
    }
    if placed_first && (short || crate::texheap::mark_on()) {
        crate::texheap::fill(list, texture, crate::texheap::mark_on());
    }
    let raw = windows::core::Interface::as_raw(texture) as usize;
    // No level is given tiles meanwhile (`crate::tiles::MAPPING`).
    let _mapping = crate::tiles::mapping_read(staging.on_demand);
    // The staging buffer lives as long as `staging`, which the deferred
    // refresh below holds until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe {
                (
                    staging.buffer.GetGPUVirtualAddress(),
                    crate::desc_cache::resource_desc!(&texture),
                )
            };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
            if placed_first {
                crate::texheap::wrote(raw);
            }
        });
    }
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand {
        crate::resource::host_tiled(resource)
    } else {
        None
    };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        return;
    };
    list.defer_texture(staging.clone());
    list.defer_host(move || {
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(
            if waiting {
                crate::host::moment().max(1)
            } else {
                0
            },
            Relaxed,
        );
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    level: Option<u32>,
) {
    // A placed texture whose first write is the card's: every subresource
    // gets zeros first (or the mark), so that what the write does not
    // cover is not what the slot's last texture left (`crate::texheap`).
    if crate::texheap::unwritten(texture) {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        crate::texheap::fill(list, texture, crate::texheap::mark_on());
    }
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // Fresh levels are a texture with levels on demand's
        // (`crate::tiles::MAPPING`).
        let _mapping = crate::tiles::mapping_read(true);
        let d = crate::desc_cache::resource_desc!(&texture);
        for level in
            (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0)
        {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device.GetCopyableFootprints(
                    &d,
                    level,
                    1,
                    0,
                    Some(&mut footprint),
                    None,
                    None,
                    Some(&mut bytes),
                );
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: level,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit =
            crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
                .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, [first, limit]: [u64; 2]) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let tail = (self.layout.first_tail_mip as usize).min(mips.len());
        let there = |from: u64, to: u64| {
            to > from
                && to <= limit
                && committed(
                    self.memory.wrapping_add(from as usize),
                    (to - from) as usize,
                )
        };
        let mut held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 {
                self.layout.slice_size
            } else {
                mips[level - 1].offset
            };
            if level as u64 >= first && there(m.offset, end) {
                held |= 1 << level;
            }
        }
        if tail < mips.len() && there(0, self.layout.alignment.min(self.layout.slice_size)) {
            for level in tail..mips.len() {
                if level as u64 >= first {
                    held |= 1 << level;
                }
            }
        }
        held
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.layout.size as usize)
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        budget!(TexRefresh);
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = if crate::tex_by_write::mode() == 0 {
            self.refresh_now()
        } else {
            let read = self.refresh_by_write();
            crate::tex_by_write::spent(0, started.elapsed().as_micros() as u64);
            read
        };
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// [`Self::refresh`] under `VICTORY_TEX_BY_WRITE` (`crate::tex_by_write`):
    /// the known-write feed asked first; under `1` a texture detiled before
    /// and not written since is left as it is, and one written is read
    /// anew whatever the asking would say.
    fn refresh_by_write(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let (at, len) = self.memory();
        let now = crate::known_writes::now();
        let seen = if self.detiles.load(Relaxed) == 0 {
            0
        } else {
            self.by_write.load(Relaxed)
        };
        // Trusted unless a writer we do not know of was seen here (the
        // title's own video decode): such a texture stays on the asking.
        let trust = crate::tex_by_write::trusted()
            && !self.asks.load(Relaxed)
            && !crate::tex_by_write::learned(at);
        let (written, skip) = crate::tex_by_write::before(at, len, seen, trust, &self.runs);
        if skip {
            #[cfg(feature = "diagnostics")]
            self.kept("by write");
            return 0;
        }
        if trust && seen != 0 {
            self.forget();
        }
        let detiles = self.detiles.load(Relaxed);
        let read = self.refresh_now();
        let detiled = self.detiles.load(Relaxed) != detiles;
        // Taken before the refresh: a write during it is seen next time.
        self.by_write.store(now, Relaxed);
        // The first detiling is no one's write.
        if seen != 0 && crate::tex_by_write::after(at, len, written, detiled, self.shape) {
            self.asks.store(true, Relaxed);
        }
        read
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        let us = whole.elapsed().as_micros() as u64;
        REFRESH_WAITS[3].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        crate::framelog::add(crate::framelog::T::RefreshUs, us);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false))
        {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                #[cfg(feature = "diagnostics")]
                self.kept("watched");
                return 0;
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                survey!(
                    Read,
                    crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false)
                );
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. The guard is kept at every
        // address that shows the texture's pages (`crate::watch::Shown`):
        // the title writes a heap texture's pages through its pool view,
        // and with only the heap's address guarded the boot movie's frames
        // waited for the hash below. What the guard still cannot see is
        // found by that hash, taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Whether the memory is guarded view memory, whose mapping changes
        // only through the runtime, which says so.
        let mut view = false;
        // Hashed only as the guarded texture's turn came ([`turn_hashes`]).
        let mut turn_only = false;
        // Whether this refresh found the memory written (or cannot tell).
        let mut written_now = true;
        if *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) =
                waited(1, || crate::watch::writes(start, start + size, true))
        {
            view = true;
            let hash_every: u64 = if hash_rare() { 32 } else { 8 };
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(hash_every)
                && last.ahead.is_none_or(|at| frame > at + 1);
            if unwritten && !turn {
                #[cfg(feature = "diagnostics")]
                self.kept("guarded");
                return 0;
            }
            turn_only = unwritten;
            written_now = !unwritten;
            if turn_only {
                turn_hashed(size);
            }
        }
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        // Whether all of it is there: asked, or (view memory, with
        // `VICTORY_TEXTURE_PRESENT_CACHE=1`) as found before if no remap
        // touched it since.
        let there = survey!(
            Committed,
            crate::texture_present::present(
                start,
                size,
                &mut last.present,
                view && crate::texture_present::on(),
                || committed(self.memory, size),
            )
        );
        if !there {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            last.partial_written |= written_now;
            if view
                && partial_quiet()
                && partial_unchanged(last.partial_written, last.partial_stamp, |since| {
                    crate::texture_present::unchanged_since(start, size, since)
                })
            {
                PARTIALS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                self.kept("partial-quiet");
                return 0;
            }
            if last.partial.is_some_and(|at| frame < at + 30) {
                #[cfg(feature = "diagnostics")]
                self.kept("partial");
                return 0;
            }
            last.partial = Some(frame);
            // Before the read: a remap after this stamp reads it again.
            last.partial_stamp = Some(crate::texture_present::stamp());
            last.partial_written = false;
            PARTIALS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PARTIALS[2].fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                survey!(
                    Read,
                    crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false)
                );
                let hash = self::hash(read);
                if last.hash == Some(hash) {
                    return false;
                }
                if turn_only {
                    turn_changed(size);
                }
                last.hash = Some(hash);
                if crate::bytes::all_zero(read) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            let _ = changed;
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = self::hash(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                if turn_only {
                    turn_changed(size);
                }
                last.hash = Some(hash);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // Committed memory of the texture's layout size, and it stays
        // committed while `_mapped` is held; read in place, or (home memory,
        // `crate::vram_home`) by streaming loads into a bounce buffer.
        let home = crate::vram_home::inside(start, size);
        let began = std::time::Instant::now();
        let mut detile_us = None;
        let read = crate::vram_home::with(
            self.memory,
            size,
            crate::vram_home::Site::Texture,
            |tiled| {
                let hash = self::hash(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                if turn_only {
                    turn_changed(size);
                }
                last.hash = Some(hash);
                let detiling = std::time::Instant::now();
                self.detile(tiled);
                detile_us = Some(detiling.elapsed().as_micros() as u64);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            },
        );
        if home {
            crate::vram_home::texture(
                size,
                began.elapsed().as_micros() as u64,
                detile_us.is_some(),
                detile_us.unwrap_or(0),
            );
        }
        read
    }

    /// Detiles the texture memory into the staging buffer ahead of the
    /// submission, on the thread of `crate::heap_worker`: read through the
    /// kernel, so that the runtime's remapping never waits for it, whole or
    /// not at all (the submission then does it, as ever). False if it was
    /// not read. What the title writes after this is found at submission.
    pub(crate) fn refresh_ahead(&self) -> bool {
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let last = &mut *last;
        if last.hash.is_some() || last.asked != 0 {
            // Detiled before: the submission's check is cheap.
            return true;
        }
        let asked = crate::watch::writes(start, start + size, false)
            .or_else(|| crate::watch::writes(start, start + size, true));
        let Some((now, _)) = asked else {
            return false;
        };
        with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            last.hash = Some(self::hash(read));
            self.detile(read);
            last.asked = now;
            last.ahead = Some(crate::frame::current());
            true
        })
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then nothing is taken and the texture
    /// is looked at again at its next refresh (what was learnt about writes
    /// to it is forgotten, so that it is not passed over as unwritten).
    /// Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = self::hash(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            #[cfg(feature = "diagnostics")]
            self.kept("unlocked");
            0
        }
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        self.detiles
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let held = self.held_levels(judged);
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        self.saw(tiled);
        #[cfg(feature = "diagnostics")]
        detiled_note(self.memory as usize, tiled);
        #[cfg(feature = "diagnostics")]
        if crate::bytes::all_zero(tiled) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let _survey = Survey(self, started);
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = (i as u32 % self.mips, i as u32 / self.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * rows as usize * f.Depth as usize;
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Not the title's: zeros, not what lies in that memory
                // (with `VICTORY_LOD_STAGING`, only where a detiling wrote
                // it: the rest is zeros already).
                if self.written.zero(mip, len) {
                    linear.fill(0);
                }
                continue;
            }
            self.written.wrote(mip);
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

/// Diagnostics: on drop, a detile's time and layout go to the S6 survey
/// (`crate::texture_survey`), whichever way the detile loop ended.
#[cfg(feature = "diagnostics")]
struct Survey<'a>(&'a Staging, std::time::Instant);

#[cfg(feature = "diagnostics")]
impl Drop for Survey<'_> {
    fn drop(&mut self) {
        let nanos = self.1.elapsed().as_nanos() as u64;
        crate::texture_survey::detiled(&self.0.layout, self.0.footprints.len() as u64, nanos);
        crate::texture_survey::add_detile(nanos);
    }
}

#[cfg(feature = "diagnostics")]
impl Staging {
    /// `VICTORY_VIDEO_STALE_DIAG`: `tiled` (the texture's memory) was
    /// detiled into the staging buffer.
    fn saw(&self, tiled: &[u8]) {
        if !stale::on() {
            return;
        }
        let hash = blake3::hash(tiled);
        let frame = crate::frame::current();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((since, path)) = seen.since.take() {
            stale::caught_up(self, frame.saturating_sub(since), path);
        }
        seen.hash = Some(hash);
        seen.frame = frame;
        seen.detiled += 1;
        if seen.detiled == 30 {
            drop(seen);
            stale::often(self);
        }
    }

    /// `VICTORY_VIDEO_STALE_DIAG`: a refresh left the staging buffer as it
    /// was, by `path`'s reckoning (nothing written). Hashes the memory and
    /// says whether it still holds what was last detiled.
    fn kept(&self, path: &'static str) {
        if !stale::on() {
            return;
        }
        let size = self.layout.size as usize;
        let now = with_title(self.memory, size, blake3::hash);
        let frame = crate::frame::current();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let Some(hash) = seen.hash else {
            return;
        };
        let differs = now != hash;
        stale::checked(path, differs);
        if !differs {
            // Back to what was detiled (or never left it).
            seen.since = None;
            return;
        }
        if seen.since.is_none() {
            seen.since = Some((frame, path));
            let behind = frame.saturating_sub(seen.frame);
            let detiled = seen.detiled;
            drop(seen);
            stale::found(self, path, behind, detiled);
        }
    }
}

/// `VICTORY_VIDEO_STALE_DIAG=1` (diagnostics builds; until the first frame of
/// 500 draws, and up to frame `VICTORY_VIDEO_STALE_DIAG_UNTIL` if set):
/// whether what a title texture's
/// staging buffer holds is what its title memory holds. At every refresh
/// that leaves the staging buffer as it was (the write watch, the guards,
/// or the partly-mapped wait said nothing changed), the memory is hashed
/// and compared with the hash of the bytes last detiled. A difference is a
/// write the refresh did not see: the host copy shows older contents until
/// a later refresh catches up. Logs each stale stretch as it starts (with
/// what the memory is: its mapping, its guard state, other addresses that
/// show the same physical pages) and as it ends, and a summary line.
/// Costs a hash of every sampled texture at every refresh: for the
/// pre-world part of a run.
#[cfg(feature = "diagnostics")]
mod stale {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A texture's last detiling and stale stretch.
    #[derive(Default)]
    pub(super) struct Seen {
        /// The hash of the bytes last detiled, the frame, and detilings so
        /// far.
        pub(super) hash: Option<blake3::Hash>,
        pub(super) frame: u64,
        pub(super) detiled: u64,
        /// Since when (frame) the memory differs from what was detiled,
        /// and the path that first kept it.
        pub(super) since: Option<(u64, &'static str)>,
    }

    const PATHS: [&str; 4] = ["watched", "guarded", "partial", "unlocked"];

    /// Per path: refreshes that kept the staging buffer, and of them
    /// those whose memory differed. Then stretches ended, their frames, the
    /// longest, and stretches begun.
    static CHECKS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    static STRETCHES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static LINES: AtomicU64 = AtomicU64::new(0);
    const MOST_LINES: u64 = 600;

    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        ON.get_or_init(|| {
            std::env::var_os("VICTORY_VIDEO_STALE_DIAG").filter(|v| v == "1")?;
            Some(
                std::env::var("VICTORY_VIDEO_STALE_DIAG_UNTIL")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(u64::MAX),
            )
        })
        .is_some_and(|until| crate::frame::current() <= until && !crate::capture::world_begun())
    }

    fn path_index(path: &str) -> usize {
        PATHS.iter().position(|p| *p == path).unwrap_or(0)
    }

    pub(super) fn checked(path: &'static str, differs: bool) {
        let i = path_index(path);
        CHECKS[i].fetch_add(1, Relaxed);
        if differs {
            CHECKS[4 + i].fetch_add(1, Relaxed);
        }
        say();
    }

    fn line() -> bool {
        LINES.fetch_add(1, Relaxed) < MOST_LINES
    }

    /// What `memory` is: the mapping, the guard state of its first block,
    /// and other addresses showing the same physical page.
    fn what(memory: usize) -> String {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(memory, crate::vram_home::Ask::Query);
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(memory as *const _, &mut info, size_of_val(&info)) };
        let mapping = if n == 0 {
            "not queried".to_string()
        } else {
            format!(
                "type {:#x} state {:#x} protect {:#x}",
                info.Type, info.State, info.Protect
            )
        };
        let (protected, clean, absent) = crate::watch::guard_state(memory);
        let aliases = match crate::inplace::aliases(memory) {
            None => "no view of the runtime's".to_string(),
            Some((section, offset, others)) => {
                let others: Vec<String> = others
                    .iter()
                    .take(6)
                    .map(|&at| {
                        let (p, c, _) = crate::watch::guard_state(at);
                        // SAFETY: as above.
                        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                        crate::vram_home::asked(at, crate::vram_home::Ask::Query);
                        // SAFETY: as above.
                        unsafe { VirtualQuery(at as *const _, &mut i, size_of_val(&i)) };
                        format!("{at:#x} (protect {:#x}, guarded {p}, clean {c})", i.Protect)
                    })
                    .collect();
                format!(
                    "section {section:#x} offset {offset:#x}; {} other addresses show that page: [{}]",
                    others.len(),
                    others.join(", ")
                )
            }
        };
        format!("{mapping}; guarded {protected}, clean {clean}, absent {absent}; {aliases}")
    }

    fn texture(s: &super::Staging) -> String {
        let f = s
            .footprints
            .first()
            .map(|f| f.Footprint)
            .unwrap_or_default();
        format!(
            "{:#x}+{:#x} ({}x{} f{} {} subresources)",
            s.memory as usize,
            s.layout.size,
            f.Width,
            f.Height,
            f.Format.0,
            s.footprints.len()
        )
    }

    pub(super) fn found(s: &super::Staging, path: &'static str, behind: u64, detiled: u64) {
        STRETCHES[3].fetch_add(1, Relaxed);
        if line() {
            tracing::warn!(
                frame = crate::frame::current(),
                path,
                "stale texture {}: title memory changed but the refresh ({path}) saw no write; staging holds what was detiled {behind} frames ago ({detiled} detilings so far); memory: {}",
                texture(s),
                what(s.memory as usize)
            );
        }
    }

    /// A texture was detiled for the 30th time (a movie's frames, a
    /// texture the title draws into on the CPU).
    pub(super) fn often(s: &super::Staging) {
        if line() {
            tracing::info!(
                frame = crate::frame::current(),
                "texture {} detiled 30 times so far; memory: {}",
                texture(s),
                what(s.memory as usize)
            );
        }
    }

    pub(super) fn caught_up(s: &super::Staging, frames: u64, path: &'static str) {
        STRETCHES[0].fetch_add(1, Relaxed);
        STRETCHES[1].fetch_add(frames, Relaxed);
        STRETCHES[2].fetch_max(frames, Relaxed);
        if line() {
            tracing::info!(
                frame = crate::frame::current(),
                "stale texture {} caught up after {frames} frames (first kept by {path})",
                texture(s)
            );
        }
    }

    /// The summary, every 150 frames.
    fn say() {
        static LAST: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let last = LAST.load(Relaxed);
        if frame < last + 150
            || LAST
                .compare_exchange(last, frame, Relaxed, Relaxed)
                .is_err()
        {
            return;
        }
        let c: Vec<u64> = CHECKS.iter().map(|c| c.load(Relaxed)).collect();
        let s: Vec<u64> = STRETCHES.iter().map(|c| c.load(Relaxed)).collect();
        let by_path: Vec<String> = PATHS
            .iter()
            .enumerate()
            .map(|(i, p)| format!("{p} {} of {}", c[4 + i], c[i]))
            .collect();
        tracing::info!(
            frame,
            "stale textures since the start: refreshes that kept the staging buffer while title memory differed, by path: {}; stale stretches begun {}, ended {} lasting {} frames in all, the longest {}",
            by_path.join(", "),
            s[3],
            s[0],
            s[1],
            s[2]
        );
    }
}

/// [`crate::bytes::content_hash`], timed in diagnostics builds.
fn hash(bytes: &[u8]) -> u128 {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let hash = crate::bytes::content_hash(bytes);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::TexHashNs,
        started.elapsed().as_nanos() as u64,
    );
    hash
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// [`fingerprint`], and 32 samples of 256 bytes spread evenly over the rest
/// of the memory (`crate::draw::keep_looking`): the title streams a
/// texture's finer levels into the place of another, or fills them in
/// parts, and run 308 found half of the textures whose memory changed
/// after their upload with the three windows unchanged. Never 0.
pub(crate) fn fingerprint_wide(at: u64, len: u64) -> u64 {
    const WINDOWS: u64 = 3 * (16 << 10);
    const SAMPLES: u64 = 32;
    const SAMPLE: usize = 256;
    let first = fingerprint(at, len);
    if len <= WINDOWS {
        return first;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&first.to_le_bytes());
    let mut read = [0u8; SAMPLE];
    let step = len / SAMPLES;
    for i in 0..SAMPLES {
        // Inside a 4 KiB page, away from its start (the windows' places).
        let from = ((i * step) & !0xfff) + 2048;
        if from >= len {
            break;
        }
        let n = SAMPLE.min((len - from) as usize);
        read[..n].fill(0);
        crate::host::copy_mapped(read.as_mut_ptr(), (at + from) as *const u8, n, false);
        hasher.update(&read[..n]);
    }
    let hash = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(bytes) | 1
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut hasher = blake3::Hasher::new();
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(
                read.as_mut_ptr(),
                (at as usize + from) as *const u8,
                bytes,
                false,
            );
            hasher.update(&read[..bytes]);
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let hash = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(first) | 1
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// `VICTORY_STAGED_CHECK=1` (diagnostics; with `VICTORY_LIST_SLOTS`): for
/// the frame listing, whether a title texture's staging buffer (what was
/// last detiled, and what an upload sends to its host copy) still holds
/// what its title memory holds now. Title memory is detiled again into a
/// scratch buffer and compared level by level (the first layer). Each
/// texture once a run: `None` after its first look, or without the switch
/// or a staging buffer.
///
/// For each level: `ok` (the same bytes), or the part of its bytes that
/// differ, then how much of the staging buffer's level is zeros and how
/// much of the memory's is (`d12% z0%/z0%`); `held-not` for a level the
/// staging buffer holds no bytes of (levels on demand).
#[cfg(feature = "diagnostics")]
fn staged_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGED_CHECK").is_some_and(|v| v == "1"))
}

/// With `VICTORY_STAGED_CHECK`: per title memory address, what was last
/// detiled there: its bytes, a hash of all of them, the 48 KiB fingerprint
/// the heap pass's rechecks compare ([`fingerprint`]), and the frame.
#[cfg(feature = "diagnostics")]
type Detiled = std::collections::HashMap<usize, (usize, u64, u64, u64)>;
#[cfg(feature = "diagnostics")]
static DETILED: Mutex<Option<Detiled>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn hash64(bytes: &[u8]) -> u64 {
    let hash = blake3::hash(bytes);
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(first)
}

/// `tiled` (title memory at `at`) was detiled into a staging buffer.
#[cfg(feature = "diagnostics")]
fn detiled_note(at: usize, tiled: &[u8]) {
    if !staged_check_on() {
        return;
    }
    let print = fingerprint(at as u64, tiled.len() as u64);
    let entry = (tiled.len(), hash64(tiled), print, crate::frame::current());
    DETILED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(at, entry);
}

/// With `VICTORY_STAGED_CHECK` (the frame listing): whether title memory
/// at `at` still holds what was last detiled from it, whatever became of
/// the staging buffer: `same`, or `CHANGED`, with whether the heap pass's
/// 48 KiB fingerprint shows it (`print-same`: it cannot) and the frames
/// since. Each address once a run.
#[cfg(feature = "diagnostics")]
pub(crate) fn detiled_check(at: u64) -> Option<String> {
    if !staged_check_on() {
        return None;
    }
    static LOOKED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    if !LOOKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(at)
    {
        return None;
    }
    let found = DETILED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&(at as usize)).copied());
    let Some((len, hash, print, frame)) = found else {
        return Some("detiled=never-seen".into());
    };
    let now = with_title(at as *const u8, len, hash64);
    let since = crate::frame::current().saturating_sub(frame);
    if now == hash {
        return Some(format!("detiled=same ({since} frames ago)"));
    }
    let print_now = fingerprint(at, len as u64);
    Some(format!(
        "detiled=CHANGED ({since} frames ago; {})",
        if print_now == print {
            "print-same: the recheck cannot see it"
        } else {
            "print differs"
        }
    ))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn staged_check(resource: This) -> Option<String> {
    use std::fmt::Write;
    if !staged_check_on() {
        return None;
    }
    static LOOKED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
    if !LOOKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(resource as usize)
    {
        return None;
    }
    let staging = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&(resource as usize))?
        .clone();
    let held = if staging.on_demand {
        staging.detiled.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        u32::MAX
    };
    let zeros = |b: &[u8]| b.iter().filter(|&&x| x == 0).count() * 100 / b.len().max(1);
    let size = staging.layout.size as usize;
    let mut text = String::new();
    with_title(staging.memory, size, |tiled| {
        for (i, (footprint, &rows)) in staging.footprints.iter().zip(&staging.rows).enumerate() {
            let (mip, slice) = (i as u32 % staging.mips, i as u32 / staging.mips);
            if slice > 0 {
                break;
            }
            if mip < 32 && held & (1 << mip) == 0 {
                let _ = write!(text, " m{mip}:held-not");
                continue;
            }
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * rows as usize * f.Depth as usize;
            // SAFETY: the subresource's part of the mapped staging buffer
            // (read only; a detiling under way shows as a difference).
            let staged = unsafe {
                std::slice::from_raw_parts(
                    staging.data.add(footprint.Offset as usize).cast_const(),
                    len,
                )
            };
            let mut fresh = vec![0u8; len];
            if staging
                .layout
                .detile(tiled, mip, slice, &mut fresh, pitch, pitch * rows as usize)
                .is_err()
            {
                let _ = write!(text, " m{mip}:no-detile");
                continue;
            }
            let differ = staged.iter().zip(&fresh).filter(|(a, b)| a != b).count();
            if differ == 0 {
                let _ = write!(text, " m{mip}:ok");
            } else {
                let _ = write!(
                    text,
                    " m{mip}:d{}% z{}%/z{}%",
                    (differ * 100).div_ceil(len.max(1)),
                    zeros(staged),
                    zeros(&fresh)
                );
            }
        }
    });
    Some(format!(
        "check=[{}] uploaded={} dirty={}",
        text.trim_start(),
        staging.uploaded.load(std::sync::atomic::Ordering::Relaxed),
        staging.dirty.load(std::sync::atomic::Ordering::Relaxed)
    ))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
pub(crate) fn staged(resource: This) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    let size = s.layout.size as usize;
    Some((size as u64, committed(s.memory, size)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    if !crate::page_cache::on() || len == 0 || crate::vram_home::inside(at, len) {
        return readable_asked(at, len, all);
    }
    // `VICTORY_PAGE_CACHE`: pages noted there are not asked about; each
    // run of the others is, and noted if all of it is there.
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let now = crate::host::now_ms();
    let known: Vec<bool> = (first..=last)
        .map(|page| crate::page_cache::known(page, now))
        .collect();
    let mut there = known.iter().filter(|&&k| k).count();
    let mut i = 0;
    while i < known.len() {
        if known[i] {
            i += 1;
            continue;
        }
        let end = known[i..]
            .iter()
            .position(|&k| k)
            .map_or(known.len(), |n| i + n);
        let asked = crate::page_cache::generation();
        let (t, n) = readable_asked((first + i) * KERNEL_PAGE, (end - i) * KERNEL_PAGE, all);
        there += t;
        if t == n {
            crate::page_cache::note(first + i..first + end, asked, now);
        } else if all {
            return (there.min(of - 1), of);
        }
        i = end;
    }
    (there, of)
}

/// [`readable`], every page asked of the kernel.
fn readable_asked(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    // Home memory (`crate::vram_home`) is mapped whole for good, and the
    // card's pages are never in the working set.
    if crate::vram_home::inside(at, len) {
        return (of, of);
    }
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        MAPPED[1].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        MAPPED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        crate::vram_home::asked(page * KERNEL_PAGE, crate::vram_home::Ask::WorkingSet);
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            let mut read = || {
                use std::sync::atomic::Ordering::Relaxed;
                MAPPED[3].fetch_add(1, Relaxed);
                let read =
                    crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte);
                if !read {
                    MAPPED[4].fetch_add(1, Relaxed);
                }
                read
            };
            if valid || read() {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// Whether [`mapped_bytes`] asks the kernel about all of a texture's 64 KiB
/// blocks in one `QueryWorkingSetEx` (up to 256 pages a question) instead
/// of one question a block (on by default since bundle2, `VICTORY_MAPPED_BATCH=0` turns it off;
/// in-run A/B). Run 568: the pass over the heap's views spent 11.7 ms a
/// frame of the recording threads in `mapped_bytes`, 6.5 of it in
/// `QueryWorkingSetEx` asked page by page.
fn mapped_batch() -> bool {
    #[cfg(test)]
    if let Some((batch, _)) = MAPPED_TEST.with(std::cell::Cell::get) {
        return batch;
    }
    crate::toggled!("VICTORY_MAPPED_BATCH", on)
}

/// Whether [`mapped_bytes`] leaves out the one-byte read of a page found
/// absent (not readable) in the last [`absent_ms`] and not mapped since by
/// the runtime ([`absent_forget`]) (on by default since bundle2, `VICTORY_MAPPED_ABSENT=0` turns it
/// off; in-run A/B). Run 568: 7.1 ms a frame of the recording threads
/// in those reads, most of them failing on blocks of textures still
/// streaming in. Known absent pages are kept either way (counted on the
/// frame line: what would be left out, and how often such a page was
/// readable after all); with the switch on they are not read again, but
/// `VICTORY_MAPPED_ABSENT_VERIFY=1` reads them anyway and counts.
fn mapped_absent() -> bool {
    #[cfg(test)]
    if let Some((_, absent)) = MAPPED_TEST.with(std::cell::Cell::get) {
        return absent;
    }
    crate::toggled!("VICTORY_MAPPED_ABSENT", on)
}

#[cfg(test)]
thread_local! {
    static MAPPED_TEST: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

fn absent_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAPPED_ABSENT_VERIFY").is_some_and(|v| v == "1"))
}

/// How long a page found absent is taken as absent with no word from the
/// runtime (`VICTORY_MAPPED_ABSENT_MS`, 1000): memory the runtime maps
/// without telling ([`crate::descriptor::host::remapped`]) is found within
/// it.
fn absent_ms() -> u64 {
    if absent_long() {
        return ABSENT_LONG_MS;
    }
    absent_base_ms()
}

fn absent_base_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_MAPPED_ABSENT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000)
    })
}

/// Whether a page found absent is taken as absent for [`ABSENT_LONG_MS`]
/// instead of [`absent_base_ms`] (on by default since runs 612 and 615:
/// failed one-byte reads -27% and -29%, none wrong, wall within noise;
/// `VICTORY_MAPPED_ABSENT_LONG=0` turns it off; in-run A/B). The runtime's maps, unmaps and kernel writes still
/// forget it at once ([`absent_forget`]). Run 594: ~470-520 one-byte reads
/// a frame still failed (5.9 ms of the recording threads in
/// `mapped_bytes`), the same blocks read again each second. One in
/// [`ABSENT_LONG_TURN`] of the pages left out only for the longer time is
/// read anyway, and one found there is counted (missed).
fn absent_long() -> bool {
    crate::toggled!("VICTORY_MAPPED_ABSENT_LONG", on)
}

const ABSENT_LONG_MS: u64 = 8000;
const ABSENT_LONG_TURN: u64 = 8;

/// Since the last frame line: calls of [`mapped_bytes`]; pages asked about
/// by it and by [`readable`]; `QueryWorkingSetEx` questions; one-byte
/// reads; of them failed; reads left out as known absent (or, switch off,
/// that would have been); known absent pages read and found there.
static MAPPED: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Kernel pages (address / 4096) found not readable, with when (ms).
static ABSENT: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
/// Ranges the runtime mapped since: their pages leave [`ABSENT`].
static FORGET: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static FORGET_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether [`ABSENT`] has had pages (no lock taken in [`absent_forget`]
/// before).
static ABSENT_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The most pages kept before [`ABSENT`] starts again.
const ABSENT_MOST: usize = 1 << 20;

/// The runtime mapped, unmapped or writes `[at, at + len)`: pages there
/// found absent are read again. Called with the runtime's locks held: one
/// lock of its own, a leaf.
pub(crate) fn absent_forget(at: usize, len: usize) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    // Pages noted there are asked about again too (`VICTORY_PAGE_CACHE`).
    if crate::page_cache::on() {
        crate::page_cache::forget(at, len);
    }
    if !ABSENT_ANY.load(Acquire) {
        return;
    }
    FORGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((at, at.saturating_add(len)));
    FORGET_ANY.store(true, Release);
}

/// [`ABSENT`], with the ranges of [`absent_forget`] taken out first.
fn absent_with<R>(f: impl FnOnce(&mut HashMap<usize, u64>) -> R) -> R {
    use std::sync::atomic::Ordering::AcqRel;
    const KERNEL_PAGE: usize = 4096;
    let mut map = ABSENT.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if FORGET_ANY.swap(false, AcqRel) {
        let ranges = std::mem::take(&mut *FORGET.lock().unwrap_or_else(|e| e.into_inner()));
        for (start, end) in ranges {
            let pages = start / KERNEL_PAGE..end.div_ceil(KERNEL_PAGE);
            if pages.len() < map.len() {
                for page in pages {
                    map.remove(&page);
                }
            } else {
                map.retain(|page, _| !pages.contains(page));
            }
        }
    }
    f(map)
}

/// Whether each page holding the addresses `at` can be read, into `out`
/// (in order): one `QueryWorkingSetEx` for up to 256 of them
/// ([`mapped_batch`]; else one each); a page not in the working set is
/// read one byte, unless it is known absent ([`mapped_absent`]).
fn pages_there(at: &[usize], out: &mut Vec<bool>) {
    // Home memory (`crate::vram_home`) is mapped whole for good; its pages
    // are the card's and never in the working set (which would send each
    // to the one-byte read below).
    if at.iter().any(|&a| crate::vram_home::inside(a, 1)) {
        let rest: Vec<usize> = at
            .iter()
            .copied()
            .filter(|&a| !crate::vram_home::inside(a, 1))
            .collect();
        let mut answered = Vec::with_capacity(rest.len());
        pages_there_asked(&rest, &mut answered);
        let mut answered = answered.into_iter();
        out.extend(
            at.iter()
                .map(|&a| crate::vram_home::inside(a, 1) || answered.next().unwrap_or(false)),
        );
        return;
    }
    pages_there_asked(at, out);
}

/// [`pages_there`] of memory not home memory.
fn pages_there_asked(at: &[usize], out: &mut Vec<bool>) {
    const KERNEL_PAGE: usize = 4096;
    if !crate::page_cache::on() {
        return pages_there_kernel(at, out);
    }
    // `VICTORY_PAGE_CACHE`: pages noted there are not asked about; those
    // asked and found there are noted.
    let now = crate::host::now_ms();
    let known: Vec<bool> = at
        .iter()
        .map(|&a| crate::page_cache::known(a / KERNEL_PAGE, now))
        .collect();
    if !known.contains(&false) {
        out.extend(known);
        return;
    }
    let ask: Vec<usize> = at
        .iter()
        .zip(&known)
        .filter(|&(_, &k)| !k)
        .map(|(&a, _)| a)
        .collect();
    let asked = crate::page_cache::generation();
    let mut answered = Vec::with_capacity(ask.len());
    pages_there_kernel(&ask, &mut answered);
    crate::page_cache::note(
        ask.iter()
            .zip(&answered)
            .filter(|&(_, &t)| t)
            .map(|(&a, _)| a / KERNEL_PAGE),
        asked,
        now,
    );
    let mut answers = answered.into_iter();
    out.extend(known.iter().map(|&k| k || answers.next().unwrap_or(false)));
}

/// [`pages_there_asked`], every page asked of the kernel.
fn pages_there_kernel(at: &[usize], out: &mut Vec<bool>) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let chunk = if mapped_batch() { 256 } else { 1 };
    let consult = mapped_absent() && !absent_verify();
    let (now, most) = (crate::host::now_ms(), absent_ms());
    MAPPED[1].fetch_add(at.len() as u64, Relaxed);
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    for part in at.chunks(chunk) {
        for (entry, &a) in info.iter_mut().zip(part) {
            entry.VirtualAddress = (a & !(KERNEL_PAGE - 1)) as *mut _;
        }
        MAPPED[2].fetch_add(1, Relaxed);
        crate::vram_home::asked(
            part.first().copied().unwrap_or(0),
            crate::vram_home::Ask::WorkingSet,
        );
        // SAFETY: `part.len()` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (part.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (entry, &a) in info.iter().zip(part) {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            if asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0 {
                out.push(true);
                continue;
            }
            let page = a / KERNEL_PAGE;
            let age = if ABSENT_ANY.load(Relaxed) {
                absent_with(|m| m.get(&page).map(|&t| now.saturating_sub(t)))
            } else {
                None
            };
            let known = age.is_some_and(|age| age < most);
            if known {
                MAPPED[5].fetch_add(1, Relaxed);
                // Left out only for the longer time: one in a turn read
                // anyway (`absent_long`).
                static TURN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let spot = age.is_some_and(|age| age >= absent_base_ms())
                    && TURN.fetch_add(1, Relaxed).is_multiple_of(ABSENT_LONG_TURN);
                if consult && !spot {
                    out.push(false);
                    continue;
                }
            }
            // A page the card owns (`crate::owner`, lazy copy-back) is
            // mapped view memory with its access taken away: there. The
            // one-byte read would release it, waiting for its flight and
            // fetching all 64 KiB (run 817: 185 class pages a frame, 48 ms
            // of this thread, the stage 3 class's whole stall).
            if crate::owner::owned_in(page * KERNEL_PAGE, 1) {
                MAPPED[7].fetch_add(1, Relaxed);
                out.push(true);
                continue;
            }
            MAPPED[3].fetch_add(1, Relaxed);
            let mut byte = [0u8];
            let there = crate::host::read_into((page * KERNEL_PAGE) as *const u8, &mut byte);
            if there {
                if known {
                    MAPPED[6].fetch_add(1, Relaxed);
                    absent_with(|m| m.remove(&page));
                }
            } else {
                MAPPED[4].fetch_add(1, Relaxed);
                absent_with(|m| {
                    if m.len() >= ABSENT_MOST {
                        m.clear();
                    }
                    m.insert(page, now);
                });
                ABSENT_ANY.store(true, Release);
            }
            out.push(there);
        }
    }
}

/// [`mapped_bytes`] by 64 KiB block through [`pages_there`]: the first and
/// last page first (neither there: none), then one page of each block.
fn mapped_by_blocks(start: usize, end: usize) -> u64 {
    const BLOCK: usize = 64 << 10;
    let mut there = Vec::with_capacity(64);
    pages_there(&[start, end - 1], &mut there);
    if !there[0] && !there[1] {
        return 0;
    }
    let blocks: Vec<usize> = (start & !(BLOCK - 1)..end)
        .step_by(BLOCK)
        .map(|block| block.max(start))
        .collect();
    there.clear();
    pages_there(&blocks, &mut there);
    blocks
        .iter()
        .zip(&there)
        .filter(|&(_, &t)| t)
        .map(|(&lo, _)| (((lo & !(BLOCK - 1)) + BLOCK).min(end) - lo) as u64)
        .sum()
}

/// The frame line of [`mapped_batch`] and [`mapped_absent`].
pub(crate) fn mapped_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if frames <= 0.0 {
        return;
    }
    crate::page_cache::line(frames);
    let c = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| MAPPED[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "texture memory questions per frame (VICTORY_MAPPED_BATCH={}, VICTORY_MAPPED_ABSENT={}, VICTORY_MAPPED_ABSENT_LONG={}{}): {:.0} mapped_bytes calls, \
         {:.0} pages asked about, {:.0} working-set questions, {:.0} one-byte reads, {:.0} of them failed; {:.0} pages known absent \
         (not read with the switch on), {:.2} of them read and found there; {:.0} owned by the card, there unread",
        u8::from(mapped_batch()),
        u8::from(mapped_absent()),
        u8::from(absent_long()),
        if absent_verify() { ", verify" } else { "" },
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7]
    );
}

#[cfg(test)]
mod mapped_tests {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    const BLOCK: usize = 64 << 10;

    /// Four reserved 64 KiB blocks, the ones in `commit` committed.
    fn blocks(commit: &[usize]) -> usize {
        // SAFETY: a fresh reservation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE, PAGE_READWRITE) }
            as usize;
        assert_ne!(at, 0);
        for &b in commit {
            map(at, b);
        }
        at
    }

    fn map(at: usize, b: usize) {
        // SAFETY: inside our reservation.
        let p = unsafe {
            VirtualAlloc(
                (at + b * BLOCK) as *const _,
                BLOCK,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!p.is_null());
    }

    struct Switches;

    impl Switches {
        fn set(batch: bool, absent: bool) -> Switches {
            super::MAPPED_TEST.with(|t| t.set(Some((batch, absent))));
            Switches
        }
    }

    impl Drop for Switches {
        fn drop(&mut self) {
            super::MAPPED_TEST.with(|t| t.set(None));
        }
    }

    /// Batched or not, known absent or not: the same bytes as page by page,
    /// for whole, partial and absent ranges.
    #[test]
    fn serial_mapped_bytes_answers_the_same_every_way() {
        let at = blocks(&[0, 2]);
        let ranges = [
            (at, 4 * BLOCK),
            (at + 100, 3 * BLOCK),
            (at + BLOCK, BLOCK),
            (at + BLOCK + 10, 2 * BLOCK),
            (at + 3 * BLOCK, BLOCK),
        ];
        let old: Vec<u64> = {
            let _s = Switches::set(false, false);
            ranges
                .iter()
                .map(|&(a, l)| super::mapped_bytes(a as *const u8, l))
                .collect()
        };
        assert_eq!(old[0], 2 * BLOCK as u64);
        assert_eq!(old[2], 0);
        for (batch, absent) in [(true, false), (false, true), (true, true)] {
            let _s = Switches::set(batch, absent);
            for _ in 0..2 {
                let new: Vec<u64> = ranges
                    .iter()
                    .map(|&(a, l)| super::mapped_bytes(a as *const u8, l))
                    .collect();
                assert_eq!(new, old, "batch {batch} absent {absent}");
            }
        }
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A block found absent is not read again until the runtime says it
    /// mapped it; then it is found.
    #[test]
    fn serial_an_absent_block_is_found_after_the_runtime_maps_it() {
        let _s = Switches::set(true, true);
        let at = blocks(&[0]);
        let len = 2 * BLOCK;
        assert_eq!(super::mapped_bytes(at as *const u8, len), BLOCK as u64);
        let page = (at + BLOCK) / 4096;
        assert!(
            super::absent_with(|m| m.contains_key(&page)),
            "known absent"
        );
        map(at, 1);
        // Not told: still taken as absent (within the time).
        assert_eq!(super::mapped_bytes(at as *const u8, len), BLOCK as u64);
        super::absent_forget(at + BLOCK, BLOCK);
        assert_eq!(super::mapped_bytes(at as *const u8, len), 2 * BLOCK as u64);
        assert!(!super::absent_with(|m| m.contains_key(&page)));
        // Unmapped again: found absent again.
        // SAFETY: ours.
        unsafe { VirtualFree((at + BLOCK) as *mut _, BLOCK, MEM_DECOMMIT) };
        super::absent_forget(at + BLOCK, BLOCK);
        assert_eq!(super::mapped_bytes(at as *const u8, len), BLOCK as u64);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(p, crate::vram_home::Ask::Query);
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    MAPPED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !by_query()
        && (mapped_batch() || mapped_absent())
        && std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_none_or(|v| v != "1")
    {
        return mapped_by_blocks(start, end);
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE
            .get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1"))
        {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(p, crate::vram_home::Ask::Query);
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, texture: &ID3D12Resource) -> Option<Arc<Staging>> {
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize)) {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    // SAFETY: 56 bytes in the description's layout (as `host_written`).
    let shape = unsafe {
        let words = std::ptr::from_ref(&desc)
            .cast::<[u32; 14]>()
            .read_unaligned();
        [words[4], words[6], words[8]]
    };
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    let d = crate::desc_cache::resource_desc!(&texture);
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (buffer, data, pooled) = staging_buffer(host, total)?;
    crate::host::name_frame(&buffer, || {
        format!(
            "staging of {resource:?} {}x{}x{} f{}",
            d.Width, d.Height, d.DepthOrArraySize, d.Format.0
        )
    });
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        #[cfg(feature = "diagnostics")]
        seen: Mutex::default(),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        pooled,
        written: crate::lod_staging::Written::default(),
        by_write: std::sync::atomic::AtomicU64::new(0),
        detiles: std::sync::atomic::AtomicU64::new(0),
        asks: std::sync::atomic::AtomicBool::new(false),
        runs: Mutex::new(None),
        shape,
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| {
                assert!(bytes.iter().all(|&b| b == 0x77))
            });
            let base =
                VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(
                VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE),
                base.cast()
            );
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(
                VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT),
                0
            );
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// `VICTORY_TEXTURE_PRESENT_CACHE`'s answer over real memory: memory
    /// found all there is not asked about again; a remap notice over it
    /// (`crate::watch::title_memory_remapped`, as the runtime sends while
    /// it unmaps) makes the next check ask, which then finds the page gone.
    #[test]
    fn a_remembered_presence_is_asked_again_after_the_runtime_remaps() {
        use crate::texture_present::present;
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x30_0000;
        // SAFETY: a private reservation of our own, committed whole, then
        // one page decommitted; nothing reads it in place.
        unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!base.is_null());
            let at = base as usize;
            let asked = std::cell::Cell::new(0);
            let ask = || {
                asked.set(asked.get() + 1);
                super::committed(base, SIZE)
            };
            let mut known = None;
            assert!(present(at, SIZE, &mut known, true, ask));
            assert!(present(at, SIZE, &mut known, true, ask));
            assert_eq!(asked.get(), 1, "remembered");
            // The runtime takes a page away, and says so.
            assert_ne!(
                VirtualFree(base.add(0x18_0000).cast(), 0x1_0000, MEM_DECOMMIT),
                0
            );
            crate::watch::title_memory_remapped(at + 0x18_0000, 0x1_0000);
            assert!(!present(at, SIZE, &mut known, true, ask), "asked again");
            assert_eq!((asked.get(), known), (2, None));
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [
                3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0,
            ];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(
                size >= row * height as usize,
                "the layout holds every texel"
            );
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(
                    std::ptr::null(),
                    (pages + 1) * 4096,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                )
                .cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(
                    VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE),
                    base.cast()
                );
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(
                        direct[y * pitch..][..row].iter().any(|&b| b != 0xee),
                        "row {y} written"
                    );
                    assert!(
                        direct[y * pitch + row..(y + 1) * pitch]
                            .iter()
                            .all(|&b| b == 0xee),
                        "nothing past row {y}"
                    );
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

#[cfg(test)]
mod evict_tests {
    use std::collections::BTreeMap;

    fn choose(
        pool: &[(u64, usize)],
        size: u64,
        cap: u64,
        asked: &[(u64, u64)],
    ) -> Option<Vec<(u64, usize)>> {
        let total = pool.iter().map(|&(s, n)| s * n as u64).sum();
        let counts: BTreeMap<u64, usize> = pool.iter().copied().collect();
        super::victims_of(&counts, total, size, cap, &asked.iter().copied().collect())
    }

    /// A full pool lets go of the sizes asked for less lately than the
    /// released one, least lately first, and only as many as make room.
    #[test]
    fn the_sizes_asked_for_least_lately_go_first() {
        let mb = 1 << 20;
        let pool = [(mb, 4), (2 * mb, 2), (4 * mb, 1)];
        let asked = [(mb, 5), (2 * mb, 1), (4 * mb, 3)];
        assert_eq!(choose(&pool, mb, 12 * mb, &asked), Some(vec![(2 * mb, 1)]));
        assert_eq!(
            choose(&pool, 4 * mb, 12 * mb, &asked),
            Some(vec![(2 * mb, 2)])
        );
        assert_eq!(choose(&pool, 2 * mb, 12 * mb, &asked), None);
        assert_eq!(choose(&pool, mb, 16 * mb, &asked), Some(vec![]));
        assert_eq!(
            choose(&[(mb, 1)], 8 * mb, 4 * mb, &[(mb, 1), (8 * mb, 2)]),
            None
        );
    }
}

#[cfg(test)]
mod slab_tests {
    /// Heaps hold sixteen buffers, 16 MB at least and 64 MB at most; up to
    /// 32 MiB is placed.
    #[test]
    fn slab_heaps_are_sized_for_sixteen_within_bounds() {
        let mb = 1u64 << 20;
        assert_eq!(super::slab_bytes(64 << 10), 16 * mb);
        assert_eq!(super::slab_bytes(2 * mb), 32 * mb);
        assert_eq!(super::slab_bytes(8 * mb), 64 * mb);
        assert_eq!(super::slab_bytes(32 * mb), 64 * mb);
        assert!(super::slab_size(32 * mb));
        assert!(!super::slab_size(64 * mb));
        assert!(!super::slab_size(3 * mb));
    }

    /// Empty slabs whose slots were all used go, but one of each size stays;
    /// a slab in use or with a slot never used stays.
    #[test]
    fn empty_slabs_go_but_one_of_each_size() {
        let mb = 1u64 << 20;
        let shape = [
            Some((mb, 0, true)),     // kept: the first empty of 1 MiB
            Some((mb, 2, true)),     // in use
            None,                    // gone already
            Some((mb, 0, true)),     // goes
            Some((mb, 0, false)),    // a slot never used: stays
            Some((2 * mb, 0, true)), // kept: the first of 2 MiB
            Some((mb, 0, true)),     // goes
        ];
        assert_eq!(super::slabs_to_let_go(&shape), vec![3, 6]);
    }
}

/// Whether a guarded texture of view memory that nothing wrote is hashed
/// on its turn every 32nd frame, not every 8th (`VICTORY_TEXTURE_HASH_RARE`;
/// on by default since run 528, `=0` every 8th as before; in-run A/B).
///
/// The turn hash finds what the guard cannot see. In run 518 the
/// submitting thread hashed 26 MB of textures a frame, 0.8 MB of them
/// changed: nearly all of it turns (xxh3 2.1 ms a frame, and the commit
/// asking before it 1.5 ms). [`turn_hashes_line`] says how many turns found
/// a change; a write the guard misses shows up to 32 frames late with this.
///
/// Run 528 (in-run A/B, 8 cycles): -2.9 +-1.3 ms a frame on the 5 clean
/// cycles (t=-4.4, on beat off in 5 of 5); turn hashes 23.2 -> 6.9 MB a
/// frame, and in 150 lines of both phases no turn found a texture changed.
fn hash_rare() -> bool {
    crate::toggled!("VICTORY_TEXTURE_HASH_RARE", on)
}

/// Since the last frame line: turn hashes of unwritten guarded textures,
/// their bytes, those that found the texture changed, and their bytes.
static TURNS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn turn_hashed(size: usize) {
    TURNS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    TURNS[1].fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed);
}

fn turn_changed(size: usize) {
    TURNS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    TURNS[3].fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a partly mapped texture of guarded view memory is read again
/// only if a write was found since its last read or a remap touched its
/// memory since (`VICTORY_PARTIAL_QUIET=1`; off by default; in-run A/B),
/// not every 30 frames whatever happened.
///
/// Pages of view memory arrive only by the runtime's mapping, which stamps
/// the chunks it touches (`crate::texture_present::remapped`), and the
/// title's writes there fault the guard. Run 518: 1.3 ms a frame on the
/// submitting thread reading such textures whole around their holes.
/// Private memory is read every 30 frames as before (it can be committed
/// with no word to us).
fn partial_quiet() -> bool {
    crate::toggled!("VICTORY_PARTIAL_QUIET")
}

/// [`partial_quiet`]'s test: nothing written since the last read, which
/// took the remap stamp `stamp`, and no remap since it (`unchanged`).
fn partial_unchanged(
    written: bool,
    stamp: Option<u64>,
    unchanged: impl FnOnce(u64) -> bool,
) -> bool {
    !written && stamp.is_some_and(unchanged)
}

/// Since the last frame line: partly mapped textures left as they were by
/// [`partial_quiet`], those read, and the bytes read.
static PARTIALS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(test)]
mod partial_tests {
    use super::partial_unchanged;

    /// Never read: read. Read, nothing since: left. A write since, or a
    /// remap since: read.
    #[test]
    fn a_partial_texture_is_read_again_only_after_a_write_or_a_remap() {
        assert!(!partial_unchanged(false, None, |_| true), "never read");
        assert!(partial_unchanged(false, Some(7), |g| g == 7), "quiet");
        assert!(!partial_unchanged(true, Some(7), |_| true), "written since");
        assert!(
            !partial_unchanged(false, Some(7), |_| false),
            "remapped since"
        );
    }
}

/// The frame line of the turn hashes ([`hash_rare`]) and of partly mapped
/// textures ([`partial_quiet`]).
pub(crate) fn turn_hashes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [quiet, read, read_bytes] = [0, 1, 2].map(|i| PARTIALS[i].swap(0, Relaxed) as f64);
    if frames > 0.0 {
        tracing::info!(
            "partly mapped textures per frame (VICTORY_PARTIAL_QUIET={}): {:.1} left as no write or remap came since their last read, {:.1} read, {:.1} MB",
            u8::from(partial_quiet()),
            quiet / frames,
            read / frames,
            read_bytes / frames / 1e6
        );
    }
    let [n, bytes, changed, changed_bytes] = [0, 1, 2, 3].map(|i| TURNS[i].swap(0, Relaxed) as f64);
    if frames <= 0.0 {
        return;
    }
    tracing::info!(
        "texture turn hashes per frame (unwritten guarded textures, VICTORY_TEXTURE_HASH_RARE={}): {:.1}, {:.1} MB; {:.2} found the texture changed, {:.2} MB",
        u8::from(hash_rare()),
        n / frames,
        bytes / frames / 1e6,
        changed / frames,
        changed_bytes / frames / 1e6
    );
}
