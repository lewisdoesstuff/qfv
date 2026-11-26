//! Host copies of small textures the title fills, placed in heaps of the
//! card's memory that hold many of them (on by default;
//! `VICTORY_TEXTURE_HEAPS=0`: each a committed resource, as before).
//!
//! Runs 405 (off) / 410 (on), mission1, same exe: p90 292 -> 217 ms, share
//! over 125 ms 29.2 -> 19.6 %, wall 131 -> 99 ms.
//!
//! Why (Nsight Systems, run 383, mission1): in the long frames the thread
//! that records waits in the kernel inside `CreateCommittedResource` for
//! host textures (`resource::host_texture_as`): 79 ms of a 421 ms frame,
//! each a kernel allocation and a wait for it to be resident. A texture
//! placed in a heap already there takes neither: one heap of
//! [`HEAP_BYTES`] is made once for 16 to 256 textures.
//!
//! From ccs03 texheap.rs (cf2e9bb3, ebda542c, 32baa610), with three
//! changes:
//! - A heap is made zeroed (no `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`), and a
//!   placed texture is written whole before anything reads it: its first
//!   upload copies every subresource (`texture::upload`). A placed texture
//!   whose first write is the card's own (a copy or resolve,
//!   `texture::card_writes`), or that has no staging to upload, gets zeros
//!   for every subresource first ([`fill`]). `VICTORY_PLACED_MARK=1`: an
//!   orange fill instead (an orange/black block checker for BC1, BC3 and
//!   BC7), before the upload too, so that what an upload does not cover
//!   shows.
//! - A slot is given back only once no list holds its texture: a released
//!   texture waits in [`PENDING`] (with a reference of ours) until ours is
//!   its only one, then for the submissions begun by then
//!   (`crate::host::retire`). ccs03 waited only for the submissions begun
//!   when the host copy went, not for lists recorded and not yet submitted.
//!
//! Textures over [`LARGEST`], with a clear value, render targets, depth or
//! unordered access, or made without memory (`crate::tiles`) are made as
//! before.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// The bytes of one heap.
const HEAP_BYTES: u64 = 16 << 20;
/// The largest texture placed in a heap; larger ones are made as before.
const LARGEST: u64 = 1 << 20;
/// The smallest slot (a texture's own alignment); slots are whole grains.
const GRAIN: u64 = 64 << 10;
/// Empty heaps kept for textures to come.
const EMPTY_KEPT: usize = 2;
/// The most bytes of free slots in all heaps together before no new heap
/// is made: past it, a texture with no free slot of its size is made as
/// before, so that free slots never take the card's room from textures.
const SLACK_MOST: u64 = 256 << 20;

/// Heaps made, textures placed, heaps let go, bytes of the heaps alive,
/// slots given back, subresources filled (zeros or the mark), textures
/// refused for having more than one plane, since the start.
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
// STATS[7]: textures made committed under budget pressure rather than placed
// in a mostly free heap ([`choose`]).

/// The card's share of its budget in use (percent) past which mostly free
/// heaps are left to drain (`VICTORY_TEXTURE_HEAPS_DRAIN_PERCENT`, 80
/// unless said; 101 or more: never).
///
/// Why: run 410 (mission1) made 224 heaps (3.5 GB) in its first 75 s and
/// let none go. The host copies in them fell from 4.1 to 2.2 GB over the
/// next three minutes, but the card stayed at 12-13 of 14.8 GB: a heap is
/// let go only when it is empty, and new textures kept landing in every
/// heap with a free slot, so few ever emptied. Under pressure, a texture
/// for which only mostly free heaps have room is made committed instead,
/// and those heaps empty as their textures go.
fn drain_percent() -> u64 {
    static P: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_HEAPS_DRAIN_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(80)
    })
}

/// Whether the card is past [`drain_percent`] of its budget, asked at most
/// every half second.
fn pressure() -> bool {
    use std::sync::atomic::AtomicBool;
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static ON: AtomicBool = AtomicBool::new(false);
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LAST_MS.load(Relaxed);
    if last != 0 && now < last + 500 {
        return ON.load(Relaxed);
    }
    LAST_MS.store(now, Relaxed);
    let on = crate::host::host()
        .and_then(|h| h.video_memory())
        .is_some_and(|[budget, used, ..]| budget > 0 && used * 100 > budget * drain_percent());
    ON.store(on, Relaxed);
    report(now, on);
    on
}

/// A line every five seconds while heaps are in use: made, let go, alive
/// and free MB, textures placed, given back, made committed to drain.
fn report(now_ms: u64, pressure: bool) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.load(Relaxed);
    if now_ms < last + 5_000 || STATS[0].load(Relaxed) == 0 {
        return;
    }
    LAST.store(now_ms, Relaxed);
    let free = heaps().slack();
    tracing::info!(
        made = STATS[0].load(Relaxed),
        let_go = STATS[2].load(Relaxed),
        alive_mb = STATS[3].load(Relaxed) >> 20,
        free_slots_mb = free >> 20,
        textures = STATS[1].load(Relaxed),
        given_back = STATS[4].load(Relaxed),
        drained = STATS[7].load(Relaxed),
        pressure,
        drain_percent = drain_percent(),
        "texture heaps now (VICTORY_TEXTURE_HEAPS)"
    );
}

/// What to do for a texture of slot `size`, given the heaps as
/// (slot size, slots in use, free slots): a slot in heap `i`, a new heap,
/// or committed (`None` with `drain`, when only mostly free heaps, under a
/// quarter used, have room).
#[derive(Debug, PartialEq)]
enum Choice {
    Slot(usize),
    Make,
    Commit,
}

fn choose(heaps: &[Option<(u64, u32, u32)>], size: u64, drain: bool) -> Choice {
    let mostly_free = |used: u32, free: u32| u64::from(used) * 4 < u64::from(used + free);
    let fits = heaps.iter().enumerate().filter_map(|(i, h)| {
        h.filter(|&(s, _, free)| s == size && free > 0)
            .map(|(_, used, free)| (i, used, free))
    });
    let mut any = false;
    let mut best: Option<(usize, u32)> = None;
    for (i, used, free) in fits {
        any = true;
        if drain && mostly_free(used, free) {
            continue;
        }
        if best.is_none_or(|(_, u)| used > u) {
            best = Some((i, used));
        }
    }
    match best {
        Some((i, _)) => Choice::Slot(i),
        None if any => Choice::Commit,
        None => Choice::Make,
    }
}

/// The planes of `format` (0 if the device does not say), asked once a
/// format.
fn planes(
    device: &ID3D12Device,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> u8 {
    static KNOWN: Mutex<Option<HashMap<i32, u8>>> = Mutex::new(None);
    if let Some(&n) = KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&format.0))
    {
        return n;
    }
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO {
        Format: format,
        PlaneCount: 0,
    };
    // SAFETY: a plain query with a structure of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_INFO,
            (&raw mut info).cast(),
            size_of_val(&info) as u32,
        )
    };
    let n = if asked.is_ok() { info.PlaneCount } else { 0 };
    KNOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(format.0, n);
    n
}

/// The subresources of a single-plane texture of description `d`: levels
/// times layers (levels alone for a 3D texture), as `texture::staging`'s
/// footprints and [`fill`] count them.
pub(crate) fn subresources(d: &D3D12_RESOURCE_DESC) -> u32 {
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize.max(1))
    };
    u32::from(d.MipLevels.max(1)) * layers
}

/// A heap of slots of one size (whole grains, from [`GRAIN`] to
/// [`LARGEST`]). One size a heap, and a texture goes into the fullest heap
/// of its size with a free slot: the textures still alive gather in few
/// heaps, and the others empty and are let go (ccs03: first fit in 64 MB
/// heaps of all sizes scattered the long-lived textures over all of them).
struct Heap {
    heap: ID3D12Heap,
    size: u64,
    free: Vec<u32>,
    used: u32,
    /// The call at which it was left empty.
    empty_at: Option<u64>,
}

// SAFETY: a D3D12 heap is free-threaded; the rest is plain data.
unsafe impl Send for Heap {}

struct Heaps {
    list: Vec<Option<Heap>>,
    /// The place of each texture in a heap, by the texture's interface
    /// pointer: the heap's index and the slot.
    placed: Option<HashMap<usize, (usize, u32)>>,
    calls: u64,
}

static HEAPS: Mutex<Heaps> = Mutex::new(Heaps {
    list: Vec::new(),
    placed: None,
    calls: 0,
});

fn heaps() -> std::sync::MutexGuard<'static, Heaps> {
    HEAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Placed textures not written yet (by interface pointer): their slot may
/// hold what its last texture left.
static UNWRITTEN: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Released placed textures, with a reference of ours, and their places:
/// given back once ours is the only reference ([`sweep`]).
static PENDING: Mutex<Vec<(ID3D12Resource, Place)>> = Mutex::new(Vec::new());

/// Whether textures are placed in shared heaps.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXTURE_HEAPS").is_none_or(|v| v != "0");
        if !on {
            tracing::info!(
                "host copies of textures the title fills are each made with memory of their own (VICTORY_TEXTURE_HEAPS=0)"
            );
        }
        on
    })
}

/// Whether placed textures are filled orange before their first write
/// (`VICTORY_PLACED_MARK=1`, a diagnostic) rather than zeros where needed.
pub(crate) fn mark_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_MARK").is_some_and(|v| v == "1"))
}

impl Heaps {
    /// Lets go of heaps left empty at an earlier call (their last texture
    /// is gone by now), keeping [`EMPTY_KEPT`] of them.
    fn purge(&mut self) -> Vec<Heap> {
        let mut kept = 0;
        let mut gone = Vec::new();
        for entry in &mut self.list {
            let Some(heap) = entry else { continue };
            if heap.used == 0 && heap.empty_at.is_some_and(|at| at < self.calls) {
                if kept >= EMPTY_KEPT {
                    STATS[2].fetch_add(1, Relaxed);
                    STATS[3].fetch_sub(HEAP_BYTES, Relaxed);
                    gone.extend(entry.take());
                } else {
                    kept += 1;
                }
            }
        }
        gone
    }

    /// The heaps as [`choose`] takes them.
    fn shape(&self) -> Vec<Option<(u64, u32, u32)>> {
        self.list
            .iter()
            .map(|h| h.as_ref().map(|h| (h.size, h.used, h.free.len() as u32)))
            .collect()
    }

    /// A free slot of heap `index`.
    fn take_at(&mut self, index: usize) -> Option<(usize, u32)> {
        let heap = self.list[index].as_mut()?;
        let slot = heap.free.pop()?;
        heap.used += 1;
        heap.empty_at = None;
        Some((index, slot))
    }

    fn give_back(&mut self, index: usize, slot: u32) {
        let calls = self.calls;
        let Some(Some(heap)) = self.list.get_mut(index) else {
            return;
        };
        heap.free.push(slot);
        heap.used = heap.used.saturating_sub(1);
        if heap.used == 0 {
            heap.empty_at = Some(calls);
        }
    }

    fn slack(&self) -> u64 {
        self.list
            .iter()
            .flatten()
            .map(|h| h.free.len() as u64 * h.size)
            .sum()
    }
}

/// The slot size for a texture of `bytes` bytes and `alignment`, if it is
/// one for a heap: whole grains (not powers of two: ccs03's 600 KiB
/// textures in 1 MiB slots held about 1 GB more than their textures).
fn slot_size(bytes: u64, alignment: u64) -> Option<u64> {
    (bytes != u64::MAX && bytes <= LARGEST && alignment <= GRAIN)
        .then(|| bytes.max(GRAIN).next_multiple_of(GRAIN))
}

/// A host texture of description `desc` placed in a shared heap, in state
/// `state`; `None` if it is not one for a heap (then it is made as
/// before). The caller passes only textures the title fills, without a
/// clear value.
pub(crate) fn place(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    sweep();
    // A texture of more than one plane (planar video formats, depth and
    // stencil) has subresources past its levels and layers, which its upload
    // does not copy (`texture::staging`'s footprints are levels times
    // layers): it stays committed.
    if planes(device, desc.Format) != 1 {
        STATS[6].fetch_add(1, Relaxed);
        return None;
    }
    // SAFETY: a plain query about one description.
    let info = unsafe { device.GetResourceAllocationInfo(0, std::slice::from_ref(desc)) };
    let size = slot_size(info.SizeInBytes, info.Alignment)?;
    let mut gone = Vec::new();
    // Asked before the heaps' lock (its line takes that lock).
    let drain = pressure();
    let (index, slot, heap) = {
        let mut all = heaps();
        all.calls += 1;
        gone.extend(all.purge());
        let (index, slot) = match choose(&all.shape(), size, drain) {
            Choice::Slot(i) => all.take_at(i)?,
            Choice::Commit => {
                STATS[7].fetch_add(1, Relaxed);
                return None;
            }
            Choice::Make => {
                let slack = all.slack();
                if slack > SLACK_MOST {
                    return None;
                }
                let heap = make_heap(device)?;
                let made_so_far = STATS[0].fetch_add(1, Relaxed) + 1;
                let alive = STATS[3].fetch_add(HEAP_BYTES, Relaxed) + HEAP_BYTES;
                if made_so_far.is_power_of_two() || made_so_far.is_multiple_of(32) {
                    tracing::info!(
                        made = made_so_far,
                        let_go = STATS[2].load(Relaxed),
                        alive_mb = alive >> 20,
                        free_slots_mb = slack >> 20,
                        textures = STATS[1].load(Relaxed),
                        given_back = STATS[4].load(Relaxed),
                        filled = STATS[5].load(Relaxed),
                        refused_planes = STATS[6].load(Relaxed),
                        "texture heaps (VICTORY_TEXTURE_HEAPS)"
                    );
                }
                let made = Heap {
                    heap,
                    size,
                    free: (0..(HEAP_BYTES / size) as u32).rev().collect(),
                    used: 0,
                    empty_at: None,
                };
                let i = all
                    .list
                    .iter()
                    .position(Option::is_none)
                    .unwrap_or(all.list.len());
                if i == all.list.len() {
                    all.list.push(Some(made));
                } else {
                    all.list[i] = Some(made);
                }
                all.take_at(i)?
            }
        };
        let heap = all.list[index].as_ref()?.heap.clone();
        (index, slot, heap)
    };
    // Heaps let go outside the lock (each a kernel call).
    drop(gone);
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a texture at its own slot of the heap, which nothing else
    // uses; the out pointer is ours.
    let made = unsafe {
        device.CreatePlacedResource(
            &heap,
            u64::from(slot) * size,
            desc,
            state,
            None,
            &mut texture,
        )
    };
    let mut all = heaps();
    match (made, texture) {
        (Ok(()), Some(texture)) => {
            all.placed
                .get_or_insert_with(HashMap::new)
                .insert(texture.as_raw() as usize, (index, slot));
            drop(all);
            UNWRITTEN
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashSet::new)
                .insert(texture.as_raw() as usize);
            STATS[1].fetch_add(1, Relaxed);
            Some(texture)
        }
        (made, _) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(error = ?made.err(), "a texture could not be placed in a shared heap; made with its own memory");
            });
            all.give_back(index, slot);
            None
        }
    }
}

fn make_heap(device: &ID3D12Device) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP_BYTES,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut made: Option<ID3D12Heap> = None;
    // SAFETY: plain creation; the out pointer is ours.
    if unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made) }.is_ok()
        && made.is_some()
    {
        return made;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!("no heap for host textures: they are made with their own memory")
    });
    None
}

/// A texture's place in a heap, given back when this is dropped.
struct Place(usize, u32);

impl Drop for Place {
    fn drop(&mut self) {
        STATS[4].fetch_add(1, Relaxed);
        heaps().give_back(self.0, self.1);
    }
}

/// The bytes of the free slots in all heaps (room for textures, though the
/// card counts them as in use).
pub(crate) fn slack() -> u64 {
    if !on() {
        return 0;
    }
    heaps().slack()
}

/// The host copy `texture` goes (its `HostTexture` is dropped): if it has a
/// place in a heap, the place waits until no list holds the texture
/// ([`sweep`]).
pub(crate) fn release(texture: &ID3D12Resource) {
    if !on() {
        return;
    }
    let raw = texture.as_raw() as usize;
    let place = heaps().placed.as_mut().and_then(|p| p.remove(&raw));
    let Some((index, slot)) = place else {
        return;
    };
    if let Some(set) = UNWRITTEN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(&raw);
    }
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((texture.clone(), Place(index, slot)));
}

/// Gives back the places of released textures that only we hold now, once
/// the submissions begun by then have finished.
fn sweep() {
    let free: Vec<(ID3D12Resource, Place)> = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return;
        }
        let (free, held) = std::mem::take(&mut *pending)
            .into_iter()
            .partition(|(texture, _)| crate::host::references(texture) == 1);
        *pending = held;
        free
    };
    for entry in free {
        crate::host::retire(entry);
    }
}

/// Whether `texture` is placed and not written yet.
pub(crate) fn unwritten(texture: &ID3D12Resource) -> bool {
    on() && UNWRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(texture.as_raw() as usize)))
}

/// `texture` was written whole (its upload or fill was submitted).
pub(crate) fn wrote(raw: usize) {
    if let Some(set) = UNWRITTEN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(&raw);
    }
}

/// Records in `list` a fill of every subresource of placed `texture`, which
/// is in the copy destination state: zeros, or with `mark` the orange mark.
/// The fill counts as its first write once the list is submitted.
pub(crate) fn fill(list: &crate::host::HostList, texture: &ID3D12Resource, mark: bool) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let d = crate::desc_cache::resource_desc!(&texture);
    let subresources = subresources(&d);
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subresources as usize];
    let mut rows = vec![0u32; subresources as usize];
    let mut total = 0u64;
    // SAFETY: outputs for `subresources` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let Some((buffer, data)) = list.upload(host, total) else {
        return;
    };
    // SAFETY: a mapped buffer of `total` bytes, just made.
    let bytes = unsafe { std::slice::from_raw_parts_mut(data, total as usize) };
    bytes.fill(0);
    if mark {
        for (f, &rows) in footprints.iter().zip(&rows) {
            let pitch = f.Footprint.RowPitch as usize;
            for z in 0..f.Footprint.Depth as usize {
                for row in 0..rows as usize {
                    let at = f.Offset as usize + (z * rows as usize + row) * pitch;
                    let end = (at + pitch).min(bytes.len());
                    mark_row(d.Format.0, row, &mut bytes[at..end]);
                }
            }
        }
    }
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    STATS[5].fetch_add(u64::from(subresources), Relaxed);
    let raw = texture.as_raw() as usize;
    list.defer_host(move || wrote(raw));
}

/// The orange mark (1, 0.5, 0, 1) for one row of a footprint (a row of
/// blocks for BC formats, as an orange/black checker of blocks); other
/// formats are left zeros.
fn mark_row(format: i32, row: usize, out: &mut [u8]) {
    const RGBA: [u8; 4] = [255, 128, 0, 255];
    const BGRA: [u8; 4] = [0, 128, 255, 255];
    // BC1: colour 0 orange in 5:6:5, every index 0.
    const BC1: [u8; 8] = [0x00, 0xfc, 0, 0, 0, 0, 0, 0];
    let bc7 = bc7_orange();
    let (unit, pattern, checker): (usize, &[u8], bool) = match format {
        27..=29 => (4, &RGBA, false),
        87 | 90 | 91 => (4, &BGRA, false),
        70..=72 => (8, &BC1, true),
        76..=78 => (16, &BC3, true),
        97..=99 => (16, &bc7, true),
        _ => return,
    };
    for (i, chunk) in out.chunks_exact_mut(unit).enumerate() {
        if !checker || (i + row) % 2 == 0 {
            chunk.copy_from_slice(pattern);
        }
    }
}

/// BC3: alpha 255 throughout (both ends 255, every index 0), then the BC1
/// orange.
const BC3: [u8; 16] = [255, 255, 0, 0, 0, 0, 0, 0, 0x00, 0xfc, 0, 0, 0, 0, 0, 0];

/// A BC7 mode 6 block of one colour: both ends red 255, green 129, blue 1,
/// alpha 255 (7-bit ends 127/64/0/127 with p-bits 1), every index 0.
fn bc7_orange() -> [u8; 16] {
    let mut v: u128 = 1 << 6; // mode 6
    let mut at = 7;
    for value in [127u128, 127, 64, 64, 0, 0, 127, 127, 1, 1] {
        let width = if at >= 63 { 1 } else { 7 };
        v |= value << at;
        at += width;
    }
    v.to_le_bytes()
}

#[cfg(test)]
mod tests {
    use super::Choice;

    /// The fullest heap with room; under pressure, heaps under a quarter
    /// used are left to drain (committed if only those have room).
    #[test]
    fn mostly_free_heaps_drain_under_pressure() {
        let k = 64u64 << 10;
        // 16 slots each: 2 used, 10 used, full, another size.
        let heaps = [
            Some((k, 2, 14)),
            Some((k, 10, 6)),
            Some((k, 16, 0)),
            Some((2 * k, 1, 7)),
            None,
        ];
        assert_eq!(super::choose(&heaps, k, false), Choice::Slot(1));
        assert_eq!(super::choose(&heaps, k, true), Choice::Slot(1));
        let only_free = [Some((k, 2, 14)), Some((k, 16, 0))];
        assert_eq!(super::choose(&only_free, k, false), Choice::Slot(0));
        assert_eq!(super::choose(&only_free, k, true), Choice::Commit);
        assert_eq!(super::choose(&only_free, 4 * k, true), Choice::Make);
        assert_eq!(super::choose(&[], k, true), Choice::Make);
    }

    /// Slots are whole 64 KiB grains, for textures of at most 1 MB with an
    /// alignment of at most 64 KiB.
    #[test]
    fn slots_are_whole_grains_of_small_textures() {
        let k = 1u64 << 10;
        assert_eq!(super::slot_size(4 * k, 4 * k), Some(64 * k));
        assert_eq!(super::slot_size(600 * k, 64 * k), Some(640 * k));
        assert_eq!(super::slot_size(1 << 20, 64 * k), Some(1 << 20));
        assert_eq!(super::slot_size((1 << 20) + 1, 64 * k), None);
        assert_eq!(super::slot_size(64 * k, 4 << 20), None, "MSAA alignment");
        assert_eq!(super::slot_size(u64::MAX, 64 * k), None);
    }

    /// The BC7 mark decodes as mode 6 with the ends and p-bits set.
    #[test]
    fn bc7_mark_is_mode_six_orange() {
        let b = u128::from_le_bytes(super::bc7_orange());
        assert_eq!(b & 0x7f, 1 << 6, "mode 6");
        let field = |at: u32, width: u32| ((b >> at) & ((1 << width) - 1)) as u32;
        assert_eq!((field(7, 7), field(14, 7)), (127, 127), "red");
        assert_eq!((field(21, 7), field(28, 7)), (64, 64), "green");
        assert_eq!((field(35, 7), field(42, 7)), (0, 0), "blue");
        assert_eq!((field(49, 7), field(56, 7)), (127, 127), "alpha");
        assert_eq!((field(63, 1), field(64, 1)), (1, 1), "p-bits");
        assert_eq!(b >> 65, 0, "indices");
    }

    /// The mark: whole pixels for RGBA8, a block checker for BC.
    #[test]
    fn mark_rows() {
        let mut row = [0u8; 8];
        super::mark_row(28, 0, &mut row);
        assert_eq!(row, [255, 128, 0, 255, 255, 128, 0, 255]);
        let mut blocks = [0u8; 16];
        super::mark_row(71, 1, &mut blocks);
        assert_eq!(&blocks[..8], &[0; 8], "row 1 starts black");
        assert_eq!(&blocks[8..], &[0x00, 0xfc, 0, 0, 0, 0, 0, 0]);
        let mut other = [7u8; 4];
        super::mark_row(2, 0, &mut other);
        assert_eq!(
            other, [7; 4],
            "other formats untouched (zeros from the fill)"
        );
    }
}
