//! The vk side of the title's descriptors (`VICTORY_BACKEND=vk`, work package
//! P3; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.5, H01-H09).
//!
//! The title writes records into descriptor memory of its own (`descriptor.rs`
//! gives them their own format: a tag and two words naming a view). Under vk,
//! every way a record changes ends in [`mirror`]: the `Create*View` calls
//! (H02-H06) and the copies (H07) through `descriptor::mirror`, and the raw
//! writes of records into a placed heap (H08) through
//! `descriptor::sync_heaps` and [`sync_record`]. The record is decoded
//! (`victory_decode::view`, P0) and written to victory-vk's heaps; nothing
//! D3D12 runs.
//!
//! **Slots.** The title makes one shader-visible view heap (1,245,184 slots)
//! and one 128-slot sampler heap (runs 1109/1111). Title slot = vk slot: the
//! first heap of each kind that is made claims victory-vk's heap
//! ([`heap_made`]); a second one is logged once, counted, and gets none.
//!
//! **Kinds.** Each view slot remembers the null kind of what it last held, so
//! a record that goes (a stale generation, a released resource, the title
//! zeroing it) writes a null of the kind the shader expects (L14); a slot
//! that never held anything is left as it is.
//!
//! **Seam for P2.** [`texture_view`] is where textures get their image
//! descriptor; until vk-mem's textures exist it writes nothing, and the slot
//! gets a null of its kind and a count ([`Counts::textures_pending`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use victory_decode::view::{Reduction, Sampler};
use victory_mem::Range;
use victory_vk::Format;
use victory_vk::backend::Backend;
use victory_vk::desc::{BufferDesc, NullKind, SamplerDesc, TITLE_SLOTS};

use crate::descriptor::{Heap, View};
use crate::object::This;

/// Sampler slots kept apart for the title's heap (the backend's heap has
/// 4,096; the title's has 128).
const SAMPLER_SLOTS: usize = 4096;

/// Whether this process runs the Vulkan backend.
pub(crate) fn selected() -> bool {
    crate::backend::selected() == crate::backend::Backend::Vk
}

/// The vk backend, when this process runs on it and it was made.
fn active() -> Option<&'static Backend> {
    if !selected() {
        return None;
    }
    crate::backend::vk()
}

// ---- counters ---------------------------------------------------------

/// What the descriptor side did since the process began (H01-H09).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Descriptors written to the view heap for a buffer (constant, storage
    /// or texel).
    pub written: u64,
    /// Null descriptors written for a record that names nothing usable
    /// (gone, unknown, empty, a format with no mapping, a resolve miss).
    pub nulls: u64,
    /// Texture views that got a null until P2's textures exist.
    pub textures_pending: u64,
    /// Addresses a descriptor named that resolved to nothing (the resolver
    /// counts them too).
    pub resolve_misses: u64,
    /// Samplers written to the sampler heap.
    pub sampler_writes: u64,
    /// Slots the sync path found changed in a placed heap (H08).
    pub raw_slots: u64,
    /// Slots copied inside the view heap (`Heap::copy_slots`, H07).
    pub copied_slots: u64,
    /// Records for a shader-visible heap that is not victory-vk's.
    pub extra_heap_writes: u64,
    /// Shader-visible heaps made after the first of their kind.
    pub extra_heaps: u64,
    /// Claimed heaps whose memory the kernel does not write-watch: raw
    /// writes there are not seen.
    pub untracked_heaps: u64,
    /// Writes victory-vk's heaps refused (a slot past their end, a sampler
    /// slot taken by a static sampler).
    pub refused: u64,
    /// Records that are no view of their heap's kind (a sampler in the view
    /// heap, a view in the sampler heap).
    pub unsupported: u64,
}

const N: usize = 12;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
const WRITTEN: usize = 0;
const NULLS: usize = 1;
const TEXTURES_PENDING: usize = 2;
const RESOLVE_MISSES: usize = 3;
const SAMPLER_WRITES: usize = 4;
const RAW_SLOTS: usize = 5;
const COPIED_SLOTS: usize = 6;
const EXTRA_HEAP_WRITES: usize = 7;
const EXTRA_HEAPS: usize = 8;
const UNTRACKED_HEAPS: usize = 9;
const REFUSED: usize = 10;
const UNSUPPORTED: usize = 11;

fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// The counters now.
pub(crate) fn counts() -> Counts {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    Counts {
        written: c(WRITTEN),
        nulls: c(NULLS),
        textures_pending: c(TEXTURES_PENDING),
        resolve_misses: c(RESOLVE_MISSES),
        sampler_writes: c(SAMPLER_WRITES),
        raw_slots: c(RAW_SLOTS),
        copied_slots: c(COPIED_SLOTS),
        extra_heap_writes: c(EXTRA_HEAP_WRITES),
        extra_heaps: c(EXTRA_HEAPS),
        untracked_heaps: c(UNTRACKED_HEAPS),
        refused: c(REFUSED),
        unsupported: c(UNSUPPORTED),
    }
}

/// Runs `say` the first time `flag` is seen unset.
fn once(flag: &AtomicBool, say: impl FnOnce()) {
    if !flag.swap(true, Relaxed) {
        say();
    }
}

// ---- heaps ------------------------------------------------------------

/// The title heaps (their addresses) that hold victory-vk's slots: views and
/// samplers. 0: none.
static VIEWS_HEAP: AtomicUsize = AtomicUsize::new(0);
static SAMPLERS_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Per slot of a claimed heap: the null kind of what the slot last held, and
/// the fingerprint of the record last seen there ([`fingerprint`]; 0: none).
struct Table {
    kinds: Box<[AtomicU8]>,
    seen: Box<[AtomicU64]>,
}

fn table(samplers: bool) -> &'static Table {
    static VIEWS: OnceLock<Table> = OnceLock::new();
    static SAMPLERS: OnceLock<Table> = OnceLock::new();
    let (cell, n) = if samplers {
        (&SAMPLERS, SAMPLER_SLOTS)
    } else {
        (&VIEWS, TITLE_SLOTS as usize)
    };
    cell.get_or_init(|| Table {
        kinds: (0..n).map(|_| AtomicU8::new(0)).collect(),
        seen: (0..n).map(|_| AtomicU64::new(0)).collect(),
    })
}

/// The samplers written, by slot (a sampler heap cannot be read back).
fn held() -> &'static Mutex<HashMap<u32, SamplerDesc>> {
    static HELD: OnceLock<Mutex<HashMap<u32, SamplerDesc>>> = OnceLock::new();
    HELD.get_or_init(Mutex::default)
}

/// A shader-visible heap was made at `at` (`count` descriptors; `tracked`:
/// its memory is write-watched, so raw record writes are seen). The first
/// of each kind is victory-vk's heap.
pub(crate) fn heap_made(at: usize, samplers: bool, count_: u32, tracked: bool) {
    let claim = if samplers {
        &SAMPLERS_HEAP
    } else {
        &VIEWS_HEAP
    };
    let kind = if samplers { "sampler" } else { "view" };
    if claim.compare_exchange(0, at, Relaxed, Relaxed).is_err() {
        count(EXTRA_HEAPS, 1);
        static SAID: AtomicBool = AtomicBool::new(false);
        once(&SAID, || {
            tracing::warn!(
                kind,
                count = count_,
                "vk: a second shader-visible heap of its kind: it gets no vk slots"
            )
        });
        return;
    }
    // A new heap starts with no record seen.
    let t = table(samplers);
    t.seen.iter().for_each(|s| s.store(0, Relaxed));
    if samplers {
        held().lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    tracing::info!(
        kind,
        count = count_,
        tracked,
        "vk: a shader-visible heap gets vk slots"
    );
    if !tracked {
        count(UNTRACKED_HEAPS, 1);
        static SAID: AtomicBool = AtomicBool::new(false);
        once(&SAID, || {
            tracing::warn!(
                kind,
                "vk: a shader-visible heap that is not write-watched: records the title copies into it as bytes are not seen"
            )
        });
    }
}

/// The title heap at `at` is gone.
pub(crate) fn heap_gone(at: usize) {
    let views = VIEWS_HEAP.compare_exchange(at, 0, Relaxed, Relaxed).is_ok();
    let samplers = SAMPLERS_HEAP
        .compare_exchange(at, 0, Relaxed, Relaxed)
        .is_ok();
    if views || samplers {
        tracing::info!(samplers, counts = ?counts(), "vk: a heap with vk slots is gone");
    }
}

/// Whether the heap at `at` is victory-vk's heap of its kind.
pub(crate) fn claimed(at: usize, samplers: bool) -> bool {
    let claim = if samplers {
        &SAMPLERS_HEAP
    } else {
        &VIEWS_HEAP
    };
    at != 0 && claim.load(Relaxed) == at
}

// ---- slot kinds -------------------------------------------------------

fn code(k: NullKind) -> u8 {
    match k {
        NullKind::SampledImage => 1,
        NullKind::StorageImage => 2,
        NullKind::UniformTexel => 3,
        NullKind::StorageTexel => 4,
        NullKind::Uniform => 5,
        NullKind::Storage => 6,
    }
}

fn kind_from(code: u8) -> Option<NullKind> {
    Some(match code {
        1 => NullKind::SampledImage,
        2 => NullKind::StorageImage,
        3 => NullKind::UniformTexel,
        4 => NullKind::StorageTexel,
        5 => NullKind::Uniform,
        6 => NullKind::Storage,
        _ => return None,
    })
}

/// Whether a slot of this kind has an entry in the strides table.
fn is_buffer_view(k: NullKind) -> bool {
    matches!(
        k,
        NullKind::UniformTexel | NullKind::StorageTexel | NullKind::Storage
    )
}

// ---- decoding (pure) ---------------------------------------------------

/// How a buffer view's descriptor is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// A raw or structured buffer: a storage buffer descriptor.
    Storage,
    /// A typed buffer: a texel buffer descriptor of this format.
    Texel(Format),
}

/// What a view record asks of the heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// A constant buffer view: title address and size.
    Cbv { address: u64, size: u32 },
    /// A buffer shader or unordered view of `len` bytes at `address`.
    Buffer {
        address: u64,
        len: u64,
        shape: Shape,
        writable: bool,
        stride: u32,
    },
    /// A texture view (P2's).
    Texture { unordered: bool },
    /// A sampler.
    Sampler,
    /// Nothing that can be written: a null of this kind.
    Null(NullKind),
}

/// The null kind a buffer view of `shape` has.
fn buffer_kind(shape: Shape, writable: bool) -> NullKind {
    match (shape, writable) {
        (Shape::Storage, _) => NullKind::Storage,
        (Shape::Texel(_), true) => NullKind::StorageTexel,
        (Shape::Texel(_), false) => NullKind::UniformTexel,
    }
}

/// The plan of a buffer view over the buffer at `base` (a title address):
/// `words` its ten description words (the PC layout), `unordered` for an
/// unordered access view.
pub(crate) fn buffer_plan(base: u64, words: &[u32; 10], unordered: bool) -> Plan {
    let bv = if unordered {
        victory_decode::view::uav_buffer(words)
    } else {
        victory_decode::view::srv_buffer(words)
    };
    let Some((address, len)) = bv.range(base) else {
        return Plan::Null(NullKind::Storage);
    };
    let shape = if bv.stride > 0 || bv.raw {
        Shape::Storage
    } else {
        // A typed view: a color format of one texel per element.
        match victory_vk::fmt::from_dxgi(bv.format) {
            Some(f) if f.aspect == vk::ImageAspectFlags::COLOR && f.block == (1, 1) => {
                Shape::Texel(f.vk)
            }
            _ => {
                return Plan::Null(if unordered {
                    NullKind::StorageTexel
                } else {
                    NullKind::UniformTexel
                });
            }
        }
    };
    Plan::Buffer {
        address,
        len,
        shape,
        writable: unordered,
        stride: bv.stride,
    }
}

/// What `view` asks of the heap. `buffer_base` gives the title address of a
/// resource object that is a buffer (`None`: a texture, or no resource).
pub(crate) fn plan(view: &View, buffer_base: impl Fn(usize) -> Option<u64>) -> Plan {
    const BUFFER: u32 = 1;
    match view {
        View::Constant(address, size) => Plan::Cbv {
            address: *address,
            size: *size,
        },
        View::Shader(r, desc) | View::Unordered(r, _, desc) => {
            let unordered = matches!(view, View::Unordered(..));
            match (buffer_base(*r), desc) {
                (Some(base), Some(d)) => buffer_plan(base, d, unordered),
                // A buffer with no description of its own: nothing says how
                // to read it.
                (Some(_), None) => Plan::Null(NullKind::Storage),
                (None, Some(d)) if d[1] == BUFFER => Plan::Null(NullKind::Storage),
                (None, _) if *r == 0 => Plan::Null(if unordered {
                    NullKind::StorageImage
                } else {
                    NullKind::SampledImage
                }),
                (None, _) => Plan::Texture { unordered },
            }
        }
        View::Placed(unordered, resource, desc) => {
            if resource[0] == BUFFER {
                let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                buffer_plan(base, words, *unordered)
            } else {
                Plan::Texture {
                    unordered: *unordered,
                }
            }
        }
        View::Sampler(_) | View::ConsoleSampler(_) => Plan::Sampler,
    }
}

/// The sampler a 13-word description (D3D12's `D3D12_SAMPLER_DESC` layout:
/// filter, three address modes, LOD bias, anisotropy, comparison function,
/// border color, LOD range) describes.
pub(crate) fn sampler_of_d3d(w: &[u32; 13]) -> Sampler {
    let f = |i: usize| f32::from_bits(w[i]);
    let filter = w[0];
    let anisotropic = filter & 0x40 != 0;
    Sampler {
        min_linear: filter & 0x10 != 0,
        mag_linear: filter & 0x04 != 0,
        mip_linear: filter & 0x01 != 0,
        anisotropic,
        reduction: match (filter >> 7) & 3 {
            1 => Reduction::Comparison,
            2 => Reduction::Minimum,
            3 => Reduction::Maximum,
            _ => Reduction::Standard,
        },
        address: [w[1], w[2], w[3]],
        mip_lod_bias: f(4),
        max_anisotropy: if anisotropic { w[5].clamp(1, 16) } else { 1 },
        comparison: w[6].max(1),
        border: [f(7), f(8), f(9), f(10)],
        min_lod: f(11),
        max_lod: f(12),
    }
}

/// The Vulkan border color of `rgba`: one of the three fixed ones, or a
/// custom color (as bits).
fn border_of(rgba: [f32; 4]) -> (vk::BorderColor, Option<[u32; 4]>) {
    match rgba {
        [0.0, 0.0, 0.0, 0.0] => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
        [0.0, 0.0, 0.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_BLACK, None),
        [1.0, 1.0, 1.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_WHITE, None),
        _ => (
            vk::BorderColor::FLOAT_CUSTOM_EXT,
            Some(rgba.map(f32::to_bits)),
        ),
    }
}

/// victory-vk's sampler description of `s` (address modes and comparison
/// numbered as D3D12 does).
pub(crate) fn sampler_desc(s: &Sampler) -> SamplerDesc {
    let address = |m: u32| match m {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let filter = |linear: bool| {
        if linear || s.anisotropic {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let addresses = s.address.map(address);
    // The border color only matters to a sampler that uses it; the rest share
    // one object whatever the title left there.
    let border = addresses
        .iter()
        .any(|&a| a == vk::SamplerAddressMode::CLAMP_TO_BORDER)
        .then(|| border_of(s.border))
        .unwrap_or((vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None));
    SamplerDesc {
        mag: filter(s.mag_linear),
        min: filter(s.min_linear),
        mip: if s.mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        address: addresses,
        mip_bias: s.mip_lod_bias.to_bits(),
        max_anisotropy: if s.anisotropic {
            s.max_anisotropy.clamp(1, 16)
        } else {
            1
        },
        compare: (s.reduction == Reduction::Comparison)
            .then(|| vk::CompareOp::from_raw((s.comparison.clamp(1, 8) - 1) as i32)),
        min_lod: s.min_lod.to_bits(),
        max_lod: s.max_lod.to_bits(),
        border: border.0,
        border_rgba: border.1,
        reduction: match s.reduction {
            Reduction::Minimum => vk::SamplerReductionMode::MIN,
            Reduction::Maximum => vk::SamplerReductionMode::MAX,
            _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        },
        unnormalized: false,
    }
}

/// What names the record `words` for the sync: `key ^ tag * K`, 0 only for
/// the empty record. Two records of ours with equal words are the same view
/// (the key is `generation << 32 | i`, `descriptor::record_key`).
pub(crate) fn fingerprint(words: [u32; 3]) -> u64 {
    let f = (u64::from(words[2]) << 32 | u64::from(words[1]))
        ^ u64::from(words[0]).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if f == 0 && words != [0; 3] { 1 } else { f }
}

/// The first three words of a record's bytes.
fn words_of(record: &[u8]) -> Option<[u32; 3]> {
    let w = |i: usize| {
        Some(u32::from_le_bytes(
            record.get(i * 4..i * 4 + 4)?.try_into().ok()?,
        ))
    };
    Some([w(0)?, w(1)?, w(2)?])
}

// ---- writing ----------------------------------------------------------

/// Title descriptor `index` of `heap` was written with the record at
/// `handle`: the funnel of the `Create*View` calls and the copies (H02-H07).
pub(crate) fn mirror(heap: &Heap, index: u32, handle: u64) {
    mirror_words(heap, index, crate::descriptor::record_words(handle));
}

/// [`mirror`] by handle (`HostHeap::mirror_title`'s way in).
pub(crate) fn mirror_handle(handle: u64) {
    crate::descriptor::mirror(handle);
}

/// [`mirror`] for a record read from a page copy (the sync, H08).
pub(crate) fn mirror_words(heap: &Heap, index: u32, words: [u32; 3]) {
    let Some(b) = active() else { return };
    let samplers = heap.samplers();
    if !claimed(heap as *const Heap as usize, samplers) {
        count(EXTRA_HEAP_WRITES, 1);
        return;
    }
    let view = crate::descriptor::view_of_words(words);
    if samplers {
        write_sampler(b, index, view);
    } else {
        write_view(b, index, view);
    }
    if let Some(seen) = table(samplers).seen.get(index as usize) {
        seen.store(fingerprint(words), Relaxed);
    }
}

/// The sync (H08) read `record` at title slot `index` of the claimed heap:
/// mirrored unless it is the record last seen there. True if it was.
pub(crate) fn sync_record(heap: &Heap, index: u32, record: &[u8]) -> bool {
    let Some(words) = words_of(record) else {
        return false;
    };
    let Some(seen) = table(heap.samplers()).seen.get(index as usize) else {
        count(REFUSED, 1);
        return false;
    };
    if seen.load(Relaxed) == fingerprint(words) {
        return false;
    }
    count(RAW_SLOTS, 1);
    mirror_words(heap, index, words);
    true
}

/// The card address range `[address, address + len)` in the current
/// snapshot; a miss is counted (here and by the resolver).
fn resolve(b: &Backend, address: u64, len: u64) -> Option<victory_vk::addr::Resolved> {
    let mut snap = b.addr();
    match b.resolve(&mut snap, address, Some(len)) {
        Ok(r) => Some(r),
        Err(_) => {
            count(RESOLVE_MISSES, 1);
            None
        }
    }
}

/// A descriptor naming title memory `title` into `slot`, pinning it and
/// letting go of what the slot named before.
fn put_buffer(b: &Backend, slot: u32, desc: &BufferDesc, title: Range) -> bool {
    match b.heap.write_buffer(&b.dev, slot, desc, Some(title)) {
        Ok(old) => {
            b.engine.pin(title);
            if let Some(old) = old {
                b.engine.unpin(old);
            }
            count(WRITTEN, 1);
            true
        }
        Err(e) => {
            refused(&e);
            false
        }
    }
}

/// A null of `kind` into `slot`, letting go of what the slot named.
fn null_of(b: &Backend, slot: u32, kind: NullKind) -> bool {
    match b.heap.write_null(slot, kind) {
        Ok(old) => {
            if let Some(old) = old {
                b.engine.unpin(old);
            }
            true
        }
        Err(e) => {
            refused(&e);
            false
        }
    }
}

/// [`null_of`], counted as a null written for a record with nothing usable.
fn put_null(b: &Backend, slot: u32, kind: NullKind) {
    if null_of(b, slot, kind) {
        count(NULLS, 1);
    }
}

fn refused(e: &victory_vk::Error) {
    count(REFUSED, 1);
    static SAID: AtomicBool = AtomicBool::new(false);
    once(
        &SAID,
        || tracing::warn!(error = %e, "vk: a descriptor write was refused"),
    );
}

/// The seam P2 fills (vk-mem's textures): write the image descriptor of the
/// texture `view` names (a shader view, or unordered if `unordered`) into
/// `slot` and note the slot with `ViewCache::note_slot`. True if it did.
/// Until textures exist: nothing is written.
pub(crate) fn texture_view(_b: &Backend, _slot: u32, _view: &View, _unordered: bool) -> bool {
    false
}

/// A view record `view` (none: the record names no live view) of the view
/// heap's slot `index`.
fn write_view(b: &Backend, index: u32, view: Option<View>) {
    let t = table(false);
    let (Some(kind_cell), true) = (t.kinds.get(index as usize), index < b.heap.slots) else {
        count(REFUSED, 1);
        return;
    };
    let before = kind_from(kind_cell.load(Relaxed));
    let Some(view) = view else {
        // Not a view of ours (never written, or a view that went): the slot
        // reads a null of the kind it held; one that held nothing is left.
        if let Some(kind) = before {
            put_null(b, index, kind);
            if is_buffer_view(kind) {
                b.strides.clear(index);
            }
        }
        return;
    };
    let buffer_base =
        |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
    // The kind the slot holds afterwards, and its strides entry if it is a
    // buffer view.
    let (now, strides) = match plan(&view, buffer_base) {
        Plan::Cbv { address, size } => {
            let len = u64::from(size);
            let wrote = len > 0
                && resolve(b, address, len).is_some_and(|r| {
                    let desc = BufferDesc::Cbv {
                        address: r.address,
                        len,
                    };
                    put_buffer(b, index, &desc, Range::new(address, len))
                });
            if !wrote {
                put_null(b, index, NullKind::Uniform);
            }
            (NullKind::Uniform, None)
        }
        Plan::Buffer {
            address,
            len,
            shape,
            writable,
            stride,
        } => {
            let kind = buffer_kind(shape, writable);
            let wrote = len > 0
                && resolve(b, address, len).is_some_and(|r| {
                    let desc = match shape {
                        Shape::Storage => BufferDesc::Storage {
                            address: r.address,
                            len,
                            writable,
                        },
                        Shape::Texel(format) => BufferDesc::Texel {
                            address: r.address,
                            len,
                            format,
                            writable,
                        },
                    };
                    put_buffer(b, index, &desc, Range::new(address, len))
                });
            if !wrote {
                put_null(b, index, kind);
            }
            (kind, Some((stride, address)))
        }
        Plan::Texture { unordered } => {
            let kind = if unordered {
                NullKind::StorageImage
            } else {
                NullKind::SampledImage
            };
            if !texture_view(b, index, &view, unordered) {
                count(TEXTURES_PENDING, 1);
                null_of(b, index, kind);
            }
            (kind, None)
        }
        Plan::Sampler => {
            // A sampler in the view heap: nothing a shader reads there.
            count(UNSUPPORTED, 1);
            return;
        }
        Plan::Null(kind) => {
            put_null(b, index, kind);
            (kind, None)
        }
    };
    kind_cell.store(code(now), Relaxed);
    match strides {
        Some((stride, address)) if is_buffer_view(now) => b.strides.set(index, stride, address),
        _ if before.is_some_and(is_buffer_view) => b.strides.clear(index),
        _ => {}
    }
}

/// A sampler record of the sampler heap's slot `index`.
fn write_sampler(b: &Backend, index: u32, view: Option<View>) {
    let sampler = match view {
        Some(View::Sampler(w)) => sampler_of_d3d(&w),
        Some(View::ConsoleSampler(w)) => victory_decode::view::console_sampler(&w),
        // No record, or a record of nothing: a sampler already there stays
        // (the cache has no null sampler).
        None => return,
        Some(_) => {
            count(UNSUPPORTED, 1);
            return;
        }
    };
    let desc = sampler_desc(&sampler);
    let written = b
        .views
        .sampler(&b.dev, &desc)
        .and_then(|s| b.samplers.write(&b.dev, index, s));
    match written {
        Ok(()) => {
            count(SAMPLER_WRITES, 1);
            held()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index, desc);
        }
        Err(e) => refused(&e),
    }
}

/// `CopyDescriptorsSimple` of `count` descriptors of `kind` from `src` to
/// `dst` (the title's bytes are copied already). True if this took the whole
/// call: nothing to do (the destination is no shader-visible heap), or
/// victory-vk's view heap copied slot to slot. False: the caller mirrors each
/// destination slot, which decodes its record again (samplers, and copies out
/// of a heap that is not shader-visible). Under D3D12 always false.
pub(crate) fn copy_views(kind: u32, dst: u64, src: u64, count_: u32) -> bool {
    if !selected() {
        return false;
    }
    if count_ == 0 {
        return true;
    }
    let Some((dst_heap, to)) = crate::descriptor::shader_slot(dst) else {
        return true;
    };
    if kind != 0 || dst_heap.samplers() {
        return false;
    }
    let Some((src_heap, from)) = crate::descriptor::shader_slot(src) else {
        return false;
    };
    let at = dst_heap as *const Heap as usize;
    if at != src_heap as *const Heap as usize || !claimed(at, false) {
        return false;
    }
    let Some(b) = active() else { return true };
    let Ok(old) = b.heap.copy_slots(to, from, count_) else {
        return false;
    };
    // The copies name their ranges again; what they replaced is let go of.
    for slot in to..to + count_ {
        if let Some(r) = b.heap.title_of(slot) {
            b.engine.pin(r);
        }
    }
    for r in old {
        b.engine.unpin(r);
    }
    b.strides.copy_slots(to, from, count_);
    // The slots' kinds and last seen records follow (the bytes are the same).
    let t = table(false);
    let (n, first, second) = (count_ as usize, from as usize, to as usize);
    // (copy_slots checked both runs against the vk heap, which is the table's size)
    let kinds: Vec<u8> = t.kinds[first..first + n]
        .iter()
        .map(|k| k.load(Relaxed))
        .collect();
    let seen: Vec<u64> = t.seen[first..first + n]
        .iter()
        .map(|s| s.load(Relaxed))
        .collect();
    for i in 0..n {
        t.kinds[second + i].store(kinds[i], Relaxed);
        t.seen[second + i].store(seen[i], Relaxed);
    }
    count(COPIED_SLOTS, u64::from(count_));
    true
}

/// The null kind slot `index` of the view heap holds (tests).
#[cfg(test)]
pub(crate) fn kind_at(index: u32) -> Option<NullKind> {
    kind_from(table(false).kinds.get(index as usize)?.load(Relaxed))
}

/// The sampler written to slot `index` of the sampler heap (tests).
#[cfg(test)]
pub(crate) fn sampler_at(index: u32) -> Option<SamplerDesc> {
    held()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&index)
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, Iid, S_OK, slot};
    use victory_vk::desc::heap::{ADDRESSES_AT, STRIDES_BYTES};

    const MIB: usize = 1 << 20;

    // ---- pure helpers (CPU) ----

    // P3, vk-lead 12-02: the 13-word sampler description is D3D12's
    // D3D12_SAMPLER_DESC: 0x55 is the anisotropic filter, bit 7 a comparison
    // sampler.
    #[test]
    fn vk_cpu_d3d_sampler_words_decode() {
        let mut w = [0u32; 13];
        w[0] = 0x55;
        w[1..4].copy_from_slice(&[1, 3, 4]);
        w[4] = 0.5f32.to_bits();
        w[5] = 40;
        w[6] = 4;
        w[7..11].copy_from_slice(&[0, 0, 0, 1.0f32.to_bits()]);
        w[12] = 1000.0f32.to_bits();
        let s = sampler_of_d3d(&w);
        assert!(s.anisotropic && s.min_linear && s.mag_linear && s.mip_linear);
        assert_eq!(s.reduction, Reduction::Standard);
        assert_eq!(s.address, [1, 3, 4]);
        assert_eq!((s.mip_lod_bias, s.max_anisotropy), (0.5, 16));
        assert_eq!(s.border, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!((s.min_lod, s.max_lod), (0.0, 1000.0));
        // Point min, linear mag, point mip; a comparison (bit 7); not aniso.
        w[0] = 0x84;
        let s = sampler_of_d3d(&w);
        assert!(!s.anisotropic && !s.min_linear && s.mag_linear && !s.mip_linear);
        assert_eq!(s.reduction, Reduction::Comparison);
        assert_eq!(s.max_anisotropy, 1);
        assert_eq!(s.comparison, 4);
        w[0] = 0x100;
        assert_eq!(sampler_of_d3d(&w).reduction, Reduction::Minimum);
        w[0] = 0x180;
        assert_eq!(sampler_of_d3d(&w).reduction, Reduction::Maximum);
    }

    // P3, vk-lead 12-02: a decoded sampler becomes victory-vk's description:
    // address modes numbered as D3D12, comparison function minus one, the
    // border color only where an axis uses it.
    #[test]
    fn vk_cpu_sampler_maps_to_vk() {
        let mut w = [0u32; 13];
        w[0] = 0x85; // a comparison; linear magnification and mips, point min
        w[1..4].copy_from_slice(&[1, 2, 5]);
        w[6] = 2;
        w[11] = 0;
        w[12] = 8.0f32.to_bits();
        w[7..11].copy_from_slice(&[0, 0, 0, 1.0f32.to_bits()]);
        let d = sampler_desc(&sampler_of_d3d(&w));
        assert_eq!(
            d.address,
            [
                vk::SamplerAddressMode::REPEAT,
                vk::SamplerAddressMode::MIRRORED_REPEAT,
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
            ]
        );
        assert_eq!(d.compare, Some(vk::CompareOp::LESS));
        assert_eq!(d.reduction, vk::SamplerReductionMode::WEIGHTED_AVERAGE);
        assert_eq!((d.mag, d.min), (vk::Filter::LINEAR, vk::Filter::NEAREST));
        assert_eq!(d.mip, vk::SamplerMipmapMode::LINEAR);
        assert_eq!(d.max_anisotropy, 1);
        assert_eq!(d.max_lod, 8.0f32.to_bits());
        // No axis at the border: its color is not part of the sampler.
        assert_eq!(d.border, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        assert_eq!(d.border_rgba, None);
        // A border axis: opaque black is a fixed color, any other custom.
        w[3] = 4;
        let d = sampler_desc(&sampler_of_d3d(&w));
        assert_eq!(d.border, vk::BorderColor::FLOAT_OPAQUE_BLACK);
        w[7..11].copy_from_slice(&[0.25f32.to_bits(), 0, 0, 1.0f32.to_bits()]);
        let d = sampler_desc(&sampler_of_d3d(&w));
        assert_eq!(d.border, vk::BorderColor::FLOAT_CUSTOM_EXT);
        assert_eq!(
            d.border_rgba,
            Some([0.25f32.to_bits(), 0, 0, 1.0f32.to_bits()])
        );
        // Anisotropy, and the min/max reductions.
        w[5] = 8;
        w[0] = 0x55;
        let d = sampler_desc(&sampler_of_d3d(&w));
        assert_eq!(d.reduction, vk::SamplerReductionMode::WEIGHTED_AVERAGE);
        assert_eq!((d.max_anisotropy, d.compare), (8, None));
        assert_eq!((d.mag, d.min), (vk::Filter::LINEAR, vk::Filter::LINEAR));
        w[0] = 0x100 | 0x15;
        assert_eq!(
            sampler_desc(&sampler_of_d3d(&w)).reduction,
            vk::SamplerReductionMode::MIN
        );
        w[0] = 0x180 | 0x15;
        assert_eq!(
            sampler_desc(&sampler_of_d3d(&w)).reduction,
            vk::SamplerReductionMode::MAX
        );
    }

    /// A placed buffer view's description (16 words, the PC layout of the
    /// shader view, then the address).
    fn srv_words(first: u32, num: u32, stride: u32, flags: u32, format: u32, at: u64) -> [u32; 16] {
        [
            format,
            1,
            0x1688,
            0,
            first,
            0,
            num,
            stride,
            flags,
            0,
            at as u32,
            (at >> 32) as u32,
            0,
            0,
            0,
            0,
        ]
    }

    fn uav_words(first: u32, num: u32, stride: u32, flags: u32, format: u32, at: u64) -> [u32; 16] {
        [
            format,
            1,
            first,
            0,
            num,
            stride,
            0,
            0,
            flags,
            0,
            at as u32,
            (at >> 32) as u32,
            0,
            0,
            0,
            0,
        ]
    }

    fn buffer_resource(len: u64) -> [u32; 14] {
        let mut r = [0u32; 14];
        r[0] = 1;
        r[4] = len as u32;
        r[5] = (len >> 32) as u32;
        r
    }

    fn texture_resource() -> [u32; 14] {
        let mut r = [0u32; 14];
        r[0] = 3;
        r[4] = 64;
        r[6] = 64;
        r
    }

    // P3, vk-lead 12-02: each kind of record the title writes asks the heap
    // for the right descriptor: structured and raw buffers are storage
    // buffers, typed ones texel buffers (writable for a UAV), a bad format is
    // a null of the texel kind, textures wait for P2.
    #[test]
    fn vk_cpu_plan_by_view_kind() {
        let none = |_: usize| None;
        let at = 0x2_0000_0000u64;
        assert_eq!(
            plan(&View::Constant(at, 256), none),
            Plan::Cbv {
                address: at,
                size: 256
            }
        );
        // Structured: stride 16, from element 4.
        let v = View::Placed(
            false,
            buffer_resource(0x1000),
            srv_words(4, 64, 16, 0, 0, at),
        );
        assert_eq!(
            plan(&v, none),
            Plan::Buffer {
                address: at + 64,
                len: 1024,
                shape: Shape::Storage,
                writable: false,
                stride: 16
            }
        );
        // Raw unordered: 4 bytes an element.
        let v = View::Placed(
            true,
            buffer_resource(0x1000),
            uav_words(8, 100, 0, 1, 0, at),
        );
        assert_eq!(
            plan(&v, none),
            Plan::Buffer {
                address: at + 32,
                len: 400,
                shape: Shape::Storage,
                writable: true,
                stride: 0
            }
        );
        // Typed: R32_FLOAT (41), shader and unordered.
        let v = View::Placed(
            false,
            buffer_resource(0x1000),
            srv_words(0, 64, 0, 0, 41, at),
        );
        let Plan::Buffer { shape, len, .. } = plan(&v, none) else {
            panic!("a typed buffer view is a buffer");
        };
        assert_eq!((shape, len), (Shape::Texel(Format::R32_SFLOAT), 256));
        let v = View::Placed(
            true,
            buffer_resource(0x1000),
            uav_words(0, 64, 0, 0, 41, at),
        );
        assert!(matches!(
            plan(&v, none),
            Plan::Buffer {
                shape: Shape::Texel(_),
                writable: true,
                ..
            }
        ));
        // No format, no stride, not raw: nothing to read it as. A depth
        // format is no texel format either.
        let v = View::Placed(
            false,
            buffer_resource(0x1000),
            srv_words(0, 64, 0, 0, 0, at),
        );
        assert_eq!(plan(&v, none), Plan::Null(NullKind::Storage));
        let v = View::Placed(
            false,
            buffer_resource(0x1000),
            srv_words(0, 64, 0, 0, 40, at),
        );
        assert_eq!(plan(&v, none), Plan::Null(NullKind::UniformTexel));
        // Textures, placed and by object; a null resource is a null.
        let tex = View::Placed(true, texture_resource(), uav_words(0, 1, 0, 0, 28, at));
        assert_eq!(plan(&tex, none), Plan::Texture { unordered: true });
        let mut d = [0u32; 10];
        d[0] = 28;
        d[1] = 4;
        assert_eq!(
            plan(&View::Shader(0x1000, Some(d)), none),
            Plan::Texture { unordered: false }
        );
        assert_eq!(
            plan(&View::Shader(0, Some(d)), none),
            Plan::Null(NullKind::SampledImage)
        );
        // A resource object that is a buffer gives the view's base.
        let mut d = [0u32; 10];
        d[1] = 1;
        d[6] = 8;
        d[7] = 4;
        let base = |r: usize| (r == 0x1000).then_some(at);
        assert_eq!(
            plan(&View::Shader(0x1000, Some(d)), base),
            Plan::Buffer {
                address: at,
                len: 32,
                shape: Shape::Storage,
                writable: false,
                stride: 4
            }
        );
        assert_eq!(plan(&View::Sampler([0; 13]), none), Plan::Sampler);
        assert_eq!(plan(&View::ConsoleSampler([0; 27]), none), Plan::Sampler);
    }

    // P3, vk-lead 12-02: the sync tells a changed record from the one last
    // seen by its fingerprint: equal for the same words, different for
    // neighbours (entries i and i + 1 of one generation), zero for none.
    #[test]
    fn vk_cpu_record_fingerprints_tell_records_apart() {
        let tag = u32::from_le_bytes(*b"vVIE");
        assert_eq!(fingerprint([0, 0, 0]), 0);
        assert_ne!(fingerprint([tag, 2, 1]), fingerprint([tag, 3, 1]));
        assert_ne!(fingerprint([tag, 2, 1]), fingerprint([tag, 2, 2]));
        assert_eq!(fingerprint([tag, 2, 1]), fingerprint([tag, 2, 1]));
        assert_ne!(fingerprint([tag, 0, 0]), 0);
        let bytes: Vec<u8> = [tag, 7, 9, 0xaaaa]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(words_of(&bytes), Some([tag, 7, 9]));
        assert_eq!(words_of(&bytes[..11]), None);
    }

    // P3, vk-lead 12-02: a slot's kind is kept as one byte and comes back.
    #[test]
    fn vk_cpu_slot_kinds_round_trip() {
        assert_eq!(kind_from(0), None);
        for k in [
            NullKind::SampledImage,
            NullKind::StorageImage,
            NullKind::UniformTexel,
            NullKind::StorageTexel,
            NullKind::Uniform,
            NullKind::Storage,
        ] {
            assert_eq!(kind_from(code(k)), Some(k));
        }
        assert!(is_buffer_view(NullKind::Storage) && !is_buffer_view(NullKind::Uniform));
    }

    // ---- through the vtables, on the card ----

    /// Runs the test in a child with the vk backend (it is latched once per
    /// process). `true` in the child, where the test does its work. Run
    /// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
    /// inherits).
    fn in_vk(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        crate::test_child::run_in_child(
            "vkdesc",
            &["vkdesc::tests::gpu_vk_"],
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    /// In the child: the vk backend exists, and the arena glue is attached.
    fn backend() -> &'static Backend {
        crate::vk_arenas::register();
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
    }

    /// 32 MiB of write-watched title memory, a class A reservation the card
    /// imports when it first names an address in it. Never freed.
    fn title() -> usize {
        static AT: OnceLock<usize> = OnceLock::new();
        *AT.get_or_init(|| {
            backend();
            let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
            assert!(mem.write_watch, "the title's memory is write-watched");
            let (at, len) = (mem.ptr as usize, mem.len);
            // Class A: cached private memory, reserved and committed at once.
            crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
            crate::vk_arenas::on_committed(at, len);
            at
        })
    }

    /// A descriptor heap of the title.
    struct TitleHeap {
        this: This,
        start: u64,
        step: u64,
    }

    impl TitleHeap {
        fn handle(&self, i: u32) -> u64 {
            self.start + u64::from(i) * self.step
        }
        fn at(&self) -> usize {
            crate::descriptor::heap(self.this) as *const Heap as usize
        }
    }

    impl Drop for TitleHeap {
        fn drop(&mut self) {
            release(self.this);
        }
    }

    fn release(o: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
    }

    fn dev() -> This {
        crate::device::device()
    }

    /// `CreateDescriptorHeap` through the device's table: `kind` 0 views, 1
    /// samplers; shader-visible ones are placed at `at` (title memory).
    fn make_heap(kind: u32, count: u32, visible: bool, at: Option<usize>) -> TitleHeap {
        #[repr(C)]
        struct Extended {
            kind: u32,
            count: u32,
            flags: u32,
            nodes: u32,
            address: u64,
            size: u64,
        }
        let step = if kind == 0 { 32 } else { 16 };
        let d = Extended {
            kind,
            count,
            flags: u32::from(visible),
            nodes: 0,
            address: at.map_or(0, |a| a as u64),
            size: at.map_or(0, |_| u64::from(count) * step),
        };
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(This, *const Extended, *const Iid, *mut This) -> HRESULT,
        >(dev(), 0x70);
        assert_eq!(
            create(dev(), &d, &crate::descriptor::HEAP_IIDS[0], &mut out),
            S_OK
        );
        let start = slot::<extern "system" fn(This) -> u64>(out, 0x48)(out);
        TitleHeap {
            this: out,
            start,
            step,
        }
    }

    fn create_cbv(handle: u64, address: u64, size: u32) {
        let desc = [address as u32, (address >> 32) as u32, size, 0];
        slot::<extern "system" fn(This, *const [u32; 4], u64)>(dev(), 0x88)(dev(), &desc, handle);
    }

    fn create_placed(unordered: bool, resource: [u32; 14], view: [u32; 16], handle: u64) {
        let offset = if unordered { 0x238 } else { 0x230 };
        slot::<extern "system" fn(This, *const [u32; 14], *const [u32; 16], u64)>(dev(), offset)(
            dev(),
            &resource,
            &view,
            handle,
        );
    }

    fn create_sampler(w: [u32; 13], handle: u64) {
        slot::<extern "system" fn(This, *const [u32; 13], u64)>(dev(), 0xb0)(dev(), &w, handle);
    }

    fn create_sampler_x(w: [u32; 27], handle: u64) {
        slot::<extern "system" fn(This, *const [u32; 27], u64)>(dev(), 0x1e8)(dev(), &w, handle);
    }

    fn copy_simple(count: u32, dst: u64, src: u64, kind: u32) {
        slot::<extern "system" fn(This, u32, u64, u64, u32)>(dev(), 0xc0)(
            dev(),
            count,
            dst,
            src,
            kind,
        );
    }

    /// `CopyDescriptors`, one range each side.
    fn copy_ranges(dst: (u64, u32), src: (u64, u32), kind: u32) {
        slot::<
            extern "system" fn(This, u32, *const u64, *const u32, u32, *const u64, *const u32, u32),
        >(dev(), 0xb8)(dev(), 1, &dst.0, &dst.1, 1, &src.0, &src.1, kind);
    }

    /// Bytes of the descriptor at `handle`.
    fn record_at(handle: u64) -> [u8; 32] {
        // SAFETY: a descriptor slot of ours, 32 bytes in a heap of views.
        unsafe { (handle as *const [u8; 32]).read_unaligned() }
    }

    /// The title writes a record as bytes (no API call).
    fn write_raw(handle: u64, record: [u8; 32]) {
        // SAFETY: a descriptor slot in write-watched title memory of ours.
        unsafe { (handle as *mut [u8; 32]).write_unaligned(record) };
    }

    fn range(at: u64, len: u64) -> Option<victory_mem::Range> {
        Some(victory_mem::Range::new(at, len))
    }

    /// The strides table's (stride, address) of each of `slots`, read back
    /// by a copy.
    fn strides_of(b: &Backend, slots: &[u32]) -> Vec<(u32, u64)> {
        let dev = &b.dev;
        let back = dev
            .buffer(
                STRIDES_BYTES,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("a readback buffer");
        dev.once(|cb| {
            let r = [vk::BufferCopy::default().size(STRIDES_BYTES)];
            // SAFETY: both buffers live until the wait inside `once`.
            unsafe {
                dev.device
                    .cmd_copy_buffer(cb, b.strides.buffer, back.buffer, &r)
            };
            dev.host_read_barrier(cb);
        })
        .expect("the copy runs (10 s limit)");
        let w = back.words();
        let out = slots
            .iter()
            .map(|&s| {
                let i = (ADDRESSES_AT / 4) as usize + s as usize * 2;
                (w[s as usize], u64::from(w[i]) | (u64::from(w[i + 1]) << 32))
            })
            .collect();
        dev.free(&back);
        out
    }

    /// What changed in the counters since `before`.
    fn since(before: Counts) -> Counts {
        let n = counts();
        Counts {
            written: n.written - before.written,
            nulls: n.nulls - before.nulls,
            textures_pending: n.textures_pending - before.textures_pending,
            resolve_misses: n.resolve_misses - before.resolve_misses,
            sampler_writes: n.sampler_writes - before.sampler_writes,
            raw_slots: n.raw_slots - before.raw_slots,
            copied_slots: n.copied_slots - before.copied_slots,
            extra_heap_writes: n.extra_heap_writes - before.extra_heap_writes,
            extra_heaps: n.extra_heaps - before.extra_heaps,
            untracked_heaps: n.untracked_heaps - before.untracked_heaps,
            refused: n.refused - before.refused,
            unsupported: n.unsupported - before.unsupported,
        }
    }

    // P3, vk-lead 12-02 (H02, H03, H04, H09): a constant buffer view and
    // buffer shader and unordered views made through the device's table land
    // in the vk heap (the slot names the title range it views) and in the
    // strides table; a view that resolves to nothing is a null, counted; a
    // record that goes leaves a null of its kind and clears its entry.
    #[test]
    fn gpu_vk_buffer_views_land_in_the_heap_and_the_strides_table() {
        if !in_vk("gpu_vk_buffer_views_land_in_the_heap_and_the_strides_table") {
            return;
        }
        let b = backend();
        let base = title();
        let heap = make_heap(0, 256, true, Some(base));
        assert!(claimed(heap.at(), false), "the first view heap is vk's");
        let data = (base + 0x20000) as u64;
        let before = counts();

        create_cbv(heap.handle(3), data, 256);
        create_placed(
            false,
            buffer_resource(0x10000),
            srv_words(4, 64, 16, 0, 0, data + 0x1000),
            heap.handle(4),
        );
        create_placed(
            true,
            buffer_resource(0x10000),
            uav_words(8, 100, 0, 1, 0, data + 0x4000),
            heap.handle(5),
        );
        // Typed views (R32_FLOAT) over class A: a texel buffer each, shader
        // and unordered.
        create_placed(
            false,
            buffer_resource(0x10000),
            srv_words(0, 64, 0, 0, 41, data + 0x8000),
            heap.handle(6),
        );
        create_placed(
            true,
            buffer_resource(0x10000),
            uav_words(0, 32, 0, 0, 41, data + 0xA000),
            heap.handle(8),
        );
        // An address the title never reserved.
        create_cbv(heap.handle(7), 0x10, 256);

        let got = since(before);
        assert_eq!(
            (got.written, got.nulls, got.resolve_misses),
            (5, 1, 1),
            "{got:?}"
        );
        assert_eq!(
            (got.refused, got.textures_pending, got.extra_heap_writes),
            (0, 0, 0)
        );
        let held = |s: u32| b.heap.title_of(s);
        assert_eq!(held(3), range(data, 256));
        assert_eq!(held(4), range(data + 0x1000 + 64, 1024));
        assert_eq!(held(5), range(data + 0x4000 + 32, 400));
        assert_eq!(held(6), range(data + 0x8000, 256));
        assert_eq!(held(8), range(data + 0xA000, 128));
        assert_eq!(held(7), None, "a miss is a null");
        assert_eq!(kind_at(3), Some(NullKind::Uniform));
        assert_eq!(kind_at(4), Some(NullKind::Storage));
        assert_eq!(kind_at(5), Some(NullKind::Storage));
        assert_eq!(kind_at(6), Some(NullKind::UniformTexel));
        assert_eq!(kind_at(8), Some(NullKind::StorageTexel));
        assert_eq!(kind_at(7), Some(NullKind::Uniform));
        assert_eq!(
            strides_of(b, &[3, 4, 5, 6, 7, 8]),
            vec![
                (0, 0),
                (16, data + 0x1000 + 64),
                (0, data + 0x4000 + 32),
                (0, data + 0x8000),
                (0, 0),
                (0, data + 0xA000)
            ]
        );

        // The structured slot made a constant buffer view: no stride left.
        create_cbv(heap.handle(4), data + 0x2000, 512);
        assert_eq!(held(4), range(data + 0x2000, 512));
        assert_eq!(kind_at(4), Some(NullKind::Uniform));
        assert_eq!(strides_of(b, &[4]), vec![(0, 0)]);

        // The title zeroes the record of the raw unordered view and the
        // slot is mirrored: a null storage buffer, no strides entry.
        let before = counts();
        write_raw(heap.handle(5), [0; 32]);
        crate::descriptor::mirror(heap.handle(5));
        assert_eq!(since(before).nulls, 1);
        assert_eq!(held(5), None);
        assert_eq!(kind_at(5), Some(NullKind::Storage));
        assert_eq!(strides_of(b, &[5]), vec![(0, 0)]);
        // A slot that never held anything stays as it is.
        let before = counts();
        crate::descriptor::mirror(heap.handle(100));
        assert_eq!(since(before).nulls, 0);

        drop(heap);
        assert_eq!(VIEWS_HEAP.load(Relaxed), 0, "the claim goes with the heap");
        vvl_clean();
    }

    // P3, vk-lead 12-02 (H06): a sampler in each encoding (D3D12's 13 words,
    // the console's 27) is decoded, made by the view cache and written to the
    // sampler heap at its title slot.
    #[test]
    fn gpu_vk_samplers_of_both_encodings_land_in_the_sampler_heap() {
        if !in_vk("gpu_vk_samplers_of_both_encodings_land_in_the_sampler_heap") {
            return;
        }
        backend();
        let base = title() + 2 * MIB;
        let heap = make_heap(1, 128, true, Some(base));
        assert!(claimed(heap.at(), true), "the first sampler heap is vk's");
        let before = counts();

        // Linear everything, wrap / clamp / border (opaque black).
        let mut w = [0u32; 13];
        w[0] = 0x15;
        w[1..4].copy_from_slice(&[1, 3, 4]);
        w[6] = 1;
        w[7..11].copy_from_slice(&[0, 0, 0, 1.0f32.to_bits()]);
        w[12] = 1000.0f32.to_bits();
        create_sampler(w, heap.handle(0));
        // The console's: bilinear mag, point min, linear mips, clamp, a
        // less-or-equal test.
        let mut x = [0u32; 27];
        x[1] = 1;
        x[3] = 2;
        x[6..9].copy_from_slice(&[3, 3, 3]);
        x[10] = 1000.0f32.to_bits();
        x[16] = 4;
        create_sampler_x(x, heap.handle(1));

        let got = since(before);
        assert_eq!(
            (got.sampler_writes, got.refused, got.unsupported),
            (2, 0, 0)
        );
        let a = sampler_at(0).expect("slot 0 written");
        assert_eq!(a, sampler_desc(&sampler_of_d3d(&w)));
        assert_eq!(
            (a.mag, a.min, a.mip),
            (
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR
            )
        );
        assert_eq!(a.address[2], vk::SamplerAddressMode::CLAMP_TO_BORDER);
        assert_eq!(a.border, vk::BorderColor::FLOAT_OPAQUE_BLACK);
        assert_eq!(a.compare, None);
        let c = sampler_at(1).expect("slot 1 written");
        assert_eq!(c, sampler_desc(&victory_decode::view::console_sampler(&x)));
        assert_eq!((c.mag, c.min), (vk::Filter::LINEAR, vk::Filter::NEAREST));
        assert_eq!(c.compare, Some(vk::CompareOp::LESS_OR_EQUAL));
        assert_eq!(c.max_lod, 1000.0f32.to_bits());
        // Nothing else was written, and no slot of the view heap.
        assert_eq!(sampler_at(2), None);
        assert_eq!(got.written + got.nulls, 0);

        drop(heap);
        vvl_clean();
    }

    // P3, vk-lead 12-02 (H07): CopyDescriptorsSimple and CopyDescriptors.
    // Views copied inside the vk heap are slot copies (ranges, strides and
    // kinds follow, overlapping runs included); views copied from a heap that
    // is not shader-visible, and samplers, are decoded again at their
    // destination.
    #[test]
    fn gpu_vk_copied_descriptors_follow_their_sources() {
        if !in_vk("gpu_vk_copied_descriptors_follow_their_sources") {
            return;
        }
        let b = backend();
        let base = title() + 3 * MIB;
        let views = make_heap(0, 256, true, Some(base));
        let samplers = make_heap(1, 128, true, Some(base + 0x10000));
        let cpu = make_heap(0, 16, false, None);
        let data = (base + 0x20000) as u64;
        let held = |s: u32| b.heap.title_of(s);

        // Inside the heap: a constant buffer view and a structured one.
        create_cbv(views.handle(10), data, 256);
        create_placed(
            false,
            buffer_resource(0x10000),
            srv_words(0, 64, 16, 0, 0, data + 0x1000),
            views.handle(11),
        );
        let before = counts();
        copy_simple(2, views.handle(20), views.handle(10), 0);
        let got = since(before);
        assert_eq!((got.copied_slots, got.written), (2, 0), "{got:?}");
        assert_eq!(held(20), range(data, 256));
        assert_eq!(held(21), range(data + 0x1000, 1024));
        assert_eq!(kind_at(20), Some(NullKind::Uniform));
        assert_eq!(kind_at(21), Some(NullKind::Storage));
        assert_eq!(strides_of(b, &[20, 21]), vec![(0, 0), (16, data + 0x1000)]);
        // Overlapping, the destination above the source: 10, 11 go to 11, 12.
        copy_simple(2, views.handle(11), views.handle(10), 0);
        assert_eq!(held(11), range(data, 256));
        assert_eq!(held(12), range(data + 0x1000, 1024));
        assert_eq!(strides_of(b, &[11, 12]), vec![(0, 0), (16, data + 0x1000)]);
        // The records are the title's bytes: the sync finds nothing new.
        assert_eq!(record_at(views.handle(12)), record_at(views.handle(21)));
        let before = counts();
        crate::descriptor::sync_heaps();
        assert_eq!(since(before).raw_slots, 0);

        // From a heap of the title's that is not shader-visible: decoded.
        create_cbv(cpu.handle(0), data + 0x2000, 256);
        create_cbv(cpu.handle(1), data + 0x3000, 128);
        let before = counts();
        copy_simple(2, views.handle(30), cpu.handle(0), 0);
        let got = since(before);
        assert_eq!((got.written, got.copied_slots), (2, 0), "{got:?}");
        assert_eq!(held(30), range(data + 0x2000, 256));
        assert_eq!(held(31), range(data + 0x3000, 128));
        copy_ranges((views.handle(40), 2), (cpu.handle(0), 2), 0);
        assert_eq!(held(40), range(data + 0x2000, 256));
        assert_eq!(held(41), range(data + 0x3000, 128));
        // Into a heap the title keeps to itself: nothing happens.
        let before = counts();
        copy_simple(2, cpu.handle(4), cpu.handle(0), 0);
        assert_eq!(since(before), Counts::default());

        // Samplers have no slot copy: the destination record is decoded.
        let mut w = [0u32; 13];
        w[0] = 0x15;
        w[1..4].copy_from_slice(&[1, 1, 1]);
        w[6] = 1;
        w[12] = 1000.0f32.to_bits();
        create_sampler(w, samplers.handle(0));
        let mut x = [0u32; 27];
        x[1] = 1;
        x[6..9].copy_from_slice(&[3, 3, 3]);
        x[10] = 8.0f32.to_bits();
        create_sampler_x(x, samplers.handle(1));
        let before = counts();
        copy_simple(2, samplers.handle(5), samplers.handle(0), 1);
        let got = since(before);
        assert_eq!((got.sampler_writes, got.copied_slots), (2, 0), "{got:?}");
        assert_eq!(sampler_at(5), sampler_at(0));
        assert_eq!(sampler_at(6), sampler_at(1));
        assert_ne!(sampler_at(5), sampler_at(6));

        drop((views, samplers, cpu));
        vvl_clean();
    }

    // P3, vk-lead 12-02 (H08): a record the title copies into a placed heap
    // as bytes, with no API call, is found by the sync from the heap's
    // write-watched pages and mirrored; a record seen again is not; one the
    // title zeroes leaves a null of its kind. Counted as raw slots.
    #[test]
    fn gpu_vk_raw_record_writes_are_found_by_the_sync() {
        if !in_vk("gpu_vk_raw_record_writes_are_found_by_the_sync") {
            return;
        }
        let b = backend();
        let base = title() + 4 * MIB;
        let before = counts();
        let views = make_heap(0, 256, true, Some(base));
        assert_eq!(
            since(before).untracked_heaps,
            0,
            "a placed heap in write-watched memory is tracked"
        );
        let cpu = make_heap(0, 16, false, None);
        let data = (base + 0x20000) as u64;
        let held = |s: u32| b.heap.title_of(s);
        // Records made where no heap mirrors them, to be copied as bytes.
        create_cbv(cpu.handle(0), data, 256);
        create_placed(
            false,
            buffer_resource(0x10000),
            srv_words(0, 64, 16, 0, 0, data + 0x1000),
            cpu.handle(1),
        );
        // What the heap's creation left is looked at once.
        crate::descriptor::sync_heaps();

        let before = counts();
        write_raw(views.handle(40), record_at(cpu.handle(0)));
        write_raw(views.handle(41), record_at(cpu.handle(1)));
        crate::descriptor::sync_heaps();
        let got = since(before);
        assert_eq!((got.raw_slots, got.written), (2, 2), "{got:?}");
        assert_eq!(held(40), range(data, 256));
        assert_eq!(held(41), range(data + 0x1000, 1024));
        assert_eq!(kind_at(41), Some(NullKind::Storage));
        assert_eq!(strides_of(b, &[40, 41]), vec![(0, 0), (16, data + 0x1000)]);

        // Nothing written since: nothing looked at. The same record written
        // again: looked at, not mirrored.
        let before = counts();
        crate::descriptor::sync_heaps();
        write_raw(views.handle(40), record_at(cpu.handle(0)));
        crate::descriptor::sync_heaps();
        assert_eq!(since(before).raw_slots, 0);

        // The title clears a slot.
        let before = counts();
        write_raw(views.handle(41), [0; 32]);
        crate::descriptor::sync_heaps();
        let got = since(before);
        assert_eq!((got.raw_slots, got.nulls), (1, 1), "{got:?}");
        assert_eq!(held(41), None);
        assert_eq!(strides_of(b, &[41]), vec![(0, 0)]);
        assert_eq!(held(40), range(data, 256), "the other slot stands");

        drop((views, cpu));
        vvl_clean();
    }

    // P3, vk-lead 12-02 (H03, the P2 seam): a texture view writes a null of
    // its kind and counts as pending until textures exist.
    #[test]
    fn gpu_vk_texture_views_write_a_null_and_count_pending() {
        if !in_vk("gpu_vk_texture_views_write_a_null_and_count_pending") {
            return;
        }
        let b = backend();
        let base = title() + 5 * MIB;
        let heap = make_heap(0, 256, true, Some(base));
        let data = (base + 0x20000) as u64;
        // A buffer view first, so the slot has something to let go of.
        create_cbv(heap.handle(50), data, 256);
        assert_eq!(b.heap.title_of(50), range(data, 256));
        let before = counts();
        create_placed(
            false,
            texture_resource(),
            [
                28,
                4,
                0x1688,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                data as u32,
                (data >> 32) as u32,
                0,
                0,
                0,
                0,
            ],
            heap.handle(50),
        );
        create_placed(
            true,
            texture_resource(),
            [
                28,
                4,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                data as u32,
                (data >> 32) as u32,
                0,
                0,
                0,
                0,
            ],
            heap.handle(51),
        );
        let got = since(before);
        assert_eq!(
            (got.textures_pending, got.written, got.nulls),
            (2, 0, 0),
            "{got:?}"
        );
        assert_eq!(
            b.heap.title_of(50),
            None,
            "the buffer it replaced is let go of"
        );
        assert_eq!(kind_at(50), Some(NullKind::SampledImage));
        assert_eq!(kind_at(51), Some(NullKind::StorageImage));
        drop(heap);
        vvl_clean();
    }

    // P3, vk-lead 12-02 (H01): a second shader-visible heap of a kind gets no
    // vk slots (counted, its records ignored); the claim goes with the heap,
    // and the next one made takes it.
    #[test]
    fn gpu_vk_a_second_view_heap_gets_no_vk_slots() {
        if !in_vk("gpu_vk_a_second_view_heap_gets_no_vk_slots") {
            return;
        }
        let b = backend();
        let base = title() + 6 * MIB;
        let first = make_heap(0, 64, true, Some(base));
        let before = counts();
        let second = make_heap(0, 64, true, Some(base + 0x10000));
        assert_eq!(since(before).extra_heaps, 1);
        assert!(claimed(first.at(), false) && !claimed(second.at(), false));
        let data = (base + 0x20000) as u64;
        let before = counts();
        create_cbv(second.handle(1), data, 256);
        let got = since(before);
        assert_eq!((got.extra_heap_writes, got.written), (1, 0), "{got:?}");
        assert_eq!(b.heap.title_of(1), None);
        // The first heap's slot is another one.
        create_cbv(first.handle(1), data, 256);
        assert_eq!(b.heap.title_of(1), range(data, 256));
        drop(first);
        assert!(!claimed(second.at(), false));
        let third = make_heap(0, 64, true, Some(base + 0x20000 + 0x10000));
        assert!(claimed(third.at(), false), "a free claim is taken");
        drop((second, third));
        vvl_clean();
    }
}
