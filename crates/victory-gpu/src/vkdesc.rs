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
//! **Textures** (P3b). [`texture_view_fast`] gets the texture a record names from
//! `vk_tex` (`lookup`, else `get_or_create`, keyed by the resource as the
//! recorder keys it), makes its view with `ViewCache::get` ([`look`] decodes
//! the record, formats through `pc_format` and `fmt::from_dxgi`, the pair
//! `vk_tex::texture_desc` made the image with), writes the image descriptor
//! and notes the slot with `ViewCache::note_slot`. A texture that cannot be
//! made yet leaves a null of the slot's kind and a count
//! ([`Counts::textures_pending`]); a record the texture cannot show
//! ([`TexCounts::unsupported`]) the same.
//!
//! **The reverse map** (TexKey → slots, [`Rev`]) holds every slot whose
//! record names a texture, with the record, and is kept on texture writes,
//! on the writes that take a slot away (nulls, buffers: before the new
//! descriptor is stored) and on copies. [`repoint`] re-decodes a key's slots
//! against a texture's image (WP-20b's grow and shrink): `note_slot` moves to
//! the new image first, so vk-mem's `forget_image(old)` finds none of them.
//!
//! **One sampler mapping.** [`sampler_desc`] (the 13- and 27-word records) and
//! [`static_sampler_desc`] (the immediate samplers of P4's `vkpipe`) share
//! the address, comparison and filter decoding.

use std::collections::HashMap;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed,
};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use victory_decode::format::pc_format;
use victory_decode::view::{Reduction, Sampler};
use victory_mem::Range;
use victory_shader::emit::StaticSampler;
use victory_vk::Format;
use victory_vk::backend::Backend;
use victory_vk::desc::{BufferDesc, CopyFlags, NullKind, SamplerDesc, TITLE_SLOTS, ViewDesc};
use victory_vk::{fmt, tex};

use crate::descriptor::{Heap, View};
use crate::object::This;
use crate::vk_tex::{TexKey, VkTexture};

/// B4: the sync's card path (`VICTORY_VK_GPU_DESC=1`).
#[path = "vkdesc_gpu.rs"]
pub(crate) mod gpu;

/// True Architecture A: the sync's plain slots decoded on the card
/// (`VICTORY_VK_GPU_DESC_XLAT`, on unless `=0`).
#[path = "vkdesc_arch_a.rs"]
pub(crate) mod arch_a;

/// XLAT-2 (T2.1): the process-wide translated-record cache
/// (`VICTORY_VK_XLAT2=1`).
#[path = "vkdesc_xlat2.rs"]
pub(crate) mod xlat2;

/// T3.1 Phase 1: the bindless view table's events
/// (`VICTORY_VK_BINDLESS_VIEWS=1`, default off).
#[path = "bindless.rs"]
pub(crate) mod bindless;

/// vk-fix-mottled-tex: the image array's consistency audit
/// (`VICTORY_VK_SLOT_AUDIT=1`, diagnostic, default off).
#[path = "vkdesc_slot_audit.rs"]
mod slot_audit;

/// Wave 31: the page sync's scan (`VICTORY_VK_W31_DESC_OPT`).
#[path = "vkdesc_w31.rs"]
pub(crate) mod w31;

/// Wave 35: constant views and lasting nulls without the full path
/// (`VICTORY_VK_W35_OPT`).
#[path = "vkdesc_w35.rs"]
pub(crate) mod w35;

/// B4's 10 s line and CHECK pass (nothing with the card path off), and
/// T3.1's (nothing with `VICTORY_VK_BINDLESS_VIEWS` off).
pub(crate) fn gpu_log_10s() {
    if let Some(b) = active() {
        gpu::log_10s(b);
        arch_a::log_10s(b);
    }
    bindless::log_10s();
}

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
    /// r1s (run 1137: title records the mirror never wrote, even after the
    /// sync): records of ours that name no view, by why. A slot that never
    /// held anything is left as it is for them (zero bytes, which is not a
    /// null for every kind): an entry whose generation went, a placed view
    /// whose shape is unknown, another kind.
    pub gone_entries: u64,
    pub unknown_shapes: u64,
    pub other_kinds: u64,
    /// Nonzero records that are not ours (no `VIEW_TAG`).
    pub not_ours: u64,
    /// r1v: typed views written to the texel array (binding 1).
    pub texels: u64,
}

const N: usize = 17;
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
const GONE_ENTRIES: usize = 12;
const UNKNOWN_SHAPES: usize = 13;
const OTHER_KINDS: usize = 14;
const NOT_OURS: usize = 15;
const TEXELS: usize = 16;

fn count(which: usize, n: u64) {
    thread_local! {
        static LOCAL: std::cell::RefCell<([u64; N], u32)> =
            const { std::cell::RefCell::new(([0; N], 0)) };
    }
    let _ = LOCAL.try_with(|c| {
        let mut guard = c.borrow_mut();
        guard.0[which] += n;
        guard.1 += 1;
        if guard.1 >= 256 {
            for i in 0..N {
                if guard.0[i] != 0 {
                    COUNTS[i].fetch_add(guard.0[i], Relaxed);
                    guard.0[i] = 0;
                }
            }
            guard.1 = 0;
        }
    });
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
        gone_entries: c(GONE_ENTRIES),
        unknown_shapes: c(UNKNOWN_SHAPES),
        other_kinds: c(OTHER_KINDS),
        not_ours: c(NOT_OURS),
        texels: c(TEXELS),
    }
}

/// Why record words `words` name no view (r1s), `None` if they name one.
/// The kind is the generation word's top two bits (`descriptor.rs`:
/// 0 an entry, 1 a constant, 2 a placed view).
pub(crate) fn no_view_why(words: [u32; 3]) -> Option<&'static str> {
    if words == [0; 3] {
        return Some("zero");
    }
    if words[0] != crate::descriptor::VIEW_TAG {
        return Some("not ours");
    }
    if crate::descriptor::view_of_words(words).is_some() {
        return None;
    }
    Some(match words[2] >> 30 {
        0 => "gone entry",
        2 => "unknown shape",
        _ => "other kind",
    })
}

fn count_no_view(words: [u32; 3]) {
    match no_view_why(words) {
        Some("gone entry") => count(GONE_ENTRIES, 1),
        Some("unknown shape") => count(UNKNOWN_SHAPES, 1),
        Some("other kind") => count(OTHER_KINDS, 1),
        Some("not ours") => count(NOT_OURS, 1),
        _ => {}
    }
}

/// r1s: why the view-heap slot `index`, whose title record is `record`, is
/// not written by the mirror: the record names no view (and why), or it
/// names one but the slot's last-seen record is this one (mirrored as
/// nothing before, never retried), or neither (the sync never saw it).
pub(crate) fn unwritten_why(index: u32, record: &[u8]) -> &'static str {
    let Some(words) = words_of(record) else {
        return "short";
    };
    if let Some(why) = no_view_why(words) {
        return why;
    }
    let seen = table(false)
        .slots
        .get(index as usize)
        .is_some_and(|s| s.seen.load(Relaxed) == fingerprint(words));
    if seen {
        "seen as nothing"
    } else {
        "not synced"
    }
}

/// Runs `say` the first time `flag` is seen unset.
fn once(flag: &AtomicBool, say: impl FnOnce()) {
    if !flag.load(Relaxed) && !flag.swap(true, Relaxed) {
        say();
    }
}

// ---- heaps ------------------------------------------------------------

/// The title heaps (their addresses) that hold victory-vk's slots: views and
/// samplers. 0: none.
static VIEWS_HEAP: AtomicUsize = AtomicUsize::new(0);
static SAMPLERS_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Wave 24: pack per-slot `(seen, tex, kind)` into one 16-byte struct so all
/// three fields live on the exact same CPU cache line (cutting 3 DRAM misses
/// per descriptor slot down to 1).
#[repr(C)]
struct SlotMeta {
    seen: AtomicU64,
    tex: AtomicU32,
    kind: AtomicU8,
}

struct Table {
    slots: Box<[SlotMeta]>,
}

/// `SlotMeta`s a cache line, and how far ahead of the slot being synced
/// `sync_page_fast` prefetches them (8 lines: a DRAM miss covers ~30 short
/// unchanged-slot iterations).
const META_PER_LINE: u64 = (64 / std::mem::size_of::<SlotMeta>()) as u64;
const META_AHEAD: u64 = 8 * META_PER_LINE;
const _: () = assert!(std::mem::size_of::<SlotMeta>() == 16);

/// A read prefetch of `p`'s cache line into L1 (a hint: never faults, any
/// address).
#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` only hints the cache; it never faults or reads
    // into the program, whatever the address.
    #[allow(unused_unsafe)]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast::<i8>());
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// Mirrors a reverse-map change of `slot` into the lock-free texture ids.
fn slot_tex(slot: u32, id: u64) {
    if let Some(c) = table(false).slots.get(slot as usize) {
        c.tex.store(u32::try_from(id).unwrap_or(0), Relaxed);
    }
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
        slots: (0..n)
            .map(|_| SlotMeta {
                seen: AtomicU64::new(0),
                tex: AtomicU32::new(0),
                kind: AtomicU8::new(0),
            })
            .collect(),
    })
}

/// The samplers written, by slot (a sampler heap cannot be read back).
fn held() -> &'static Mutex<HashMap<u32, SamplerDesc>> {
    static HELD: OnceLock<Mutex<HashMap<u32, SamplerDesc>>> = OnceLock::new();
    HELD.get_or_init(Mutex::default)
}

/// The memory engine's CPU watches of the claimed heaps' title memory (H08;
/// vk-mem WP-M19): (heap, watch), views then samplers.
static CPU_WATCHES: Mutex<[Option<(usize, victory_mem::engine::CpuWatch)>; 2]> =
    Mutex::new([None, None]);

fn cpu_watches() -> MutexGuard<'static, [Option<(usize, victory_mem::engine::CpuWatch)>; 2]> {
    CPU_WATCHES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Appends to `out` the title ranges of the heap at `at` the CPU wrote since
/// the last call (the engine's CPU watch, H08). `false`: the heap has no
/// watch (not claimed, tracked by the kernel, or not placed).
pub(crate) fn take_cpu_writes(at: usize, out: &mut Vec<Range>) -> bool {
    let Some(b) = active() else { return false };
    let w = cpu_watches();
    let Some((_, watch)) = w.iter().flatten().find(|(h, _)| *h == at) else {
        return false;
    };
    // Read the heap's bytes after this returns (vk-mem's contract): a store
    // before the re-arm is in that read, one after faults into the next take.
    b.engine.take_cpu_writes(*watch, out);
    #[cfg(test)]
    out.append(
        &mut tests::INJECTED_CPU_WRITES
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    true
}

/// vk-eliminate-11mb-cpu-watch: the CPU watches' own-store maps (views, then
/// samplers; null: none), leaked `Arc`s ([`heap_made`]).
static OWN_WRITES: [std::sync::atomic::AtomicPtr<victory_mem::guard::OwnWrites>; 2] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 2];

/// Own copies whose destination record was not the one its slot last saw
/// (a source the title wrote that no sync had read yet), mirrored by
/// [`own_copied`].
pub(crate) static OWN_COPY_CHANGED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_DESC_CPU_WATCH_OPT` (on unless `=0`; flips with
/// `VICTORY_BENCH_AB`): the runtime's own stores into a CPU-watched title
/// heap (`CopyDescriptorsSimple`, `Create*View`) go through the section's own
/// view, so they neither fault nor send the page to the next take's walk.
/// Off: they store at the title address, as before.
pub(crate) fn own_writes_on() -> bool {
    crate::toggled!("VICTORY_VK_DESC_CPU_WATCH_OPT", on)
}

/// Our own store of `bytes` at title address `at`, which the caller mirrors
/// into victory-vk's heaps itself (a record it made, a copy it mirrors or
/// checks with [`own_copied`]). True: written, past the CPU watch (no fault,
/// nothing for the take or the walk). False: the caller stores all of
/// `bytes` at `at` itself (no watched heap there, a page the card or a
/// texture guard has, or the switch off; pages before such a page may hold
/// their part already, the same bytes).
pub(crate) fn own_write(at: u64, bytes: &[u8]) -> bool {
    if !own_writes_on() {
        return false;
    }
    let end = at.saturating_add(bytes.len() as u64);
    for p in &OWN_WRITES {
        let o = p.load(std::sync::atomic::Ordering::Acquire);
        if o.is_null() {
            continue;
        }
        // SAFETY: a leaked `Arc` ([`heap_made`]): never freed.
        let o = std::mem::ManuallyDrop::new(unsafe { std::sync::Arc::from_raw(o.cast_const()) });
        let r = o.range();
        if at >= r.start && end <= r.end {
            return active().is_some_and(|b| b.engine.write_own(&o, at, bytes));
        }
    }
    false
}

/// Our own `CopyDescriptorsSimple` of `len` bytes from `src` to `dst`
/// through [`own_write`]: the source is read first (into a buffer of this
/// thread's), then stored. `Some(true)`: copied past the watch; `Some(false)`:
/// copied at the title address from that buffer (a page [`own_write`] left
/// to it; the source may overlap what it stored); `None`: nothing done, the
/// caller copies.
pub(crate) fn own_copy(dst: u64, src: u64, len: usize) -> Option<bool> {
    if len == 0 || !own_writes_on() || !own_covers(dst, len) {
        return None;
    }
    std::thread_local! {
        static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    BUF.try_with(|b| {
        let mut b = b.try_borrow_mut().ok()?;
        b.clear();
        b.reserve(len);
        // SAFETY: the title's source slots, `len` bytes (as the plain copy
        // reads them); the buffer has room for them.
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const u8, b.as_mut_ptr(), len);
            b.set_len(len);
        }
        if own_write(dst, &b) {
            return Some(true);
        }
        // SAFETY: the title's destination slots, `len` bytes (as the plain
        // copy writes them); the buffer is ours.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, len) };
        Some(false)
    })
    .ok()
    .flatten()
}

/// Whether `[at, at + len)` lies in a heap with an own-store map.
fn own_covers(at: u64, len: usize) -> bool {
    let end = at.saturating_add(len as u64);
    OWN_WRITES.iter().any(|p| {
        let o = p.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: a leaked `Arc` ([`heap_made`]): never freed.
        !o.is_null() && {
            let r = unsafe { &*o }.range();
            at >= r.start && end <= r.end
        }
    })
}

/// After an own copy ([`own_copy`]) that [`copy_views`] took: what the page
/// walk would have done for its `count` destination slots at `dst` (`step`
/// bytes each), which no fault sends it to now. A slot whose record is the
/// one it last saw re-stamps its texture's use (residency); one whose record
/// is not (the copy carried a source's last-seen record, but the title wrote
/// that source since and no sync has read it yet) is mirrored from its bytes
/// now ([`sync_record_with_snap`]).
pub(crate) fn own_copied(dst: u64, count_: u32, step: u64) {
    let Some((heap, to)) = crate::descriptor::shader_slot(dst) else {
        return;
    };
    // Wave H2b: hoist heap claim/table/residency lookups out of the per-slot
    // loop and fast-check `meta.seen == fp` inline (99.996% of copied slots
    // match `seen` and never need `sync_record_with_snap`).
    let samplers = heap.samplers();
    let t = table(samplers);
    let resid = !samplers && crate::vk_tex::residency_on();
    let frame = if resid {
        crate::frame::current() as u32
    } else {
        0
    };
    let tag = crate::descriptor::VIEW_TAG;
    let mut last_use = 0u32;
    let mut changed = 0u64;
    let arch = active().filter(|b| !samplers && arch_a::on(b).is_some());
    for i in 0..count_ {
        let slot = to + i;
        // True Architecture A: a slot the card owns was staged by the copy.
        if let Some(b) = arch
            && arch_a::gpu_owned(b, slot)
        {
            continue;
        }
        let words = crate::descriptor::record_words(dst + u64::from(i) * step);
        if let Some(meta) = t.slots.get(slot as usize)
            && meta.seen.load(Relaxed) == fingerprint(words)
        {
            if resid && words[0] == tag {
                let id = meta.tex.load(Relaxed);
                if id != 0 && id != last_use {
                    crate::vk_tex::note_use(victory_mem::TextureId(id), frame);
                    last_use = id;
                }
            }
            continue;
        }
        let mut record = [0u8; 12];
        for (k, w) in words.iter().enumerate() {
            record[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        if sync_record_with_snap(heap, slot, &record, None) {
            changed += 1;
        }
    }
    if changed != 0 {
        OWN_COPY_CHANGED.fetch_add(changed, Relaxed);
    }
}

/// A shader-visible heap was made at `at` (`count` descriptors; `tracked`:
/// its memory is write-watched, so raw record writes are seen; `placed`: the
/// title memory of a placed heap, its records). The first of each kind is
/// victory-vk's heap. A claimed placed heap the kernel does not watch gets
/// the memory engine's CPU watch (H08, run 1118).
pub(crate) fn heap_made(
    at: usize,
    samplers: bool,
    count_: u32,
    tracked: bool,
    placed: Option<Range>,
) {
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
    t.slots.iter().for_each(|s| s.seen.store(0, Relaxed));
    if samplers {
        held().lock().unwrap_or_else(|e| e.into_inner()).clear();
    } else {
        release_slots();
    }
    let watched = match (tracked, placed, active()) {
        (false, Some(range), Some(b)) => {
            let w = b.engine.watch_cpu(range);
            cpu_watches()[usize::from(samplers)] = Some((at, w));
            // vk-eliminate-11mb-cpu-watch: our own stores into it skip the
            // watch ([`own_write`]); the map is leaked (a heap is made a
            // few times a run).
            if let Some(own) = b.engine.own_writes(w) {
                OWN_WRITES[usize::from(samplers)].store(
                    std::sync::Arc::into_raw(own).cast_mut(),
                    std::sync::atomic::Ordering::Release,
                );
            }
            true
        }
        _ => false,
    };
    tracing::info!(
        kind,
        count = count_,
        tracked,
        watched,
        "vk: a shader-visible heap gets vk slots"
    );
    // T3.1: the view heap's records, bound as t251 if the card has them.
    if !samplers && bindless::on() {
        bindless::heap_claimed(placed, count_);
    }
    if !tracked && !watched {
        count(UNTRACKED_HEAPS, 1);
        static SAID: AtomicBool = AtomicBool::new(false);
        once(&SAID, || {
            tracing::warn!(
                kind,
                "vk: a shader-visible heap that is not watched: records the title copies into it as bytes are not seen"
            )
        });
    }
}

/// The title heap at `at` is gone.
pub(crate) fn heap_gone(at: usize) {
    let gone: Vec<victory_mem::engine::CpuWatch> = {
        let mut w = cpu_watches();
        for (i, e) in w.iter().enumerate() {
            if e.is_some_and(|(h, _)| h == at) {
                // Its own stores are no longer the map's (a store already
                // past this look is ended by the unwatch's reset).
                OWN_WRITES[i].store(std::ptr::null_mut(), std::sync::atomic::Ordering::Release);
            }
        }
        w.iter_mut()
            .filter(|e| e.is_some_and(|(h, _)| h == at))
            .filter_map(|e| e.take().map(|(_, w)| w))
            .collect()
    };
    if let Some(b) = active() {
        for w in gone {
            b.engine.unwatch_cpu(w);
        }
    }
    let views = VIEWS_HEAP.compare_exchange(at, 0, Relaxed, Relaxed).is_ok();
    let samplers = SAMPLERS_HEAP
        .compare_exchange(at, 0, Relaxed, Relaxed)
        .is_ok();
    if views {
        release_slots();
        bindless::heap_released();
    }
    if views || samplers {
        tracing::info!(samplers, counts = ?counts(), textures = ?tex_counts(), "vk: a heap with vk slots is gone");
    }
}

/// The view heap's title heap is gone (or a new one takes its claim): its
/// texture slots read nulls of their kinds, and the reverse map and the view
/// cache's index let go of them, so a later retire cannot null what another
/// heap writes there.
fn release_slots() {
    let mut gone = Vec::new();
    for (i, s) in rev_shards().iter().enumerate() {
        let map = {
            let mut g = s.write().unwrap_or_else(|e| e.into_inner());
            let map = std::mem::replace(&mut *g, Rev::of_shard(i));
            // Under the lock: the shard's slots have no entry from here.
            map.by_slot.untrack_all();
            map.clear_key_shards();
            map
        };
        for k in map.by_key.keys() {
            KEY_REFS[key_ref_bucket(k)].fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
        gone.extend(map.by_slot);
    }
    if gone.is_empty() {
        return;
    }
    let Some(b) = active() else { return };
    for (slot, n) in gone {
        let _ = b.heap.write_null(slot, image_kind(n.unordered));
        b.views.slot_cleared(slot);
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

/// Bit 6 of `Table::kinds[slot]`: `heap.titles[slot]` holds a pinned Class B
/// title range (Wave 9: skip touching the 16 MiB `titles` array for Class A/C
/// buffers that neither pin nor replace a Class B range).
const HAS_TITLE: u8 = 0x40;

/// Bit 7 of `Table::kinds[slot]`: binding 1 (the texel array) holds a non-null
/// texel descriptor for this slot (Wave 8: skip touching `texel_shadow` for
/// the ~95% of changed slots that are not texel buffers).
const HAS_TEXEL: u8 = 0x80;

/// Bit 5 of `Table::kinds[slot]`: the slot's record in the BDA mirror is not
/// zero (Stage 4A Phase 2: slots that never had one skip the mirror's compare).
const HAS_REC: u8 = 0x20;

/// Bit 4 of `Table::kinds[slot]`: `b.strides` holds a non-zero stride/address
/// entry for this slot (skips WC `b.strides.clear` writes on BDA-skipped slots).
const HAS_STRIDE: u8 = 0x10;

/// Bit 3 of `Table::kinds[slot]`: the slot is registered in `vkrt`'s TLAS
/// slot-refresh table (`Plan::Accel`), so overwriting it calls `vkrt::forget_slot`.
const HAS_ACCEL: u8 = 0x08;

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
    Some(
        match code & !(HAS_TEXEL | HAS_TITLE | HAS_REC | HAS_STRIDE | HAS_ACCEL) {
            1 => NullKind::SampledImage,
            2 => NullKind::StorageImage,
            3 => NullKind::UniformTexel,
            4 => NullKind::StorageTexel,
            5 => NullKind::Uniform,
            6 => NullKind::Storage,
            _ => return None,
        },
    )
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
    /// A ray-tracing acceleration structure view (SRV dimension 11): the
    /// title's location is a console BVH we do not build, so the slot gets
    /// a null acceleration structure and every ray misses, as on D3D12 with
    /// ray tracing off (main 12-03, run 1254: the GI chain came out black).
    /// With `VICTORY_VK_HW_RT=1` ([`crate::vkrt`]): the console structure's
    /// address the title's description holds (`tlas_view_va`; 0: none), whose
    /// host structure the slot names.
    Accel(u64),
}

/// The console structure's address in a ray-tracing structure's view
/// description (words 4 and 5: the `Location`), 0 when it holds none.
fn tlas_view_va(d: &[u32; 10]) -> u64 {
    u64::from(d[4]) | u64::from(d[5]) << 32
}

/// `VICTORY_VK_NULL_ACCEL=0`: the old null sampled image instead.
fn null_accel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NULL_ACCEL").map_or(true, |v| v != "0"))
}

/// Acceleration-structure views written as null ones, and their failures.
pub(crate) static ACCEL_VIEWS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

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
/// r1u (run 1142): a typed buffer view is written as a storage (raw)
/// descriptor, not a texel one. Translated shaders read buffers raw
/// (`rawBufferLoad`, raw atomics; the four faulting shaders have no typed
/// buffer op), and on NVIDIA a texel descriptor's first word is the address
/// divided by the element size, so a raw read of it went to a card address
/// nothing is bound at (0xd71d5260 for a buffer at 0x35c754980, 89d08e5's
/// StorageTexel slot 933861). Typed reads (`bufferLoad`, `buffer_*_format`)
/// of such a slot are then wrong instead, until the heap has a texel array
/// beside the mutable one. `VICTORY_VK_TYPED_AS_RAW=0` writes texel ones.
///
/// r1v: with the texel array (`victory_vk::desc::texel_array`, on by
/// default) a typed view is planned as texel and written to both bindings
/// (`write_view`), so this applies only with `VICTORY_VK_TEXEL_ARRAY=0`.
pub(crate) fn typed_as_raw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !victory_vk::desc::texel_array()
            && std::env::var("VICTORY_VK_TYPED_AS_RAW").map_or(true, |v| v != "0")
    })
}

pub(crate) fn buffer_plan(base: u64, words: &[u32; 10], unordered: bool) -> Plan {
    buffer_plan_as(base, words, unordered, typed_as_raw())
}

/// [`buffer_plan`] with the typed-as-raw choice given.
fn buffer_plan_as(base: u64, words: &[u32; 10], unordered: bool, typed_raw: bool) -> Plan {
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
                if typed_raw {
                    Shape::Storage
                } else {
                    Shape::Texel(f.vk)
                }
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
    // Match D3D12 `descriptor::host::view_stride`: non-zero stride tells
    // `lower.rs` (`slot_stride`, e.g. `BatchCullMeshlets`) that this heap slot
    // holds a buffer view (raw = 1, typed = element bytes) rather than a CBV (0).
    let stride = if bv.stride > 0 {
        bv.stride
    } else if bv.raw {
        1
    } else {
        crate::resource::element(bv.format).map_or(0, |(bytes, _)| bytes as u32)
    };
    Plan::Buffer {
        address,
        len,
        shape,
        writable: unordered,
        stride,
    }
}

/// What `view` asks of the heap. `buffer_base` gives the title address of a
/// resource object that is a buffer (`None`: a texture, or no resource).
pub(crate) fn plan(view: &View, buffer_base: impl Fn(usize) -> Option<u64>) -> Plan {
    const BUFFER: u32 = 1;
    const ACCEL: u32 = 11;
    if let View::Shader(_, Some(d)) = view {
        if d[1] == ACCEL && (null_accel() || crate::vkrt::requested()) {
            return Plan::Accel(tlas_view_va(d));
        }
    }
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

/// What a `D3D12_FILTER` says (P3b: the one decoding of its bits, for the
/// sampler records and the immediate samplers alike): bit 0 the mip filter,
/// bit 2 magnification, bit 4 minification (linear when set), bit 6
/// anisotropic, bits 7-8 the reduction.
struct FilterBits {
    min_linear: bool,
    mag_linear: bool,
    mip_linear: bool,
    anisotropic: bool,
    reduction: Reduction,
}

fn filter_bits(filter: u32) -> FilterBits {
    FilterBits {
        min_linear: filter & 0x10 != 0,
        mag_linear: filter & 0x04 != 0,
        mip_linear: filter & 0x01 != 0,
        anisotropic: filter & 0x40 != 0,
        reduction: match (filter >> 7) & 3 {
            1 => Reduction::Comparison,
            2 => Reduction::Minimum,
            3 => Reduction::Maximum,
            _ => Reduction::Standard,
        },
    }
}

/// `D3D12_TEXTURE_ADDRESS_MODE` 1-5 (wrap, mirror, clamp, border, mirror
/// once); `None` for any other number.
fn address_of(mode: u32) -> Option<vk::SamplerAddressMode> {
    Some(match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => return None,
    })
}

/// `D3D12_COMPARISON_FUNC` 1-8 (never ... always); `None` for any other
/// number.
fn compare_of(function: u32) -> Option<vk::CompareOp> {
    (1..=8)
        .contains(&function)
        .then(|| vk::CompareOp::from_raw(function as i32 - 1))
}

/// The sampler a 13-word description (D3D12's `D3D12_SAMPLER_DESC` layout:
/// filter, three address modes, LOD bias, anisotropy, comparison function,
/// border color, LOD range) describes.
pub(crate) fn sampler_of_d3d(w: &[u32; 13]) -> Sampler {
    let f = |i: usize| f32::from_bits(w[i]);
    let bits = filter_bits(w[0]);
    let anisotropic = bits.anisotropic;
    Sampler {
        min_linear: bits.min_linear,
        mag_linear: bits.mag_linear,
        mip_linear: bits.mip_linear,
        anisotropic,
        reduction: bits.reduction,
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
    let address = |m: u32| address_of(m).unwrap_or(vk::SamplerAddressMode::CLAMP_TO_EDGE);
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
            .then(|| compare_of(s.comparison.clamp(1, 8)).unwrap_or(vk::CompareOp::NEVER)),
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

/// The Vulkan border color of a `D3D12_STATIC_BORDER_COLOR`: transparent
/// black, opaque black, opaque white, then the two integer ones.
fn static_border(color: u32) -> Option<vk::BorderColor> {
    Some(match color {
        0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        3 => vk::BorderColor::INT_OPAQUE_BLACK,
        4 => vk::BorderColor::INT_OPAQUE_WHITE,
        _ => return None,
    })
}

/// An immediate sampler (a D3D12 static sampler description) as a Vulkan
/// sampler: P4's `vkpipe::sampler_desc` calls this. It decodes with the same
/// pieces as [`sampler_of_d3d`] and [`sampler_desc`] (the filter's bits, the
/// address modes, the comparison functions) and differs only where a static
/// sampler differs: a number D3D12 does not define is an error (a dynamic
/// record's falls back), the border color is the static enumeration and is
/// kept whether or not an axis uses it, and a comparison function is checked
/// only for a comparison filter.
pub(crate) fn static_sampler_desc(s: &StaticSampler) -> Result<SamplerDesc, String> {
    let unknown = |what: &str, v: u32| Err(format!("{what} {v} has no Vulkan equivalent"));
    for a in s.address {
        if address_of(a).is_none() {
            return unknown("address mode", a);
        }
    }
    let bits = filter_bits(s.filter);
    if bits.reduction == Reduction::Comparison && compare_of(s.comparison).is_none() {
        return unknown("comparison function", s.comparison);
    }
    let Some(border) = static_border(s.border) else {
        return unknown("static border colour", s.border);
    };
    let sampler = Sampler {
        min_linear: bits.min_linear,
        mag_linear: bits.mag_linear,
        mip_linear: bits.mip_linear,
        anisotropic: bits.anisotropic,
        reduction: bits.reduction,
        address: s.address,
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison: s.comparison,
        border: [0.0; 4],
        min_lod: s.min_lod,
        max_lod: s.max_lod,
    };
    let mut d = sampler_desc(&sampler);
    d.border = border;
    d.border_rgba = None;
    Ok(d)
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

/// [`mirror`] for a record read from a page copy (the sync, H08).
pub(crate) fn mirror_words(heap: &Heap, index: u32, words: [u32; 3]) {
    mirror_words_with_snap(heap, index, words, None);
}

/// Wave 10: per-branch CPU-time & count split of `mirror_words_with_snap` /
/// `write_view` (10 s totals summed across worker threads):
/// `[lookup_ns, cbv_ns, buf_ns, tex_ns, null_ns, cbv_n, buf_n, tex_n, null_n]`.
pub(crate) static VIEW_SPLIT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

std::thread_local! {
    static VIEW_SPLIT_TL: std::cell::Cell<([u64; 9], u32)> = const { std::cell::Cell::new(([0; 9], 0)) };
}

#[inline]
fn record_view_split(lookup_ns: u64, bucket: usize, ns: u64) {
    let _ = VIEW_SPLIT_TL.try_with(|c| {
        let (mut a, mut n) = c.get();
        a[0] += lookup_ns;
        a[1 + bucket] += ns;
        a[5 + bucket] += 1;
        n += 1;
        if n >= 4096 {
            for (dst, src) in VIEW_SPLIT.iter().zip(&mut a) {
                dst.fetch_add(std::mem::take(src), Relaxed);
            }
            n = 0;
        }
        c.set((a, n));
    });
}

#[inline]
fn view_split_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_VIEW_SPLIT").as_deref() == Ok("1"))
}

fn mirror_words_with_snap(
    heap: &Heap,
    index: u32,
    words: [u32; 3],
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) {
    let Some(b) = active() else { return };
    let samplers = heap.samplers();
    if !claimed(heap as *const Heap as usize, samplers) {
        count(EXTRA_HEAP_WRITES, 1);
        return;
    }
    // True Architecture A: as in `sync_record_with_snap`.
    if !samplers && arch_a::gpu_owned(b, index) && arch_a::single(b, heap, index, words) {
        return;
    }
    let timed = view_split_on();
    let t_look = timed.then(std::time::Instant::now);
    let view = if words[0] != crate::descriptor::VIEW_TAG {
        if words != [0; 3] {
            count(NOT_OURS, 1);
        }
        None
    } else {
        let v = crate::descriptor::view_of_words(words);
        if v.is_none() {
            count_no_view(words);
        }
        v
    };
    let look_ns = t_look.map_or(0, |t| t.elapsed().as_nanos() as u64);
    if samplers {
        write_sampler(b, index, view);
    } else if timed {
        let t_w = std::time::Instant::now();
        let bucket = write_view(b, index, view, snap);
        record_view_split(look_ns, bucket, t_w.elapsed().as_nanos() as u64);
    } else {
        let _ = write_view(b, index, view, snap);
    }
    if let Some(meta) = table(samplers).slots.get(index as usize) {
        meta.seen.store(fingerprint(words), Relaxed);
    }
}

/// Wave 9: snapshot the active backend's `AddrTable` once per `sync_pages`
/// worker thread instead of calling `b.addr()` (2 global RwLocks + 2 Arc
/// refcount bounces) on every buffer descriptor slot.
pub(crate) fn addr_snapshot() -> Option<std::sync::Arc<victory_vk::addr::AddrTable>> {
    active().map(|b| b.addr())
}

/// Wave 29: batched per-page descriptor sync that hoists `active()`, `table()`,
/// `claimed()`, `residency_on()`, `frame::current()`, and `RAW_SLOTS` counting
/// to once per page instead of once per slot (~30M slots / 10 s).
/// Returns `(unchanged_count, changed_count)`.
pub(crate) fn sync_page_fast(
    heap: &Heap,
    page_bytes: &[u8],
    from: usize,
    start: u64,
    step: u64,
    indices: std::ops::Range<u64>,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> (u64, u64) {
    let Some(b) = active() else {
        return (0, 0);
    };
    // True Architecture A: the page's records staged for the card; only the
    // CPU's slots come back here (inner).
    if let Some(r) = arch_a::page(
        b,
        heap,
        page_bytes,
        from,
        start,
        step,
        indices.clone(),
        snap.as_deref_mut(),
    ) {
        return r;
    }
    sync_page_body(b, heap, page_bytes, from, start, step, indices, snap, None)
}

/// True Architecture A's CPU slots of a page for [`sync_page_body`]: the
/// pre-filter's list (in slot order, at most [`w31::LIST`]), each item's
/// words and fingerprint decoded already for slots `lo..hi` (the others are
/// read from the page bytes); the list replaces Wave 31's scan.
struct Listed<'a> {
    items: &'a [w31::W31Item],
    lo: u32,
    hi: u32,
}

/// [`sync_page_fast`]'s CPU path: every slot of `indices`, or only the
/// pre-filter's `listed` ones (True Architecture A: one call a page, one
/// setup).
#[allow(clippy::too_many_arguments)]
fn sync_page_body(
    b: &'static Backend,
    heap: &Heap,
    page_bytes: &[u8],
    from: usize,
    start: u64,
    step: u64,
    indices: std::ops::Range<u64>,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    listed: Option<Listed<'_>>,
) -> (u64, u64) {
    // Wave 31: the switch's state for this page, and the page's cycles by
    // it (the 10 s line's per-variant cost).
    let w31_t0 = tsc();
    let w31_want = w31::on();
    let cyc_on = sync_cyc_on();
    let page_t0 = if cyc_on { tsc() } else { 0 };
    let samplers = heap.samplers();
    // vk-desc-fast-wave8: the page's binding 0/1 and strides-table stores go
    // to the write-combined mapping together when this drops (at the page's
    // end, before the submission that reads them), not one partial line a
    // slot drained by the next locked instruction (`Heap::wc_batch`).
    let _wc = (!samplers).then(|| b.heap.wc_batch_with(Some(&b.strides)));
    let is_claimed = claimed(heap as *const Heap as usize, samplers);
    let t = table(samplers);
    let resid = !samplers && crate::vk_tex::residency_on();
    let frame = if resid {
        crate::frame::current() as u32
    } else {
        0
    };
    let timed = view_split_on();
    let step_us = step as usize;
    let (mut unch_n, mut chg_n, mut extra_n, mut refused_n) = (0u64, 0u64, 0u64, 0u64);
    // The translated-record cache (`Xlat`): view slots of the claimed heap,
    // without the split's timers.
    let xlat_ok = !samplers && !timed && is_claimed;
    let (mut xlat_hits, mut xlat_fills) = (0u64, 0u64);
    // XLAT-2 replaces the per-thread cache while on (the address epochs
    // are stamped from the first page it is on).
    let xlat2 = xlat_ok && xlat2_on();
    // T2.1b: texture views too (`VICTORY_VK_XLAT2_TEX`, on with XLAT-2).
    let xlat2_tex = xlat2 && xlat2_tex_on();
    // H18b-A: the upload ring, whose placed buffer views XLAT-2 neither
    // looks up nor keeps (`xlat2::xlat2_opt_on`).
    let ring = if xlat2 { xlat2_ring_now() } else { None };
    // vk-desc-micro-opt: the wide apply (pinned, image and texel slots).
    let xlat_wide = xlat_wide_now();
    // Wave 11B: kept typed views are applied (off: a miss).
    let texel_keep = xlat_ok && xlat2_texel_on();
    if xlat2 && !victory_vk::addr::epoch::on() {
        victory_vk::addr::epoch::enable();
    }
    // Wave 35: constant views written where they are decoded, lasting nulls
    // kept by XLAT-2 ([`w35`]); off: as before. Its lasting nulls stay out
    // of the way of XLAT-2's checker.
    let w35_on = xlat_ok && xlat2 && w35::on();
    let w35_nulls = w35_on && xlat2_check_every() == 0;
    let mut w35c = [0u64; w35::N];
    // T3.1: kind-0 records the view table holds are skipped (one flag with
    // t251's binding); the table's queued work and remaps first.
    let vt_skip = !samplers && is_claimed && bindless::skip_kind0();
    if !samplers && bindless::on() {
        bindless::pass(snap.as_deref().map(|s| s.seq()));
    }
    let mut m = SyncMeters {
        cyc_on,
        variant: usize::from(ab_off() != 0),
        ..SyncMeters::default()
    };
    // B4: plain buffer slots go to the card as ops, pushed at the page's
    // end (no lock is held across the CPU path's work).
    let mut card = if !samplers && !timed && is_claimed {
        gpu::Page::open(b)
    } else {
        None
    };
    // vk-l3-desc-shrink (uProf 1710: this loop at IPC 0.60, L3/DRAM-miss
    // bound): the page's `SlotMeta`s (16 B, 4 a cache line; `seen` and `tex`
    // are both read on the unchanged path, so they stay together) are
    // prefetched `META_AHEAD` slots ahead, one line per 4 slots. The page's
    // bytes need none: `sync_pages` has just copied them into a stack buffer.
    let meta_end = indices.end.min(t.slots.len() as u64);
    let mut meta_pf = indices.start;
    while meta_pf < meta_end && meta_pf < indices.start + META_AHEAD {
        prefetch(t.slots.as_ptr().wrapping_add(meta_pf as usize));
        meta_pf += META_PER_LINE;
    }
    // vk-desc-sync-opt (uProf 1737: `write_buffer_fast` / `write_null_fast`
    // IPC 0.65, each a load of the heap's 20 MiB shadow): from a page's
    // first changed slot on, the heap shadow's lines (16 bytes a slot, as
    // the metas) are prefetched with the metas'. A page with no change
    // prefetches none.
    // vk-desc-micro-opt: the lazy path (CPU path only: B4's card path
    // writes its nulls as before).
    let ab = ab_off();
    let lazy_not_ours =
        !samplers && is_claimed && card.is_none() && desc_lazy_not_ours_on() && ab & AB_LAZY == 0;
    let heap_pf = !samplers;
    let mut shadow_pf = false;
    // vk-desc-micro-opt: with the heap's shadow, binding 1's shadow and the
    // strides table's (the null, buffer and texel writes read them all).
    let side_pf = heap_pf && sync_side_pf_on() && ab & AB_SIDE == 0;
    // vk-desc-micro-opt: the record `pf_ahead` slots on, if it changed, has
    // its XLAT-2 entry and its entry's `LIVE` word prefetched (both random
    // reads of tables far past L2; the metas above are sequential).
    let pf_ahead = if xlat2 && ab & AB_PF == 0 {
        sync_pf_ahead()
    } else {
        0
    };
    let pf_end = indices.end;
    if cyc_on {
        m.page[m.variant][2] = tsc().wrapping_sub(page_t0);
    }
    // Wave 31: the page's unchanged, empty and lazy records first, in one
    // tight pass ([`w31::scan`]); the loop below runs over the others only.
    // Views of the CPU path (B4's card path and the split's timers: as
    // before).
    let mut w31_list = [const { std::mem::MaybeUninit::<w31::W31Item>::uninit() }; w31::LIST];
    let w31_scan = if let Some(l) = listed {
        // True Architecture A: the pre-filter did the scan's records.
        let n = l.items.len().min(w31::LIST);
        for (k, it) in l.items[..n].iter().enumerate() {
            w31_list[k].write(*it);
        }
        meta_pf = meta_end;
        shadow_pf = true;
        if heap_pf {
            for it in &l.items[..n.min(w31::SHADOW_AHEAD)] {
                b.heap.prefetch_slot(it.slot);
                if side_pf {
                    prefetch_side(b, it.slot);
                }
            }
        }
        Some(w31::Scanned {
            n,
            scanned_lo: l.lo,
            scanned_hi: l.hi.min(t.slots.len() as u32),
            ..w31::Scanned::default()
        })
    } else if w31_want && !samplers && !timed && card.is_none() {
        let t_scan = if cyc_on { tsc() } else { 0 };
        let s = w31::scan(
            t,
            page_bytes,
            from,
            start,
            step,
            indices.clone(),
            resid,
            frame,
            lazy_not_ours,
            &mut w31_list,
        );
        if let Some(s) = s {
            unch_n += s.unch + s.empty + s.lazy;
            m.paths[P_UNCH] += s.unch;
            m.paths[P_EMPTY] += s.empty;
            m.paths[P_LAZY] += s.lazy;
            if cyc_on {
                // The pass's cycles, shared out by its records.
                let cyc = tsc().wrapping_sub(t_scan);
                let done = s.unch + s.empty + s.lazy;
                for (p, n) in [(P_UNCH, s.unch), (P_EMPTY, s.empty), (P_LAZY, s.lazy)] {
                    m.cyc[m.variant][p] += cyc * n / done.max(1);
                    m.cyc_n[m.variant][p] += n;
                }
            }
            // The metas are read; the listed slots' shadow lines are
            // prefetched `w31::SHADOW_AHEAD` listed records ahead.
            meta_pf = meta_end;
            shadow_pf = true;
            if heap_pf {
                for k in 0..s.n.min(w31::SHADOW_AHEAD) {
                    // SAFETY: the scan wrote the first `s.n` entries.
                    let slot = unsafe { w31_list[k].assume_init() }.slot;
                    b.heap.prefetch_slot(slot);
                    if side_pf {
                        prefetch_side(b, slot);
                    }
                }
            }
        }
        s
    } else {
        None
    };
    let w31_n = w31_scan.map(|s| s.n);
    let rounds = w31_n.unwrap_or((indices.end - indices.start) as usize);
    'records: for round in 0..rounds {
        let mut pre_decoded: Option<([u32; 3], u64)> = None;
        let index = match w31_scan {
            // SAFETY: the scan wrote the first `s.n` entries.
            Some(s) => {
                let n = s.n;
                let k = round + w31::SHADOW_AHEAD;
                if heap_pf && k < n {
                    // SAFETY: as above (`k < n`).
                    let ahead = unsafe { w31_list[k].assume_init() }.slot;
                    b.heap.prefetch_slot(ahead);
                    if side_pf {
                        prefetch_side(b, ahead);
                    }
                }
                if pf_ahead != 0 && round + (pf_ahead as usize) < n {
                    // SAFETY: as above.
                    let ahead = unsafe { w31_list[round + pf_ahead as usize].assume_init() };
                    if ahead.slot >= s.scanned_lo && ahead.slot < s.scanned_hi {
                        prefetch_listed_words(t, ahead.words, u64::from(ahead.slot), xlat2_tex);
                    } else {
                        let slot = u64::from(ahead.slot);
                        prefetch_listed(t, page_bytes, from, start + slot * step, slot, xlat2_tex);
                    }
                }
                // SAFETY: `round < n`.
                let item = unsafe { w31_list[round].assume_init() };
                if item.slot >= s.scanned_lo && item.slot < s.scanned_hi {
                    pre_decoded = Some((item.words, item.fp));
                }
                u64::from(item.slot)
            }
            None => indices.start + round as u64,
        };
        if cyc_on {
            m.t0 = tsc();
        }
        if meta_pf < meta_end && index + META_AHEAD >= meta_pf {
            prefetch(t.slots.as_ptr().wrapping_add(meta_pf as usize));
            if shadow_pf {
                b.heap.prefetch_slot(meta_pf as u32);
                if side_pf {
                    prefetch_side(b, meta_pf as u32);
                }
            }
            meta_pf += META_PER_LINE;
        }
        if pf_ahead != 0 && w31_n.is_none() && index + pf_ahead < pf_end {
            prefetch_ahead(
                t,
                page_bytes,
                from,
                start + (index + pf_ahead) * step,
                index + pf_ahead,
                xlat2_tex,
            );
        }
        let (words, meta, fp) = if let Some((words, fp)) = pre_decoded {
            // Wave H12a: `w31::scan` already bounds-checked `index < t.slots.len()`,
            // decoded `words`, computed `fp`, and filtered unchanged/empty/lazy slots.
            // SAFETY: `s.scanned_hi <= t.slots.len()` and `index < s.scanned_hi`.
            let meta = unsafe { t.slots.get_unchecked(index as usize) };
            (words, meta, fp)
        } else {
            let handle = start + index * step;
            let Some(off) = (handle as usize).checked_sub(from) else {
                continue;
            };
            let Some(record) = page_bytes.get(off..off + step_us) else {
                continue;
            };
            let Some(words) = words_of(record) else {
                unch_n += 1;
                m.hit(P_UNCH);
                continue;
            };
            let Some(meta) = t.slots.get(index as usize) else {
                refused_n += 1;
                unch_n += 1;
                m.hit(P_UNCH);
                continue;
            };
            let fp = fingerprint(words);
            if meta.seen.load(Relaxed) == fp {
                // A slot left lazily under words not of ours stamps nothing.
                if resid && words[0] == crate::descriptor::VIEW_TAG {
                    let id = meta.tex.load(Relaxed);
                    if id != 0 {
                        crate::vk_tex::note_use(victory_mem::TextureId(id), frame);
                    }
                }
                unch_n += 1;
                m.hit(P_UNCH);
                continue;
            }
            // Fast path: non-view words written over an already-empty slot (common in
            // the 27 MiB ring-buffer overlap with the descriptor heap) require no
            // descriptor write, Acquire load, or `write_view` call.
            if !samplers && words[0] != crate::descriptor::VIEW_TAG && meta.kind.load(Relaxed) == 0
            {
                meta.seen.store(fp, Relaxed);
                unch_n += 1;
                m.hit(P_EMPTY);
                continue;
            }
            // vk-desc-micro-opt: nonzero words not of ours (the title's ring data
            // over a descriptor it is done with) leave the slot's descriptor and
            // all that follows it (reverse map, view index, pins, kind) as they
            // are: no shader reads a slot through such words. Zero words still
            // write the null (a console title's empty slot). Run 1931: ~5.8M
            // records / 10 s at ~630 cycles each.
            if lazy_not_ours && words[0] != crate::descriptor::VIEW_TAG && words != [0; 3] {
                meta.seen.store(fp, Relaxed);
                unch_n += 1;
                m.hit(P_LAZY);
                continue;
            }
            (words, meta, fp)
        };
        // The page's first slot the heap is written for: its shadow lines
        // from here to the metas' prefetch point, then on with the metas.
        if heap_pf && !shadow_pf {
            shadow_pf = true;
            let mut s = index & !(META_PER_LINE - 1);
            while s < meta_pf {
                b.heap.prefetch_slot(s as u32);
                if side_pf {
                    prefetch_side(b, s as u32);
                }
                s += META_PER_LINE;
            }
        }
        // T3.1: the shader finds a kind-0 record's view in the view table, not
        // in this slot: no translation. The slot keeps the entry's texture id
        // for the use stamps of the unchanged path above. Every `n`-th one
        // (`VICTORY_VK_BINDLESS_CHECK=n`) is translated the old way and
        // compared with the table.
        if vt_skip && let Some(tex_id) = bindless::skips(words) {
            chg_n += 1;
            if bindless::check_due() {
                let view = crate::descriptor::view_of_words(words);
                if view.is_none() {
                    count_no_view(words);
                }
                let _ = write_view(b, index as u32, view, snap.as_deref_mut());
                bindless::check(b, index as u32, words);
            } else if resid && tex_id != 0 {
                crate::vk_tex::note_use(victory_mem::TextureId(tex_id), frame);
            }
            meta.tex.store(tex_id, Relaxed);
            meta.seen.store(fp, Relaxed);
            m.hit(P_VT);
            continue;
        }
        if let Some(p) = card.as_mut()
            && p.take(b, index as u32, words, fp, meta)
        {
            chg_n += 1;
            m.hit(P_CARD);
            continue;
        }
        // Wave 117 + Wave D + Wave H10c: unified single-decode, single-resolve
        // CBV path. Handles inline non-Section CBV overwrites, lock-free null
        // CBVs on plain slots (~580k/10s), and pre-resolved Section fallbacks
        // without re-decoding or re-resolving.
        if !samplers
            && !timed
            && is_claimed
            && words[0] == crate::descriptor::VIEW_TAG
            && (words[2] >> 30) == 1
            && let Some((address, size)) = crate::descriptor::constant_addr_size(words)
        {
            let before_raw = meta.kind.load(Relaxed);
            let before_no_stride = before_raw & !HAS_STRIDE;
            let plain_before = before_no_stride == code(NullKind::Uniform)
                || before_no_stride == code(NullKind::Storage)
                || before_no_stride == 0;
            if plain_before {
                let resolved = if size > 0 {
                    if w35_on {
                        w35::resolve(
                            b,
                            snap.as_deref_mut(),
                            address,
                            u64::from(size),
                            &mut w35c[w35::NEG_HITS],
                        )
                    } else {
                        resolve_with(b, snap.as_deref_mut(), address, u64::from(size))
                    }
                } else {
                    None
                };
                if let Some((card_addr, class)) = resolved
                    && class != victory_mem::Class::Section
                    && b.heap
                        .write_cbv_ssbo_inline(index as u32, card_addr, u64::from(size))
                {
                    if before_raw & HAS_STRIDE != 0 {
                        b.strides.clear(index as u32);
                    }
                    if before_raw != code(NullKind::Uniform) {
                        meta.kind.store(
                            code(NullKind::Uniform),
                            std::sync::atomic::Ordering::Release,
                        );
                    }
                    meta.seen.store(fp, Relaxed);
                    chg_n += 1;
                    m.hit(P_INLINE_CBV);
                    continue;
                }
                if w35_on && (index as u32) < b.heap.slots {
                    chg_n += 1;
                    if resolved.is_none() {
                        // Plain slot with no image/title/accel/texel state: write
                        // the uniform null directly without touching title or
                        // image locks, and without resolving a second time.
                        if b.heap
                            .write_null_fast(index as u32, NullKind::Uniform, false, false)
                            .is_ok()
                        {
                            count(NULLS, 1);
                        }
                        if before_raw & HAS_STRIDE != 0 {
                            b.strides.clear(index as u32);
                        }
                        if before_raw != code(NullKind::Uniform) {
                            meta.kind.store(
                                code(NullKind::Uniform),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        w35c[w35::CBV_FAST] += 1;
                        w35c[w35::CBV_NULL] += 1;
                        meta.seen.store(fp, Relaxed);
                        m.hit(P_SLOW_CBV);
                        continue;
                    }
                    let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
                    let (after, wrote) = w35::cbv_slot_resolved(
                        &mut ops,
                        index as u32,
                        before_raw,
                        address,
                        size,
                        resolved,
                    );
                    meta.kind.store(after, std::sync::atomic::Ordering::Release);
                    w35c[w35::NEG_HITS] += ops.neg_hits;
                    w35c[w35::CBV_FAST] += 1;
                    if !wrote {
                        w35c[w35::CBV_NULL] += 1;
                    }
                    meta.seen.store(fp, Relaxed);
                    m.hit(P_SLOW_CBV);
                    continue;
                }
            } else if w35_on && (index as u32) < b.heap.slots {
                chg_n += 1;
                let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
                let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
                let (after, wrote) =
                    w35::cbv_slot(&mut ops, index as u32, before_raw, address, size);
                meta.kind.store(after, std::sync::atomic::Ordering::Release);
                w35c[w35::NEG_HITS] += ops.neg_hits;
                w35c[w35::CBV_FAST] += 1;
                if !wrote {
                    w35c[w35::CBV_NULL] += 1;
                }
                meta.seen.store(fp, Relaxed);
                m.hit(P_SLOW_CBV);
                continue;
            }
        }
        chg_n += 1;
        if !is_claimed {
            extra_n += 1;
            m.hit(P_UNCLAIMED);
            continue;
        }
        // Wave 35: timed/sampler-exempt fallback when `cbv_slot` was skipped above.
        if w35_on
            && (samplers || timed)
            && (index as u32) < b.heap.slots
            && let Some((address, size)) = crate::descriptor::constant_addr_size(words)
        {
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
            let (after, wrote) = w35::cbv_slot(&mut ops, index as u32, before_raw, address, size);
            meta.kind.store(after, std::sync::atomic::Ordering::Release);
            w35c[w35::NEG_HITS] += ops.neg_hits;
            w35c[w35::CBV_FAST] += 1;
            if !wrote {
                w35c[w35::CBV_NULL] += 1;
            }
            meta.seen.store(fp, Relaxed);
            m.hit(P_SLOW_CBV);
            continue;
        }
        let xkey = (xlat_ok && words[0] == crate::descriptor::VIEW_TAG)
            .then(|| crate::descriptor::record_key(words));
        // XLAT-2: where the record's translation is kept; a hit the checker
        // takes goes on to the full path with what was kept.
        let x2at = if xlat2 {
            xkey.and_then(|_| xlat2_at(words))
        } else {
            None
        };
        // H18b-A: a placed buffer view in the upload ring (its addresses
        // churn every frame): try the inline placed storage fast path FIRST
        // (zero XLAT-2 probe/fill and zero eviction of world buffers). If the
        // view is not inlineable (misaligned RO SSBO, typed buffer, or a
        // non-plain previous slot), fall through to 4-way XLAT-2 instead of
        // dumping it into `slow_buf`.
        let ring_placed = ring.is_some()
            && matches!(x2at, Some(xlat2::At::Hashed))
            && ring_placed_in(words, ring);
        if ring_placed && !samplers && !timed {
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            let before_no_stride = before_raw & !HAS_STRIDE;
            if (before_no_stride == code(NullKind::Storage)
                || before_no_stride == code(NullKind::Uniform)
                || before_no_stride == 0)
                && let Some((address, len, stride, _writable)) =
                    crate::descriptor::placed_storage_inline(words)
                && let Some((card_addr, class)) = if w35_on {
                    w35::resolve(
                        b,
                        snap.as_deref_mut(),
                        address,
                        len,
                        &mut w35c[w35::NEG_HITS],
                    )
                } else {
                    resolve_with(b, snap.as_deref_mut(), address, len)
                }
                && class != victory_mem::Class::Section
                && card_addr % 16 == 0
                && b.heap.write_storage_inline(index as u32, card_addr, len)
            {
                count(WRITTEN, 1);
                b.strides.set(index as u32, stride, address);
                let want = code(NullKind::Storage) | HAS_STRIDE;
                if before_raw != want {
                    meta.kind.store(want, std::sync::atomic::Ordering::Release);
                }
                m.x2[xlat2::RING_SKIP] += 1;
                m.x2[xlat2::RING_FAST] += 1;
                meta.seen.store(fp, Relaxed);
                m.hit(P_INLINE_CBV);
                continue;
            }
        }
        let mut checking: Option<Xlat> = None;
        let mut checking_tex: Option<TexXlat> = None;
        // Wave H6b: keep texture views for both dense view-table entries and
        // placed texture records (`At::Hashed`). Placed records check
        // `is_placed_texture` so placed textures go straight to `XLAT2_TEX`
        // without probing the buffer cache, and cold placed buffers skip
        // `XLAT2_TEX` completely.
        let placed_tex =
            matches!(x2at, Some(xlat2::At::Hashed)) && crate::descriptor::is_placed_texture(words);
        let tex_at = xlat2_tex && (matches!(x2at, Some(xlat2::At::Dense(_))) || placed_tex);
        if let (Some(key), Some(at)) = (xkey, x2at) {
            let t_x2 = if cyc_on { tsc() } else { 0 };
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            // Wave 35 + Wave H12a: single-probe XLAT2 for dense slots so
            // `w35::NullXlat` and `Xlat` share one seqlock read (~15.7M fewer
            // atomic seqlock probes / 10 s).
            let mut raw_x2: Option<Result<(u64, u64, u64, [u64; xlat2::WORDS]), xlat2::Why>> = None;
            if w35_nulls && matches!(at, xlat2::At::Dense(_)) && (index as u32) < b.heap.slots {
                let r = XLAT2.read_raw(at, key);
                if let Ok((ver, start, len, w)) = r
                    && w35::null_valid(start, len, ver)
                    && let Some(n) = <w35::NullXlat as xlat2::Pack>::unpack(start, len, w)
                    && crate::descriptor::record_still_names(words)
                {
                    let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
                    let after = w35::null_slot(&mut ops, index as u32, before_raw, n.kind);
                    meta.kind.store(after, std::sync::atomic::Ordering::Release);
                    w35c[w35::NULL_FAST] += 1;
                    meta.seen.store(fp, Relaxed);
                    m.hit(P_NULL);
                    continue 'records;
                }
                raw_x2 = Some(r);
            }
            // The buffer cache's miss, counted if the texture cache has
            // nothing either; the texture cache is asked when the buffer one
            // has nothing for the key.
            let mut missed: Option<usize> = None;
            let mut miss_split: Option<usize> = None;
            let mut ask_tex = tex_at && tex_xlat_plain_before(before_raw);
            let mut ask_buf = !placed_tex && xlat_ok_before(before_raw, xlat_wide);
            if !placed_tex && !ask_buf {
                m.why[why_skip(before_raw)] += 1;
            }
            // vk-desc-micro-opt: with the wide apply a slot holding an image
            // asks the texture cache first (a texture's record over one is
            // the common case) and the buffer one only if that has nothing
            // for the key; any other slot asks the buffer cache first.
            let tex_first = ask_tex && (placed_tex || matches!(before_raw & 0x07, 1 | 2));
            for turn in 0..2 {
                if (turn == 0) != tex_first {
                    if !ask_buf {
                        continue;
                    }
                    let t_ask = st_now();
                    let found = match raw_x2.take() {
                        Some(r) => r.and_then(|(ver, start, len, w)| {
                            if victory_vk::addr::epoch::span_unchanged(start, len, ver) {
                                <Xlat as xlat2::Pack>::unpack(start, len, w)
                                    .ok_or(xlat2::Why::Absent)
                            } else {
                                Err(xlat2::Why::Stale)
                            }
                        }),
                        None => {
                            XLAT2.lookup::<Xlat>(at, key, victory_vk::addr::epoch::span_unchanged)
                        }
                    };
                    let t_found = st_now();
                    match found {
                        // A pinned translation is the wide apply's only.
                        Ok(x) if !xlat_wide && x.raw & HAS_TITLE != 0 => {
                            ask_tex = false;
                            missed = Some(xlat2::MISS_BY_WHY);
                        }
                        // Wave 11B: a typed view with its switch off.
                        Ok(x) if x.texel.is_some() && !texel_keep => {
                            ask_tex = false;
                            missed = Some(xlat2::MISS_BY_WHY);
                        }
                        Ok(x) if crate::descriptor::record_still_names(words) => {
                            ask_tex = false;
                            let t_named = st_now();
                            if xlat2_check_due() {
                                checking = Some(x);
                            } else if xlat_apply(b, index as u32, &meta.kind, before_raw, &x) {
                                if cyc_on {
                                    let case = if matches!(before_raw & 0x07, 1 | 2) {
                                        2
                                    } else if (before_raw | x.raw) & HAS_TITLE != 0 {
                                        1
                                    } else {
                                        0
                                    };
                                    st_add(S_X2B_PRE, t_ask.wrapping_sub(m.t0));
                                    st_add(S_X2B_LOOKUP, t_found.wrapping_sub(t_ask));
                                    st_add(S_X2B_NAMES, t_named.wrapping_sub(t_found));
                                    let t_applied = st(S_X2B_APPLY + case, t_named);
                                    meta.seen.store(fp, Relaxed);
                                    m.x2[xlat2::HITS] += 1;
                                    st(S_X2B_TAIL, t_applied);
                                    m.hit(P_XLAT2);
                                    continue 'records;
                                }
                                meta.seen.store(fp, Relaxed);
                                m.x2[xlat2::HITS] += 1;
                                m.hit(P_XLAT2);
                                continue 'records;
                            }
                        }
                        Ok(_) => {
                            ask_tex = false;
                            missed = Some(xlat2::MISS_GONE);
                        }
                        Err(why) => {
                            ask_tex &= why == xlat2::Why::Absent;
                            missed = Some(why.counter());
                            // H18b-A: where an absent key was missed.
                            if why == xlat2::Why::Absent {
                                miss_split = Some(match at {
                                    xlat2::At::Dense(_) => xlat2::DENSE_MISS,
                                    xlat2::At::Hashed if XLAT2.hashed_has_empty(key) => {
                                        xlat2::HASHED_EMPTY
                                    }
                                    xlat2::At::Hashed => xlat2::HASHED_CONFLICT,
                                });
                            }
                        }
                    }
                } else {
                    if !ask_tex {
                        continue;
                    }
                    // Asked first: the buffer cache only if this has
                    // nothing kept for the key.
                    let mut absent = false;
                    match XLAT2_TEX.lookup::<TexXlat>(at, key, |_, _, _| true) {
                        Ok(x) if crate::descriptor::record_still_names(words) => {
                            if xlat2_check_due() {
                                checking_tex = Some(x);
                            } else {
                                if cyc_on {
                                    st(S_X2T_ASK, m.t0);
                                }
                                match tex_xlat_apply(b, index as u32, words, &x) {
                                    Ok(()) => {
                                        if before_raw & HAS_STRIDE != 0 {
                                            b.strides.clear(index as u32);
                                        }
                                        meta.seen.store(fp, Relaxed);
                                        m.x2[xlat2::TEX_HITS] += 1;
                                        m.hit(P_XLAT2);
                                        continue 'records;
                                    }
                                    Err(TexMiss::Gone) => m.x2[xlat2::TEX_GONE] += 1,
                                    Err(TexMiss::Stale) => m.x2[xlat2::TEX_STALE] += 1,
                                    Err(TexMiss::Refused) => m.x2[xlat2::TEX_REFUSED] += 1,
                                }
                            }
                        }
                        Ok(_) => m.x2[xlat2::TEX_GONE] += 1,
                        Err(xlat2::Why::Busy) => m.x2[xlat2::TEX_BUSY] += 1,
                        Err(_) => absent = true,
                    }
                    if tex_first && !absent {
                        ask_buf = false;
                    }
                }
            }
            if let Some(c) = missed {
                m.x2[xlat2::MISSES] += 1;
                m.x2[c] += 1;
                if let Some(s) = miss_split {
                    m.x2[s] += 1;
                }
            }
            if cyc_on {
                st(S_X2_MISS_ASK, t_x2);
            }
        } else if let (Some(key), Some(s), false) = (xkey, snap.as_deref(), xlat2) {
            let owner = std::sync::Arc::as_ptr(s) as usize;
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            if xlat_ok_before(before_raw, xlat_wide)
                && let Ok(Some(x)) = XLAT.try_with(|c| c.borrow().get(owner, key))
                && (xlat_wide || x.raw & HAS_TITLE == 0)
                && (texel_keep || x.texel.is_none())
                && crate::descriptor::record_still_names(words)
                && xlat_apply(b, index as u32, &meta.kind, before_raw, &x)
            {
                meta.seen.store(fp, Relaxed);
                xlat_hits += 1;
                m.hit(P_XLAT);
                continue;
            }
        }
        // Wave H4a-v2: inline placed storage buffer fast path AFTER XLAT2 miss
        // (avoids stealing XLAT2 hits on repeated buffers, while skipping the
        // 112-byte Shape copy, `View` decoding, and `write_view_out` on cold
        // misses, and populates XLAT2 for subsequent reuse).
        if !samplers
            && !timed
            && checking.is_none()
            && checking_tex.is_none()
            && words[0] == crate::descriptor::VIEW_TAG
            && (words[2] >> 30) == 2
        {
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            let before_no_stride = before_raw & !HAS_STRIDE;
            if (before_no_stride == code(NullKind::Storage)
                || before_no_stride == code(NullKind::Uniform)
                || before_no_stride == 0)
                && let Some((address, len, stride, writable)) =
                    crate::descriptor::placed_storage_inline(words)
            {
                let ver = snap.as_deref().map(|s| s.seq());
                if let Some((card_addr, class)) = if w35_on {
                    w35::resolve(
                        b,
                        snap.as_deref_mut(),
                        address,
                        len,
                        &mut w35c[w35::NEG_HITS],
                    )
                } else {
                    resolve_with(b, snap.as_deref_mut(), address, len)
                } && class != victory_mem::Class::Section
                    && card_addr % 16 == 0
                    && b.heap.write_storage_inline(index as u32, card_addr, len)
                {
                    count(WRITTEN, 1);
                    b.strides.set(index as u32, stride, address);
                    let want = code(NullKind::Storage) | HAS_STRIDE;
                    if before_raw != want {
                        meta.kind.store(want, std::sync::atomic::Ordering::Release);
                    }
                    if xlat2
                        && let (Some(key), Some(at), Some(ver), Some(s)) =
                            (xkey, x2at, ver, snap.as_deref())
                        && s.seq() == ver
                        && victory_vk::addr::epoch::Epochs::trackable(address, len)
                        && crate::descriptor::record_still_names(words)
                    {
                        let x = Xlat {
                            desc: BufferDesc::Storage {
                                address: card_addr,
                                len,
                                writable,
                            },
                            raw: want,
                            stride,
                            address,
                            title: address,
                            texel: None,
                        };
                        if let Some(kept) = XLAT2.put_at(at, key, ver, &x) {
                            m.x2[xlat2::FILLS] += 1;
                            if kept == xlat2::Kept::Evicted {
                                m.x2[xlat2::EVICT] += 1;
                            }
                        }
                    }
                    if ring_placed {
                        m.x2[xlat2::RING_FAST] += 1;
                    }
                    meta.seen.store(fp, Relaxed);
                    m.hit(P_INLINE_CBV);
                    continue;
                }
            }
        }
        let t_slow = if cyc_on { st(S_SLOW_PRE, m.t0) } else { 0 };
        let t_look = timed.then(std::time::Instant::now);
        let view = if words[0] != crate::descriptor::VIEW_TAG {
            if words != [0; 3] {
                count(NOT_OURS, 1);
            }
            None
        } else if (words[2] >> 30) == 1 {
            // Wave 32: direct CBV fast-path (skips `view_of_words` / TLS `QUICK`).
            crate::descriptor::constant_in(words)
        } else {
            let v = crate::descriptor::view_of_words(words);
            if v.is_none() {
                count_no_view(words);
            }
            v
        };
        // Wave 35: a lasting null of a view table entry, kept below.
        let w35_null = if w35_nulls && matches!(x2at, Some(xlat2::At::Dense(_))) {
            view.as_ref().and_then(w35::lasting_null)
        } else {
            None
        };
        let w35_no_view = view.is_none();
        let look_ns = t_look.map_or(0, |t0| t0.elapsed().as_nanos() as u64);
        let t_viewed = if cyc_on { st(S_SLOW_VIEW, t_slow) } else { 0 };
        let mut t_written = 0u64;
        let mut bucket = 3;
        if samplers {
            write_sampler(b, index as u32, view);
        } else if timed {
            let t_w = std::time::Instant::now();
            bucket = write_view(b, index as u32, view, snap.as_deref_mut());
            record_view_split(look_ns, bucket, t_w.elapsed().as_nanos() as u64);
        } else if let Some(key) = xkey {
            let mut out = None;
            let mut tex_out = None;
            // The table the translation is made in (a resolve that binds a
            // missing arena keeps its number; one that changed it: not kept).
            let ver = snap.as_deref().map(|s| s.seq());
            bucket = write_view_out(
                b,
                index as u32,
                view,
                snap.as_deref_mut(),
                Some(&mut out),
                tex_at.then_some(&mut tex_out),
            );
            if cyc_on {
                t_written = st(S_SLOW_W + bucket.min(3), t_viewed);
            }
            if let Some(kept) = checking {
                xlat2_check(words, &kept, out.as_ref(), &mut m);
            }
            if let Some(kept) = checking_tex {
                xlat2_tex_check(
                    words,
                    &kept,
                    tex_out.as_ref(),
                    meta.kind.load(Relaxed),
                    meta.tex.load(Relaxed),
                    &mut m,
                );
            }
            // Kept for the address table the descriptor was resolved in (a
            // resolve may have taken a newer one), while the record still
            // names its view.
            if xlat2 && let Some(at) = x2at {
                if let (Some(x), Some(ver), Some(s)) = (out, ver, snap.as_deref())
                    && s.seq() == ver
                    && victory_vk::addr::epoch::Epochs::trackable(x.title, x.card().1)
                    && crate::descriptor::record_still_names(words)
                    && let Some(kept) = XLAT2.put_at(at, key, ver, &x)
                {
                    m.x2[xlat2::FILLS] += 1;
                    if kept == xlat2::Kept::Evicted {
                        m.x2[xlat2::EVICT] += 1;
                    }
                } else if let (Some(x), true) = (tex_out, tex_at)
                    && crate::descriptor::record_still_names(words)
                    && XLAT2_TEX.put(at, key, 0, &x)
                {
                    m.x2[xlat2::TEX_FILLS] += 1;
                } else if out.is_none() {
                    m.x2[xlat2::UNKEPT_NONE] += 1;
                    if bucket == 2 {
                        m.x2[xlat2::TEX_UNKEPT] += 1;
                    } else {
                        m.why[why_unkept(bucket, meta.kind.load(Relaxed))] += 1;
                    }
                } else {
                    m.x2[xlat2::UNKEPT_OTHER] += 1;
                }
            } else if !ring_placed
                && let (Some(x), Some(s)) = (out, snap.as_deref())
                && crate::descriptor::record_still_names(words)
            {
                let owner = std::sync::Arc::as_ptr(s) as usize;
                let _ = XLAT.try_with(|c| {
                    let mut c = c.borrow_mut();
                    c.own(owner, || s.clone());
                    c.put(owner, key, x);
                });
                xlat_fills += 1;
            }
            // Wave 35: the full path's nulls of view records; a lasting one
            // is kept in its entry's XLAT-2 line while the record still
            // names its view.
            if w35_on && bucket == 3 {
                if let (Some(kind), Some(at)) = (w35_null, x2at)
                    && crate::descriptor::record_still_names(words)
                    && XLAT2.put(at, key, w35::NULL_VER, &w35::NullXlat { kind })
                {
                    w35c[w35::NULL_FILLS] += 1;
                } else if w35_no_view {
                    w35c[w35::NULL_NOVIEW] += 1;
                } else if w35_null.is_none() {
                    w35c[w35::NULL_OTHER] += 1;
                }
            }
        } else {
            bucket = write_view(b, index as u32, view, snap.as_deref_mut());
            if cyc_on {
                t_written = st(S_SLOW_W + bucket.min(3), t_viewed);
            }
        }
        if cyc_on && t_written != 0 {
            st(S_SLOW_KEEP, t_written);
        }
        // M6: the full path's outcome.
        m.hit(if samplers {
            P_SAMPLER
        } else if words[0] != crate::descriptor::VIEW_TAG {
            if words != [0; 3] { P_NOT_OURS } else { P_NULL }
        } else {
            match bucket {
                0..=2 => P_SLOW_CBV + bucket,
                _ => P_NULL,
            }
        });
        meta.seen.store(fp, Relaxed);
    }
    let settle_t0 = if cyc_on { tsc() } else { 0 };
    if let Some(p) = card {
        p.close(b, t, snap.as_deref_mut());
    }
    // The page's batched stores reach the mapping here (they did at the
    // function's end before; nothing after this reads the heap).
    drop(_wc);
    if cyc_on {
        let now = tsc();
        let v = m.variant;
        m.page[v][0] = 1;
        m.page[v][1] = now.wrapping_sub(page_t0);
        m.page[v][3] = now.wrapping_sub(settle_t0);
    }
    if xlat_hits | xlat_fills != 0 {
        XLAT_COUNTS[0].fetch_add(xlat_hits, Relaxed);
        XLAT_COUNTS[1].fetch_add(xlat_fills, Relaxed);
    }
    flush_meters(&m);
    w35::add(&w35c);
    if chg_n != 0 {
        count(RAW_SLOTS, chg_n);
    }
    if extra_n != 0 {
        count(EXTRA_HEAP_WRITES, extra_n);
    }
    if refused_n != 0 {
        count(REFUSED, refused_n);
    }
    let cyc = tsc().wrapping_sub(w31_t0);
    let slots = unch_n + chg_n;
    match w31_scan {
        Some(s) => w31::add(&[
            (w31::PAGES_ON, 1),
            (w31::CYC_ON, cyc),
            (w31::SLOTS_ON, slots),
            (w31::UNCH, s.unch),
            (w31::EMPTY, s.empty),
            (w31::LAZY, s.lazy),
            (w31::LISTED, s.n as u64),
            (w31::USES, s.uses),
            (w31::USE_REPEATS, s.use_repeats),
        ]),
        None if w31_want => w31::add(&[
            (w31::PAGES_ON, 1),
            (w31::CYC_ON, cyc),
            (w31::SLOTS_ON, slots),
            (w31::FALLBACK, 1),
        ]),
        None => w31::add(&[
            (w31::PAGES_OFF, 1),
            (w31::CYC_OFF, cyc),
            (w31::SLOTS_OFF, slots),
        ]),
    }
    (unch_n, chg_n)
}

// ---- vk-desc-micro-opt: the sync's interleaved A/B -------------------------
//
// `VICTORY_VK_SYNC_AB=<mask>` (release builds too; unset or 0: off): each
// thread's `sync_pages` runs alternate between the switches as set and the
// mask's switches forced off, and the path meter (`VICTORY_VK_SYNC_PATH_CYC
// =1`) keeps the two apart: one run, one load, one scene. Every switch here
// leaves state either variant reads correctly (they are all choices
// between two correct ways to write a slot).

/// The lazy not-ours path ([`desc_lazy_not_ours_on`]).
const AB_LAZY: u8 = 1;
/// The wide XLAT-2 apply ([`xlat2_wide_on`]).
const AB_WIDE: u8 = 2;
/// The look-ahead prefetch ([`sync_pf_ahead`]).
const AB_PF: u8 = 4;
/// The side shadows' prefetch ([`sync_side_pf_on`]).
const AB_SIDE: u8 = 8;
/// The write-combined batch over a run ([`wc_run_on`]).
const AB_RUN: u8 = 16;
/// vk-xlat2-1200cyc: binding 2's stores in the batch ([`wc_images_on`]).
const AB_IMG: u8 = 32;

/// vk-xlat2-1200cyc: `VICTORY_VK_DESC_WC_IMAGES` (default on; `0`: binding
/// 2's stores at once under the shard lock, as before): a slot's own write
/// in the sync stores the image array's bytes through the thread's
/// write-combined batch ([`victory_vk::desc::heap::ImageDefer`]).
fn wc_images_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DESC_WC_IMAGES").map_or(true, |v| v.trim() != "0"))
}

/// The guard of a slot's own write ([`wc_images_on`]; none off or in the
/// A/B's off runs). Never around a retire's, a repoint's or a fill's
/// stores: those store at once.
#[inline]
fn image_defer() -> Option<victory_vk::desc::heap::ImageDefer> {
    (wc_images_on() && ab_off() & AB_IMG == 0).then(victory_vk::desc::heap::image_defer)
}

fn sync_ab_mask() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_AB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

std::thread_local! {
    /// This thread's current run: the switches forced off, and its turn.
    static SYNC_AB: std::cell::Cell<(u8, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// The switches forced off in this thread's current sync run.
#[inline]
fn ab_off() -> u8 {
    SYNC_AB.try_with(|c| c.get().0).unwrap_or(0)
}

/// vk-xlat2-1200cyc: the page chunk of a parallel sync ([`sync_chunk`]).
/// With this bit in the mask the A/B alternates by parallel sync (a batch
/// of pages and all its threads' runs: [`ab_call`], [`ab_force`]), not by
/// thread run.
pub(crate) const AB_CHUNK: u8 = 64;

std::thread_local! {
    /// [`ab_force`]'s variant for this thread's runs (none: by run).
    static AB_FORCE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// A parallel sync's variant (with [`AB_CHUNK`] in the mask; none
/// without): every other one has the mask's switches off.
pub(crate) fn ab_call() -> Option<u8> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let mask = sync_ab_mask();
    (mask & AB_CHUNK != 0).then(|| {
        if CALLS.fetch_add(1, Relaxed) & 1 == 1 {
            mask
        } else {
            0
        }
    })
}

/// Until the guard drops, this thread's sync runs take `call`'s variant
/// ([`ab_call`]; none: as before).
pub(crate) struct AbForce(Option<u8>);

pub(crate) fn ab_force(call: Option<u8>) -> AbForce {
    AbForce(AB_FORCE.try_with(|c| c.replace(call)).unwrap_or(None))
}

impl Drop for AbForce {
    fn drop(&mut self) {
        let _ = AB_FORCE.try_with(|c| c.set(self.0));
    }
}

/// vk-xlat2-1200cyc: `VICTORY_VK_SYNC_CHUNK=n` (default 4 up to 8 sync
/// threads, 32 / threads above: `cpu::shard_chunk`; 8 as before):
/// the pages a parallel sync's thread takes at once from the shared cursor.
/// The reverse map's, the view index's and the image shadow's 64 shard
/// locks go by 128-slot pages (`(slot >> 7) & 63`), two to a 4 KiB page:
/// pages 32 apart share them. Six threads on consecutive 8-page chunks span
/// 48 pages, so two of them walk the same shards in step (chunk k and
/// k + 4); 4-page chunks give 8 phases over the 32 pages, more than the
/// threads. A call in the A/B's off half ([`AB_CHUNK`]) takes 8.
pub(crate) fn sync_chunk(call: Option<u8>) -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    if call.is_some_and(|off| off & AB_CHUNK != 0) {
        return 8;
    }
    // 4 at 4 to 8 sync threads, 2 at 12 (`victory_mem::cpu::shard_chunk`:
    // threads x chunk stays within the 32 page-pairs of the 64 shards).
    *N.get_or_init(|| {
        victory_mem::cpu::shard_chunk(crate::cores::threads(victory_mem::cpu::Pool::Sync))
    })
}

/// A new run's variant: every other run of the thread has the mask's
/// switches off (or the parallel sync's, under [`ab_force`]). Returns them.
fn ab_pick() -> u8 {
    let mask = sync_ab_mask();
    if mask == 0 {
        return 0;
    }
    if let Some(off) = AB_FORCE.try_with(std::cell::Cell::get).ok().flatten() {
        let _ = SYNC_AB.try_with(|c| c.set((off, c.get().1 + 1)));
        return off;
    }
    SYNC_AB
        .try_with(|c| {
            let (_, n) = c.get();
            let off = if n & 1 == 1 { mask } else { 0 };
            c.set((off, n + 1));
            off
        })
        .unwrap_or(0)
}

/// `VICTORY_VK_DESC_WC_RUN` (default on; `0`: a batch a page only, as
/// before): [`wc_run`] opens one write-combined batch over a whole
/// `sync_pages` run.
fn wc_run_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DESC_WC_RUN").map_or(true, |v| v.trim() != "0"))
}

/// Since the last split line: TSC cycles of the run batches' settles (the
/// path meter's switch).
static RUN_SETTLE_CYC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// vk-desc-micro-opt: a write-combined batch over a run of pages
/// (`descriptor::sync_pages`): the pages' own batches are inert inside it
/// (`Heap::wc_batch_with`), and the run's binding 0/1 and strides stores
/// reach the mapping once, behind one fence pair and recheck, when this
/// drops at the run's end (before the submission that reads them, as each
/// page's did). Run 1931: a page's settle was ~8.3k TSC cycles, ~7% of the
/// sync. Inert with the switch off or no backend.
/// It also picks the run's A/B variant (`VICTORY_VK_SYNC_AB`).
pub(crate) struct WcRun(Option<victory_vk::desc::heap::WcBatch<'static>>, usize);

pub(crate) fn wc_run() -> WcRun {
    let _ = IN_SYNC.try_with(|c| c.set(true));
    let off = ab_pick();
    WcRun(
        (wc_run_on() && off & AB_RUN == 0)
            .then(active)
            .flatten()
            .map(|b| b.heap.wc_batch_with(Some(&b.strides))),
        usize::from(off != 0),
    )
}

impl Drop for WcRun {
    fn drop(&mut self) {
        if let Some(batch) = self.0.take() {
            if sync_cyc_on() {
                let t0 = tsc();
                drop(batch);
                RUN_SETTLE_CYC[self.1].fetch_add(tsc().wrapping_sub(t0), Relaxed);
            }
        }
        let _ = SYNC_AB.try_with(|c| c.set((0, c.get().1)));
        let _ = IN_SYNC.try_with(|c| c.set(false));
    }
}

std::thread_local! {
    /// Inside a `sync_pages` run ([`wc_run`]): the reverse map's lock meter
    /// counts this thread's takes.
    static IN_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_VK_DESC_LAZY_NOT_OURS` (default on; `0`: off, every such
/// record writes the slot's null as before): [`sync_page_fast`] leaves a
/// slot holding its descriptor under nonzero words not of ours ([`P_LAZY`]).
fn desc_lazy_not_ours_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_DESC_LAZY_NOT_OURS").map_or(true, |v| v.trim() != "0")
    })
}

/// `VICTORY_VK_SYNC_SIDE_PF` (default on; `0`: off): [`sync_page_fast`]
/// prefetches the texel array's and the strides table's shadow lines with
/// the heap's.
fn sync_side_pf_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SYNC_SIDE_PF").map_or(true, |v| v.trim() != "0"))
}

/// The side shadows' lines of `slot` (binding 1's 16 bytes a slot as the
/// heap's; the strides table's 4 and 8, so most of these hit a line already
/// asked for).
#[inline(always)]
fn prefetch_side(b: &Backend, slot: u32) {
    b.heap.prefetch_texel_slot(slot);
    b.strides.prefetch_slot(slot);
}

/// `VICTORY_VK_SYNC_PF_AHEAD=n` (default 4; `0`: off): how many records
/// ahead [`sync_page_fast`] prefetches a changed record's XLAT-2 entry and
/// `LIVE` word.
fn sync_pf_ahead() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_PF_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
            .min(64)
    })
}

/// [`sync_page_fast`]'s look-ahead for record `index` at `handle`: if it is
/// a view record that changed (its meta's line is in cache: the metas are
/// prefetched further ahead), the lines its cache lookup reads are
/// prefetched. Hints only: nothing is read into the program but the record
/// and its `seen`.
#[inline(always)]
fn prefetch_ahead(t: &Table, page_bytes: &[u8], from: usize, handle: u64, index: u64, tex: bool) {
    let Some(off) = (handle as usize).checked_sub(from) else {
        return;
    };
    let Some(words) = page_bytes.get(off..off + 12).and_then(words_of) else {
        return;
    };
    if words[0] != crate::descriptor::VIEW_TAG {
        return;
    }
    let Some(meta) = t.slots.get(index as usize) else {
        return;
    };
    if meta.seen.load(Relaxed) == fingerprint(words) {
        return;
    }
    match xlat2_at(words) {
        Some(at @ xlat2::At::Dense(i)) => {
            let key = crate::descriptor::record_key(words);
            // An image slot asks the texture cache first; the others the
            // buffer one.
            if tex && matches!(meta.kind.load(Relaxed) & 0x07, 1 | 2) {
                XLAT2_TEX.prefetch(at, key);
            } else {
                XLAT2.prefetch(at, key);
            }
            crate::descriptor::prefetch_live(i);
        }
        Some(at @ xlat2::At::Hashed) => {
            // H18b-A: an upload ring view is never looked up.
            if !ring_placed_in(words, xlat2_ring_now()) {
                XLAT2.prefetch(at, crate::descriptor::record_key(words));
            }
        }
        None => {}
    }
}

/// Wave 31: [`prefetch_ahead`] of a record the scan listed ([`w31::scan`]):
/// it is known not to be the one seen there, so its meta's `seen` is not
/// read and its words are not hashed again.
#[inline(always)]
fn prefetch_listed_words(t: &Table, words: [u32; 3], index: u64, tex: bool) {
    if words[0] != crate::descriptor::VIEW_TAG {
        return;
    }
    match xlat2_at(words) {
        Some(at @ xlat2::At::Dense(i)) => {
            let key = crate::descriptor::record_key(words);
            let image = tex
                && t.slots
                    .get(index as usize)
                    .is_some_and(|meta| matches!(meta.kind.load(Relaxed) & 0x07, 1 | 2));
            if image {
                XLAT2_TEX.prefetch(at, key);
            } else {
                XLAT2.prefetch(at, key);
            }
            crate::descriptor::prefetch_live(i);
        }
        Some(at @ xlat2::At::Hashed) => {
            let key = crate::descriptor::record_key(words);
            if tex && crate::descriptor::is_placed_texture(words) {
                XLAT2_TEX.prefetch(at, key);
            } else if !ring_placed_in(words, xlat2_ring_now()) {
                // H18b-A: an upload ring view is never looked up.
                XLAT2.prefetch(at, key);
            }
        }
        None => {}
    }
}

#[inline(always)]
fn prefetch_listed(t: &Table, page_bytes: &[u8], from: usize, handle: u64, index: u64, tex: bool) {
    let Some(off) = (handle as usize).checked_sub(from) else {
        return;
    };
    let Some(words) = page_bytes.get(off..off + 12).and_then(words_of) else {
        return;
    };
    prefetch_listed_words(t, words, index, tex);
}

/// The sync (H08) read `record` at title slot `index` of the claimed heap:
/// mirrored unless it is the record last seen there. True if it was.
pub(crate) fn sync_record_with_snap(
    heap: &Heap,
    index: u32,
    record: &[u8],
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> bool {
    let Some(words) = words_of(record) else {
        return false;
    };
    // True Architecture A: a record over a slot the card owns is the card's
    // (or the slot comes back to the CPU, its fingerprint forgotten).
    if !heap.samplers()
        && let Some(b) = active()
        && arch_a::gpu_owned(b, index)
        && arch_a::single(b, heap, index, words)
    {
        return true;
    }
    let Some(meta) = table(heap.samplers()).slots.get(index as usize) else {
        count(REFUSED, 1);
        return false;
    };
    if meta.seen.load(Relaxed) == fingerprint(words) {
        // WP-M17: a record the title wrote again names its texture again (the
        // use stamp is "last named"; the title's per-frame tables re-stamp
        // what they re-write). Only with residency on: it takes the map's lock.
        if !heap.samplers() && crate::vk_tex::residency_on() {
            let id = meta.tex.load(Relaxed);
            if id != 0 {
                crate::vk_tex::note_use(victory_mem::TextureId(id), crate::frame::current() as u32);
            }
        }
        return false;
    }
    count(RAW_SLOTS, 1);
    mirror_words_with_snap(heap, index, words, snap);
    true
}

// ---- translated records (vk-desc-fast) -----------------------------------

/// What [`write_view`] made of a record in a slot, when that is the whole of
/// it: the buffer descriptor written (no title range pinned), the slot's kind
/// byte afterwards (its kind code, and [`HAS_STRIDE`] at most) and its
/// strides entry. Run 1531 (`VICTORY_VK_VIEW_SPLIT`): a changed buffer slot
/// cost ~340 ns, mostly the view's lookup (`QUICK`, `LIVE`), its plan and
/// the address table's resolve, all random reads; the title's per-draw
/// tables write the same few thousand records into new slots every frame.
/// A record seen before is written again from this (one direct-mapped read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Xlat {
    desc: BufferDesc,
    raw: u8,
    stride: u32,
    address: u64,
    /// The view's title address (its span is `desc`'s length from it):
    /// what XLAT-2 checks the address epochs of.
    title: u64,
    /// Wave 11B (`VICTORY_VK_XLAT2_TEXEL`): a typed buffer view written with
    /// the texel array (r1v) is a storage descriptor in binding 0 (`desc`)
    /// and a texel one of this format in binding 1, over the same range and
    /// with the same access. `None`: no texel descriptor (the slot's texel
    /// one, if any, is nulled).
    texel: Option<vk::Format>,
}

impl Xlat {
    /// The binding 1 descriptor of a typed view ([`Xlat::texel`]).
    fn texel_desc(&self) -> Option<BufferDesc> {
        let format = self.texel?;
        match self.desc {
            BufferDesc::Storage {
                address,
                len,
                writable,
            } => Some(BufferDesc::Texel {
                address,
                len,
                format,
                writable,
            }),
            _ => None,
        }
    }

    /// The descriptor's card address and length.
    fn card(&self) -> (u64, u64) {
        match self.desc {
            BufferDesc::Cbv { address, len }
            | BufferDesc::Storage { address, len, .. }
            | BufferDesc::Texel { address, len, .. } => (address, len),
        }
    }

    /// The descriptor's kind for XLAT-2's checker (0 constant, 1 storage,
    /// 2 texel).
    fn kind_index(&self) -> usize {
        match self.desc {
            BufferDesc::Cbv { .. } => 0,
            BufferDesc::Storage { .. } => 1,
            BufferDesc::Texel { .. } => 2,
        }
    }
}

/// XLAT-2's packing: `[card address, tag | writable << 2 | texel << 3 |
/// raw << 8 | format << 32, stride]`, the span being `(title, len)`. The
/// strides entry's address is the title address whenever there is one. A
/// storage descriptor with a texel one ([`Xlat::texel`], bit 3) keeps the
/// texel format where a texel descriptor keeps its own.
impl xlat2::Pack for Xlat {
    fn pack(&self) -> Option<(u64, u64, [u64; xlat2::WORDS])> {
        let (address, len) = self.card();
        let (tag, writable, format) = match (self.desc, self.texel) {
            (BufferDesc::Cbv { .. }, None) => (0u64, false, 0i32),
            (BufferDesc::Storage { writable, .. }, None) => (1, writable, 0),
            (BufferDesc::Storage { writable, .. }, Some(f)) => (1 | 8, writable, f.as_raw()),
            (
                BufferDesc::Texel {
                    writable, format, ..
                },
                None,
            ) => (2, writable, format.as_raw()),
            _ => return None,
        };
        let stride_ok = if self.raw & HAS_STRIDE != 0 {
            self.address == self.title
        } else {
            self.address == 0 && self.stride == 0
        };
        stride_ok.then_some((
            self.title,
            len,
            [
                address,
                tag | u64::from(writable) << 2
                    | u64::from(self.raw) << 8
                    | u64::from(format as u32) << 32,
                u64::from(self.stride),
            ],
        ))
    }

    fn unpack(start: u64, len: u64, w: [u64; xlat2::WORDS]) -> Option<Self> {
        let writable = w[1] & 4 != 0;
        let desc = match w[1] & 3 {
            0 => BufferDesc::Cbv { address: w[0], len },
            1 => BufferDesc::Storage {
                address: w[0],
                len,
                writable,
            },
            2 => BufferDesc::Texel {
                address: w[0],
                len,
                format: vk::Format::from_raw((w[1] >> 32) as u32 as i32),
                writable,
            },
            _ => return None,
        };
        let texel = if w[1] & 8 != 0 {
            if w[1] & 3 != 1 {
                return None;
            }
            Some(vk::Format::from_raw((w[1] >> 32) as u32 as i32))
        } else {
            None
        };
        let raw = (w[1] >> 8) as u8;
        Some(Xlat {
            desc,
            raw,
            stride: w[2] as u32,
            address: if raw & HAS_STRIDE != 0 { start } else { 0 },
            title: start,
            texel,
        })
    }
}

/// The process's XLAT-2 cache.
static XLAT2: xlat2::DenseXlat = xlat2::DenseXlat::new();

/// XLAT-2 is always on (Stage 0 cleanup, runs 2072..2089).
fn xlat2_on() -> bool {
    true
}

/// `VICTORY_VK_XLAT2_CHECK=n`: every n-th XLAT-2 hit of a thread also takes
/// the full path and compares (0, the default: never).
fn xlat2_check_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_XLAT2_CHECK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

std::thread_local! {
    static XLAT2_TICK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether this XLAT-2 hit is one the checker takes.
#[inline]
fn xlat2_check_due() -> bool {
    let n = xlat2_check_every();
    n != 0
        && XLAT2_TICK
            .try_with(|c| {
                let t = c.get() + 1;
                c.set(if t >= n { 0 } else { t });
                t >= n
            })
            .unwrap_or(false)
}

/// H18b-A: the upload ring's `(start, end)` while its placed buffer views
/// stay out of XLAT-2 ([`xlat2::xlat2_opt_on`]); `None` otherwise.
#[inline]
fn xlat2_ring_now() -> Option<(usize, usize)> {
    if xlat2::xlat2_opt_on() {
        crate::vram_home::vk_ring_bounds()
    } else {
        None
    }
}

/// H18b-A: whether `words` is a placed buffer view whose resource lies in
/// `ring` (decoded from the words alone: no shape read).
#[inline(always)]
fn ring_placed_in(words: [u32; 3], ring: Option<(usize, usize)>) -> bool {
    match (ring, crate::descriptor::placed_buffer_address(words)) {
        (Some((start, end)), Some(a)) => (start as u64) <= a && a < end as u64,
        _ => false,
    }
}

/// Where XLAT-2 keeps the record `words` (a view record): a table entry by
/// its index, a constant or placed view (whole in its words) hashed;
/// another kind is not kept.
#[inline]
fn xlat2_at(words: [u32; 3]) -> Option<xlat2::At> {
    use crate::descriptor::RecordKind;
    match crate::descriptor::record_kind(words) {
        RecordKind::Entry => Some(xlat2::At::Dense(words[1])),
        RecordKind::Constant | RecordKind::Placed => Some(xlat2::At::Hashed),
        RecordKind::Other => None,
    }
}

/// The checker's verdict on a hit `kept` whose full path gave `full`.
fn xlat2_check(words: [u32; 3], kept: &Xlat, full: Option<&Xlat>, m: &mut SyncMeters) {
    if full == Some(kept) {
        m.x2[xlat2::CHECK_OK] += 1;
        return;
    }
    m.x2[xlat2::CHECK_BAD] += 1;
    let kind = full.map_or(3, |_| kept.kind_index());
    m.x2[xlat2::BAD_BY_KIND + kind] += 1;
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            ?words,
            ?kept,
            ?full,
            "vk: XLAT-2 check: the kept translation differs from the full path's"
        );
    }
}

/// T2.1b: what [`texture_view_fast`] wrote for a texture view record, when
/// that is the whole of it: the image descriptor of the texture made for
/// resource `resource` (`vk_tex`'s `TexKey::Resource`), the texture's id
/// and swap count, and the image the descriptor names. Its view (in the
/// view cache) lives while the image is the texture's (`forget_image` runs
/// only after a swap or the texture's end), so a hit checks, under the
/// slot's reverse-map shard as the full path does, that the texture of the
/// key is still this one, on this image, with no swap since; and then does
/// the full path's bookkeeping (view index, reverse map, kind, `note_use`,
/// `on_named`). Run 1660: 8.92M of 10.34M XLAT-2 misses per 10 s were
/// texture views.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TexXlat {
    resource: usize,
    texture_id: u64,
    swaps: u32,
    image: vk::Image,
    bytes: victory_vk::desc::DescBytes,
    unordered: bool,
    is_handle: bool,
    is_placed: bool,
}

/// The swap count's bits a [`TexXlat`] keeps (a hit also needs the image).
const TEX_SWAP_MASK: u32 = (1 << 24) - 1;
/// The descriptor bytes a [`TexXlat`] keeps (the heap's stride, 16 B: the
/// heap refuses a wider one).
const TEX_DESC_MAX: usize = 16;

impl TexXlat {
    #[inline]
    fn tex_key(&self) -> TexKey {
        if self.is_handle {
            TexKey::Handle(self.resource as u64)
        } else {
            TexKey::Resource(self.resource)
        }
    }

    /// What a write of `t`'s current image would keep (tests: the sync
    /// keeps what [`texture_view_fast`] wrote).
    #[cfg(test)]
    pub(crate) fn of(
        resource: usize,
        t: &VkTexture,
        unordered: bool,
        bytes: victory_vk::desc::DescBytes,
    ) -> TexXlat {
        let swaps = t.swap_gen();
        TexXlat {
            resource,
            texture_id: t.id(),
            swaps,
            image: t.texture().image,
            bytes,
            unordered,
            is_handle: false,
            is_placed: false,
        }
    }

    /// This, naming `image` (tests: a swap back to a reused handle).
    #[cfg(test)]
    pub(crate) fn with_image(self, image: vk::Image) -> TexXlat {
        TexXlat { image, ..self }
    }

    /// Whether what was kept still holds for `t`, the texture its key has
    /// now: the same texture (ids are never reused; a released key's next
    /// texture is another), no swap since (WP-20b's grow and shrink, the
    /// alias-private move: each is a [`VkTexture::swap_image`]), still on the
    /// kept image, and no twin an unordered view would name instead. Asked
    /// under the slot's reverse-map shard: a swap after it re-points the
    /// slot, which waits for the shard.
    pub(crate) fn holds_for(&self, t: &VkTexture) -> bool {
        t.id() == self.texture_id
            && t.swap_gen() & TEX_SWAP_MASK == self.swaps & TEX_SWAP_MASK
            && t.current_image() == self.image
            && !(self.unordered && t.twin().is_some())
    }
}

impl PartialEq for TexXlat {
    fn eq(&self, o: &Self) -> bool {
        self.resource == o.resource
            && self.texture_id == o.texture_id
            && self.swaps & TEX_SWAP_MASK == o.swaps & TEX_SWAP_MASK
            && self.image == o.image
            && self.bytes.as_slice() == o.bytes.as_slice()
            && self.unordered == o.unordered
            && self.is_handle == o.is_handle
            && self.is_placed == o.is_placed
    }
}

/// XLAT-2's packing of a texture view: the span words carry the image and
/// the resource/handle, then `[texture id | swaps << 32 | len << 56 | unordered <<
/// 61 | is_handle << 62 | is_placed << 63, descriptor bytes 0..8, 8..16]` (the
/// swap count's low 24 bits).
impl xlat2::Pack for TexXlat {
    fn pack(&self) -> Option<(u64, u64, [u64; xlat2::WORDS])> {
        let len = usize::from(self.bytes.len);
        let id = u32::try_from(self.texture_id).ok()?;
        if len > TEX_DESC_MAX || id == 0 {
            return None;
        }
        // Only the descriptor's own bytes (what follows them is not kept).
        let mut d = [0u8; TEX_DESC_MAX];
        d[..len].copy_from_slice(self.bytes.as_slice());
        let (a, b) = (
            u64::from_le_bytes(d[..8].try_into().unwrap_or([0; 8])),
            u64::from_le_bytes(d[8..].try_into().unwrap_or([0; 8])),
        );
        Some((
            vk::Handle::as_raw(self.image),
            self.resource as u64,
            [
                u64::from(id)
                    | u64::from(self.swaps & TEX_SWAP_MASK) << 32
                    | (len as u64) << 56
                    | u64::from(self.unordered) << 61
                    | u64::from(self.is_handle) << 62
                    | u64::from(self.is_placed) << 63,
                a,
                b,
            ],
        ))
    }

    fn unpack(start: u64, len: u64, w: [u64; xlat2::WORDS]) -> Option<Self> {
        let n = ((w[0] >> 56) & 0x1F) as usize;
        let id = w[0] as u32;
        if n > TEX_DESC_MAX || id == 0 || start == 0 {
            return None;
        }
        let mut bytes = victory_vk::desc::DescBytes {
            bytes: [0; victory_vk::desc::DESC_BYTES_MAX],
            len: n as u8,
        };
        bytes.bytes[..8].copy_from_slice(&w[1].to_le_bytes());
        bytes.bytes[8..16].copy_from_slice(&w[2].to_le_bytes());
        bytes.bytes[n..].fill(0);
        Some(TexXlat {
            resource: usize::try_from(len).ok()?,
            texture_id: u64::from(id),
            swaps: ((w[0] >> 32) as u32) & TEX_SWAP_MASK,
            image: vk::Handle::from_raw(start),
            bytes,
            unordered: (w[0] >> 61) & 1 != 0,
            is_handle: (w[0] >> 62) & 1 != 0,
            is_placed: (w[0] >> 63) & 1 != 0,
        })
    }
}

/// The process's XLAT-2 texture cache (view table entries only).
static XLAT2_TEX: xlat2::DenseXlat = xlat2::DenseXlat::new();

/// Texture views are in XLAT-2 (always: what was kept is checked against the
/// texture at each hit).
fn xlat2_tex_on() -> bool {
    true
}

/// Wave 11B: `VICTORY_VK_XLAT2_TEXEL` (default on; `0`: off, as before):
/// typed buffer views written with the texel array (a storage descriptor
/// and a texel one over the same range, r1v) are kept by the sync's caches
/// too ([`Xlat::texel`]), pinned ones with the wide apply. Run 2034 (house
/// pan, 10 s): 2.6M of the slow path's buffer records were these
/// (`sync_why` `unkept_texel` + `unkept_pinned`), at ~2.7k TSC cycles each
/// against ~0.9-1.6k for a kept one. Lap-flippable: off, a kept typed view
/// is a miss (the slow path writes it as before).
fn xlat2_texel_on() -> bool {
    crate::toggled!("VICTORY_VK_XLAT2_TEXEL", on)
}

/// Whether a slot whose kind byte is `before_raw` can take a [`TexXlat`]
/// without the slow path: it pins no title range and has no texel
/// descriptor, BDA record or acceleration structure (an image or a buffer
/// before is fine: the hit moves the view index and the reverse map as the
/// full path does; a strides entry is cleared by the caller).
#[inline]
fn tex_xlat_plain_before(before_raw: u8) -> bool {
    before_raw & (HAS_TITLE | HAS_TEXEL | HAS_REC | HAS_ACCEL) == 0
}

/// Why a kept texture translation was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TexMiss {
    /// The record no longer names the view it was kept for.
    Gone,
    /// The key's texture is another, gone, swapped, or on another image.
    Stale,
    /// The heap refused the descriptor.
    Refused,
}

/// Writes the kept `x` into view slot `slot` for record `words` (kind byte
/// `before_raw`, [`tex_xlat_plain_before`]), as [`texture_view_fast`] would:
/// the texture's use stamp, then under the slot's reverse-map shard the
/// check that the key's texture is `x`'s on `x`'s image with no swap since,
/// the view index, the descriptor, the reverse map and the slot's kind; the
/// rest after the lock. Nothing written on an error.
fn tex_xlat_apply(b: &Backend, slot: u32, words: [u32; 3], x: &TexXlat) -> Result<(), TexMiss> {
    let mut ts = st_now();
    let view = crate::descriptor::view_of_words(words).ok_or(TexMiss::Gone)?;
    let key = x.tex_key();
    let names = if x.is_placed {
        match &view {
            View::Placed(u, resource, desc) if *u == x.unordered && resource[0] != 1 => {
                let addr = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if x.is_handle {
                    addr == x.resource as u64 && crate::vk_tex::mips::is_handle(addr)
                } else {
                    texture_source(&view).is_some_and(|s| s.key == key)
                }
            }
            _ => false,
        }
    } else {
        match &view {
            View::Shader(r, _) if !x.unordered => {
                if !x.is_handle {
                    *r == x.resource
                } else {
                    texture_source(&view).is_some_and(|s| s.key == key)
                }
            }
            View::Unordered(r, _, _) if x.unordered => {
                if !x.is_handle {
                    *r == x.resource
                } else {
                    texture_source(&view).is_some_and(|s| s.key == key)
                }
            }
            _ => false,
        }
    };
    if !names {
        return Err(TexMiss::Gone);
    }
    ts = st(S_TX_VIEW, ts);
    let t = crate::vk_tex::global().lookup(&key).ok_or(TexMiss::Stale)?;
    if t.id() != x.texture_id {
        return Err(TexMiss::Stale);
    }
    ts = st(S_TX_LOOKUP, ts);
    crate::vk_tex::note_use(t.texture_id(), crate::frame::current() as u32);
    ts = st(S_TX_USE, ts);
    let kind = image_kind(x.unordered);
    let (slot_named, old) = {
        let mut rev = rev_slot(slot);
        // vk-repoint-res-cut: the key's bucket is held in this shard before
        // `holds_for` reads the texture's image ([`KEY_SHARDS`]).
        let held = rev.hold(&key);
        if !x.holds_for(&t) {
            rev.unhold(held);
            return Err(TexMiss::Stale);
        }
        ts = st(S_TX_LOCK, ts);
        // Wave H6c: when this slot already holds `(x.image, kind)` for the same
        // live texture (guaranteed not retired since `holds_for` passed under
        // `rev.hold`), skip the `ViewCache` shard mutex lock completely.
        let already_noted = rev.by_slot.get(&slot).is_some_and(|n| {
            n.key == key
                && n.image == Some(x.image)
                && n.unordered == x.unordered
                && n.texture_id == t.id()
        }) && b.views.is_occupied(slot);
        if !already_noted {
            b.views.note_slot(x.image, slot, kind);
        } else {
            debug_assert_eq!(b.views.slot_image(slot), Some((x.image, kind)));
        }
        ts = st(S_TX_NOTE, ts);
        // The index moved on a refusal: the full path that follows writes
        // the slot.
        let written = {
            let _defer = image_defer();
            b.heap.write_image_fast(slot, &x.bytes, false)
        };
        let old = match written {
            Ok(old) => old,
            Err(_) => {
                rev.unhold(held);
                return Err(TexMiss::Refused);
            }
        };
        ts = st(S_TX_WRITE, ts);
        let named = name_texture_slot(
            &mut rev,
            slot,
            Some(key),
            &view,
            x.unordered,
            t.id(),
            Fill::Image(x.image),
        );
        rev.unhold(held);
        (named, old)
    };
    ts = st(S_TX_NAME, ts);
    finish_texture_slot(
        b,
        slot,
        Some(key),
        Some(&t),
        Fill::Image(x.image),
        slot_named,
        old,
    );
    st(S_TX_FINISH, ts);
    Ok(())
}

/// The checker's verdict on a texture hit `kept` whose full path gave
/// `full` and left the slot's kind byte `raw` and texture id `tex_id`.
fn xlat2_tex_check(
    words: [u32; 3],
    kept: &TexXlat,
    full: Option<&TexXlat>,
    raw: u8,
    tex_id: u32,
    m: &mut SyncMeters,
) {
    let same = full == Some(kept)
        && raw == code(image_kind(kept.unordered))
        && u64::from(tex_id) == kept.texture_id;
    if same {
        m.x2[xlat2::TEX_CHECK_OK] += 1;
        return;
    }
    m.x2[xlat2::CHECK_BAD] += 1;
    m.x2[xlat2::TEX_CHECK_BAD] += 1;
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            ?words,
            ?kept,
            ?full,
            raw,
            tex_id,
            "vk: XLAT-2 check: the kept texture translation differs from the full path's"
        );
    }
}

/// M6: changed-record paths of [`sync_page_fast`] (counts only).
pub(crate) const CHG_PATHS: [&str; N_PATHS] = [
    "unch",
    "empty",
    "card",
    "inline_cbv",
    "xlat",
    "xlat2",
    "slow_cbv",
    "slow_buf",
    "slow_tex",
    "null",
    "not_ours",
    "sampler",
    "unclaimed",
    "vt",
    "lazy",
];
const N_PATHS: usize = 15;
const P_UNCH: usize = 0;
const P_EMPTY: usize = 1;
const P_CARD: usize = 2;
const P_INLINE_CBV: usize = 3;
const P_XLAT: usize = 4;
const P_XLAT2: usize = 5;
const P_SLOW_CBV: usize = 6;
const P_NULL: usize = 9;
const P_NOT_OURS: usize = 10;
const P_SAMPLER: usize = 11;
const P_UNCLAIMED: usize = 12;
/// T3.1: kind-0 records the view table holds (`VICTORY_VK_BINDLESS_VIEWS=1`
/// with `t251` bound to the records): skipped, a 12-byte header check.
const P_VT: usize = 13;
/// vk-desc-micro-opt: a nonzero record not of ours over a slot that holds
/// a descriptor, left holding it ([`desc_lazy_not_ours_on`]).
const P_LAZY: usize = 14;

/// Since the last split line: records by [`CHG_PATHS`] (M6).
pub(crate) static CHG_PATH_COUNTS: [AtomicU64; N_PATHS] = [const { AtomicU64::new(0) }; N_PATHS];

/// A page's meters, summed per thread and added to the shared ones every
/// ~64K records (no shared line written per page).
#[derive(Clone, Copy, Default)]
struct SyncMeters {
    paths: [u64; N_PATHS],
    x2: [u64; xlat2::N_COUNTS],
    /// vk-desc-micro-opt (`VICTORY_VK_SYNC_PATH_CYC=1`): TSC cycles of each
    /// path's records, from the top of the record's iteration to its path,
    /// and their count, by A/B variant (`VICTORY_VK_SYNC_AB`; 0 without).
    cyc: [[u64; N_PATHS]; 2],
    cyc_n: [[u64; N_PATHS]; 2],
    /// `[pages, whole call, prologue, write-combined settle + card close]`
    /// cycles of the pages (the same switch), by variant.
    page: [[u64; PAGE_CYC_N]; 2],
    /// The current record's start (TSC), while metering.
    t0: u64,
    cyc_on: bool,
    /// This page's A/B variant (1: the mask's switches off).
    variant: usize,
    /// vk-desc-micro-opt: why slow-path records did not use or fill XLAT-2
    /// ([`WHY_NAMES`]).
    why: [u64; WHY_N],
}

const WHY_N: usize = 9;
/// `[skip: the slot held a texel / pinned title / image / other, unkept: a
/// constant view / buffer with a texel / pinned / other buffer, a null]`.
const WHY_NAMES: [&str; WHY_N] = [
    "skip_texel",
    "skip_title",
    "skip_image",
    "skip_other",
    "unkept_cbv",
    "unkept_texel",
    "unkept_pinned",
    "unkept_buf",
    "unkept_null",
];
/// Since the last split line: [`SyncMeters::why`] summed.
static WHY: [AtomicU64; WHY_N] = [const { AtomicU64::new(0) }; WHY_N];

/// Why a slot of kind byte `before_raw` did not ask the buffer cache.
#[inline]
fn why_skip(before_raw: u8) -> usize {
    if before_raw & HAS_TITLE != 0 {
        1
    } else if matches!(before_raw & 0x07, 1 | 2) {
        2
    } else if before_raw & HAS_TEXEL != 0 {
        0
    } else {
        3
    }
}

/// Why the full path's outcome (`bucket`, kind byte `raw` after) was not
/// kept.
#[inline]
fn why_unkept(bucket: usize, raw: u8) -> usize {
    match bucket {
        0 if raw & HAS_TITLE == 0 => 4,
        _ if bucket > 1 => 8,
        _ if raw & HAS_TITLE != 0 => 6,
        _ if raw & HAS_TEXEL != 0 => 5,
        _ => 7,
    }
}

/// The why line (nothing while all are 0).
pub(crate) fn sync_why_line() -> Option<String> {
    let v: [u64; WHY_N] = std::array::from_fn(|i| WHY[i].swap(0, Relaxed));
    (v.iter().any(|&x| x != 0)).then(|| {
        WHY_NAMES
            .iter()
            .zip(v)
            .map(|(n, x)| format!("{n}={x}"))
            .collect::<Vec<_>>()
            .join(" ")
    })
}

impl SyncMeters {
    /// The record went path `p`: counted, and its cycles while metering.
    #[inline(always)]
    fn hit(&mut self, p: usize) {
        self.paths[p] += 1;
        if self.cyc_on {
            self.cyc[self.variant][p] += tsc().wrapping_sub(self.t0);
            self.cyc_n[self.variant][p] += 1;
        }
    }
}

/// The time stamp counter (0 off x86-64): the path meter's clock.
#[inline(always)]
fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `rdtsc` has no preconditions.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// `VICTORY_VK_SYNC_PATH_CYC=1` (default off): [`sync_page_fast`] meters
/// each record's TSC cycles by path and its pages' parts (a `sync_cyc` line
/// after the 10 s split). Two `rdtsc`s a record (~50 cycles) while on.
fn sync_cyc_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SYNC_PATH_CYC").as_deref() == Ok("1"))
}

// ---- vk-xlat2-1200cyc: the sub-stage meter ---------------------------------
//
// With the path meter (`VICTORY_VK_SYNC_PATH_CYC=1`) the changed-record
// paths' parts are metered too (TSC cycles and counts by [`STAGES`], summed
// per thread and added to the shared ones with the path meter's), and the
// `sync_cyc` line gets a `stages=[...]` part. Nothing while the meter is off
// (one `OnceLock` read a stage).

/// The metered parts: XLAT-2 buffer hits (`x2b_*`, their apply `ap_*`),
/// texture hits (`x2t_ask`, their apply `tx_*`), the slow paths (`slow_*`),
/// `write_view_out`'s parts (`wv_*`, `nl_*`) and `texture_view_fast`'s
/// (`tv_*`).
pub(crate) const STAGES: [&str; ST_N] = [
    "x2b_pre",
    "x2b_lookup",
    "x2b_names",
    "x2b_apply_plain",
    "x2b_apply_pin",
    "x2b_apply_img",
    "ap_leave",
    "ap_write",
    "ap_pin",
    "ap_side",
    "x2b_tail",
    "x2t_ask",
    "tx_view",
    "tx_lookup",
    "tx_use",
    "tx_lock",
    "tx_note",
    "tx_write",
    "tx_name",
    "tx_finish",
    "slow_pre_ask",
    "slow_view",
    "slow_cbv_w",
    "slow_buf_w",
    "slow_tex_w",
    "slow_null_w",
    "slow_keep",
    "tv_source",
    "tv_texture",
    "tv_pre",
    "tv_locked",
    "tv_finish",
    "nl_leave",
    "nl_write",
    "wv_plan",
    "wv_put",
    "wv_tail",
    "x2_miss_ask",
    "rev_wait",
    "rev_locks",
    "lv_lock",
    "lv_remove",
    "lv_cleared",
];
const ST_N: usize = 43;
/// A reverse-map shard lock that was held by another thread: the cycles
/// until it was taken (counts: the contended takes).
const S_REV_WAIT: usize = 38;
/// Every reverse-map shard lock taken (counts only).
const S_REV_LOCKS: usize = 39;
const S_LV_LOCK: usize = 40;
const S_LV_REMOVE: usize = 41;
const S_LV_CLEARED: usize = 42;
const S_X2B_PRE: usize = 0;
const S_X2B_LOOKUP: usize = 1;
const S_X2B_NAMES: usize = 2;
const S_X2B_APPLY: usize = 3;
const S_AP_LEAVE: usize = 6;
const S_AP_WRITE: usize = 7;
const S_AP_PIN: usize = 8;
const S_AP_SIDE: usize = 9;
const S_X2B_TAIL: usize = 10;
const S_X2T_ASK: usize = 11;
const S_TX_VIEW: usize = 12;
const S_TX_LOOKUP: usize = 13;
const S_TX_USE: usize = 14;
const S_TX_LOCK: usize = 15;
const S_TX_NOTE: usize = 16;
const S_TX_WRITE: usize = 17;
const S_TX_NAME: usize = 18;
const S_TX_FINISH: usize = 19;
const S_SLOW_PRE: usize = 20;
const S_SLOW_VIEW: usize = 21;
const S_SLOW_W: usize = 22;
const S_SLOW_KEEP: usize = 26;
const S_TV_SOURCE: usize = 27;
const S_TV_TEXTURE: usize = 28;
const S_TV_PRE: usize = 29;
const S_TV_LOCKED: usize = 30;
const S_TV_FINISH: usize = 31;
const S_NL_LEAVE: usize = 32;
const S_NL_WRITE: usize = 33;
const S_WV_PLAN: usize = 34;
const S_WV_PUT: usize = 35;
const S_WV_TAIL: usize = 36;
const S_X2_MISS_ASK: usize = 37;

std::thread_local! {
    /// By A/B variant (`VICTORY_VK_SYNC_AB`): cycles, then counts.
    static ST_TL: std::cell::UnsafeCell<[u64; 4 * ST_N]> =
        const { std::cell::UnsafeCell::new([0; 4 * ST_N]) };
}
/// Since the last split line: [`ST_TL`] summed.
static ST_G: [AtomicU64; 4 * ST_N] = [const { AtomicU64::new(0) }; 4 * ST_N];

/// The TSC now while the meter is on (0 off).
#[inline(always)]
fn st_now() -> u64 {
    if sync_cyc_on() { tsc() } else { 0 }
}

/// Adds `d` cycles (one count) to stage `i` (no check of the switch).
#[inline(always)]
fn st_add(i: usize, d: u64) {
    let bank = if ab_off() != 0 { 2 * ST_N } else { 0 };
    let _ = ST_TL.try_with(|c| {
        // SAFETY: this thread's own array; no reference to it outlives this
        // closure and nothing here re-enters it.
        let a = unsafe { &mut *c.get() };
        a[bank + i] += d;
        a[bank + ST_N + i] += 1;
    });
}

/// Stage `i` ran from `t0` (an [`st_now`]) until now: metered; the TSC now
/// (0 with the meter off).
#[inline(always)]
fn st(i: usize, t0: u64) -> u64 {
    if !sync_cyc_on() {
        return 0;
    }
    let now = tsc();
    st_add(i, now.wrapping_sub(t0));
    now
}

/// Meters stage `.0` from `.1` (an [`st_now`]) to its drop.
struct StEnd(usize, u64);

impl Drop for StEnd {
    #[inline(always)]
    fn drop(&mut self) {
        st(self.0, self.1);
    }
}

/// This thread's stages to the shared ones.
fn st_flush() {
    let _ = ST_TL.try_with(|c| {
        // SAFETY: as in `st_add`.
        let a = unsafe { &mut *c.get() };
        for bank in [0, 2 * ST_N] {
            for i in bank..bank + ST_N {
                if a[ST_N + i] != 0 {
                    ST_G[i].fetch_add(std::mem::take(&mut a[i]), Relaxed);
                    ST_G[ST_N + i].fetch_add(std::mem::take(&mut a[ST_N + i]), Relaxed);
                }
            }
        }
    });
}

/// The stages' part of the `sync_cyc` line: `name=mean/count` of each
/// stage that ran (by A/B variant when the A/B is on).
fn st_line() -> String {
    let v: [u64; 4 * ST_N] = std::array::from_fn(|i| ST_G[i].swap(0, Relaxed));
    let mut out = String::new();
    for (bank, name) in [(0, "stages"), (2 * ST_N, "stages_ab_off")] {
        let parts: Vec<String> = (0..ST_N)
            .filter(|&i| v[bank + ST_N + i] != 0)
            .map(|i| {
                let n = v[bank + ST_N + i];
                format!("{}={}/{}", STAGES[i], v[bank + i] / n, n)
            })
            .collect();
        if !parts.is_empty() || bank == 0 {
            out.push_str(&format!(" {name}=[{}]", parts.join(" ")));
        }
    }
    out
}

const PAGE_CYC_N: usize = 4;
/// Since the last split line: TSC cycles by [`CHG_PATHS`].
pub(crate) static CHG_PATH_CYC: [[AtomicU64; N_PATHS]; 2] =
    [const { [const { AtomicU64::new(0) }; N_PATHS] }; 2];
/// Since the last split line: [`SyncMeters::page`] summed.
pub(crate) static PAGE_CYC: [[AtomicU64; PAGE_CYC_N]; 2] =
    [const { [const { AtomicU64::new(0) }; PAGE_CYC_N] }; 2];

/// The path meter's line (`VICTORY_VK_SYNC_PATH_CYC=1`; nothing while off):
/// mean TSC cycles a record of each path (with the counts the meter saw),
/// and the pages' mean parts.
pub(crate) fn sync_cyc_line() -> Option<String> {
    let mut out = Vec::new();
    for v in 0..2 {
        let cyc: [u64; N_PATHS] = std::array::from_fn(|i| CHG_PATH_CYC[v][i].swap(0, Relaxed));
        let page: [u64; PAGE_CYC_N] = std::array::from_fn(|i| PAGE_CYC[v][i].swap(0, Relaxed));
        let n: [u64; N_PATHS] = std::array::from_fn(|i| CYC_PATH_N[v][i].swap(0, Relaxed));
        let run = RUN_SETTLE_CYC[v].swap(0, Relaxed);
        if page[0] == 0 {
            continue;
        }
        let parts: Vec<String> = CHG_PATHS
            .iter()
            .enumerate()
            .map(|(i, name)| format!("{name}={}/{}", cyc[i] / n[i].max(1), n[i]))
            .collect();
        let slots: u64 = n.iter().sum();
        let loop_cyc: u64 = cyc.iter().sum();
        out.push(format!(
            "{}per_record=[{}] pages={} per_page=whole+run:{} whole:{} prologue:{} settle:{} run_settle:{} records:{} slots_per_page={:.1} total_mcyc={}",
            if sync_ab_mask() == 0 {
                ""
            } else if v == 0 {
                "AB on: "
            } else {
                "AB off: "
            },
            parts.join(" "),
            page[0],
            (page[1] + run) / page[0],
            page[1] / page[0],
            page[2] / page[0],
            page[3] / page[0],
            run / page[0],
            loop_cyc / page[0],
            slots as f64 / page[0] as f64,
            (page[1] + run) / 1_000_000,
        ));
    }
    if out.is_empty() {
        return None;
    }
    let mut line = out.join(" | ");
    line.push_str(&st_line());
    Some(line)
}

/// The record counts the cycle meter saw (its own: [`CHG_PATH_COUNTS`]
/// counts with the meter off too).
static CYC_PATH_N: [[AtomicU64; N_PATHS]; 2] =
    [const { [const { AtomicU64::new(0) }; N_PATHS] }; 2];

std::thread_local! {
    static SYNC_METERS: std::cell::Cell<(SyncMeters, u64)> =
        std::cell::Cell::new((SyncMeters::default(), 0));
}

fn flush_meters(m: &SyncMeters) {
    let n: u64 = m.paths.iter().sum();
    let _ = SYNC_METERS.try_with(|c| {
        let (mut acc, mut since) = c.get();
        for (a, v) in acc.paths.iter_mut().zip(m.paths) {
            *a += v;
        }
        for (a, v) in acc.x2.iter_mut().zip(m.x2) {
            *a += v;
        }
        for (a, v) in acc.why.iter_mut().zip(m.why) {
            *a += v;
        }
        if m.cyc_on {
            for v in 0..2 {
                for (a, x) in acc.cyc[v].iter_mut().zip(m.cyc[v]) {
                    *a += x;
                }
                for (a, x) in acc.cyc_n[v].iter_mut().zip(m.cyc_n[v]) {
                    *a += x;
                }
                for (a, x) in acc.page[v].iter_mut().zip(m.page[v]) {
                    *a += x;
                }
            }
            acc.cyc_on = true;
        }
        since += n.max(1);
        if since >= 1 << 16 {
            if acc.cyc_on {
                st_flush();
                for v in 0..2 {
                    for (g, a) in CHG_PATH_CYC[v].iter().zip(&mut acc.cyc[v]) {
                        g.fetch_add(std::mem::take(a), Relaxed);
                    }
                    for (g, a) in CYC_PATH_N[v].iter().zip(&mut acc.cyc_n[v]) {
                        g.fetch_add(std::mem::take(a), Relaxed);
                    }
                    for (g, a) in PAGE_CYC[v].iter().zip(&mut acc.page[v]) {
                        g.fetch_add(std::mem::take(a), Relaxed);
                    }
                }
            }
            for (g, a) in CHG_PATH_COUNTS.iter().zip(&mut acc.paths) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            for (g, a) in WHY.iter().zip(&mut acc.why) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            for (g, a) in xlat2::COUNTS.iter().zip(&mut acc.x2) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            since = 0;
        }
        c.set((acc, since));
    });
}

/// The XLAT-2 line of the 10 s split (nothing while it was never on).
pub(crate) fn xlat2_line() -> Option<String> {
    let c: [u64; xlat2::N_COUNTS] = std::array::from_fn(|i| xlat2::COUNTS[i].swap(0, Relaxed));
    (c.iter().any(|&v| v != 0)).then(|| {
        format!(
            "hits={} fills={} misses={} check_ok={} check_bad={} bad=[cbv={} storage={} texel={} none={} tex={}] \
             miss=[absent={} stale={} busy={} gone={}] unkept=[none={} other={}] \
             tex=[hits={} fills={} stale={} gone={} busy={} refused={} unkept={} check_ok={} check_bad={}] \
             opt={} ways={} miss_split=[dense_miss={} hashed_empty={} hashed_conflict={}] evict={} \
             ring=[fast={} skip={}]",
            c[xlat2::HITS],
            c[xlat2::FILLS],
            c[xlat2::MISSES],
            c[xlat2::CHECK_OK],
            c[xlat2::CHECK_BAD],
            c[xlat2::BAD_BY_KIND],
            c[xlat2::BAD_BY_KIND + 1],
            c[xlat2::BAD_BY_KIND + 2],
            c[xlat2::BAD_BY_KIND + 3],
            c[xlat2::TEX_CHECK_BAD],
            c[xlat2::MISS_BY_WHY],
            c[xlat2::MISS_BY_WHY + 1],
            c[xlat2::MISS_BY_WHY + 2],
            c[xlat2::MISS_GONE],
            c[xlat2::UNKEPT_NONE],
            c[xlat2::UNKEPT_OTHER],
            c[xlat2::TEX_HITS],
            c[xlat2::TEX_FILLS],
            c[xlat2::TEX_STALE],
            c[xlat2::TEX_GONE],
            c[xlat2::TEX_BUSY],
            c[xlat2::TEX_REFUSED],
            c[xlat2::TEX_UNKEPT],
            c[xlat2::TEX_CHECK_OK],
            c[xlat2::TEX_CHECK_BAD],
            u8::from(xlat2::xlat2_opt_on()),
            XLAT2.ways(),
            c[xlat2::DENSE_MISS],
            c[xlat2::HASHED_EMPTY],
            c[xlat2::HASHED_CONFLICT],
            c[xlat2::EVICT],
            c[xlat2::RING_FAST],
            c[xlat2::RING_SKIP],
        )
    })
}

/// M6's field of the 10 s split: `[name=count ...]`.
pub(crate) fn chg_paths_line() -> String {
    let parts: Vec<String> = CHG_PATHS
        .iter()
        .zip(&CHG_PATH_COUNTS)
        .map(|(name, c)| format!("{name}={}", c.swap(0, Relaxed)))
        .collect();
    format!("[{}]", parts.join(" "))
}

/// The translated-record cache: per thread, direct-mapped, keyed by the
/// record's [`crate::descriptor::record_key`] and valid for one address
/// table (a new table is a new generation: nothing kept from the old one is
/// read). A hit stands only while the record still names its view
/// ([`crate::descriptor::record_still_names`]: an entry's `LIVE`
/// generation; a constant or placed view is whole in its words), checked at
/// each use. Pure (no backend), for the tests.
pub(crate) mod xlat {
    /// Entries of a thread's cache (2,048 x 64 B: 128 KiB, L2-resident).
    pub(crate) const SLOTS: usize = 2048;

    /// M5: [`Cache::own`] calls that changed the owner (each drops every
    /// entry of that thread's cache), since the last split line.
    pub(crate) static OWNER_CHANGES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    #[derive(Clone, Copy)]
    struct Entry<V: Copy> {
        key: u64,
        generation: u32,
        val: Option<V>,
    }

    pub(crate) struct Cache<V: Copy, H> {
        entries: Vec<Entry<V>>,
        generation: u32,
        /// What the entries were made under (an address table's pointer),
        /// and the holder that keeps it from being freed and its address
        /// reused while the entries name it.
        owner: usize,
        _held: Option<H>,
    }

    impl<V: Copy, H> Default for Cache<V, H> {
        fn default() -> Self {
            Self {
                entries: Vec::new(),
                generation: 1,
                owner: 0,
                _held: None,
            }
        }
    }

    #[inline]
    fn at(key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - SLOTS.trailing_zeros())) as usize
    }

    impl<V: Copy, H> Cache<V, H> {
        /// Makes `owner` the entries' owner: a new one drops every entry.
        #[inline]
        pub(crate) fn own(&mut self, owner: usize, hold: impl FnOnce() -> H) {
            if owner == self.owner {
                return;
            }
            OWNER_CHANGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.generation = self.generation.wrapping_add(1);
            if self.generation == 0 {
                // Generations wrapped: an old entry could pass for new.
                for e in &mut self.entries {
                    e.val = None;
                }
                self.generation = 1;
            }
            self.owner = owner;
            self._held = Some(hold());
        }

        #[inline]
        pub(crate) fn get(&self, owner: usize, key: u64) -> Option<V> {
            if owner != self.owner || owner == 0 {
                return None;
            }
            let e = self.entries.get(at(key))?;
            (e.generation == self.generation && e.key == key)
                .then_some(e.val)
                .flatten()
        }

        #[inline]
        pub(crate) fn put(&mut self, owner: usize, key: u64, val: V) {
            if owner != self.owner || owner == 0 {
                return;
            }
            if self.entries.is_empty() {
                self.entries = vec![
                    Entry {
                        key: 0,
                        generation: 0,
                        val: None,
                    };
                    SLOTS
                ];
            }
            self.entries[at(key)] = Entry {
                key,
                generation: self.generation,
                val: Some(val),
            };
        }
    }
}

type XlatCache = xlat::Cache<Xlat, std::sync::Arc<victory_vk::addr::AddrTable>>;

std::thread_local! {
    static XLAT: std::cell::RefCell<XlatCache> = std::cell::RefCell::new(XlatCache::default());
}

/// Since the last split line: `[hits, fills]` of the translated-record cache.
pub(crate) static XLAT_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a slot whose kind byte is `before_raw` can take an [`Xlat`]
/// without the slow path: it names no image (no reverse map or image array
/// to leave), pins no title range, has no texel descriptor, BDA record or
/// acceleration structure. Its strides entry is set or cleared by the apply.
#[inline]
fn xlat_plain_before(before_raw: u8) -> bool {
    before_raw & (HAS_TITLE | HAS_TEXEL | HAS_REC | HAS_ACCEL) == 0
        && !matches!(before_raw & 0x07, 1 | 2)
}

/// vk-desc-micro-opt: `VICTORY_VK_XLAT2_WIDE` (default on; `0`: off, as
/// before). Run 1932 (`sync_why`): of the slow path's buffer records, ~3M
/// / 10 s were not kept because they pin their title range (class B), and
/// ~2.1M + ~1.5M never asked the cache because the slot pinned one or held
/// an image. With this the cache keeps pinned translations and its apply
/// takes a slot that pins a range, holds an image or a texel descriptor:
/// it does what the full path does for those ([`xlat_apply`]).
fn xlat2_wide_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_XLAT2_WIDE").map_or(true, |v| v.trim() != "0"))
}

/// [`xlat2_wide_on`] for this sync run (off in the A/B's off runs).
#[inline]
fn xlat_wide_now() -> bool {
    xlat2_wide_on() && ab_off() & AB_WIDE == 0
}

/// [`xlat_plain_before`] for the sync's own caches (XLAT, XLAT-2): with
/// `wide`, a slot that pins a title range, names an image or holds a texel
/// descriptor qualifies too ([`xlat_apply`] lets go of them). A BDA record
/// or an acceleration structure never does. (B4's card path keeps
/// [`xlat_plain_before`]: it writes binding 0 only.)
#[inline]
fn xlat_ok_before(before_raw: u8, wide: bool) -> bool {
    if wide {
        before_raw & (HAS_REC | HAS_ACCEL) == 0
    } else {
        xlat_plain_before(before_raw)
    }
}

/// Writes `x` into view slot `slot` (kind byte `before_raw`, which
/// [`xlat_ok_before`] took), as [`write_view_out`] would for its record:
/// a slot that named an image lets go of it first ([`leave_image`], before
/// the store), a pinned translation pins its title range and a slot that
/// pinned one lets go of it ([`put_buffer_fast`]), a texel descriptor is
/// nulled, the strides entry set or cleared. False: the heap refused it (the
/// slot is left to the slow path).
#[inline]
fn xlat_apply(b: &Backend, slot: u32, kind_cell: &AtomicU8, before_raw: u8, x: &Xlat) -> bool {
    // Wave 11B: a typed view's texel descriptor (binding 1); without the
    // texel array (never kept so) the slow path writes it.
    let texel = x.texel_desc();
    if x.texel.is_some() && (texel.is_none() || !b.heap.has_texel_array()) {
        return false;
    }
    let before = kind_from(before_raw);
    let was_image = before.is_some_and(is_image_kind);
    let had_title = before_raw & HAS_TITLE != 0;
    let pin = (x.raw & HAS_TITLE != 0).then(|| Range::new(x.title, x.card().1));
    let mut t = st_now();
    if was_image || had_title || pin.is_some() {
        if was_image {
            leave_image(b, slot, before);
            t = st(S_AP_LEAVE, t);
        }
        // The image null (`was_image`) through the batch.
        let _defer = was_image.then(image_defer).flatten();
        if !put_buffer_metered(b, slot, &x.desc, pin, was_image, had_title, &mut t) {
            return false;
        }
        t = st_now();
    } else {
        let fast = match x.desc {
            BufferDesc::Storage { address, len, .. } if len > 0 && address % 16 == 0 => {
                b.heap.write_storage_inline(slot, address, len)
            }
            BufferDesc::Cbv { address, len } if len > 0 => {
                b.heap.write_cbv_ssbo_inline(slot, address, len)
            }
            _ => false,
        };
        if fast {
            count(WRITTEN, 1);
        } else {
            match b
                .heap
                .write_buffer_fast(&b.dev, slot, &x.desc, None, false, false)
            {
                Ok(_) => count(WRITTEN, 1),
                Err(_) => return false,
            }
        }
        t = st(S_AP_WRITE, t);
    }
    let _side = StEnd(S_AP_SIDE, t);
    let mut raw = x.raw;
    if let Some(td) = texel.as_ref() {
        // As `write_view_out`: a texel descriptor that did not go in leaves
        // the slot without one.
        if b.heap.write_texel(&b.dev, slot, Some(td)).is_ok() {
            count(TEXELS, 1);
        } else {
            raw &= !HAS_TEXEL;
        }
    } else if before_raw & HAS_TEXEL != 0 && b.heap.has_texel_array() {
        let _ = b.heap.write_texel(&b.dev, slot, None);
    }
    if x.raw & HAS_STRIDE != 0 {
        b.strides.set(slot, x.stride, x.address);
    } else if before_raw & HAS_STRIDE != 0 {
        b.strides.clear(slot);
    }
    if before_raw != raw {
        kind_cell.store(raw, std::sync::atomic::Ordering::Release);
    }
    true
}

/// Wave 32: 4-entry thread-local cache of `(seq, lo, hi, base_card, class)`
/// so consecutive buffer/CBV descriptor resolves in `sync_page_fast` hit in L1
/// registers instead of binary-searching `AddrTable` 12M+ times / 10 s.
///
/// Entries are keyed by the table's sequence number ([`AddrTable::seq`]:
/// never reused, new for every change of the mapping), not by the
/// snapshot's pointer. Run 1648 (`VICTORY_VK_XLAT2=1`, device lost on an
/// invalid card read): nothing held the snapshots any more (the per-thread
/// `XLAT` did, by owning the last one it filled under), so a freed table's
/// allocation came back as a newer table and its stale entries passed for
/// it: card addresses of arenas already gone, written into descriptors and
/// kept by XLAT-2.
///
/// [`AddrTable::seq`]: victory_vk::addr::AddrTable::seq
#[derive(Clone, Copy)]
struct AddrCacheEntry {
    /// The table's sequence number; 0 (no table has it): empty.
    seq: u64,
    lo: u64,
    hi: u64,
    base_card: u64,
    class: victory_mem::Class,
}

impl AddrCacheEntry {
    const EMPTY: Self = Self {
        seq: 0,
        lo: 0,
        hi: 0,
        base_card: 0,
        class: victory_mem::Class::InPlace,
    };
}

std::thread_local! {
    static ADDR_CACHE: std::cell::Cell<([AddrCacheEntry; 4], usize)> =
        const { std::cell::Cell::new(([AddrCacheEntry::EMPTY; 4], 0)) };
}

/// `[address, address + len)` in `s` through [`ADDR_CACHE`]: a hit, or the
/// table's own lookup (kept for the next); `None` if the table can't
/// translate it as it is (the resolver's hook may still bind its arena).
fn resolve_cached(
    s: &victory_vk::addr::AddrTable,
    address: u64,
    len: u64,
) -> Option<(u64, victory_mem::Class)> {
    let end = address.saturating_add(len);
    let seq = s.seq();
    if let Ok(Some(hit)) = ADDR_CACHE.try_with(|c| {
        let (entries, _) = c.get();
        entries
            .iter()
            .find(|e| e.seq == seq && address >= e.lo && end <= e.hi)
            .map(|e| (e.base_card + (address - e.lo), e.class))
    }) {
        return Some(hit);
    }
    let (r, lo, hi, base_card) = s.resolve_with_bounds(address, len).ok()?;
    let _ = ADDR_CACHE.try_with(|c| {
        let (mut entries, next) = c.get();
        entries[next & 3] = AddrCacheEntry {
            seq,
            lo,
            hi,
            base_card,
            class: r.class,
        };
        c.set((entries, next.wrapping_add(1)));
    });
    Some((r.address, r.class))
}

/// The card address range `[address, address + len)` in `snap` (or a fresh
/// snapshot if `None`); a miss is counted (here and by the resolver).
fn resolve_with(
    b: &Backend,
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    address: u64,
    len: u64,
) -> Option<(u64, victory_mem::Class)> {
    if let Some(s) = snap {
        if let Some(hit) = resolve_cached(s, address, len) {
            return Some(hit);
        }
        match b.resolve(s, address, Some(len)) {
            Ok(r) => Some((r.address, r.class)),
            Err(_) => {
                count(RESOLVE_MISSES, 1);
                None
            }
        }
    } else {
        let mut s = b.addr();
        match b.resolve(&mut s, address, Some(len)) {
            Ok(r) => Some((r.address, r.class)),
            Err(_) => {
                count(RESOLVE_MISSES, 1);
                None
            }
        }
    }
}

/// A descriptor naming title memory `title` (Class B only; Class A/C have no
/// sparse pages to pin or back) into `slot`, pinning it and letting go of what
/// the slot named before.
fn put_buffer_fast(
    b: &Backend,
    slot: u32,
    desc: &BufferDesc,
    title: Option<Range>,
    was_image: bool,
    had_title: bool,
) -> bool {
    let mut t = 0;
    put_buffer_core(b, slot, desc, title, was_image, had_title, &mut t, false)
}

/// [`put_buffer_fast`] for [`xlat_apply`]: the heap's write and the pins'
/// part metered apart (`ap_write`, `ap_pin`) from `*t` on (an [`st_now`]),
/// which is left at the end.
#[inline]
fn put_buffer_metered(
    b: &Backend,
    slot: u32,
    desc: &BufferDesc,
    title: Option<Range>,
    was_image: bool,
    had_title: bool,
    t: &mut u64,
) -> bool {
    put_buffer_core(b, slot, desc, title, was_image, had_title, t, true)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn put_buffer_core(
    b: &Backend,
    slot: u32,
    desc: &BufferDesc,
    title: Option<Range>,
    was_image: bool,
    had_title: bool,
    t: &mut u64,
    metered: bool,
) -> bool {
    let written = b
        .heap
        .write_buffer_fast(&b.dev, slot, desc, title, was_image, had_title);
    if metered {
        *t = st(S_AP_WRITE, *t);
    }
    let _pins = metered.then(|| StEnd(S_AP_PIN, *t));
    match written {
        Ok(old) => {
            if title.is_some() {
                crate::vk_tex::sparse_dup::stamp(slot, crate::vk_tex::sparse_dup::kind_of(desc));
            }
            if old != title {
                // Wave 19E: `PageTable::pin`/`unpin` operate at 64 KiB page
                // granularity (`Range::start >> 16 .. (end - 1) >> 16`). Skip
                // both atomic page pin/unpin loops when the slot stays on the
                // exact same 64 KiB page span (common for per-frame ring buffers).
                let same_pages = old.zip(title).is_some_and(|(o, t)| {
                    !o.is_empty()
                        && !t.is_empty()
                        && (o.start >> 16) == (t.start >> 16)
                        && ((o.end - 1) >> 16) == ((t.end - 1) >> 16)
                });
                if !same_pages {
                    if let Some(t) = title {
                        slot_pin(b, t);
                    }
                    if let Some(old) = old {
                        slot_unpin(b, old);
                    }
                }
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

/// A title slot now names Class B title range `t`: pinned for as long as
/// it does. Arch A Step 2 (`VICTORY_VK_CREATE_TIME_PIN`, `crate::create_pin`):
/// the view's `Create*` pinned it already, so nothing but a count (and with
/// `VICTORY_VK_CREATE_TIME_PIN_VERIFY=1` the check that its pages are
/// pinned).
#[inline(always)]
fn slot_pin(b: &Backend, t: Range) {
    if crate::create_pin::on() {
        crate::create_pin::skipped(1);
        if crate::create_pin::verify_on() {
            crate::create_pin::verify(b, t);
        }
        return;
    }
    b.engine.pin(t);
}

/// A title slot no longer names title range `o` (written over, nulled,
/// gone): its pin goes, unless create-time pins hold it ([`slot_pin`]).
#[inline(always)]
fn slot_unpin(b: &Backend, o: Range) {
    if crate::create_pin::on() {
        crate::create_pin::skipped(1);
        return;
    }
    b.engine.unpin(o);
}

/// `VICTORY_VK_CREATE_TIME_PIN_VERIFY=1`'s sweep (`crate::create_pin`, cold,
/// every 10 s): `f` with each title slot's Class B title range.
pub(crate) fn title_slot_ranges(mut f: impl FnMut(Range)) {
    let Some(b) = active() else { return };
    for slot in 0..b.heap.slots.min(TITLE_SLOTS) {
        if let Some(t) = b.heap.title_of(slot) {
            f(t);
        }
    }
}

/// A null of `kind` into `slot`, letting go of what the slot named.
fn null_of(b: &Backend, slot: u32, kind: NullKind) -> bool {
    match b.heap.write_null(slot, kind) {
        Ok(old) => {
            if let Some(old) = old {
                slot_unpin(b, old);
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

// ---- textures (P3b) -----------------------------------------------------

/// What the texture side did since the process began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TexCounts {
    /// Image descriptors written (by [`texture_view_fast`] and [`repoint`]).
    pub views: u64,
    /// Records of a made texture that it cannot show (a view its flags,
    /// format or dimension forbid, or the card refused): a null of the slot's
    /// kind.
    pub unsupported: u64,
    /// [`repoint`] calls that found slots, and the slots they rewrote.
    pub repoints: u64,
    pub repointed_slots: u64,
    /// Slots the reverse map holds now.
    pub mapped: u64,
    /// Reverse-map entries dropped because their texture was released.
    pub pruned: u64,
}

const TEX_N: usize = 5;
static TEX: [AtomicU64; TEX_N] = [const { AtomicU64::new(0) }; TEX_N];
const T_VIEWS: usize = 0;
const T_UNSUPPORTED: usize = 1;
const T_REPOINTS: usize = 2;
const T_REPOINTED: usize = 3;
const T_PRUNED: usize = 4;

fn count_tex(which: usize, n: u64) {
    TEX[which].fetch_add(n, Relaxed);
}

/// The texture counters now.
pub(crate) fn tex_counts() -> TexCounts {
    let c = |i: usize| TEX[i].load(Relaxed);
    let mapped: u64 = rev_shards()
        .iter()
        .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).by_slot.len() as u64)
        .sum();
    TexCounts {
        views: c(T_VIEWS),
        unsupported: c(T_UNSUPPORTED),
        repoints: c(T_REPOINTS),
        repointed_slots: c(T_REPOINTED),
        mapped,
        pruned: c(T_PRUNED),
    }
}

/// How a texture view record sees an image: a `ViewDesc` without the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Look {
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub components: [vk::ComponentSwizzle; 4],
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub aspect: vk::ImageAspectFlags,
    pub storage: bool,
}

impl Look {
    /// The view cache's key for this look at `image`.
    pub(crate) fn view_desc(&self, image: vk::Image) -> ViewDesc {
        ViewDesc {
            image,
            view_type: self.view_type,
            format: self.format,
            components: self.components,
            base_mip: self.base_mip,
            mips: self.mips,
            base_layer: self.base_layer,
            layers: self.layers,
            aspect: self.aspect,
            storage: self.storage,
            twin: false,
            ring: None,
        }
    }
}

/// "All the rest" in a view description's counts.
const ALL: u32 = u32::MAX;

/// The format `format` (a view description's word 0) names, as the image is
/// made with it: `vk_tex::texture_desc` takes `pc_format(desc.format)` and
/// `tex::create` maps it with `fmt::from_dxgi`; a view does the same, and a
/// description with no format (0) shows the image's own.
pub(crate) fn view_dxgi(image_dxgi: u32, format: u32) -> u32 {
    if format == 0 {
        image_dxgi
    } else if image_dxgi == 28 && matches!(pc_format(format), 86 | 115) {
        // The RGBA8 stand-in of a 16-bit colour RT/storage texture
        // (`vk_tex::image_dxgi`): its views name the stand-in.
        28
    } else if image_dxgi == 10 && pc_format(format) == 67 {
        // The RGBA16F stand-in of an R9G9B9E5 RT/storage texture.
        10
    } else {
        pc_format(format)
    }
}

/// The plane a depth-stencil image's view reads: the depth or the stencil.
/// `image` and `view` are PC format numbers. `None` for a format the image
/// does not read as (a colour format of a depth image).
fn plane_of(image: u32, view: u32) -> Option<vk::ImageAspectFlags> {
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    match (image, view) {
        // D32S8: R32_FLOAT_X8X24 reads depth, X32_G8_UINT stencil.
        (19..=22, 19..=21) => Some(depth),
        (19..=22, 22) => Some(stencil),
        // D32 and D16, read as R32_FLOAT and R16_UNORM.
        (40, 40 | 41) | (55, 55 | 56) => Some(depth),
        // D24S8 (the console's 118-120 after `pc_format`): R24_UNORM_X8
        // reads depth, X24_G8_UINT stencil.
        (44..=47, 44..=46) => Some(depth),
        (44..=47, 47) => Some(stencil),
        _ => None,
    }
}

/// The Vulkan format and aspect of a view of an image of `image_dxgi`
/// (word 0 of the description is `format`).
fn view_format(
    image_dxgi: u32,
    format: u32,
    unordered: bool,
) -> Result<(vk::Format, vk::ImageAspectFlags), &'static str> {
    let image = fmt::from_dxgi(image_dxgi).ok_or("the texture's format has no Vulkan format")?;
    let view_dxgi = view_dxgi(image_dxgi, format);
    let view = fmt::from_dxgi(view_dxgi).ok_or("the view's format has no Vulkan format")?;
    if image.aspect != vk::ImageAspectFlags::COLOR {
        if unordered {
            return Err("unordered access to a depth-stencil texture");
        }
        // One format, the image's own; the view names the plane.
        let plane = plane_of(image_dxgi, view_dxgi).ok_or("a colour view of a depth texture")?;
        return Ok((image.vk, plane));
    }
    if view.aspect != vk::ImageAspectFlags::COLOR {
        return Err("a depth view of a colour texture");
    }
    if view.vk != image.vk && !fmt::view_family(image_dxgi).contains(&view.vk) {
        return Err("a format outside the texture's family");
    }
    // Main 12-04 (runs 1268-1271): the translated programs read every
    // texture as float (`textureLoad.f32`, `textureGather.f32`); a sampled
    // view of 32-bit integer channels may be made as the 32-bit float format
    // of the same shape (the same bits). `VICTORY_VK_UINT_AS_FLOAT=1`; off by
    // default: run 1271 showed no change (the black indirect light was the
    // depth textures' dropped UAV writes: `vk_tex::twin`).
    if !unordered && uint_as_float() {
        let f = match view.vk {
            vk::Format::R32_UINT | vk::Format::R32_SINT => Some(vk::Format::R32_SFLOAT),
            vk::Format::R32G32_UINT | vk::Format::R32G32_SINT => Some(vk::Format::R32G32_SFLOAT),
            vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT => {
                Some(vk::Format::R32G32B32A32_SFLOAT)
            }
            _ => None,
        };
        if let Some(f) = f.filter(|f| *f == image.vk || fmt::view_family(image_dxgi).contains(f)) {
            return Ok((f, vk::ImageAspectFlags::COLOR));
        }
    }
    Ok((view.vk, vk::ImageAspectFlags::COLOR))
}

fn uint_as_float() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_UINT_AS_FLOAT").is_ok_and(|v| v == "1"))
}

/// `D3D12_SHADER_COMPONENT_MAPPING` (word 2 of a shader view): three bits a
/// component (0-3 a source component, 4 zero, 5 one). A mapping without the
/// always-set bit (1 << 12) is no mapping: the identity.
fn components_of(mapping: u32) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as C;
    let mut out = [C::IDENTITY; 4];
    if mapping & 0x1000 == 0 {
        return out;
    }
    for (k, slot) in out.iter_mut().enumerate() {
        let m = (mapping >> (3 * k)) & 7;
        *slot = match m {
            0..=3 if m as usize == k => C::IDENTITY,
            0 => C::R,
            1 => C::G,
            2 => C::B,
            3 => C::A,
            4 => C::ZERO,
            5 => C::ONE,
            _ => C::IDENTITY,
        };
    }
    out
}

/// A stencil view's mapping. D3D12's X24_G8 and X32_G8 views give the
/// stencil in green; a Vulkan stencil-aspect view gives it in red. So a read
/// of green takes red, red and blue read 0 and alpha 1 (vkd3d-proton does the
/// same). `VICTORY_VK_STENCIL_SWIZZLE=0` leaves the mapping alone.
fn stencil_components(c: [vk::ComponentSwizzle; 4]) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as C;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_VK_STENCIL_SWIZZLE").map_or(true, |v| v != "0")) {
        return c;
    }
    let identity = [C::R, C::G, C::B, C::A];
    let mut out = c;
    for (k, slot) in out.iter_mut().enumerate() {
        let from = if *slot == C::IDENTITY {
            identity[k]
        } else {
            *slot
        };
        *slot = match from {
            C::G => C::R,
            C::R | C::B => C::ZERO,
            C::A => C::ONE,
            other => other,
        };
    }
    out
}

/// Whether Vulkan can show `image` as a cube (`tex::create` sets
/// `CUBE_COMPATIBLE` by this rule).
fn cube_compatible(image: &tex::TextureDesc) -> bool {
    image.image_type == vk::ImageType::TYPE_2D
        && image.samples == vk::SampleCountFlags::TYPE_1
        && image.layers >= 6
        && image.extent.width == image.extent.height
}

/// Decodes a texture view record (`words` the ten words of a shader view:
/// format, dimension, component mapping, a pad, then the dimension's fields;
/// of an unordered one: format, dimension, then the fields; none: the
/// resource's own) against the image `image`: its format, view type, ranges
/// and aspect. `Err`: a view the image cannot show.
///
/// - A shader view needs the texture's sampled flag, an unordered one its
///   storage flag (and a texture of one sample; never a depth format).
/// - Counts of -1 and counts past the end take the rest. A count of 0 is no
///   view. An unordered view names one mip. A cube is six layers of a square
///   texture; a cube array a multiple of six.
/// - The plane slice and the minimum LOD clamp are not carried: the format
///   names the plane, and Vulkan has no clamp per view.
/// - A 3-D unordered view of part of the slices is refused (Vulkan's storage
///   view is the whole mip).
pub(crate) fn look(
    words: Option<&[u32; 10]>,
    unordered: bool,
    image: &tex::TextureDesc,
) -> Result<Look, &'static str> {
    use vk::ImageViewType as V;
    let needed = if unordered {
        vk::ImageUsageFlags::STORAGE
    } else {
        vk::ImageUsageFlags::SAMPLED
    };
    if !image.usage.contains(needed) {
        return Err("the texture's flags forbid this kind of view");
    }
    let multisampled = image.samples != vk::SampleCountFlags::TYPE_1;
    if unordered && multisampled {
        return Err("unordered access to a multisampled texture");
    }
    let (format, aspect) = view_format(image.dxgi, words.map_or(0, |w| w[0]), unordered)?;
    let three_d = image.image_type == vk::ImageType::TYPE_3D;
    let dimension = words.map_or(0, |w| w[1]);
    // The dimension's own fields start at word 4 (shader) or 2 (unordered).
    let field = |i: usize| words.map_or(0, |w| w[if unordered { 2 } else { 4 } + i]);
    // (type, first mip, mips, first layer, layers) as asked.
    let (view_type, base_mip, mips, base_layer, layers) = match (unordered, dimension) {
        (_, 0) => {
            let array = image.layers > 1;
            let ty = match image.image_type {
                vk::ImageType::TYPE_1D if array => V::TYPE_1D_ARRAY,
                vk::ImageType::TYPE_1D => V::TYPE_1D,
                vk::ImageType::TYPE_3D => V::TYPE_3D,
                _ if array => V::TYPE_2D_ARRAY,
                _ => V::TYPE_2D,
            };
            (ty, 0, if unordered { 1 } else { ALL }, 0, ALL)
        }
        (false, 2) => (V::TYPE_1D, field(0), field(1), 0, 1),
        (false, 3) => (V::TYPE_1D_ARRAY, field(0), field(1), field(2), field(3)),
        (false, 4) => (V::TYPE_2D, field(0), field(1), 0, 1),
        (false, 5) => (V::TYPE_2D_ARRAY, field(0), field(1), field(2), field(3)),
        (false, 6) => (V::TYPE_2D, 0, 1, 0, 1),
        (false, 7) => (V::TYPE_2D_ARRAY, 0, 1, field(0), field(1)),
        (false, 8) => (V::TYPE_3D, field(0), field(1), 0, 1),
        (false, 9) => (V::CUBE, field(0), field(1), 0, 6),
        (false, 10) => {
            let cubes = field(3);
            let layers = if cubes == ALL {
                ALL
            } else {
                cubes.checked_mul(6).ok_or("too many cubes")?
            };
            (V::CUBE_ARRAY, field(0), field(1), field(2), layers)
        }
        (true, 2) => (V::TYPE_1D, field(0), 1, 0, 1),
        (true, 3) => (V::TYPE_1D_ARRAY, field(0), 1, field(1), field(2)),
        (true, 4) => (V::TYPE_2D, field(0), 1, 0, 1),
        (true, 5) => (V::TYPE_2D_ARRAY, field(0), 1, field(1), field(2)),
        (true, 8) => {
            let depth = (image.extent.depth >> field(0).min(31)).max(1);
            let (first, size) = (field(1), field(2));
            if first != 0 || (size != ALL && size < depth) {
                return Err("an unordered view of part of a 3-D texture's slices");
            }
            (V::TYPE_3D, field(0), 1, 0, 1)
        }
        _ => return Err("not a view of a texture of this kind"),
    };
    let wants_ms = if dimension == 0 {
        multisampled
    } else {
        !unordered && matches!(dimension, 6 | 7)
    };
    if wants_ms != multisampled {
        return Err("the view's sample count is not the texture's");
    }
    let fits = match view_type {
        V::TYPE_1D | V::TYPE_1D_ARRAY => image.image_type == vk::ImageType::TYPE_1D,
        V::TYPE_3D => three_d,
        _ => image.image_type == vk::ImageType::TYPE_2D,
    };
    if !fits {
        return Err("the view's dimension is not the texture's");
    }
    if base_mip >= image.mips || mips == 0 {
        return Err("a view of mips the texture does not have");
    }
    let mips = if mips == ALL {
        image.mips - base_mip
    } else {
        mips.min(image.mips - base_mip)
    };
    let (base_layer, layers) = if three_d {
        (0, 1)
    } else {
        if base_layer >= image.layers || layers == 0 {
            return Err("a view of layers the texture does not have");
        }
        let left = image.layers - base_layer;
        (
            base_layer,
            if layers == ALL {
                left
            } else {
                layers.min(left)
            },
        )
    };
    let layers = match view_type {
        V::CUBE if layers != 6 => return Err("a cube of other than six faces"),
        V::CUBE_ARRAY => layers - layers % 6,
        _ => layers,
    };
    if matches!(view_type, V::CUBE | V::CUBE_ARRAY) && (layers == 0 || !cube_compatible(image)) {
        return Err("a cube of a texture that is no cube");
    }
    Ok(Look {
        view_type,
        format,
        components: if unordered {
            [vk::ComponentSwizzle::IDENTITY; 4]
        } else if aspect == vk::ImageAspectFlags::STENCIL {
            stencil_components(components_of(words.map_or(0, |w| w[2])))
        } else {
            components_of(words.map_or(0, |w| w[2]))
        },
        base_mip,
        mips,
        base_layer,
        layers,
        aspect,
        storage: unordered,
    })
}

/// `l` (a look at the texture's title levels) at an image that holds the
/// levels from `first` on (WP-20b shrink: image level 0 is title mip
/// `first`). A sampled view's mips shift down by `first`; one that asks for
/// finer levels than the image holds starts at the finest it holds (as a
/// minimum-LOD clamp would), and one that asks only for levels it lacks
/// sees that finest level alone. An unordered view of a level the image
/// lacks is refused: its writes would land on another level.
pub(crate) fn resident(mut l: Look, first: u32) -> Result<Look, &'static str> {
    if l.base_mip >= first {
        l.base_mip -= first;
        return Ok(l);
    }
    if l.storage {
        return Err("an unordered view of a level the card does not hold (shrunk)");
    }
    l.mips = (l.base_mip + l.mips).saturating_sub(first).max(1);
    l.base_mip = 0;
    Ok(l)
}

// ---- the reverse map ----------------------------------------------------

/// What a texture slot was written with: the record (so [`repoint`] can
/// decode it again), the texture it names and the image it shows now. Its
/// [`Hot`] part is what the sync reads and writes; `view` is read only to
/// decode the record again ([`repoint`], [`prepare_views`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Named {
    hot: Hot,
    view: View,
}

/// Wave 27A: the part of a [`Named`] the sync's hot paths use (~104 bytes
/// of the ~232): the key, the texture, the image, the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hot {
    key: TexKey,
    unordered: bool,
    /// The `VkTexture` it was made against (0: none was, a null).
    texture_id: u64,
    /// The image the heap slot names (`None`: a null of its kind).
    image: Option<vk::Image>,
}

impl std::ops::Deref for Named {
    type Target = Hot;
    #[inline]
    fn deref(&self) -> &Hot {
        &self.hot
    }
}

impl Named {
    #[inline]
    fn new(
        key: TexKey,
        view: View,
        unordered: bool,
        texture_id: u64,
        image: Option<vk::Image>,
    ) -> Named {
        Named {
            hot: Hot {
                key,
                unordered,
                texture_id,
                image,
            },
            view,
        }
    }

    /// The same record showing `image` (against `texture_id`).
    #[inline]
    fn showing(mut self, texture_id: u64, image: Option<vk::Image>) -> Named {
        self.hot.texture_id = texture_id;
        self.hot.image = image;
        self
    }
}

/// `VICTORY_VK_W27A_OPT` and `VICTORY_VK_W27A_HOT_REV` (both default on;
/// either `=0`: one array of whole entries, as before). Read once: each map
/// keeps the layout it was made with.
fn hot_rev_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "0");
        !off("VICTORY_VK_W27A_OPT") && !off("VICTORY_VK_W27A_HOT_REV")
    })
}

/// [`hot_rev_on`], for the 10 s line.
pub(crate) fn hot_rev_enabled() -> bool {
    hot_rev_on()
}

/// Wave 36: inline single-slot fast path for `KeySlots` (replaces heap-allocated
/// `BTreeSet<u32>` which was 1.49% of total CPU cycles at CPI ~2.0 in uProf).
///
/// vk-take-pin-batch: a key named by many slots of one shard (a texture
/// most draw tables use) keeps them in a hash set (`Big`) past
/// [`KEY_SET_BIG`] slots: `Many`'s `contains` on every insert and
/// `position` on every remove walked the whole list under the shard's lock
/// (`Rev::set`, and `leave_image`'s `Rev::remove`, both at IPC 0.2-0.4 in
/// uProf 1777). `VICTORY_VK_KEY_SET_BIG=0`: lists only, as before.
#[derive(Default)]
enum KeySlotSet {
    #[default]
    Empty,
    /// Wave H4b: inline up to 6 slots inside the existing enum size (fits in
    /// the 32-byte `Big(FxHashSet<u32>)` footprint — zero extra RAM, avoids
    /// heap allocation and pointer chases for 2..=6 slot textures).
    Small([u32; 6], u8),
    Many(Vec<u32>),
    Big(victory_mem::fxhash::FxHashSet<u32>),
}

/// Slots a `Many` list holds before it becomes a `Big` set; a `Big` set
/// that falls to a quarter of it goes back to a list.
const KEY_SET_BIG: usize = 32;

/// `VICTORY_VK_KEY_SET_BIG` (default on; `0`: off).
fn key_set_big_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEY_SET_BIG").map_or(true, |v| v.trim() != "0"))
}

/// Lists that became `Big` sets, since the last 10 s line.
pub(crate) static KEY_SETS_BIG: AtomicU64 = AtomicU64::new(0);

impl KeySlotSet {
    fn is_empty(&self) -> bool {
        matches!(self, KeySlotSet::Empty)
    }

    fn len(&self) -> usize {
        match self {
            KeySlotSet::Empty => 0,
            KeySlotSet::Small(_, n) => usize::from(*n),
            KeySlotSet::Many(v) => v.len(),
            KeySlotSet::Big(s) => s.len(),
        }
    }

    fn insert(&mut self, slot: u32) {
        match self {
            KeySlotSet::Empty => *self = KeySlotSet::Small([slot, 0, 0, 0, 0, 0], 1),
            KeySlotSet::Small(arr, len) => {
                let n = usize::from(*len);
                if arr[..n].contains(&slot) {
                    return;
                }
                if n < 6 {
                    arr[n] = slot;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(12);
                    v.extend_from_slice(arr);
                    v.push(slot);
                    *self = KeySlotSet::Many(v);
                }
            }
            KeySlotSet::Many(v) => {
                if !v.contains(&slot) {
                    if v.len() >= KEY_SET_BIG && key_set_big_on() {
                        let mut s: victory_mem::fxhash::FxHashSet<u32> =
                            victory_mem::fxhash::FxHashSet::with_capacity_and_hasher(
                                v.len() * 2,
                                Default::default(),
                            );
                        s.extend(v.iter().copied());
                        s.insert(slot);
                        *self = KeySlotSet::Big(s);
                        KEY_SETS_BIG.fetch_add(1, Relaxed);
                    } else {
                        v.push(slot);
                    }
                }
            }
            KeySlotSet::Big(s) => {
                s.insert(slot);
            }
        }
    }

    fn remove(&mut self, slot: u32) {
        match self {
            KeySlotSet::Empty => {}
            KeySlotSet::Small(arr, len) => {
                let n = usize::from(*len);
                if let Some(pos) = arr[..n].iter().position(|&x| x == slot) {
                    let last = n - 1;
                    arr[pos] = arr[last];
                    *len -= 1;
                    if *len == 0 {
                        *self = KeySlotSet::Empty;
                    }
                }
            }
            KeySlotSet::Many(v) => {
                if let Some(pos) = v.iter().position(|&x| x == slot) {
                    v.swap_remove(pos);
                }
                if v.len() <= 6 {
                    if v.is_empty() {
                        *self = KeySlotSet::Empty;
                    } else {
                        let mut arr = [0u32; 6];
                        let n = v.len();
                        arr[..n].copy_from_slice(v);
                        *self = KeySlotSet::Small(arr, n as u8);
                    }
                }
            }
            KeySlotSet::Big(s) => {
                s.remove(&slot);
                if s.len() <= KEY_SET_BIG / 4 {
                    let v: Vec<u32> = s.iter().copied().collect();
                    *self = match v.len() {
                        0 => KeySlotSet::Empty,
                        n if n <= 6 => {
                            let mut arr = [0u32; 6];
                            arr[..n].copy_from_slice(&v);
                            KeySlotSet::Small(arr, n as u8)
                        }
                        _ => KeySlotSet::Many(v),
                    };
                }
            }
        }
    }

    fn to_sorted_vec(&self) -> Vec<u32> {
        match self {
            KeySlotSet::Empty => Vec::new(),
            KeySlotSet::Small(arr, len) => {
                let mut out = arr[..usize::from(*len)].to_vec();
                out.sort_unstable();
                out
            }
            KeySlotSet::Many(v) => {
                let mut out = v.clone();
                out.sort_unstable();
                out
            }
            KeySlotSet::Big(s) => {
                let mut out: Vec<u32> = s.iter().copied().collect();
                out.sort_unstable();
                out
            }
        }
    }

    fn for_each(&self, mut f: impl FnMut(u32)) {
        match self {
            KeySlotSet::Empty => {}
            KeySlotSet::Small(arr, len) => {
                for &s in &arr[..usize::from(*len)] {
                    f(s);
                }
            }
            KeySlotSet::Many(v) => {
                for &s in v {
                    f(s);
                }
            }
            KeySlotSet::Big(s) => {
                for &x in s {
                    f(x);
                }
            }
        }
    }
}

/// The slots of one texture key.
#[derive(Default)]
struct KeySlots {
    /// The texture they were written against (0: none yet).
    id: u64,
    slots: KeySlotSet,
    /// How many of them hold a null for want of a texture.
    pending: u32,
}

/// Wave 49: direct-indexed `slot -> Named` map backed by a `Vec` of entries
/// and a `slot >> shift -> u32` index table (`u32::MAX` = absent).
/// Eliminates `FxHashMap<u32, Named>` hashing & 152-byte bucket probing in
/// `Rev::remove` (2.44% of exe, CPI 2.04) and `Rev::set` (2.07%, CPI 2.15)
/// while keeping RAM overhead tiny (~4.8 MB across all 64 shards).
///
/// vk-desc-micro-opt (uProf 1884: `SlotMap::remove` 5.3k samples at IPC
/// 0.73): a removed entry leaves a hole on a free list instead of the last
/// entry moving into it (a second random entry read and write, and its
/// slot's index rewritten); an insert fills a hole first.
///
/// Wave 27A (`VICTORY_VK_W27A_HOT_REV`): the entries are split in two
/// arrays by position, the [`Hot`] parts (~104 bytes) and their views
/// (128), so the sync's lookups, compares and removes touch the hot part
/// only; a rewrite of the same view leaves its line clean. Off: one array
/// of whole entries, as before.
struct SlotMap {
    idx: Vec<u32>,
    /// Whole entries, without the split (`None`: a hole, its position on
    /// `free`).
    entries: Vec<Option<Named>>,
    /// With the split: the hot parts (`None`: a hole) ...
    hot: Vec<Option<Hot>>,
    /// ... and each one's view at the same position (a hole's is stale).
    views: Vec<View>,
    split: bool,
    /// Each entry's slot (`u32::MAX` for a hole).
    slots: Vec<u32>,
    /// Holes of `entries` / `hot`.
    free: Vec<u32>,
    shift: u8,
    /// Whether this map is one of the process's reverse-map shards, whose
    /// entries [`REV_PRESENT`] mirrors (the tests' own maps are not).
    tracked: bool,
    /// Wave 27A counts (under the shard's lock), taken by the 10 s line:
    /// [`W27A_REV_STAT_NAMES`].
    stats: [u64; W27A_REV_STATS],
}

/// [`SlotMap::stats`]: rewrites of an entry in place (`Rev::set`'s fast
/// path), other inserts, removes, in-place rewrites whose view was the same
/// (its line left clean; split only).
const W27A_REV_STATS: usize = 4;
pub(crate) const W27A_REV_STAT_NAMES: [&str; W27A_REV_STATS] =
    ["same_key_sets", "inserts", "removes", "views_kept"];

impl Default for SlotMap {
    fn default() -> Self {
        Self::with_shift(0)
    }
}

/// One bit per title slot (`TITLE_SLOTS / 64` words, ~152 KB): set while the
/// slot has an entry in its reverse-map shard's [`SlotMap`]. Written only
/// under that shard's lock (a word's 64 slots share one 128-slot shard page,
/// [`REV_PAGE_SHIFT`]), read without it: [`leave_image`] skips the shard
/// lock and the map's probe for a slot whose bit is clear.
static REV_PRESENT: [AtomicU64; REV_PRESENT_WORDS] =
    [const { AtomicU64::new(0) }; REV_PRESENT_WORDS];
const REV_PRESENT_WORDS: usize = (TITLE_SLOTS as usize).div_ceil(64);
const _: () = assert!(
    1 << REV_PAGE_SHIFT >= 64,
    "a presence word spans one shard page"
);

/// Whether `slot` may have a reverse-map entry (`false`: it has none). A
/// slot past [`REV_PRESENT`] always may. `Acquire`, pairing with the
/// `Release` RMWs of [`SlotMap::insert`] / [`SlotMap::remove`]: whoever saw
/// a store made after an insert (such as the slot's kind, published under
/// the shard lock after `Rev::set`) sees its bit.
#[inline]
fn rev_maybe_present(slot: u32) -> bool {
    REV_PRESENT
        .get(slot as usize / 64)
        .is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1 << (slot % 64)) != 0)
}

#[inline]
fn rev_mark_present(slot: u32, present: bool) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    // Single writer per 64-slot word under that 128-slot shard's lock
    // (asserted above: `1 << REV_PAGE_SHIFT >= 64`), so load + store avoids
    // locked bus RMWs on every `SlotMap::put_at` / `SlotMap::remove`.
    if let Some(w) = REV_PRESENT.get(slot as usize / 64) {
        let bit = 1u64 << (slot % 64);
        let cur = w.load(Relaxed);
        let next = if present { cur | bit } else { cur & !bit };
        if next != cur {
            w.store(next, Release);
        }
    }
}

impl SlotMap {
    const EMPTY: u32 = u32::MAX;

    fn with_shift(shift: u8) -> Self {
        Self::with_mode(shift, hot_rev_on())
    }

    /// A map with the Wave 27A split on or off (tests compare the two).
    fn with_mode(shift: u8, split: bool) -> Self {
        Self {
            idx: Vec::new(),
            entries: Vec::new(),
            hot: Vec::new(),
            views: Vec::new(),
            split,
            slots: Vec::new(),
            free: Vec::new(),
            shift,
            tracked: false,
            stats: [0; W27A_REV_STATS],
        }
    }

    /// A shard's map: its entries are mirrored into [`REV_PRESENT`].
    fn tracked(shift: u8) -> Self {
        Self {
            tracked: true,
            ..Self::with_shift(shift)
        }
    }

    /// The map is let go whole (under its shard's lock): its slots' bits
    /// are cleared.
    fn untrack_all(&self) {
        if self.tracked {
            for &s in &self.slots {
                if s != Self::EMPTY {
                    rev_mark_present(s, false);
                }
            }
        }
    }

    #[inline]
    fn key(&self, slot: u32) -> usize {
        if self.shift == 0 {
            slot as usize
        } else {
            // Wave 52: page-aligned sharding strips bits `7..13` (`(slot >> 7) & 63`)
            // so consecutive slots on a 4 KiB page map to contiguous indices.
            let s = slot as usize;
            ((s >> (REV_PAGE_SHIFT + 6)) << REV_PAGE_SHIFT) | (s & ((1 << REV_PAGE_SHIFT) - 1))
        }
    }

    /// The entries held (holes not counted).
    #[inline]
    fn len(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    /// The position of `slot`'s entry.
    #[inline]
    fn find(&self, slot: u32) -> Option<usize> {
        let i = *self.idx.get(self.key(slot))?;
        (i != Self::EMPTY).then_some(i as usize)
    }

    /// The hot part of the entry at position `i` (one that [`Self::find`]
    /// gave).
    #[inline]
    fn hot_at(&self, i: usize) -> &Hot {
        if self.split {
            self.hot[i].as_ref()
        } else {
            self.entries[i].as_ref().map(|n| &n.hot)
        }
        .expect("a found position holds an entry")
    }

    #[inline]
    fn get(&self, slot: &u32) -> Option<&Hot> {
        self.find(*slot).map(|i| self.hot_at(i))
    }

    fn contains_key(&self, slot: &u32) -> bool {
        self.find(*slot).is_some()
    }

    /// The whole entry of `slot` (its view copied): for [`repoint`] and the
    /// copies, which write it on.
    #[inline]
    fn named(&self, slot: &u32) -> Option<Named> {
        let i = self.find(*slot)?;
        if self.split {
            Some(Named {
                hot: *self.hot[i].as_ref()?,
                view: self.views[i].clone(),
            })
        } else {
            self.entries[i].clone()
        }
    }

    /// Writes `n` over the entry at position `i`.
    #[inline]
    fn put_at(&mut self, i: usize, n: Named) {
        if self.split {
            self.hot[i] = Some(n.hot);
            if self.views[i] == n.view {
                self.stats[3] += 1;
            } else {
                self.views[i] = n.view;
            }
        } else {
            self.entries[i] = Some(n);
        }
    }

    /// `slot` holds `n` now (a new entry, or `n` written over its entry).
    #[inline]
    fn insert(&mut self, slot: u32, n: Named) {
        let k = self.key(slot);
        if k >= self.idx.len() {
            self.idx.resize(k + 1, Self::EMPTY);
        }
        let i = self.idx[k];
        if i != Self::EMPTY {
            self.put_at(i as usize, n);
            return;
        }
        self.stats[1] += 1;
        let new_i = match self.free.pop() {
            Some(h) => {
                let hi = h as usize;
                // Wave H4b: hole holds a stale view; overwrite directly without
                // reading cold `self.views[hi]` for an equality check.
                if self.split {
                    self.hot[hi] = Some(n.hot);
                    self.views[hi] = n.view;
                } else {
                    self.entries[hi] = Some(n);
                }
                self.slots[hi] = slot;
                h
            }
            None => {
                if self.split {
                    self.hot.push(Some(n.hot));
                    self.views.push(n.view);
                } else {
                    self.entries.push(Some(n));
                }
                self.slots.push(slot);
                (self.slots.len() - 1) as u32
            }
        };
        self.idx[k] = new_i;
        if self.tracked {
            rev_mark_present(slot, true);
        }
    }

    /// Takes `slot`'s entry out; returns its hot part (the view is left
    /// where it is, unread).
    #[inline]
    fn remove(&mut self, slot: &u32) -> Option<Hot> {
        let k = self.key(*slot);
        let i = *self.idx.get(k)?;
        if i == Self::EMPTY {
            return None;
        }
        self.stats[2] += 1;
        self.idx[k] = Self::EMPTY;
        if self.tracked {
            rev_mark_present(*slot, false);
        }
        self.slots[i as usize] = Self::EMPTY;
        self.free.push(i);
        if self.split {
            self.hot[i as usize].take()
        } else {
            self.entries[i as usize].take().map(|n| n.hot)
        }
    }

    /// The entries, with their slots (in no order).
    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = (u32, Named)> + '_ {
        self.slots
            .iter()
            .filter(|&&s| s != Self::EMPTY)
            .filter_map(|&s| Some((s, self.named(&s)?)))
    }
}

impl std::ops::Index<&u32> for SlotMap {
    type Output = Hot;
    fn index(&self, slot: &u32) -> &Hot {
        self.get(slot).expect("slot present in SlotMap")
    }
}

impl IntoIterator for SlotMap {
    type Item = (u32, Hot);
    type IntoIter = std::vec::IntoIter<(u32, Hot)>;
    fn into_iter(self) -> Self::IntoIter {
        let out: Vec<(u32, Hot)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s != Self::EMPTY)
            .map(|(i, &s)| (s, *self.hot_at(i)))
            .collect();
        out.into_iter()
    }
}

/// TexKey → the slots whose records name it, and each slot's entry. Slots
/// that name no texture (buffers, nulls without a key) are in neither map.
#[derive(Default)]
struct Rev {
    by_slot: SlotMap,
    by_key: victory_mem::fxhash::FxHashMap<TexKey, KeySlots>,
    /// The size at which the next sweep of released textures runs.
    prune_at: usize,
    /// vk-repoint-res-cut: which of the global shards this map is (`None`:
    /// a test's own map, which leaves [`KEY_SHARDS`] alone).
    shard: Option<u8>,
    /// Per key bucket ([`key_ref_bucket`]): the keys of the bucket in
    /// `by_key`, plus the writers' holds in flight ([`Rev::hold`]). The
    /// shard's bit in `KEY_SHARDS[bucket]` is set while this is above 0.
    /// Empty unless `shard` is set.
    bucket_refs: Box<[u32]>,
}

impl Rev {
    fn sharded() -> Self {
        Self {
            by_slot: SlotMap::tracked(REV_SHARDS.trailing_zeros() as u8),
            by_key: Default::default(),
            prune_at: 0,
            shard: None,
            bucket_refs: Box::default(),
        }
    }

    /// Global shard `shard`: [`Self::sharded`], and its keys' buckets are
    /// mirrored in [`KEY_SHARDS`].
    fn of_shard(shard: usize) -> Self {
        Self {
            shard: Some(shard as u8),
            bucket_refs: vec![0u32; KEY_REF_BUCKETS].into_boxed_slice(),
            ..Self::sharded()
        }
    }

    /// One more reference to `bucket` in this shard: the first sets the
    /// shard's bit (`SeqCst`: see [`KEY_SHARDS`]). Under the shard's lock.
    #[inline]
    fn bucket_up(&mut self, bucket: usize) {
        if let Some(s) = self.shard {
            let c = &mut self.bucket_refs[bucket];
            *c += 1;
            if *c == 1 {
                KEY_SHARDS[bucket].fetch_or(1u64 << s, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    /// One reference to `bucket` fewer: the last clears the shard's bit.
    /// Under the shard's lock.
    #[inline]
    fn bucket_down(&mut self, bucket: usize) {
        if let Some(s) = self.shard {
            let c = &mut self.bucket_refs[bucket];
            debug_assert!(*c > 0, "bucket {bucket} of shard {s} let go more than held");
            *c = c.saturating_sub(1);
            if *c == 0 {
                KEY_SHARDS[bucket].fetch_and(!(1u64 << s), std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    /// `key` enters `by_key`.
    #[inline]
    fn key_in(&mut self, key: &TexKey) {
        let b = key_ref_bucket(key);
        KEY_REFS[b].fetch_add(1, std::sync::atomic::Ordering::Release);
        self.bucket_up(b);
    }

    /// `key` leaves `by_key`.
    #[inline]
    fn key_out(&mut self, key: &TexKey) {
        let b = key_ref_bucket(key);
        KEY_REFS[b].fetch_sub(1, std::sync::atomic::Ordering::Release);
        self.bucket_down(b);
    }

    /// vk-repoint-res-cut: a writer that is about to read a texture's
    /// current image and name it in a slot of this shard holds the key's
    /// bucket first (under the shard's lock, until [`Self::unhold`] in the
    /// same lock): the shard's bit is set, and seen set with `SeqCst`,
    /// before the image is read (`VkTexture::current_image`, `SeqCst`).
    /// That is one side of the pair [`lock_key_shards`] relies on (see
    /// [`KEY_SHARDS`]). `None` for a test's own map.
    #[inline]
    fn hold(&mut self, key: &TexKey) -> Option<usize> {
        let s = self.shard?;
        let b = key_ref_bucket(key);
        self.bucket_up(b);
        let seen = KEY_SHARDS[b].load(std::sync::atomic::Ordering::SeqCst);
        debug_assert!(seen & (1u64 << s) != 0);
        let _ = seen;
        Some(b)
    }

    /// Ends a [`Self::hold`] (still under the shard's lock): the entry the
    /// writer made, if any, keeps the bucket referenced.
    #[inline]
    fn unhold(&mut self, held: Option<usize>) {
        if let Some(b) = held {
            self.bucket_down(b);
        }
    }

    /// The map is let go whole (`release_slots`, under its shard's lock):
    /// its buckets' bits are cleared.
    fn clear_key_shards(&self) {
        if let Some(s) = self.shard {
            for (b, &c) in self.bucket_refs.iter().enumerate() {
                if c != 0 {
                    KEY_SHARDS[b].fetch_and(!(1u64 << s), std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    }

    /// `slot` holds `n` now. True when that gives a texture its **first**
    /// name (WP-M28): `n` names a texture (`texture_id` not 0) that no slot
    /// named before (`counts` was 0: a first slot of the key, or another
    /// texture of the key than the slots held). The caller tells
    /// `vk_tex::on_named` once its lock is let go.
    fn set(&mut self, slot: u32, n: Named) -> bool {
        // Wave 23 + Wave 49: direct-indexed fast path; if `slot` already holds
        // the exact same texture key/id/pending status, update in-place with
        // one array load and zero `by_key` lookups.
        let prev = if let Some(i) = self.by_slot.find(slot) {
            let cur = self.by_slot.hot_at(i);
            if cur.key == n.key
                && cur.texture_id == n.texture_id
                && cur.image.is_some() == n.image.is_some()
            {
                self.by_slot.stats[0] += 1;
                self.by_slot.put_at(i, n);
                return false;
            }
            Some((cur.key, cur.image.is_none()))
        } else {
            None
        };
        // Detach the slot's previous key (if any) before attaching `n.key`.
        // Keep exact `first` semantics when `old_key == n.key`: `slot` already
        // belonged to `n.key` before this write, so update `by_key[n.key]` in
        // place without removing and re-inserting `slot` or the key.
        if let Some((old_key, old_pending)) = prev {
            if old_key == n.key {
                let ent = self.by_key.entry(n.key).or_default();
                let first = n.texture_id != 0
                    && !((ent.id == 0 || ent.id == n.texture_id) && !ent.slots.is_empty());
                ent.pending = ent.pending.saturating_sub(u32::from(old_pending));
                if n.texture_id != 0 {
                    if ent.id != 0 && ent.id != n.texture_id {
                        std::mem::take(&mut ent.slots).for_each(|s| {
                            if s != slot {
                                self.by_slot.remove(&s);
                                slot_tex(s, 0);
                            }
                        });
                        ent.pending = 0;
                        ent.slots.insert(slot);
                    }
                    ent.id = n.texture_id;
                }
                ent.pending += u32::from(n.image.is_none());
                slot_tex(slot, n.texture_id);
                self.by_slot.insert(slot, n);
                return first;
            }
            if let Some(ent) = self.by_key.get_mut(&old_key) {
                ent.slots.remove(slot);
                ent.pending = ent.pending.saturating_sub(u32::from(old_pending));
                if ent.slots.is_empty() {
                    self.by_key.remove(&old_key);
                    // vk-repoint-res-cut: the key's count goes too (it was
                    // left behind here, so `KEY_REFS` only grew).
                    self.key_out(&old_key);
                }
            }
        }
        // Wave 49: single `by_key.entry(n.key)` lookup for both `first` check
        // and insertion (eliminates hashing the 72-byte `TexKey` twice).
        let ent = self.by_key.entry(n.key).or_default();
        let was_absent = ent.slots.is_empty();
        let first = n.texture_id != 0 && !((ent.id == 0 || ent.id == n.texture_id) && !was_absent);
        if n.texture_id != 0 {
            if ent.id != 0 && ent.id != n.texture_id {
                // Another texture of this key: the slots of the one that went
                // were nulled when it retired.
                std::mem::take(&mut ent.slots).for_each(|s| {
                    self.by_slot.remove(&s);
                    slot_tex(s, 0);
                });
                ent.pending = 0;
            }
            ent.id = n.texture_id;
        }
        ent.slots.insert(slot);
        ent.pending += u32::from(n.image.is_none());
        if was_absent {
            self.key_in(&n.key);
        }
        slot_tex(slot, n.texture_id);
        self.by_slot.insert(slot, n);
        first
    }

    /// `slot` names no texture any more.
    fn remove(&mut self, slot: u32) -> Option<Hot> {
        let n = self.by_slot.remove(&slot)?;
        slot_tex(slot, 0);
        if let Some(ent) = self.by_key.get_mut(&n.key) {
            ent.slots.remove(slot);
            ent.pending = ent.pending.saturating_sub(u32::from(n.image.is_none()));
            if ent.slots.is_empty() {
                self.by_key.remove(&n.key);
                self.key_out(&n.key);
            }
        }
        Some(n)
    }

    /// The slots that name `key`, ascending.
    fn slots_of(&self, key: &TexKey) -> Vec<u32> {
        self.by_key
            .get(key)
            .map(|e| e.slots.to_sorted_vec())
            .unwrap_or_default()
    }

    fn has_pending(&self, key: &TexKey) -> bool {
        self.by_key.get(key).is_some_and(|e| e.pending > 0)
    }

    /// WP-M25 (read only): per `(key, texture id)`, how many slots name that
    /// texture now. A key whose slots were written against another texture
    /// (`KeySlots::id` differs) does not count; one whose slots wait for a
    /// texture (`id` 0) does.
    fn counts(&self, keys: &[(TexKey, u64)]) -> Vec<u32> {
        keys.iter()
            .map(|(key, id)| {
                self.by_key
                    .get(key)
                    .filter(|e| e.id == 0 || e.id == *id)
                    .map_or(0, |e| e.slots.len() as u32)
            })
            .collect()
    }

    /// What a copy of `count` slots from `from` to `to` does to the map:
    /// the entries of the sources are copied, the destinations that had one
    /// and whose source has none lose it. Returns, per destination slot, what
    /// the view cache's index must do, and the textures (key, id) the copy
    /// named for the first time (WP-M28: `set`'s answer for each new entry;
    /// a texture is listed once however many slots it got). A plain copy
    /// reports none: its sources name their textures already. Only an
    /// overlapping run that overwrites a texture's only slot before copying
    /// it on can report one.
    fn copy(&mut self, to: u32, from: u32, count: u32) -> (Vec<IndexOp>, Vec<(TexKey, u64)>) {
        // Sources first: the runs may overlap.
        let sources: Vec<Option<Named>> = (0..count)
            .map(|i| self.by_slot.named(&(from + i)))
            .collect();
        let mut effects = Vec::new();
        let mut named = Vec::new();
        for (i, source) in sources.into_iter().enumerate() {
            let dst = to + i as u32;
            match source {
                Some(n) => {
                    effects.push(match n.image {
                        Some(image) => IndexOp::Note(image, dst, image_kind(n.unordered)),
                        None => IndexOp::Clear(dst),
                    });
                    let (key, id) = (n.key, n.texture_id);
                    if self.set(dst, n) {
                        named.push((key, id));
                    }
                }
                None => {
                    if self.remove(dst).is_some() {
                        effects.push(IndexOp::Clear(dst));
                    }
                }
            }
        }
        (effects, named)
    }

    /// Drops every entry of `key`, returning `(slot, unordered)` for each.
    fn drop_key_slots(&mut self, key: &TexKey) -> Vec<(u32, bool)> {
        let Some(ent) = self.by_key.remove(key) else {
            return Vec::new();
        };
        self.key_out(key);
        let mut out = Vec::with_capacity(ent.slots.len());
        ent.slots.for_each(|s| {
            if let Some(n) = self.by_slot.remove(&s) {
                out.push((s, n.unordered));
            }
            slot_tex(s, 0);
        });
        out
    }

    /// Drops every entry of `key`.
    fn drop_key(&mut self, key: &TexKey) -> usize {
        self.drop_key_slots(key).len()
    }
}

/// What a change of the reverse map asks of the view cache's index.
use victory_vk::desc::cache::IndexOp;

/// Lock-free per-key-bucket count of shards whose `by_key` currently holds a
/// key hashing to that bucket. Lets `repoint` and `forget_key` skip locking all
/// 64 reverse-map shards for the 95%+ of shrunk/superseded textures that have
/// zero descriptor heap slots naming them.
///
/// vk-repoint-res-cut: 65,536 buckets (was 4,096), picked by the hash's top
/// bits ([`key_ref_bucket`]). Run 1794 locked 61.6 of 64 shards a call with
/// 4,096 buckets of the low bits: FxHash's low bits follow the key's low
/// bits only, and resource addresses are aligned, so a few hundred buckets
/// held every key and every shard referenced all of them.
const KEY_REF_BITS: u32 = 16;
const KEY_REF_BUCKETS: usize = 1 << KEY_REF_BITS;
static KEY_REFS: [std::sync::atomic::AtomicU32; KEY_REF_BUCKETS] =
    [const { std::sync::atomic::AtomicU32::new(0) }; KEY_REF_BUCKETS];

/// vk-repoint-res-cut: per key bucket, a bit for each reverse-map shard
/// whose `by_key` holds a key of the bucket, or in which a writer holds the
/// bucket ([`Rev::hold`]). A shard's bit is set and cleared only under that
/// shard's lock, always by a `SeqCst` read-modify-write of the one word, so
/// the word's modification order is the order of every shard's changes.
/// [`repoint`] and [`forget_key`] lock only the shards of the key's bucket
/// ([`lock_key_shards`]); they used to lock all 64 for each of the
/// 2,600-9,000 swaps a 10 s window (run 1792: `repoint` 115-214 ms a
/// window on the title's threads).
///
/// **Why no stale image is missed.** A swap stores the new image
/// (`VkTexture::swap_image`, `cur_image` `SeqCst`), and `repoint` then runs a
/// `SeqCst` fence and reads this word (`SeqCst`). A writer, under its slot's
/// shard lock, holds the bucket (its bit set by its own `SeqCst` RMW, or
/// seen set by a `SeqCst` load of a set made under the same lock earlier)
/// and only then reads the image (`SeqCst`). In the single total order of
/// `SeqCst` operations either the writer's image read comes after the
/// fence, and it sees the new image, or it comes before, and then the bit's
/// set precedes the fence and `repoint`'s read of the word sees it (or a
/// later value: every later change is an RMW, and the bit is cleared only
/// once the shard holds no key of the bucket). Seen, `repoint` locks the
/// shard and waits for the writer, then re-points what it wrote.
///
/// **Copies.** `copy_views` moves entries between shards under both shards'
/// locks, setting the destination's bit there. `lock_key_shards` reads the
/// word again once it holds its shards, and starts over with the union
/// when a bit was added: a copy out of a held shard that ran before the lock
/// set its bit before the lock was let go (so the second read sees it), and
/// one after waits for the shards `repoint` holds; a shard whose bit was
/// never seen held no stale entry to copy (the same argument, one copy at a
/// time: a copy's destination bit is set before its source's is cleared, in
/// the one word's order).
static KEY_SHARDS: [std::sync::atomic::AtomicU64; KEY_REF_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; KEY_REF_BUCKETS];

/// `VICTORY_VK_REPOINT_MASK` (default on; `0`: `repoint` and `forget_key`
/// lock all 64 shards, as before). The bits are kept either way.
fn repoint_mask_on() -> bool {
    crate::toggled!("VICTORY_VK_REPOINT_MASK", on)
}

/// [`repoint_mask_on`], for the 10 s line.
pub(crate) fn repoint_mask_enabled() -> bool {
    repoint_mask_on()
}

/// vk-repoint-res-cut: 10 s totals of [`lock_key_shards`]: calls, shards
/// locked, retries (a bit added between the two reads), calls that locked
/// none.
static KEY_SHARD_LOCKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Wave 27A: the reverse-map shards' [`SlotMap::stats`] summed (and
/// zeroed), and the entries they hold now. One lock of each shard.
pub(crate) fn take_w27a_rev_stats() -> ([u64; W27A_REV_STATS], u64) {
    let mut out = [0u64; W27A_REV_STATS];
    let mut held = 0u64;
    for s in rev_shards() {
        let mut g = s.write().unwrap_or_else(|e| e.into_inner());
        for (o, v) in out.iter_mut().zip(g.by_slot.stats.iter_mut()) {
            *o += std::mem::take(v);
        }
        held += g.by_slot.len() as u64;
    }
    (out, held)
}

/// [`KEY_SHARD_LOCKS`] taken (and zeroed): (calls, shards locked, retries,
/// calls with no shard).
pub(crate) fn take_key_shard_locks() -> [u64; 4] {
    std::array::from_fn(|i| KEY_SHARD_LOCKS[i].swap(0, Relaxed))
}

/// The guards of the shards that may hold a key of `bucket` (every shard
/// with `VICTORY_VK_REPOINT_MASK=0`), locked in ascending order; `None`
/// when no shard can (nothing to do). The caller has already made the
/// change the shards' writers must see (the swap's new image, the release's
/// lookups): the fence orders it before the read of the word ([`KEY_SHARDS`]).
fn lock_key_shards(bucket: usize) -> Option<[Option<RevGuard>; REV_SHARDS]> {
    use std::sync::atomic::Ordering::SeqCst;
    if !repoint_mask_on() {
        if KEY_REFS[bucket].load(std::sync::atomic::Ordering::Acquire) == 0 {
            return None;
        }
        return Some(rev_masked(u64::MAX));
    }
    std::sync::atomic::fence(SeqCst);
    let mut mask = KEY_SHARDS[bucket].load(SeqCst);
    KEY_SHARD_LOCKS[0].fetch_add(1, Relaxed);
    loop {
        if mask == 0 {
            KEY_SHARD_LOCKS[3].fetch_add(1, Relaxed);
            return None;
        }
        let held = rev_masked(mask);
        let now = KEY_SHARDS[bucket].load(SeqCst);
        if now & !mask == 0 {
            KEY_SHARD_LOCKS[1].fetch_add(u64::from(mask.count_ones()), Relaxed);
            return Some(held);
        }
        drop(held);
        KEY_SHARD_LOCKS[2].fetch_add(1, Relaxed);
        mask |= now;
    }
}

#[inline]
fn key_ref_bucket(key: &TexKey) -> usize {
    use std::hash::{Hash, Hasher};
    let mut h = victory_mem::fxhash::FxHasher::default();
    key.hash(&mut h);
    // The top bits: a product's low bits depend on its inputs' low bits only.
    (h.finish() >> (64 - KEY_REF_BITS)) as usize
}

/// Wave 11 + Wave 26 + Wave 52: 64-way page-aligned sharded reverse map
/// (`(slot >> 7) & 63`, 128 slots = 1 full 4 KiB OS page per shard) with
/// 64-byte cache-line alignment so parallel `sync_pages` threads stay on one
/// uncontended shard per page with contiguous L1 locality.
const REV_SHARDS: usize = 64;
const REV_PAGE_SHIFT: u32 = 7;

#[inline]
fn rev_shard_of(slot: u32) -> usize {
    ((slot as usize) >> REV_PAGE_SHIFT) & (REV_SHARDS - 1)
}

/// Tests: the sharded reverse map seen whole (Wave 11 sharded it; the tests
/// were written against one map). Reads are a snapshot taken at [`rev`];
/// `set` goes to the slot's shard.
#[cfg(test)]
struct RevAll {
    by_slot: HashMap<u32, Named>,
    by_key: HashMap<TexKey, Vec<u32>>,
}

#[cfg(test)]
impl RevAll {
    fn slots_of(&self, key: &TexKey) -> Vec<u32> {
        let mut v = self.by_key.get(key).cloned().unwrap_or_default();
        v.sort_unstable();
        v
    }

    fn set(&mut self, slot: u32, n: Named) -> bool {
        rev_slot(slot).set(slot, n)
    }
}

#[cfg(test)]
fn rev() -> RevAll {
    let mut all = RevAll {
        by_slot: HashMap::new(),
        by_key: HashMap::new(),
    };
    for s in rev_shards() {
        let g = s.read().unwrap_or_else(|e| e.into_inner());
        for (k, _) in g.by_key.iter() {
            all.by_key
                .entry(k.clone())
                .or_default()
                .extend(g.slots_of(k));
        }
        for (slot, n) in g.by_slot.iter() {
            all.by_slot.insert(slot, n);
        }
    }
    all
}

/// vk-record-wave3: each shard is a reader-writer lock. Every taker that
/// changes a shard (or must keep it from changing while it writes slots it
/// covers) takes it for writing, as it took the mutex before; only a copy's
/// shards that hold source slots and no destination slot are taken for
/// reading ([`copy_views`], `VICTORY_VK_REV_RW`), so copies out of the same
/// title table run beside each other instead of in turn.
#[repr(align(64))]
struct PaddedRev(RwLock<Rev>);

impl std::ops::Deref for PaddedRev {
    type Target = RwLock<Rev>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// A held reverse-map shard: written ([`RevGuard::W`], every taker but a
/// copy's source-only shards) or read ([`RevGuard::R`]). A read shard is only
/// read: [`std::ops::DerefMut`] on one is a bug (it panics).
enum RevGuard {
    R(RwLockReadGuard<'static, Rev>),
    W(RwLockWriteGuard<'static, Rev>),
}

impl std::ops::Deref for RevGuard {
    type Target = Rev;
    #[inline]
    fn deref(&self) -> &Rev {
        match self {
            RevGuard::R(g) => g,
            RevGuard::W(g) => g,
        }
    }
}

impl std::ops::DerefMut for RevGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Rev {
        match self {
            RevGuard::W(g) => g,
            RevGuard::R(_) => unreachable!("a reverse-map shard held for reading is written"),
        }
    }
}

fn rev_shards() -> &'static [PaddedRev; REV_SHARDS] {
    static REV: OnceLock<[PaddedRev; REV_SHARDS]> = OnceLock::new();
    REV.get_or_init(|| std::array::from_fn(|i| PaddedRev(RwLock::new(Rev::of_shard(i)))))
}

/// Shard `i` held for writing.
#[inline]
fn rev_write(i: usize) -> RwLockWriteGuard<'static, Rev> {
    rev_shards()[i].write().unwrap_or_else(|e| e.into_inner())
}

/// Shard `i` held for reading (only to read it; tests).
#[cfg(test)]
fn rev_read(i: usize) -> RwLockReadGuard<'static, Rev> {
    rev_shards()[i].read().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn rev_slot(slot: u32) -> RwLockWriteGuard<'static, Rev> {
    let m = &rev_shards()[rev_shard_of(slot)];
    // vk-xlat2-1200cyc: with the path meter, the takes that waited and how
    // long (a `try_write` first: the same one RMW when the lock is free).
    if sync_cyc_on() && IN_SYNC.try_with(std::cell::Cell::get).unwrap_or(false) {
        st_add(S_REV_LOCKS, 0);
        match m.try_write() {
            Ok(g) => return g,
            Err(std::sync::TryLockError::Poisoned(e)) => return e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let t = tsc();
                let g = m.write().unwrap_or_else(|e| e.into_inner());
                st(S_REV_WAIT, t);
                return g;
            }
        }
    }
    m.write().unwrap_or_else(|e| e.into_inner())
}

/// Wave 26: lock only the shards whose bit is set in `mask` (each for
/// writing), in ascending shard order (deadlock-free with `rev_slot` and
/// other `rev_masked` / [`rev_masked_rw`] calls).
fn rev_masked(mask: u64) -> [Option<RevGuard>; REV_SHARDS] {
    std::array::from_fn(|i| ((mask >> i) & 1 != 0).then(|| RevGuard::W(rev_write(i))))
}

/// vk-record-wave3 (`VICTORY_VK_REV_RW`): the shards of `write` for writing
/// and those of `read` that are not in `write` for reading, in ascending
/// shard order like [`rev_masked`]. Each take tries first and counts in
/// [`COPY_LOCKS`] when it had to wait, how long, and whether the shard held
/// a destination slot (`dst`) or only source slots.
fn rev_masked_rw(write: u64, read: u64, dst: u64) -> [Option<RevGuard>; REV_SHARDS] {
    let shards = rev_shards();
    let read = read & !write;
    let mut st = [0u64; COPY_LOCK_STATS];
    let out = std::array::from_fn(|i| {
        let m = &shards[i];
        let waited = |st: &mut [u64; COPY_LOCK_STATS], which: usize, t: std::time::Instant| {
            st[which] += 1;
            st[if (dst >> i) & 1 != 0 {
                CL_DST_WAITED
            } else {
                CL_SRC_WAITED
            }] += 1;
            st[CL_WAIT_NS] += t.elapsed().as_nanos() as u64;
        };
        if (write >> i) & 1 != 0 {
            st[CL_W] += 1;
            Some(RevGuard::W(match m.try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let t = std::time::Instant::now();
                    let g = m.write().unwrap_or_else(|e| e.into_inner());
                    waited(&mut st, CL_W_WAITED, t);
                    g
                }
            }))
        } else if (read >> i) & 1 != 0 {
            st[CL_R] += 1;
            Some(RevGuard::R(match m.try_read() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let t = std::time::Instant::now();
                    let g = m.read().unwrap_or_else(|e| e.into_inner());
                    waited(&mut st, CL_R_WAITED, t);
                    g
                }
            }))
        } else {
            None
        }
    });
    st[CL_CALLS] = 1;
    copy_lock_count(&st);
    out
}

/// [`copy_views`]' shard takes (vk-record-wave3), summed per thread and
/// handed on every [`COPY_LOCK_FLUSH`] copies: copies, shards written,
/// shards read, written takes that waited, read takes that waited, and the
/// waits' ns; then, with the switch's role split whatever it is set to, the
/// waited takes of shards that held only source slots and of shards that
/// held a destination slot.
const COPY_LOCK_STATS: usize = 8;
const CL_CALLS: usize = 0;
const CL_W: usize = 1;
const CL_R: usize = 2;
const CL_W_WAITED: usize = 3;
const CL_R_WAITED: usize = 4;
const CL_WAIT_NS: usize = 5;
const CL_SRC_WAITED: usize = 6;
const CL_DST_WAITED: usize = 7;
const COPY_LOCK_FLUSH: u32 = 64;
static COPY_LOCKS: [AtomicU64; COPY_LOCK_STATS] = [const { AtomicU64::new(0) }; COPY_LOCK_STATS];

fn copy_lock_count(st: &[u64; COPY_LOCK_STATS]) {
    thread_local! {
        static LOCAL: std::cell::Cell<([u64; COPY_LOCK_STATS], u32)> =
            const { std::cell::Cell::new(([0; COPY_LOCK_STATS], 0)) };
    }
    let _ = LOCAL.try_with(|c| {
        let (mut acc, mut n) = c.get();
        for (a, v) in acc.iter_mut().zip(st) {
            *a += v;
        }
        n += 1;
        if n >= COPY_LOCK_FLUSH {
            for (g, a) in COPY_LOCKS.iter().zip(acc.iter_mut()) {
                if *a != 0 {
                    g.fetch_add(std::mem::take(a), Relaxed);
                }
            }
            n = 0;
        }
        c.set((acc, n));
    });
}

/// [`COPY_LOCKS`] taken (and zeroed), for the 10 s line.
pub(crate) fn take_copy_locks() -> [u64; COPY_LOCK_STATS] {
    std::array::from_fn(|i| COPY_LOCKS[i].swap(0, Relaxed))
}

/// `VICTORY_VK_REV_RW` (vk-record-wave3, on; `=0` off; flips in-run by A/B
/// lap): a copy takes its source-only shards for reading.
pub(crate) fn rev_rw_on() -> bool {
    crate::toggled!("VICTORY_VK_REV_RW", on)
}

/// The shards (bits) that hold slots `start..start + n` (every shard when
/// the run spans them all).
#[inline]
fn rev_range_mask(start: usize, n: usize) -> u64 {
    if n == 0 {
        return 0;
    }
    if n >= (REV_SHARDS << REV_PAGE_SHIFT) {
        return u64::MAX;
    }
    let mut m = 0u64;
    let p0 = start >> REV_PAGE_SHIFT;
    let p1 = (start + n - 1) >> REV_PAGE_SHIFT;
    for p in p0..=p1 {
        m |= 1u64 << (p & (REV_SHARDS - 1));
    }
    m
}

/// Copies `count` slots from `from` to `to` across the sharded reverse map
/// (caller must have locked every shard touched by `from..from+count` and
/// `to..to+count` via `rev_masked`).
#[cfg(test)]
fn copy_sharded(
    shards: &mut [Option<RevGuard>; REV_SHARDS],
    to: u32,
    from: u32,
    count: u32,
) -> (Vec<IndexOp>, Vec<(TexKey, u64)>) {
    let mut s = CopyScratch::new();
    copy_sharded_into(shards, to, from, count, &mut s);
    (s.effects, s.named)
}

/// [`copy_views`]' working lists, kept by each thread between copies
/// (vk-desc-sync-fast: six allocations a copy, `mi_malloc_aligned` was #10
/// of the process in uProf 1884).
struct CopyScratch {
    /// Wave H9a: sparse `(offset, Named)` pairs (only present source slots,
    /// avoiding zero-filling `count * sizeof(Option<Named>)` for empty slots).
    sources: Vec<(u32, Named)>,
    effects: Vec<IndexOp>,
    named: Vec<(TexKey, u64)>,
    noted: Vec<Option<vk::Image>>,
    saved: Vec<(u8, u64)>,
    pins: Vec<Range>,
    unpins: Vec<Range>,
}

impl CopyScratch {
    const fn new() -> Self {
        Self {
            sources: Vec::new(),
            effects: Vec::new(),
            named: Vec::new(),
            noted: Vec::new(),
            saved: Vec::new(),
            pins: Vec::new(),
            unpins: Vec::new(),
        }
    }

    /// Empty lists, at most this many entries' room kept (a huge copy's
    /// lists are let go).
    fn reset(&mut self) {
        const KEEP: usize = 4096;
        fn clear<T>(v: &mut Vec<T>) {
            v.clear();
            if v.capacity() > KEEP {
                *v = Vec::new();
            }
        }
        clear(&mut self.sources);
        clear(&mut self.effects);
        clear(&mut self.named);
        clear(&mut self.noted);
        clear(&mut self.saved);
        clear(&mut self.pins);
        clear(&mut self.unpins);
    }
}

/// Takes out of both lists every range found in each (as a multiset: one
/// pin cancels one unpin of the same range). What is left pins and unpins
/// to the same page counts as the whole lists did; the remaining order is
/// sorted, which no caller relies on.
fn cancel_pin_pairs(pins: &mut Vec<Range>, unpins: &mut Vec<Range>) {
    if pins.is_empty() || unpins.is_empty() {
        return;
    }
    pins.sort_unstable();
    unpins.sort_unstable();
    let (mut i, mut j) = (0, 0);
    let (mut pk, mut uk) = (0, 0);
    while i < pins.len() && j < unpins.len() {
        match pins[i].cmp(&unpins[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                pins[pk] = pins[i];
                pk += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                unpins[uk] = unpins[j];
                uk += 1;
                j += 1;
            }
        }
    }
    while i < pins.len() {
        pins[pk] = pins[i];
        pk += 1;
        i += 1;
    }
    while j < unpins.len() {
        unpins[uk] = unpins[j];
        uk += 1;
        j += 1;
    }
    pins.truncate(pk);
    unpins.truncate(uk);
}

std::thread_local! {
    static COPY_SCRATCH: std::cell::Cell<CopyScratch> =
        const { std::cell::Cell::new(CopyScratch::new()) };
}

/// This thread's [`CopyScratch`], given back (emptied) when dropped.
struct ScratchGuard(CopyScratch);

impl ScratchGuard {
    fn take() -> Self {
        let mut s = COPY_SCRATCH
            .try_with(|c| c.replace(CopyScratch::new()))
            .unwrap_or_else(|_| CopyScratch::new());
        s.reset();
        ScratchGuard(s)
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let mut s = std::mem::replace(&mut self.0, CopyScratch::new());
        s.reset();
        let _ = COPY_SCRATCH.try_with(|c| c.set(s));
    }
}

/// The reverse map follows a copy of `count` slots `from` → `to` (both
/// runs' shards held): `s.effects` gets the view cache index's ops, in slot
/// order, and `s.named` the textures named for the first time.
fn copy_sharded_into(
    shards: &mut [Option<RevGuard>; REV_SHARDS],
    to: u32,
    from: u32,
    count: u32,
    s: &mut CopyScratch,
) {
    s.sources.clear();
    for i in 0..count {
        let src = from + i;
        if !rev_maybe_present(src) {
            continue;
        }
        if let Some(n) = shards[rev_shard_of(src)]
            .as_deref()
            .expect("source shard locked")
            .by_slot
            .named(&src)
        {
            s.sources.push((i, n));
        }
    }
    let mut next_src = s.sources.drain(..).peekable();
    for i in 0..count {
        let dst = to + i;
        if next_src.peek().is_some_and(|&(si, _)| si == i) {
            let (_, n) = next_src.next().unwrap();
            let sh = shards[rev_shard_of(dst)]
                .as_deref_mut()
                .expect("dest shard locked");
            s.effects.push(match n.image {
                Some(image) => IndexOp::Note(image, dst, image_kind(n.unordered)),
                None => IndexOp::Clear(dst),
            });
            let (key, id) = (n.key, n.texture_id);
            if sh.set(dst, n) {
                s.named.push((key, id));
            }
        } else if rev_maybe_present(dst) {
            let sh = shards[rev_shard_of(dst)]
                .as_deref_mut()
                .expect("dest shard locked");
            if sh.remove(dst).is_some() {
                s.effects.push(IndexOp::Clear(dst));
            }
        }
    }
}

fn image_kind(unordered: bool) -> NullKind {
    if unordered {
        NullKind::StorageImage
    } else {
        NullKind::SampledImage
    }
}

fn is_image_kind(k: NullKind) -> bool {
    matches!(k, NullKind::SampledImage | NullKind::StorageImage)
}

/// vk-fix-slot-audit's fixes, each switched off by a test that shows the bug
/// it fixes (the old behaviour first, then the fixed one, in one process:
/// the vk tests run one at a time in their child).
#[cfg(test)]
static UNFIXED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
/// [`copy_views`]: checked notes and the retire check after the stores.
const FIX_COPY: usize = 0;
/// [`leave_image`]: the index let go of under the shard lock, entry or not.
const FIX_LEAVE: usize = 1;

#[inline(always)]
fn fixed(which: usize) -> bool {
    #[cfg(test)]
    if UNFIXED[which].load(Relaxed) {
        return false;
    }
    let _ = which;
    true
}

/// A slot that held an image is written with something that is not one:
/// the reverse map and the view cache's index let go of it. Before the new
/// descriptor is stored (a repoint cannot write an image over it after), and
/// only for a slot whose kind says it held one.
fn leave_image(b: &Backend, slot: u32, before: Option<NullKind>) {
    // vk-desc-sync-opt (uProf 1737: `Rev::remove` IPC 0.48): a slot of an
    // image kind with no reverse-map entry and no view-index entry (a null
    // image view, an acceleration structure, a view naming no texture)
    // takes no shard lock and no probe. The caller read `before` with
    // `Acquire` from the kind `name_texture_slot` published after its
    // `Rev::set`, so an entry made by that write has its bit seen here.
    if !before.is_some_and(is_image_kind) {
        return;
    }
    if !fixed(FIX_LEAVE) {
        // Before vk-fix-slot-audit (tests only).
        if rev_maybe_present(slot) {
            let removed = rev_slot(slot).remove(slot);
            if removed.is_some_and(|n| n.image.is_some()) {
                b.views.slot_cleared(slot);
            }
        }
        return;
    }
    // vk-fix-slot-audit: the view index is let go of whether or not the
    // reverse map has an entry (`Rev::set` drops the slots of a key's other
    // texture from the map only, so such a slot stayed in the index, and the
    // image's retire later nulled whatever the slot held then: a buffer's
    // descriptor in binding 0, and its pin). `maybe_noted` is the index's
    // own lock-free filter.
    if !rev_maybe_present(slot) && !b.views.maybe_noted(slot) {
        return;
    }
    // vk-fix-slot-audit: both under the slot's shard lock. An image writer
    // (`texture_view_fast`, `tex_xlat_apply`, `repoint`, `copy_views`) notes
    // and stores under that lock; a clear outside it could land between its
    // note and its store and leave the slot holding the image with no index
    // entry, which the image's retire then never nulls (DEVICE_LOST on the
    // destroyed image, run playtest-house-20261209). Ours runs whole before
    // or after the writer's; the null our caller stores next clears binding 2
    // (`was_image`) or loses to the writer's store, which is in the index.
    let mut t = st_now();
    let mut rev = rev_slot(slot);
    t = st(S_LV_LOCK, t);
    rev.remove(slot);
    t = st(S_LV_REMOVE, t);
    b.views.slot_cleared(slot);
    st(S_LV_CLEARED, t);
}

/// [`leave_image`] of `slots` (V3, true Architecture A's pre-pass: each
/// held a plain image; in slot order): as one `leave_image` a slot, but each
/// reverse-map shard's lock is taken once for its run of slots (a page is one
/// shard: `REV_PAGE_SHIFT`), and the view index let go of under it in one
/// hold of each index shard ([`victory_vk::desc::ViewCache::slots_cleared`]).
fn leave_images(b: &Backend, slots: &[u32]) {
    if !fixed(FIX_LEAVE) {
        for &s in slots {
            leave_image(b, s, Some(NullKind::SampledImage));
        }
        return;
    }
    let mut at = 0usize;
    let mut run: Vec<u32> = Vec::new();
    while at < slots.len() {
        let shard = rev_shard_of(slots[at]);
        let mut end = at + 1;
        while end < slots.len() && rev_shard_of(slots[end]) == shard {
            end += 1;
        }
        // `leave_image`'s lock-free filter, slot by slot.
        run.clear();
        run.extend(
            slots[at..end]
                .iter()
                .copied()
                .filter(|&s| rev_maybe_present(s) || b.views.maybe_noted(s)),
        );
        at = end;
        let Some(&first) = run.first() else { continue };
        let mut rev = rev_slot(first);
        for &s in &run {
            rev.remove(s);
        }
        b.views.slots_cleared(&run);
        drop(rev);
    }
}

// ---- texture views -------------------------------------------------------

/// Placed R9G9B9E5 shader views resolved to the texture the title writes
/// in their memory ([`texture_source`]), since launch.
pub(crate) static ALIAS_READS: AtomicU64 = AtomicU64::new(0);

/// The texture a view record names: its key, description and title address.
struct Source {
    key: TexKey,
    desc: victory_decode::texture::Desc,
    address: u64,
}

/// The ten words of a texture view's description (none: the resource's own).
fn view_words(view: &View) -> Option<[u32; 10]> {
    match view {
        View::Shader(_, d) | View::Unordered(_, _, d) => *d,
        View::Placed(_, _, d) => d[..10].try_into().ok(),
        _ => None,
    }
}

/// The resource `view` is of and how `vk_tex` keys it (the resource, as the
/// recorder will: [`vk_tex::TexKey::Resource`](crate::vk_tex)). A placed view
/// names its memory and description: the resource made for that memory
/// (`resource::texture_at`, made on first use as the D3D12 host does).
fn texture_source(view: &View) -> Option<Source> {
    let resource = match view {
        View::Shader(r, _) | View::Unordered(r, _, _) if *r != 0 => *r,
        View::Placed(unordered, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // A view at a handle of the engine hooks names the handle's
            // texture (`vk_tex::mips`), never memory at the handle.
            if crate::vk_tex::mips::is_handle(address) {
                return Some(Source {
                    key: TexKey::Handle(address),
                    desc: crate::vk_tex::mips::plain_of(resource),
                    address,
                });
            }
            let placed = crate::resource::texture_at(address, resource)?;
            // Run 1227: a shader view placed as R9G9B9E5 over a texture the
            // title writes (the packed sky and probe light) reads that
            // texture's image, cast by the view (`look`), not an image of
            // its own that nothing writes. `VICTORY_ALIAS_CAST=0`: off.
            match (!unordered)
                .then(|| crate::resource::rgb9e5_alias(placed))
                .flatten()
            {
                Some(held) => {
                    ALIAS_READS.fetch_add(1, Relaxed);
                    held.get() as usize
                }
                None => placed as usize,
            }
        }
        _ => return None,
    };
    let (data, description) = crate::resource::texture_memory(resource as This)?;
    let at = data as u64;
    Some(Source {
        key: if crate::vk_tex::mips::is_handle(at) {
            TexKey::Handle(at)
        } else {
            TexKey::Resource(resource)
        },
        desc: description.plain(),
        address: data as u64,
    })
}

/// The vk texture a texture view names, if it has been made.
/// The PC format number a view names (0: none, or a view without words).
pub(crate) fn view_format_of(view: &View) -> u32 {
    view_words(view).map_or(0, |w| victory_decode::format::pc_format(w[0]))
}

pub(crate) fn texture_of(view: &View) -> Option<std::sync::Arc<crate::vk_tex::VkTexture>> {
    let s = texture_source(view)?;
    crate::vk_tex::global().lookup(&s.key)
}

/// What writing a texture slot came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fill {
    /// The image's descriptor.
    Image(vk::Image),
    /// No texture could be made: a null.
    Pending,
    /// The texture cannot show the record: a null.
    Unsupported,
}

/// Logs the first few views a texture cannot show.
fn say_unsupported(why: &str) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            why,
            "vk: a texture view the texture cannot show (logged for the first 16)"
        );
    }
}

/// Main 12-04 (runs 1272-1275: 16 views refused, TemporalResolve takes its
/// depth-0 early-out): each distinct refused view (reason, texture format,
/// usage, kind, view words), with a texture id, the first 64.
fn say_unsupported_of(
    why: &str,
    t: &VkTexture,
    desc: &tex::TextureDesc,
    unordered: bool,
    view: &View,
) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let words = view_words(view);
    let key = format!(
        "{why} {} {:?} {unordered} {:?}",
        desc.dxgi,
        desc.usage,
        words.map(|w| w[0])
    );
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() >= 64 || g.contains(&key) {
        return;
    }
    g.push(key);
    drop(g);
    tracing::warn!(
        why,
        id = t.id(),
        dxgi = desc.dxgi,
        usage = ?desc.usage,
        extent = ?desc.extent,
        unordered,
        words = ?words,
        "vk: a refused view (distinct, first 64)"
    );
}

/// A null of `kind` into `slot`, which names no image now.
fn null_slot(b: &Backend, slot: u32, kind: NullKind, old: &mut Option<Range>) {
    match b.heap.write_null(slot, kind) {
        Ok(o) => *old = o,
        Err(e) => refused(&e),
    }
    b.views.slot_cleared(slot);
}

/// Run 1120: the intro movie (Bink 2) came out a solid YUV green, its planes
/// all zero. Video planes are one- or two-channel 8-bit textures (R8, R8G8);
/// the first 32 such textures written into a slot are logged with their
/// title memory, so the memory class they sit in is known (vk-mem WP-M20).
fn say_plane(slot: u32, t: &VkTexture, texture: &victory_vk::tex::Texture) {
    use std::sync::atomic::AtomicU32;
    let plane = matches!(
        texture.format,
        vk::Format::R8_UNORM | vk::Format::R8G8_UNORM | vk::Format::R8_UINT | vk::Format::R8G8_UINT
    );
    if !plane || texture.desc.extent.width < 64 {
        return;
    }
    // From frame `VICTORY_VK_PLANE_LOG_FROM_FRAME` (default 65: run 1121's 32
    // lines all came before the movie, which starts after frame 64).
    static FROM: OnceLock<u64> = OnceLock::new();
    let from = *FROM.get_or_init(|| {
        std::env::var("VICTORY_VK_PLANE_LOG_FROM_FRAME")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(65)
    });
    let frame = crate::frame::current();
    if frame < from {
        return;
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) >= 32 {
        return;
    }
    let e = texture.desc.extent;
    let [draws, clears, copies] = crate::vklist::flip::writes_of(u64::from(t.texture_id().0));
    tracing::info!(
        frame,
        slot,
        id = t.texture_id().0,
        usage = ?texture.desc.usage,
        draws,
        clears,
        copies,
        key = ?t.key(),
        format = ?texture.format,
        size = format_args!("{}x{}", e.width, e.height),
        mips = texture.desc.mips,
        source = format_args!("{:#x}", texture.desc.source.as_ref().map_or(0, |s| s.address)),
        tiling = texture.desc.source.as_ref().map_or(0, |s| s.tiling),
        "vk: a video-plane-like texture in a slot (first 32)"
    );
}

/// One texture in words (the r1l picture log): id, format, size, mips,
/// source and its class, and the draws, clears and copies into it.
pub(crate) fn texture_text(t: &VkTexture) -> String {
    let ti = t.texture();
    let e = ti.desc.extent;
    let id = u64::from(t.texture_id().0);
    let [d, c, cp] = crate::vklist::flip::writes_of(id);
    format!(
        "texture {id} {:?} {}x{} mips {} source {:#x} {:?} draws/clears/copies {d}/{c}/{cp}",
        ti.format,
        e.width,
        e.height,
        ti.desc.mips,
        ti.desc.source.as_ref().map_or(0, |s| s.address),
        t.source_class(),
    )
}

/// What view-heap slot `slot` holds, in words (the r1l picture log), the
/// source address of its texture (0: none) and the texture if it lives.
pub(crate) fn slot_text(slot: u32) -> (String, u64, Option<std::sync::Arc<VkTexture>>) {
    let named = rev_slot(slot)
        .by_slot
        .get(&slot)
        .map(|n| (n.key, n.texture_id, n.unordered, n.image));
    let Some((key, id, unordered, slot_image)) = named else {
        return match kind_at(slot) {
            Some(k) => (format!("{slot}: {k:?}"), 0, None),
            None => (format!("{slot}: never written"), 0, None),
        };
    };
    let rw = if unordered { "UAV" } else { "SRV" };
    let null = if slot_image.is_some() {
        ""
    } else {
        " (slot holds a null)"
    };
    let t = u32::try_from(id)
        .ok()
        .filter(|&i| i != 0)
        .and_then(|i| crate::vk_tex::global().by_id(victory_mem::TextureId(i)));
    match t {
        Some(t) => {
            let at = t.texture().desc.source.as_ref().map_or(0, |s| s.address);
            // r1p (run 1133: t1703 holds the picture, the composite that
            // samples it gives black): the image the slot's descriptor names
            // against the texture's image now.
            let now = t.texture().image;
            let image = match slot_image {
                Some(i) if i == now => format!(" image {:#x}", vk::Handle::as_raw(i)),
                Some(i) => format!(
                    " image {:#x} NOT the texture's image now {:#x}",
                    vk::Handle::as_raw(i),
                    vk::Handle::as_raw(now)
                ),
                None => String::new(),
            };
            (
                format!("{slot}: {rw} {}{image}{null}", texture_text(&t)),
                at,
                Some(t),
            )
        }
        None => (
            format!("{slot}: {rw} key {key:?} texture {id} (not live){null}"),
            0,
            None,
        ),
    }
}

/// The slot `slot` of the view heap shows `view` of texture `t` (none: no
/// texture): its image descriptor, noted in the view cache's index first, or
/// a null of the view's kind. `old` gets the title range the slot named
/// before (a buffer's: the caller unpins it). The caller holds the reverse
/// map and the texture alive.
fn fill(
    b: &Backend,
    slot: u32,
    view: &View,
    unordered: bool,
    t: Option<&VkTexture>,
    old: &mut Option<Range>,
) -> Fill {
    fill_young(b, slot, view, unordered, t, old, Young::Write, &mut false)
}

/// Texture writes with no texture ([`Fill::Pending`]) over a slot that
/// showed an image, since the last 10 s line ([`take_live_to_null`]).
static LIVE_TO_NULL: AtomicU64 = AtomicU64::new(0);

/// [`LIVE_TO_NULL`] taken (and zeroed), for the 10 s line.
pub(crate) fn take_live_to_null() -> u64 {
    LIVE_TO_NULL.swap(0, Relaxed)
}

/// W40-1: [`LIVE_TO_NULL`] of the title's writes, by what the slot named:
/// the same mip handle (its texture went), another handle or none (a slot
/// reused, or a handle's first write), or no mip handle at all.
static LIVE_TO_NULL_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const LTN_SAME_TEX: usize = 0;
const LTN_REUSE_OR_FIRST: usize = 1;
const LTN_NON_MIP: usize = 2;

/// [`LIVE_TO_NULL_SPLIT`] taken (and zeroed): same_tex, reuse_or_first,
/// non_mip.
pub(crate) fn take_live_to_null_split() -> [u64; 3] {
    std::array::from_fn(|i| LIVE_TO_NULL_SPLIT[i].swap(0, Relaxed))
}

/// [`fill`]; vk-w20a: `young` says what to do when the view to write is
/// young ([`Young`]); `deferred` is set when it was not written (the caller
/// queues the key's adopt).
#[allow(clippy::too_many_arguments)]
fn fill_young(
    b: &Backend,
    slot: u32,
    view: &View,
    unordered: bool,
    t: Option<&VkTexture>,
    old: &mut Option<Range>,
    young: Young,
    deferred: &mut bool,
) -> Fill {
    let kind = image_kind(unordered);
    let Some(t) = t else {
        // A slot that showed an image becomes a null (a mip handle with no
        // texture yet was the one-frame black of promotions: `mips::succeed`).
        if b.views.slot_image(slot).is_some() {
            LIVE_TO_NULL.fetch_add(1, Relaxed);
        }
        null_slot(b, slot, kind, old);
        return Fill::Pending;
    };
    // WP-M17: a texture a slot names is about to be used (the pressure
    // eviction's last-use stamp; lock-free, nothing with residency off).
    crate::vk_tex::note_use(t.texture_id(), crate::frame::current() as u32);
    let mut texture = t.texture();
    // Main 12-04: an unordered view of a depth texture names its colour
    // twin (`vk_tex::twin`).
    if unordered && let Some(tw) = t.twin() {
        let format = view_words(view).map_or(0, |w| victory_decode::format::pc_format(w[0]));
        match tw.for_view(format) {
            Some((img, _)) => texture = img.clone(),
            None => {
                crate::vk_tex::twin::TWIN_COUNTS[3].fetch_add(1, Relaxed);
            }
        }
    }
    say_plane(slot, t, &texture);
    let looked = match look(view_words(view).as_ref(), unordered, &texture.desc)
        .and_then(|l| resident(l, texture.first_level))
    {
        Ok(l) => l,
        Err(why) => {
            say_unsupported(why);
            say_unsupported_of(why, t, &texture.desc, unordered, view);
            null_slot(b, slot, kind, old);
            return Fill::Unsupported;
        }
    };
    // (The frame stamp only ages ring views out; an image's is not one.)
    let want = looked.view_desc(texture.image);
    let born = match b.views.get_born(&b.dev, &want, 0) {
        Ok(born) => born,
        Err(e) => {
            refused(&e);
            null_slot(b, slot, kind, old);
            return Fill::Unsupported;
        }
    };
    let mut bytes = born.bytes;
    // vk-w20a: a young view is not written where a list in flight may read
    // it ([`Young`]).
    if young != Young::Write && b.views.is_young(born.serial) {
        let shown = b.views.slot_image(slot).filter(|&(_, k)| k == kind);
        match young {
            Young::TitleLive => {
                if let Some((img, _)) = shown {
                    *deferred = true;
                    w20a_count(W20A_FILL_TITLE_DEFERRED);
                    return Fill::Image(img);
                }
            }
            Young::Repoint => {
                *deferred = true;
                match b.views.safe_alternative(&want) {
                    // The image's newest safe view of this shape: written
                    // below as the view (another level range for a frame).
                    Some((_, alt)) => {
                        w20a_count(W20A_FILL_ALT);
                        bytes = alt;
                    }
                    None => {
                        w20a_count(W20A_FILL_KEPT);
                        return match shown {
                            Some((img, _)) => Fill::Image(img),
                            // Whatever it holds is no live view (a null).
                            None => Fill::Pending,
                        };
                    }
                }
            }
            Young::Write => {}
        }
    }
    // The index first: a slot that named another image moves, so that image's
    // forget cannot null what is stored next.
    b.views.note_slot(texture.image, slot, kind);
    match b.heap.write_image(slot, &bytes) {
        Ok(o) => {
            *old = o;
            Fill::Image(texture.image)
        }
        Err(e) => {
            refused(&e);
            null_slot(b, slot, kind, old);
            Fill::Unsupported
        }
    }
}

/// Whether `prev` and `cur` name the same live title texture for `w20a`
/// young-view deferral (including `Handle(old) -> Handle(new)` mip promotions
/// linked by `mips::succeed`, where the title rewrites a live descriptor slot
/// in flight from `old` to `new`).
#[inline]
fn same_texture_key(prev: TexKey, cur: TexKey) -> bool {
    prev == cur
        || matches!(
            (prev, cur),
            (TexKey::Handle(old), TexKey::Handle(new))
                if crate::vk_tex::mips::is_predecessor(old, new)
        )
}

/// Writes the image descriptor of the texture `view` names (a shader view, or
/// an unordered one if `unordered`) into `slot` and notes the slot with
/// `ViewCache::note_slot`; the reverse map keeps the slot under the texture's
/// key. True if it wrote the descriptor. Otherwise it left a null of the
/// slot's kind: counted as pending when no texture could be made (the map
/// keeps the slot, and the next [`repoint`] of the key fills it), as
/// unsupported when the texture cannot show the record. `out` gets what was
/// written when XLAT-2 can keep it ([`TexXlat`]: an image descriptor of a
/// resource's texture, made on the pre-resolved path, no twin).
fn texture_view_fast(
    b: &Backend,
    slot: u32,
    view: &View,
    unordered: bool,
    had_title: bool,
    out: Option<&mut Option<TexXlat>>,
) -> bool {
    slot_audit::start();
    let mut ts = st_now();
    let w20a = w20a_on();
    let source = texture_source(view);
    ts = st(S_TV_SOURCE, ts);
    // The texture, made on first use, with no lock of ours held.
    let texture = source.as_ref().and_then(|s| {
        crate::vk_tex::register();
        let table = crate::vk_tex::global();
        table
            .lookup(&s.key)
            .or_else(|| table.get_or_create(s.key, &s.desc, s.address).ok())
    });
    ts = st(S_TV_TEXTURE, ts);
    // T2.1b: the texture's swap count, read before its image (a swap in
    // between keeps an old count with the new image: never a hit).
    let swaps = texture.as_deref().map_or(0, |t| t.swap_gen());
    let mut twinned = false;
    // Wave 8: pre-resolve the image view + descriptor bytes (sharded RwLock
    // read in `b.views.get`) and stamp `note_use` BEFORE acquiring the global
    // `rev()` mutex. Under `rev()`, we verify `t.texture().image == pre_image`
    // (99.999% hit) and only fall back to `fill()` if a concurrent residency
    // swap replaced the image in between.
    let pre = texture.as_deref().map(|t| {
        crate::vk_tex::note_use(t.texture_id(), crate::frame::current() as u32);
        let mut tex = t.texture();
        let base_img = tex.image;
        if unordered && let Some(tw) = t.twin() {
            twinned = true;
            let format = view_words(view).map_or(0, |w| victory_decode::format::pc_format(w[0]));
            match tw.for_view(format) {
                Some((img, _)) => tex = img.clone(),
                None => {
                    crate::vk_tex::twin::TWIN_COUNTS[3].fetch_add(1, Relaxed);
                }
            }
        }
        say_plane(slot, t, &tex);
        let res = match look(view_words(view).as_ref(), unordered, &tex.desc)
            .and_then(|l| resident(l, tex.first_level))
        {
            Ok(l) => match b.views.get_born(&b.dev, &l.view_desc(tex.image), 0) {
                // vk-w20a: young, not only made by this call (a view another
                // writer made a moment ago comes back as a hit).
                Ok(born) => Ok((
                    tex.image,
                    born.bytes,
                    born.made,
                    born.made || (w20a && b.views.is_young(born.serial)),
                    born.serial,
                )),
                Err(e) => {
                    refused(&e);
                    Err(())
                }
            },
            Err(why) => {
                say_unsupported(why);
                say_unsupported_of(why, t, &tex.desc, unordered, view);
                Err(())
            }
        };
        (base_img, res)
    });
    ts = st(S_TV_PRE, ts);
    let mut old = None;
    // The image, descriptor and birth serial written on the pre-resolved path.
    let mut wrote: Option<(vk::Image, victory_vk::desc::DescBytes, u64)> = None;
    // vk-w16b: the write was left for a gated re-point (see below).
    let mut deferred = false;
    let (filled, slot_named, prev_tex_id) = {
        let mut rev = rev_slot(slot);
        let prev_tex_id = rev
            .by_slot
            .get(&slot)
            .map(|n| n.texture_id)
            .filter(|&id| id != 0);
        // vk-repoint-res-cut: the key's bucket is held in this shard before
        // the texture's image is read below ([`KEY_SHARDS`]).
        let held = match (&texture, &source) {
            (Some(_), Some(s)) => rev.hold(&s.key),
            _ => None,
        };
        let filled = match (&texture, &pre) {
            // vk-fix-slot-audit: the swap count too, not only the handle: two
            // swaps between the pre-resolve and here can bring back the old
            // image's handle on a new image (the old one destroyed), and the
            // pre-resolved bytes are then a destroyed view's descriptor.
            (Some(t), Some((base_img, res)))
                if t.swap_gen() == swaps && t.current_image() == *base_img =>
            {
                let kind = image_kind(unordered);
                // vk-w20a: the slot's reverse-map entry names this key (and
                // kind), and the live view the slot shows (the view index).
                // (Only for a young view: the common write pays nothing.)
                let shown = match res {
                    Ok((_, _, _, true, _))
                        if w20a
                            && source.as_ref().is_some_and(|s| {
                                rev.by_slot.get(&slot).is_some_and(|n| {
                                    same_texture_key(n.key, s.key) && n.unordered == unordered
                                })
                            }) =>
                    {
                        b.views.slot_image(slot).filter(|&(_, k)| k == kind)
                    }
                    _ => None,
                };
                match res {
                    // vk-w20a: a young view (made now or a moment ago, by
                    // anyone) over a slot that shows a live view of this key
                    // (this image, or another image of it): the slot keeps
                    // the view it shows, the key's adopt writes the new one
                    // once the lists in flight now are done.
                    Ok((img, _, made, true, _)) if w20a && shown.is_some() => {
                        let shown_img = shown.map_or(*img, |(i, _)| i);
                        deferred = true;
                        SYNC_FRESH_DEFERRED.fetch_add(1, Relaxed);
                        if !*made {
                            w20a_count(W20A_TITLE_DEFERRED);
                        }
                        if shown_img != *img {
                            w20a_count(W20A_TITLE_OTHER_IMAGE);
                        }
                        Fill::Image(shown_img)
                    }
                    // vk-w16b (run 2066: ~250 a second, after the mips
                    // worker's re-points were gated): the title rewrote a slot
                    // that shows a view of this same image (the same key and
                    // kind: a streamed texture's mip range, `rewrite_view`)
                    // with a view made just now. Lists in flight may read the
                    // slot, and a view made after they were submitted can be
                    // read through its texture-header index's previous header
                    // ([`prepare_views`]). The slot keeps the view it shows
                    // (alive while the image is: the same image, noted under
                    // it), the reverse map takes the new record, and the key
                    // is re-pointed once the lists in flight are done
                    // (`vk_tex::queue_adopt`): a lag of a frame or so, of a
                    // view of the same image.
                    Ok((img, _, true, _, _))
                        if crate::vk_tex::swap_views_first_on()
                            && source.as_ref().is_some_and(|s| {
                                rev.by_slot.get(&slot).is_some_and(|n| {
                                    n.key == s.key
                                        && n.unordered == unordered
                                        && n.image == Some(*img)
                                })
                            })
                            // The view index still lists the slot under the
                            // image: no retire has taken it (the map keeps a
                            // retired image's entry, and a later image can
                            // have its handle), so the slot holds a live view
                            // of it, not a retire's null.
                            && b.views.slot_image(slot) == Some((*img, kind)) =>
                    {
                        deferred = true;
                        SYNC_FRESH_DEFERRED.fetch_add(1, Relaxed);
                        Fill::Image(*img)
                    }
                    Ok((img, bytes, made, young, serial)) => {
                        // vk-w20a: a young view into a slot that shows no live
                        // view of this key (a null, another key's view): the
                        // title's own order (no list in flight reads a slot
                        // the title gives another texture). Counted.
                        if w20a && *young {
                            w20a_count(W20A_TITLE_WRITTEN);
                        }
                        // vk-w16b: the title rewrote a slot that showed this
                        // key's texture (another image of it) with a view made
                        // just now: counted, not gated.
                        if *made
                            && let Some(s) = &source
                            && rev
                                .by_slot
                                .get(&slot)
                                .is_some_and(|n| n.key == s.key && n.image.is_some())
                        {
                            SYNC_FRESH_LIVE.fetch_add(1, Relaxed);
                        }
                        // Wave H6c: skip redundant `ViewCache::note_slot` lock
                        // when this slot already holds the same live base image.
                        let already_noted = !twinned
                            && source.as_ref().is_some_and(|s| {
                                rev.by_slot.get(&slot).is_some_and(|n| {
                                    n.key == s.key
                                        && n.image == Some(*img)
                                        && n.unordered == unordered
                                        && n.texture_id == t.id()
                                })
                            })
                            && b.views.is_occupied(slot);
                        if !already_noted {
                            b.views.note_slot(*img, slot, kind);
                        } else {
                            debug_assert_eq!(b.views.slot_image(slot), Some((*img, kind)));
                        }
                        let written = {
                            let _defer = image_defer();
                            b.heap.write_image_fast(slot, bytes, had_title)
                        };
                        match written {
                            Ok(o) => {
                                old = o;
                                wrote = Some((*img, *bytes, *serial));
                                Fill::Image(*img)
                            }
                            Err(e) => {
                                refused(&e);
                                null_slot(b, slot, kind, &mut old);
                                Fill::Unsupported
                            }
                        }
                    }
                    Err(()) => {
                        null_slot(b, slot, kind, &mut old);
                        Fill::Unsupported
                    }
                }
            }
            // A swap between the pre-resolve and here (or no texture): the
            // current image, as before. vk-w20a: a young view over a live
            // view of this key waits for the adopt, as above.
            _ => {
                let same_key = w20a
                    && source.as_ref().is_some_and(|s| {
                        rev.by_slot.get(&slot).is_some_and(|n| {
                            same_texture_key(n.key, s.key) && n.unordered == unordered
                        })
                    });
                let young = if same_key {
                    Young::TitleLive
                } else {
                    Young::Write
                };
                // W40-1: a slot that showed an image becomes a null
                // ([`LIVE_TO_NULL`]): split by what it named before.
                if texture.is_none() && b.views.slot_image(slot).is_some() {
                    let key = source.as_ref().map(|s| s.key);
                    let class = match key {
                        Some(k @ TexKey::Handle(_)) => {
                            if rev.by_slot.get(&slot).is_some_and(|n| n.key == k) {
                                LTN_SAME_TEX
                            } else {
                                LTN_REUSE_OR_FIRST
                            }
                        }
                        _ => LTN_NON_MIP,
                    };
                    LIVE_TO_NULL_SPLIT[class].fetch_add(1, Relaxed);
                }
                fill_young(
                    b,
                    slot,
                    view,
                    unordered,
                    texture.as_deref(),
                    &mut old,
                    young,
                    &mut deferred,
                )
            }
        };
        let texture_id = texture.as_ref().map_or(0, |t| t.id());
        let slot_named = name_texture_slot(
            &mut rev,
            slot,
            source.as_ref().map(|s| s.key),
            view,
            unordered,
            texture_id,
            filled,
        );
        rev.unhold(held);
        (filled, slot_named, prev_tex_id)
    };
    ts = st(S_TV_LOCKED, ts);
    finish_texture_slot(
        b,
        slot,
        source.as_ref().map(|s| s.key),
        texture.as_ref(),
        filled,
        slot_named,
        old,
    );
    // vk-w16b: the deferred write lands with the key's gated re-point.
    // Hold the previously shown `TexImage` alive until `adopt_step` completes
    // `repoint` so `retire_image` cannot null the slot in between.
    if deferred && let (Some(s), Some(t)) = (source.as_ref(), texture.as_ref()) {
        let keep = prev_tex_id
            .and_then(|id| u32::try_from(id).ok())
            .and_then(|id| crate::vk_tex::global().by_id(victory_mem::TextureId(id)))
            .map(|old_t| old_t.texture());
        if !crate::vk_tex::queue_adopt_keep(s.key, t, keep) {
            repoint(s.key, t);
        }
    }
    st(S_TV_FINISH, ts);
    // vk-w20a: a young view is not kept for XLAT-2 (its hits write without
    // this function's checks); the next write of the record after the view
    // is safe keeps it.
    let wrote = match wrote {
        Some((_, _, serial)) if w20a && b.views.is_young(serial) => {
            w20a_count(W20A_XLAT_REFUSED);
            None
        }
        w => w,
    };
    if let (Some(out), Some((image, bytes, _)), Some(t), Some(s), false) =
        (out, wrote, texture.as_deref(), source.as_ref(), twinned)
    {
        let is_placed = matches!(view, View::Placed(..));
        if is_placed || matches!(view, View::Shader(..) | View::Unordered(..)) {
            if let Some((resource, is_handle)) = match s.key {
                TexKey::Resource(r) => Some((r, false)),
                TexKey::Handle(a) => Some((a as usize, true)),
                _ => None,
            } {
                *out = Some(TexXlat {
                    resource,
                    texture_id: t.id(),
                    swaps,
                    image,
                    bytes,
                    unordered,
                    is_handle,
                    is_placed,
                });
            }
        }
    }
    matches!(filled, Fill::Image(_))
}

/// What [`name_texture_slot`] leaves for after the reverse map's lock: the
/// key and texture a slot named first (WP-M28's `on_named`), whether slots
/// waiting for the texture are filled now, and whether the shard is pruned.
struct SlotNamed {
    named: Option<(TexKey, u64)>,
    adopt: bool,
    need_prune: bool,
}

/// The reverse map's side of a texture view written into `slot` (`filled`,
/// against texture `texture_id`, 0: none) for `view` of `key` (none: the view
/// names no texture), under the slot's shard `rev`: the slot is kept under
/// the key, and the slot's kind published while the lock is held (so a
/// concurrent non-image `write_view` of this slot cannot see
/// `was_image == false` and leave a live descriptor in binding 2,
/// `heap.image`). The full path and XLAT-2's texture hits both come here.
fn name_texture_slot(
    rev: &mut Rev,
    slot: u32,
    key: Option<TexKey>,
    view: &View,
    unordered: bool,
    texture_id: u64,
    filled: Fill,
) -> SlotNamed {
    let mut named = None;
    match key {
        Some(key) => {
            if rev.set(
                slot,
                Named::new(
                    key,
                    view.clone(),
                    unordered,
                    texture_id,
                    match filled {
                        Fill::Image(i) => Some(i),
                        _ => None,
                    },
                ),
            ) {
                named = Some((key, texture_id));
            }
        }
        None => {
            rev.remove(slot);
        }
    }
    if let Some(meta) = table(false).slots.get(slot as usize) {
        meta.kind.store(
            code(image_kind(unordered)),
            std::sync::atomic::Ordering::Release,
        );
    }
    // Slots of this texture that waited for it are filled now.
    let adopt = matches!(filled, Fill::Image(_)) && key.is_some_and(|k| rev.has_pending(&k));
    if rev.prune_at == 0 {
        rev.prune_at = 512;
    }
    let need_prune = rev.by_slot.len() >= rev.prune_at;
    SlotNamed {
        named,
        adopt,
        need_prune,
    }
}

/// A texture view's write, after the reverse map's lock is let go: the
/// first naming (WP-M28: the texture may be stale, no slot named it until
/// this write), the unpin of the title range the slot held, the counts, the
/// slots that waited for the texture, the shard's prune.
fn finish_texture_slot(
    b: &Backend,
    slot: u32,
    key: Option<TexKey>,
    texture: Option<&std::sync::Arc<VkTexture>>,
    filled: Fill,
    s: SlotNamed,
    old: Option<Range>,
) {
    if let Some((key, id)) = s.named {
        crate::vk_tex::on_named(key, id);
    }
    if let Some(o) = old {
        slot_unpin(b, o);
    }
    match filled {
        Fill::Image(_) => count_tex(T_VIEWS, 1),
        Fill::Pending => count(TEXTURES_PENDING, 1),
        Fill::Unsupported => count_tex(T_UNSUPPORTED, 1),
    }
    // T3.1: view-table entries that waited for this texture.
    if bindless::on()
        && matches!(filled, Fill::Image(_))
        && let (Some(k), Some(t)) = (key, texture)
    {
        bindless::texture_filled(k, t);
    }
    // vk-fix-slot-audit: queued and re-pointed once lists in flight that
    // read the waiting slots are done (`vk_tex::queue_adopt`); at once when
    // that is off.
    if s.adopt
        && let (Some(k), Some(t)) = (key, texture)
        && !crate::vk_tex::queue_adopt(k, t)
    {
        repoint(k, t);
    }
    if s.need_prune {
        prune_shard(rev_shard_of(slot));
    }
}

/// vk-fix-slot-audit (runs 1846-1850, house-pan device losses): makes, ahead
/// of a [`repoint`] of `key` onto `image` (`desc`, finest level held
/// `first_level`), every view that repoint will write into the slots naming
/// the key now. Returns how many it made now (0: each was made before, or no
/// slot names the key).
///
/// Why: on NVIDIA an image descriptor is an index into the driver's texture
/// header pool, and an index is reused once its view is destroyed. A view
/// made *after* a list was submitted is not seen by that list: when the list
/// reads a slot that a re-point has just given the new view's index, it may
/// read the index's previous header, that of a view destroyed long ago,
/// which names an image whose arena block may be freed by then (1850: the
/// indices of a block's images, destroyed 30-57 s before, reused by one
/// burst of swaps' new views 1-3 s before the loss; the faulting address in
/// one of those images). A re-point that waits until everything submitted
/// before its views were made has finished writes only views every list in
/// flight can see (`vk_tex`'s `finish_swaps`).
pub(crate) fn prepare_views(
    key: TexKey,
    image: vk::Image,
    desc: &tex::TextureDesc,
    first_level: u32,
    twinned: bool,
) -> usize {
    let Some(b) = active() else { return 0 };
    let mut wanted: Vec<(View, bool)> = Vec::new();
    {
        let Some(shards) = lock_key_shards(key_ref_bucket(&key)) else {
            return 0;
        };
        for rev in shards.iter().flatten() {
            for slot in rev.slots_of(&key) {
                if let Some(n) = rev.by_slot.named(&slot) {
                    // An unordered view of a depth texture names its twin's
                    // image, which a swap does not change.
                    if n.unordered && twinned {
                        continue;
                    }
                    let unordered = n.unordered;
                    wanted.push((n.view, unordered));
                }
            }
        }
    }
    let mut descs: Vec<ViewDesc> = wanted
        .iter()
        .filter_map(|(v, unordered)| {
            look(view_words(v).as_ref(), *unordered, desc)
                .and_then(|l| resident(l, first_level))
                .ok()
                .map(|l| l.view_desc(image))
        })
        .collect();
    descs.sort_unstable_by_key(|d| {
        use std::hash::{Hash, Hasher};
        let mut h = victory_mem::fxhash::FxHasher::default();
        d.hash(&mut h);
        h.finish()
    });
    descs.dedup();
    let mut made = 0;
    // vk-w20a: views another writer made a moment ago are as new as ours:
    // the caller's gate must come after them too.
    let mut young = 0;
    let w20a = w20a_on();
    for d in &descs {
        match b.views.get_born(&b.dev, d, 0) {
            Ok(born) if born.made => made += 1,
            Ok(born) if w20a && b.views.is_young(born.serial) => young += 1,
            _ => {}
        }
    }
    if made > 0 {
        PREPARED_VIEWS.fetch_add(made as u64, Relaxed);
    }
    made + young
}

/// Views [`prepare_views`] made ahead of a re-point.
pub(crate) static PREPARED_VIEWS: AtomicU64 = AtomicU64::new(0);

/// vk-w16b (diagnostic): title view writes (the sync) into a slot that
/// already showed the same key's texture, with a view the write made just
/// now: the title's own in-place rewrites (e.g. a streamed texture's mip
/// range, `vk_tex::mips::front::rewrite_view`). Not gated (the title's
/// order stands); what is left of the hazard [`prepare_views`] closes for
/// our re-points.
pub(crate) static SYNC_FRESH_LIVE: AtomicU64 = AtomicU64::new(0);

/// vk-w16b: title view writes of a view made just now into a slot that shows
/// a view of the same image, left for the key's gated re-point (the slot
/// keeps its view until the lists in flight are done).
pub(crate) static SYNC_FRESH_DEFERRED: AtomicU64 = AtomicU64::new(0);

// ---- vk-w20a: young views ----------------------------------------------
//
// Run 2081 (on Wave 16B) still lost the device the same way: a 4 MiB arena
// block read 9 s after it was freed, through a texture header that a slot's
// new view had inherited. The rule the earlier waves enforce for the paths
// they named ("a view made after a list was submitted is not written into a
// slot that list reads", `prepare_views`) is enforced here for every writer
// of a live slot, by what a view *is*, not by who made it:
//
// - A view is young from its birth (`ViewCache::serial_now` / `Born::serial`)
//   until a gate read after it (`TexCard::submitted`, which notes the serial
//   first: [`w20a_gate_read`]) is reached ([`w20a_reached`]). Wave 16B keyed
//   its title deferral on "this call made the view": a view another thread
//   (or `prepare_views` of an adopt, or the mips worker) had made a moment
//   before came back as a hit and went straight into a live slot.
// - The title's own writes ([`texture_view_fast`], XLAT-2's
//   [`tex_xlat_apply`], the swap-raced `fill`) of a young view into a slot
//   that shows a live view of the same key keep the shown view and leave the
//   new one to the key's gated adopt (as Wave 16B did for made views of the
//   same image).
// - Slot copies ([`copy_views`]) of a young view's descriptor over a slot
//   that shows the same image leave that destination for the adopt.
// - Re-points (`repoint` -> `fill`) never write a young view: they write the
//   image's newest safe view of the same shape (`ViewCache::safe_alternative`:
//   another level range for a frame), or keep what the slot shows, and queue
//   the key's adopt.
// `VICTORY_VK_W20A_TIC_SAFE=0` restores 55c2d2507 (Wave 16B's rule).

/// `[title_young_deferred, title_young_other_image, title_young_written,
/// xlat_young_not_kept, copy_young_deferred, fill_young_alt, fill_young_kept,
/// fill_young_title_deferred, repoint_requeued, gate_pairs_reached]`.
pub(crate) static W20A_COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const W20A_TITLE_DEFERRED: usize = 0;
const W20A_TITLE_OTHER_IMAGE: usize = 1;
const W20A_TITLE_WRITTEN: usize = 2;
const W20A_XLAT_REFUSED: usize = 3;
const W20A_COPY_DEFERRED: usize = 4;
const W20A_FILL_ALT: usize = 5;
const W20A_FILL_KEPT: usize = 6;
const W20A_FILL_TITLE_DEFERRED: usize = 7;
const W20A_REPOINT_REQUEUED: usize = 8;
const W20A_PAIRS_REACHED: usize = 9;

#[inline]
fn w20a_count(i: usize) {
    W20A_COUNTS[i].fetch_add(1, Relaxed);
}

/// Whether vk-w20a's rule is on (and views first, which its deferrals use).
#[inline]
pub(crate) fn w20a_on() -> bool {
    victory_vk::desc::cache::w20a_on() && crate::vk_tex::swap_views_first_on()
}

/// Gates read and not reached yet: (the latest birth serial before the read,
/// the epoch read).
struct W20aGates {
    pairs: Vec<(u64, victory_mem::GpuEpoch)>,
    last_push: Option<std::time::Instant>,
}

static W20A_GATES: Mutex<W20aGates> = Mutex::new(W20aGates {
    pairs: Vec::new(),
    last_push: None,
});

/// At most this many gates kept (a full list takes no more until one is
/// reached: later views stay young a little longer).
const W20A_MAX_PAIRS: usize = 64;

fn w20a_gates() -> MutexGuard<'static, W20aGates> {
    W20A_GATES.lock().unwrap_or_else(|e| e.into_inner())
}

/// vk-w20a: a gate read. `read` is the submitter's `submitted()`; the view
/// cache's birth serial is read first, so once the epoch is reached every
/// view up to that serial is safe.
pub(crate) fn w20a_gate_read(
    read: impl FnOnce() -> victory_mem::GpuEpoch,
) -> victory_mem::GpuEpoch {
    let Some(b) = active().filter(|_| w20a_on()) else {
        return read();
    };
    let cut = b.views.serial_now();
    let e = read();
    if cut > b.views.safe_serial() {
        let mut g = w20a_gates();
        let full = g.pairs.len() >= W20A_MAX_PAIRS;
        match g.pairs.iter_mut().find(|(_, pe)| *pe == e) {
            Some(p) => p.0 = p.0.max(cut),
            None if !full => g.pairs.push((cut, e)),
            None => {}
        }
        g.last_push = Some(std::time::Instant::now());
    }
    e
}

/// vk-w20a: every queue has reached `e`: the gates it covers make their
/// views safe.
pub(crate) fn w20a_reached(e: victory_mem::GpuEpoch) {
    let Some(b) = active().filter(|_| w20a_on()) else {
        return;
    };
    let best = {
        let mut g = w20a_gates();
        if g.pairs.is_empty() {
            return;
        }
        let mut best = 0u64;
        g.pairs.retain(|(s, pe)| {
            if pe.passed(&e) {
                best = best.max(*s);
                false
            } else {
                true
            }
        });
        best
    };
    if best > 0 {
        W20A_COUNTS[W20A_PAIRS_REACHED].fetch_add(1, Relaxed);
        b.views.mark_safe(best);
    }
}

/// vk-w20a: the adopt step's tick: the oldest gate checked, and a new one
/// read when views are young and none was read in the last millisecond.
pub(crate) fn w20a_tick(
    read: impl FnOnce() -> victory_mem::GpuEpoch,
    reached: impl Fn(victory_mem::GpuEpoch) -> bool,
) {
    let Some(b) = active().filter(|_| w20a_on()) else {
        return;
    };
    if !b.views.any_young() {
        return;
    }
    let (oldest, stale) = {
        let g = w20a_gates();
        (
            g.pairs.first().map(|p| p.1),
            g.last_push
                .is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(1)),
        )
    };
    if let Some(e) = oldest
        && reached(e)
    {
        w20a_reached(e);
    }
    if stale {
        w20a_gate_read(read);
    }
}

/// vk-w20a: the periodic line (with the views-first one).
pub(crate) fn w20a_log(reason: &str) {
    let c = |i: usize| W20A_COUNTS[i].load(Relaxed);
    let (serial, safe, pairs) = match active() {
        Some(b) => (
            b.views.serial_now(),
            b.views.safe_serial(),
            w20a_gates().pairs.len(),
        ),
        None => (0, 0, 0),
    };
    tracing::info!(
        reason,
        on = w20a_on(),
        title_young_deferred = c(W20A_TITLE_DEFERRED),
        title_young_other_image = c(W20A_TITLE_OTHER_IMAGE),
        title_young_written = c(W20A_TITLE_WRITTEN),
        xlat_young_not_kept = c(W20A_XLAT_REFUSED),
        copy_young_deferred = c(W20A_COPY_DEFERRED),
        fill_young_alt = c(W20A_FILL_ALT),
        fill_young_kept = c(W20A_FILL_KEPT),
        fill_young_title_deferred = c(W20A_FILL_TITLE_DEFERRED),
        repoint_requeued = c(W20A_REPOINT_REQUEUED),
        gates_reached = c(W20A_PAIRS_REACHED),
        gates_waiting = pairs,
        views_born = serial,
        views_young = serial.saturating_sub(safe),
        w23a_on = victory_vk::desc::cache::w23a_on(),
        w23a_dying_refused = victory_vk::desc::cache::W23A_REFUSED.load(Relaxed),
        w23a_orphans = victory_vk::desc::cache::W23A_ORPHANS.load(Relaxed),
        w24a_on = victory_vk::desc::tic_flush::carrier_on(),
        w24a_prelude_dispatches = victory_vk::desc::tic_flush::CARRIER_FLUSHES.load(Relaxed),
        w24a_prelude_skipped = victory_vk::desc::tic_flush::CARRIER_SKIPPED.load(Relaxed),
        w24a_prelude_no_pipeline = victory_vk::desc::tic_flush::CARRIER_NO_PIPE.load(Relaxed),
        w24a_grave_on = victory_vk::desc::grave::on(),
        "vk w20a young views (VICTORY_VK_W20A_TIC_SAFE): never written over a live slot lists in flight read"
    );
    {
        use victory_vk::desc::tic_hold as h;
        tracing::info!(
            reason,
            on = h::on(),
            held_now = h::HELD_NOW.load(Relaxed),
            held_mb = h::HELD_MB_NOW.load(Relaxed),
            held_mb_high = h::HELD_MB_HIGH.load(Relaxed),
            freed_reused = h::RELEASED_REUSED.load(Relaxed),
            freed_aged = h::RELEASED_AGED.load(Relaxed),
            freed_forced = h::RELEASED_FORCED.load(Relaxed),
            tic_reuses = h::REUSES.load(Relaxed),
            tics_tracked = h::TICS_NOW.load(Relaxed),
            w35 = %h::w35_report(),
            w35_idle_ticks = victory_vk::mem::image_arena::IDLE_TICKS.load(Relaxed),
            w35_idle_busy = victory_vk::mem::image_arena::IDLE_BUSY.load(Relaxed),
            "vk w24a texture-header hold (VICTORY_VK_W24A_TIC_HOLD): image memory kept until its views' headers are reused"
        );
    }
}

/// vk-w20a: what `fill` does with a young view.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Young {
    /// Writes it (the old rule).
    Write,
    /// A title write: keeps the view the slot shows when it shows a live
    /// view (the caller checked the slot names the same key).
    TitleLive,
    /// A re-point: never writes it.
    Repoint,
}

/// The texture of `key` is now `t` (WP-20b's grow and shrink: the same
/// texture on another image; also a texture made after slots named it): every
/// slot that names the key is decoded again against `t.texture()`. For each,
/// the view cache's index moves to the new image first, so that
/// `forget_image` of the old one finds none of them, and then the new
/// descriptor is stored. A no-op for a key no slot names. The caller keeps `t`
/// alive; it takes no lock but the reverse map's.
pub(crate) fn repoint(key: TexKey, t: &VkTexture) {
    let Some(b) = active() else { return };
    // V4: the card's image entries of the key, before the reverse map.
    arch_a::img::repoint(key, t);
    // T3.1: the view table's entries of the key go to their other bank
    // (none of them is in the reverse map), before the caller retires the
    // old image.
    if bindless::on() {
        bindless::repoint(key, t);
    }
    let mut old = Vec::new();
    let mut rewritten = 0u64;
    let mut moved = false;
    let w20a = w20a_on();
    let mut requeue = false;
    // Hold every reverse-map shard that may name the key at once, in
    // canonical order, so a concurrent `copy_slots(to, from)` cannot copy an
    // old descriptor from a higher shard into a lower shard that `repoint`
    // already visited (runs 1319/1320/1323/1463 `VK_ERROR_DEVICE_LOST` on
    // freed ImageArena blocks). vk-repoint-res-cut: only the shards of the
    // key's bucket ([`KEY_SHARDS`]: the swap's new image is stored, so the
    // fence there orders it before the read); was all 64.
    let Some(mut all_shards) = lock_key_shards(key_ref_bucket(&key)) else {
        return;
    };
    for rev in all_shards.iter_mut().flatten() {
        let slots = rev.slots_of(&key);
        if slots.is_empty() {
            continue;
        }
        if let Some(ent) = rev.by_key.get_mut(&key) {
            if ent.id != t.id() {
                moved = true;
            }
            ent.id = t.id();
        }
        for slot in slots {
            let Some(n) = rev.by_slot.named(&slot) else {
                continue;
            };
            let mut o = None;
            // vk-w20a: never a young view ([`Young::Repoint`]).
            let mut kept = false;
            let filled = fill_young(
                b,
                slot,
                &n.view,
                n.unordered,
                Some(t),
                &mut o,
                if w20a { Young::Repoint } else { Young::Write },
                &mut kept,
            );
            requeue |= kept;
            old.extend(o);
            rev.set(
                slot,
                n.showing(
                    t.id(),
                    match filled {
                        Fill::Image(i) => Some(i),
                        _ => None,
                    },
                ),
            );
            match filled {
                Fill::Image(_) => count_tex(T_VIEWS, 1),
                _ => count_tex(T_UNSUPPORTED, 1),
            }
            rewritten += 1;
        }
    }
    drop(all_shards);
    // vk-w20a: a slot that waits for a young view: the key's adopt writes it
    // once a gate read after the view is reached (the texture of the key,
    // if it is still `t`).
    if requeue {
        w20a_count(W20A_REPOINT_REQUEUED);
        if let Some(arc) = crate::vk_tex::global()
            .lookup(&key)
            .filter(|a| a.id() == t.id())
        {
            crate::vk_tex::queue_adopt(key, &arc);
        }
    }
    if rewritten == 0 {
        return;
    }
    // WP-M28: after the reverse map's lock.
    if moved {
        crate::vk_tex::on_named(key, t.id());
    }
    for o in old {
        slot_unpin(b, o);
    }
    count_tex(T_REPOINTS, 1);
    count_tex(T_REPOINTED, rewritten);
    arch_a::count_repoints(rewritten);
}

/// WP-M25 (read only; the card-budget audit's question "does any heap slot
/// still name this texture?"): for each `(key, texture id)`, the number of
/// slots that name it now (0: none). One lock per shard for the whole slice.
pub(crate) fn slots_naming(keys: &[(TexKey, u64)]) -> Vec<u32> {
    let mut totals = vec![0u32; keys.len()];
    // T3.1: entries of the view table name textures too (no slot does).
    if bindless::on() {
        bindless::naming(keys, &mut totals);
    }
    // V4: the card's image entries name textures too.
    arch_a::img::naming(keys, &mut totals);
    // A key in no bucket of `KEY_REFS` is in no shard: 0 without a lookup.
    let asked: Vec<usize> = (0..keys.len())
        .filter(|&i| {
            KEY_REFS[key_ref_bucket(&keys[i].0)].load(std::sync::atomic::Ordering::Acquire) != 0
        })
        .collect();
    if asked.is_empty() {
        return totals;
    }
    // Many keys (the audit asks about every superseded texture: ~200k in run
    // 1624, which was 64 shards x 200k lookups): each shard's `by_key` is
    // copied once under its lock and matched against the keys outside it.
    if asked.len() > SLOTS_NAMING_SNAPSHOT_MIN {
        let mut want: victory_mem::fxhash::FxHashMap<TexKey, Vec<usize>> = Default::default();
        want.reserve(asked.len());
        for &i in &asked {
            want.entry(keys[i].0).or_default().push(i);
        }
        let mut snap: Vec<(TexKey, u64, u32)> = Vec::new();
        for s in rev_shards() {
            snap.clear();
            {
                let rev = s.read().unwrap_or_else(|e| e.into_inner());
                snap.extend(
                    rev.by_key
                        .iter()
                        .map(|(k, e)| (*k, e.id, e.slots.len() as u32)),
                );
            }
            for &(k, eid, n) in &snap {
                if let Some(at) = want.get(&k) {
                    for &i in at {
                        if eid == 0 || eid == keys[i].1 {
                            totals[i] += n;
                        }
                    }
                }
            }
        }
        return totals;
    }
    for s in rev_shards() {
        let rev = s.read().unwrap_or_else(|e| e.into_inner());
        for &i in &asked {
            let (key, id) = &keys[i];
            totals[i] += rev
                .by_key
                .get(key)
                .filter(|e| e.id == 0 || e.id == *id)
                .map_or(0, |e| e.slots.len() as u32);
        }
    }
    totals
}

/// [`slots_naming`] snapshots each shard's key map above this many keys.
const SLOTS_NAMING_SNAPSHOT_MIN: usize = 2048;

/// The texture of `key` was released (`Drop for Resource`, step 3 of
/// [`crate::vk_tex::Textures::release`]): its slots leave the reverse map at
/// once, so a texture made later under the same key (the resource object's
/// address is reused) never adopts them, and a swap's `repoint` of the key
/// finds nothing. Every dropped slot is ALSO nulled in `b.heap` and removed
/// from `b.views`'s index while holding all reverse-map shards so a concurrent
/// `copy_views` cannot copy a dying image's descriptor into another slot
/// between `forget_key` and `tex::retire` (runs 1463-1465 `DEVICE_LOST`).
pub(crate) fn forget_key(key: TexKey) {
    // V4: the card's image entries of the key die first.
    arch_a::img::forget_key(key);
    // vk-repoint-res-cut: the shards of the key's bucket ([`KEY_SHARDS`]),
    // all held at once as before (was all 64).
    let Some(mut all_shards) = lock_key_shards(key_ref_bucket(&key)) else {
        return;
    };
    let b = active();
    let mut dropped = 0usize;
    let mut unpin = Vec::new();
    for rev in all_shards.iter_mut().flatten() {
        let slots = rev.drop_key_slots(&key);
        dropped += slots.len();
        if let Some(b) = b {
            for (slot, unordered) in slots {
                if let Ok(Some(old)) = b.heap.write_null(slot, image_kind(unordered)) {
                    unpin.push(old);
                }
                b.views.slot_cleared(slot);
            }
        }
    }
    drop(all_shards);
    if let Some(b) = b {
        for r in unpin {
            slot_unpin(b, r);
        }
    }
    count_tex(T_PRUNED, dropped as u64);
}

/// W40-1: [`forget_key`] of `old`, a mip handle the title's texture moved
/// away from to `new` (`mips::succeed`), whose texture is `t`: each slot
/// that still names `old` is written against `t` and kept under `new`
/// instead of nulled. A `late_view` class moves its view only at the
/// release (`front::swap_levels`), so the title's slots can still name the
/// old handle when it goes (run 2340: the one-frame nulls of
/// `live_to_null`). As [`repoint`] for each slot (no young view written,
/// the key's adopt queued for one that waits), under the shards of `old`'s
/// bucket; `new`'s bucket is held in each before its texture is looked at
/// ([`KEY_SHARDS`]). If `new` no longer has `t` (released meanwhile: its own
/// `forget_key` may have run), the slots are nulled as `forget_key` does.
/// Returns the slots handed on and the slots nulled.
pub(crate) fn forget_key_to(old: TexKey, new: TexKey, t: &std::sync::Arc<VkTexture>) -> (u64, u64) {
    // V4: the card's image entries of `old` first.
    arch_a::img::forget_key_to(old, new, t);
    let Some(mut all_shards) = lock_key_shards(key_ref_bucket(&old)) else {
        return (0, 0);
    };
    let b = active();
    let w20a = w20a_on();
    let table = crate::vk_tex::global();
    let (mut handed, mut nulled) = (0u64, 0u64);
    let (mut requeue, mut first) = (false, false);
    let mut unpin = Vec::new();
    for rev in all_shards.iter_mut().flatten() {
        let slots = rev.slots_of(&old);
        if slots.is_empty() {
            continue;
        }
        let named: Vec<(u32, Named)> = slots
            .iter()
            .filter_map(|&s| rev.by_slot.named(&s).map(|n| (s, n)))
            .collect();
        rev.drop_key_slots(&old);
        let held = rev.hold(&new);
        let live = table.lookup(&new).is_some_and(|a| a.id() == t.id());
        for (slot, n) in named {
            let Some(b) = b else {
                nulled += 1;
                continue;
            };
            if !live {
                if let Ok(Some(o)) = b.heap.write_null(slot, image_kind(n.unordered)) {
                    unpin.push(o);
                }
                b.views.slot_cleared(slot);
                nulled += 1;
                continue;
            }
            let mut o = None;
            let mut kept = false;
            let filled = fill_young(
                b,
                slot,
                &n.view,
                n.unordered,
                Some(t),
                &mut o,
                if w20a { Young::Repoint } else { Young::Write },
                &mut kept,
            );
            requeue |= kept;
            unpin.extend(o);
            first |= rev.set(
                slot,
                Named::new(
                    new,
                    n.view.clone(),
                    n.unordered,
                    t.id(),
                    match filled {
                        Fill::Image(i) => Some(i),
                        _ => None,
                    },
                ),
            );
            match filled {
                Fill::Image(_) => count_tex(T_VIEWS, 1),
                _ => count_tex(T_UNSUPPORTED, 1),
            }
            handed += 1;
        }
        rev.unhold(held);
    }
    drop(all_shards);
    if requeue {
        w20a_count(W20A_REPOINT_REQUEUED);
        if let Some(arc) = table.lookup(&new).filter(|a| a.id() == t.id()) {
            crate::vk_tex::queue_adopt(new, &arc);
        }
    }
    // WP-M28: after the reverse map's lock.
    if first {
        crate::vk_tex::on_named(new, t.id());
    }
    if let Some(b) = b {
        for r in unpin {
            slot_unpin(b, r);
        }
    }
    count_tex(T_PRUNED, nulled);
    (handed, nulled)
}

/// Sweeps one shard of the reverse map of slots of released textures.
fn prune_shard(shard: usize) {
    let s = &rev_shards()[shard];
    let keys: Vec<(TexKey, u64)> = s
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .by_key
        .iter()
        .filter(|(_, e)| e.id != 0)
        .map(|(k, e)| (*k, e.id))
        .collect();
    let table = crate::vk_tex::global();
    let dead: Vec<(TexKey, u64)> = keys
        .into_iter()
        .filter(|(k, id)| table.lookup(k).is_none_or(|t| t.id() != *id))
        .collect();
    let b = active();
    let mut unpin = Vec::new();
    let mut rev = s.write().unwrap_or_else(|e| e.into_inner());
    let mut dropped = 0;
    for (k, id) in dead {
        if rev.by_key.get(&k).is_some_and(|e| e.id == id) {
            let slots = rev.drop_key_slots(&k);
            dropped += slots.len();
            if let Some(b) = b {
                for (slot, unordered) in slots {
                    if let Ok(Some(old)) = b.heap.write_null(slot, image_kind(unordered)) {
                        unpin.push(old);
                    }
                    b.views.slot_cleared(slot);
                }
            }
        }
    }
    rev.prune_at = (rev.by_slot.len() * 2).max(512);
    drop(rev);
    if let Some(b) = b {
        for r in unpin {
            slot_unpin(b, r);
        }
    }
    count_tex(T_PRUNED, dropped as u64);
}

// ---- Stage 4A Phase 2: records on the card ------------------------------

/// A view record `view` (none: the record names no live view) of the view
/// heap's slot `index`.
/// Returns bucket index for `VIEW_SPLIT`: 0=cbv, 1=buf, 2=tex, 3=null/other.
fn write_view(
    b: &Backend,
    index: u32,
    view: Option<View>,
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> usize {
    write_view_out(b, index, view, snap, None, None)
}

/// [`write_view`], telling `out` the slot's whole outcome when it is a plain
/// buffer one ([`Xlat`]: a buffer descriptor, no pin, texel, BDA record or
/// acceleration structure), for the sync's translated-record cache, and
/// `tex_out` the same of a texture view ([`TexXlat`]).
fn write_view_out(
    b: &Backend,
    index: u32,
    view: Option<View>,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    out: Option<&mut Option<Xlat>>,
    tex_out: Option<&mut Option<TexXlat>>,
) -> usize {
    let mut ts = st_now();
    let mut tex_kept: Option<TexXlat> = None;
    // The descriptor written, when no title range was pinned for it (or,
    // with the wide apply, when one was).
    let mut plain_desc: Option<BufferDesc> = None;
    let keep_pinned = out.is_some() && xlat_wide_now();
    // Wave 11B: a typed view's storage and texel descriptors are kept too.
    let keep_texel = out.is_some() && xlat2_texel_on();
    let t = table(false);
    // `kinds` covers the title's slots only, so the null slot past them
    // (r1u) is never written here.
    let (Some(meta), true) = (t.slots.get(index as usize), index < b.heap.slots) else {
        count(REFUSED, 1);
        return 3;
    };
    let kind_cell = &meta.kind;
    let before_raw = kind_cell.load(std::sync::atomic::Ordering::Acquire);
    let before = kind_from(before_raw);
    let had_texel = before_raw & HAS_TEXEL != 0;
    let had_title = before_raw & HAS_TITLE != 0;
    let had_stride = before_raw & HAS_STRIDE != 0;
    let had_accel = before_raw & HAS_ACCEL != 0;
    let was_image = before.is_some_and(is_image_kind);
    // vk-xlat2-1200cyc: this slot's own image null (a buffer, a constant
    // or a null over an image) through the batch; dropped before a texture
    // view's or an acceleration structure's write (`texture_view_fast`
    // takes its own around the slot's store only: its fill, adopt and
    // repoint store at once). Only needed when `was_image` is true.
    let mut defer = if was_image { image_defer() } else { None };
    // r1v: binding 1 (the texel array) follows every write of the slot: a
    // typed view's texel descriptor, else a texel null.
    let texel_array = b.heap.has_texel_array();
    let mut texel: Option<BufferDesc> = None;
    let Some(view) = view else {
        // Not a view of ours (never written, or a view that went): the slot
        // reads a null of the kind it held; one that held nothing is left.
        if let Some(kind) = before {
            leave_image(b, index, before);
            ts = st(S_NL_LEAVE, ts);
            if had_accel {
                crate::vkrt::forget_slot(index);
            }
            if let Ok(old) = b.heap.write_null_fast(index, kind, was_image, had_title) {
                if let Some(old) = old {
                    slot_unpin(b, old);
                }
                count(NULLS, 1);
            }
            st(S_NL_WRITE, ts);
            if had_stride {
                b.strides.clear(index);
            }
            if texel_array && had_texel {
                let _ = b.heap.write_texel(&b.dev, index, None);
            }
            // Wave 8: mark slot cleared so subsequent non-view writes don't
            // re-run `leave_image` (sharded `rev` + `ViewCache::index` locks)
            // and `put_null` over and over.
            kind_cell.store(0, std::sync::atomic::Ordering::Release);
        }
        return 3;
    };
    let buffer_base =
        |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
    let planned = plan(&view, buffer_base);
    // The title address the descriptor translates (XLAT-2's span start).
    let title = match planned {
        Plan::Cbv { address, .. } | Plan::Buffer { address, .. } => address,
        _ => 0,
    };
    let bucket = match planned {
        Plan::Cbv { .. } => 0,
        Plan::Buffer { .. } => 1,
        Plan::Texture { .. } => 2,
        _ => 3,
    };
    // A slot that named an image and is to name something else lets go of
    // the image first (P3b), before the new descriptor is stored.
    if !matches!(planned, Plan::Texture { .. } | Plan::Sampler) {
        leave_image(b, index, before);
    }
    if had_accel && !matches!(planned, Plan::Accel(_)) {
        crate::vkrt::forget_slot(index);
    }
    ts = st(S_WV_PLAN, ts);
    // The kind the slot holds afterwards, its strides entry if it is a
    // buffer view, and whether it pinned a Class B title range.
    let mut has_accel = false;
    let (now, strides, now_has_title) = match planned {
        Plan::Cbv { address, size } => {
            let len = u64::from(size);
            let mut pinned = false;
            let wrote = len > 0
                && resolve_with(b, snap.as_deref_mut(), address, len).is_some_and(
                    |(card_addr, class)| {
                        let desc = BufferDesc::Cbv {
                            address: card_addr,
                            len,
                        };
                        let pin = (class == victory_mem::Class::Section)
                            .then_some(Range::new(address, len));
                        pinned = pin.is_some();
                        let ok = put_buffer_fast(b, index, &desc, pin, was_image, had_title);
                        // vk-desc-micro-opt: a pinned one is kept for the
                        // wide apply (its kind byte says it pins).
                        if ok && (!pinned || keep_pinned) {
                            plain_desc = Some(desc);
                        }
                        ok
                    },
                );
            if !wrote {
                pinned = false;
                put_null(b, index, NullKind::Uniform);
            }
            (NullKind::Uniform, None, pinned)
        }
        Plan::Buffer {
            address,
            len,
            shape,
            writable,
            stride,
        } => {
            // r1v: with the texel array a typed view is a storage descriptor
            // here (raw reads) and a texel one in binding 1 (typed reads).
            let both = texel_array && matches!(shape, Shape::Texel(_));
            let kind = if both {
                NullKind::Storage
            } else {
                buffer_kind(shape, writable)
            };
            let mut pinned = false;
            let wrote = len > 0
                && resolve_with(b, snap.as_deref_mut(), address, len).is_some_and(
                    |(card_addr, class)| {
                        let desc = match shape {
                            Shape::Texel(format) if both => {
                                texel = Some(BufferDesc::Texel {
                                    address: card_addr,
                                    len,
                                    format,
                                    writable,
                                });
                                BufferDesc::Storage {
                                    address: card_addr,
                                    len,
                                    writable,
                                }
                            }
                            Shape::Storage => BufferDesc::Storage {
                                address: card_addr,
                                len,
                                writable,
                            },
                            Shape::Texel(format) => BufferDesc::Texel {
                                address: card_addr,
                                len,
                                format,
                                writable,
                            },
                        };
                        let pin = (class == victory_mem::Class::Section)
                            .then_some(Range::new(address, len));
                        pinned = pin.is_some();
                        let ok = put_buffer_fast(b, index, &desc, pin, was_image, had_title);
                        // vk-desc-micro-opt: a pinned one is kept for the
                        // wide apply (its kind byte says it pins).
                        if ok && (!pinned || keep_pinned) {
                            plain_desc = Some(desc);
                        }
                        ok
                    },
                );
            if !wrote {
                pinned = false;
                texel = None;
                put_null(b, index, kind);
            }
            (kind, Some((stride, address)), pinned)
        }
        Plan::Texture { unordered } => {
            defer = None;
            // The image descriptor, or a null of the kind (counted).
            texture_view_fast(
                b,
                index,
                &view,
                unordered,
                had_title,
                tex_out.is_some().then_some(&mut tex_kept),
            );
            (image_kind(unordered), None, false)
        }
        Plan::Sampler => {
            // A sampler in the view heap: nothing a shader reads there.
            count(UNSUPPORTED, 1);
            return 3;
        }
        Plan::Null(kind) => {
            if let Ok(old) = b.heap.write_null_fast(index, kind, was_image, had_title) {
                if let Some(old) = old {
                    slot_unpin(b, old);
                }
                count(NULLS, 1);
            }
            (kind, None, false)
        }
        Plan::Accel(console_va) => {
            defer = None;
            // `VICTORY_VK_HW_RT=1`: the host structure built for the console
            // one (the empty one until it is; 0 with the manager off, a null
            // structure as before). The slot is written again at each build.
            let host_va = if crate::vkrt::requested() {
                has_accel = console_va != 0;
                crate::vkrt::tlas_for_slot(console_va, index)
            } else {
                0
            };
            let tag = if has_accel {
                crate::vkrt::accel_tag(console_va)
            } else {
                0
            };
            if let Ok(old) = b.heap.write_accel(&b.dev, index, host_va, tag) {
                if let Some(old) = old {
                    slot_unpin(b, old);
                }
                if ACCEL_VIEWS[0].fetch_add(1, Relaxed).is_power_of_two() {
                    tracing::info!(
                        written = ACCEL_VIEWS[0].load(Relaxed),
                        failed = ACCEL_VIEWS[1].load(Relaxed),
                        "vk: acceleration-structure views written as null ones (VICTORY_VK_NULL_ACCEL)"
                    );
                }
            } else {
                if has_accel {
                    crate::vkrt::forget_slot(index);
                    has_accel = false;
                }
                ACCEL_VIEWS[1].fetch_add(1, Relaxed);
                put_null(b, index, NullKind::SampledImage);
            }
            (NullKind::SampledImage, None, false)
        }
    };
    ts = st(S_WV_PUT, ts);
    drop(defer);
    let _tail = StEnd(S_WV_TAIL, ts);
    let has_texel = if texel_array && (texel.is_some() || had_texel) {
        let wrote = b.heap.write_texel(&b.dev, index, texel.as_ref()).is_ok();
        if wrote && texel.is_some() {
            count(TEXELS, 1);
            true
        } else {
            false
        }
    } else {
        false
    };
    let has_stride = match strides {
        Some((stride, address)) if is_buffer_view(now) => {
            b.strides.set(index, stride, address);
            true
        }
        _ => {
            if had_stride {
                b.strides.clear(index);
            }
            false
        }
    };
    let flags = (if has_texel { HAS_TEXEL } else { 0 })
        | (if now_has_title { HAS_TITLE } else { 0 })
        | (if has_stride { HAS_STRIDE } else { 0 })
        | (if has_accel { HAS_ACCEL } else { 0 });
    kind_cell.store(code(now) | flags, std::sync::atomic::Ordering::Release);
    // T2.1b: a texture view's outcome is whole when nothing but its image
    // descriptor is left in the slot (no texel, record, strides or title).
    if let (Some(tex_out), Some(x), 0) = (tex_out, tex_kept, flags)
        && bucket == 2
    {
        *tex_out = Some(x);
    }
    let pin_flag = if keep_pinned { HAS_TITLE } else { 0 };
    let kept = match (plain_desc, texel) {
        (Some(desc), None) if flags & !HAS_STRIDE == 0 => Some((desc, None)),
        (Some(desc), None) if keep_pinned && flags & !(HAS_STRIDE | HAS_TITLE) == 0 => {
            Some((desc, None))
        }
        // Wave 11B: a typed view whose texel descriptor went in, over the
        // storage one's range with its access ([`Xlat::texel_desc`]).
        (
            Some(
                desc @ BufferDesc::Storage {
                    address,
                    len,
                    writable,
                },
            ),
            Some(BufferDesc::Texel {
                address: ta,
                len: tl,
                format,
                writable: tw,
            }),
        ) if keep_texel
            && has_texel
            && (ta, tl, tw) == (address, len, writable)
            && flags & !(HAS_STRIDE | HAS_TEXEL | pin_flag) == 0 =>
        {
            Some((desc, Some(format)))
        }
        _ => None,
    };
    if let (Some(out), Some((desc, texel))) = (out, kept)
        && bucket <= 1
    {
        let (stride, address) = match strides {
            Some(s) if has_stride => s,
            _ => (0, 0),
        };
        *out = Some(Xlat {
            desc,
            raw: code(now) | flags,
            stride,
            address,
            title,
            texel,
        });
    }
    bucket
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
    // The runs are inside the heap (what `copy_slots` checks, and the tables'
    // size) or this is not ours to copy.
    // The title's slots only: the host heap's last slot is the null view
    // indices clamp to (r1u), never written.
    let slots = u64::from(b.heap.slots.min(TITLE_SLOTS));
    if u64::from(to) + u64::from(count_) > slots || u64::from(from) + u64::from(count_) > slots {
        return false;
    }
    // True Architecture A: a copy out of or into slots the card owns: the
    // destinations' records are staged as a page's are.
    if arch_a::on(b).is_some()
        && (b.heap.gpu_owned_any(from, count_) || b.heap.gpu_owned_any(to, count_))
        && arch_a::copy(b, dst_heap, to, dst, count_)
    {
        return true;
    }
    // B4: a source slot the card wrote has no CPU copy of its descriptor
    // (the shadow is stale): each destination decodes its record instead.
    // Before anything follows the copy (reverse map, records, kinds).
    if b.heap.gpu_owned_any(from, count_) {
        gpu::count_copy_fallback(count_);
        return false;
    }
    // P3b: when a slot of either run names an image, the reverse map and the
    // view cache's index follow the copy, and a repoint must not interleave
    // with it: only the touched shards are held across the copy (Wave 26).
    let t = table(false);
    let (n, first, second) = (count_ as usize, from as usize, to as usize);
    // Always lock the reverse-map shards covering `from` and `to` so a
    // concurrent `write_view` or `repoint` cannot race on `t.slots[..].kind`
    // and leave an untracked image descriptor in `to`.
    // vk-record-wave3 (`VICTORY_VK_REV_RW`): the shards that hold only
    // source slots are read here and nowhere written (`copy_sharded_into`
    // reads the sources' entries; every write below is to a destination
    // slot), so they are held for reading: every writer of a shard (a
    // `write_view`, a `repoint`, another copy into it) still waits for this
    // copy and this copy for it, while copies out of the same title table
    // no longer wait for each other. Off: every shard for writing, as before.
    let src_mask = rev_range_mask(first, n);
    let dst_mask = rev_range_mask(second, n);
    let shard_mask = src_mask | dst_mask;
    let (w_mask, r_mask) = if rev_rw_on() {
        (dst_mask, src_mask & !dst_mask)
    } else {
        (shard_mask, 0)
    };
    let mut texture_map = (shard_mask != 0).then(|| rev_masked_rw(w_mask, r_mask, dst_mask));
    // Update the reverse map and ViewCache index BEFORE copying descriptor
    // bytes in `b.heap`, so a concurrent `forget_image` cannot miss `to`
    // while `to` already holds the copied image descriptor.
    let mut scratch = ScratchGuard::take();
    let sc = &mut scratch.0;
    // Wave H1b: snapshot source `(kind, seen)` and scan source+dest flags once
    // under `texture_map` so `copy_slots_skip_fast_into` skips touching the 16–20 MiB
    // `titles`, `texel_shadow`, `image_shadow`, `accel_tags`, and `strides`
    // arrays whenever neither run carries that kind.
    let mut flags_or = 0u8;
    let mut any_image = false;
    sc.saved.reserve(n);
    for s in &t.slots[first..first + n] {
        let k = s.kind.load(std::sync::atomic::Ordering::Acquire);
        flags_or |= k;
        any_image |= matches!(k & 0x07, 1 | 2);
        sc.saved.push((k, s.seen.load(Relaxed)));
    }
    for s in &t.slots[second..second + n] {
        let k = s.kind.load(std::sync::atomic::Ordering::Acquire);
        flags_or |= k;
        any_image |= matches!(k & 0x07, 1 | 2);
    }
    // vk-w20a: destinations left as they are (a young view's descriptor over
    // a live view of the same image), and the keys whose adopts write them.
    let mut skip: Vec<u32> = Vec::new();
    let mut adopt_keys: Vec<TexKey> = Vec::new();
    let mut gen0 = 0u64;
    let mut had_effects = false;
    let mut any_noted_image = false;
    // Wave H7c: every entry in `rev.by_slot` publishes `kind & 0x07` as 1 or 2
    // under its shard lock, so when `!any_image` neither run has any image slot
    // in `rev` and we can skip `sc.noted.resize`, `take_gen`, `any_young`, and
    // `copy_sharded_into` completely.
    if any_image && let Some(shards) = texture_map.as_mut() {
        sc.noted.resize(n, None);
        // vk-fix-slot-audit: a retire running beside the copy ([`copy_retire_check`]).
        gen0 = b.views.take_gen();
        let w20a = w20a_on() && b.views.any_young();
        copy_sharded_into(shards, to, from, count_, sc);
        if !sc.effects.is_empty() {
            had_effects = true;
            any_image = true;
            let noted_image = &mut sc.noted;
            b.views.apply_copy_ops(
                fixed(FIX_COPY),
                w20a,
                &sc.effects,
                |slot, _image, _kind| {
                    if slot >= to && (slot - to) < count_ && copy_young(b, from + (slot - to), slot)
                    {
                        // The destination shows a live view of this image: it
                        // keeps it (its index entry is this image already), and
                        // the key's adopt writes the copied record's view once
                        // the lists in flight now are done (the reverse map took
                        // the record).
                        skip.push(slot - to);
                        if let Some(n) = shards[rev_shard_of(slot)]
                            .as_deref()
                            .and_then(|r| r.by_slot.get(&slot))
                        {
                            adopt_keys.push(n.key);
                        }
                        w20a_count(W20A_COPY_DEFERRED);
                        true
                    } else {
                        false
                    }
                },
                |slot, image, noted| {
                    if noted {
                        if slot >= to && (slot - to) < count_ {
                            noted_image[(slot - to) as usize] = Some(image);
                            any_noted_image = true;
                        }
                    } else {
                        copy_dying(slot, image);
                    }
                },
            );
            sc.effects.clear();
        }
    }
    if skip.len() > 1 {
        skip.sort_unstable();
    }
    let any_title = flags_or & HAS_TITLE != 0;
    let any_texel = flags_or & HAS_TEXEL != 0;
    let any_accel = flags_or & HAS_ACCEL != 0;
    let any_stride = flags_or & HAS_STRIDE != 0;
    let copy_flags = CopyFlags {
        any_title,
        any_texel,
        any_image,
        any_accel,
    };
    let wc = (count_ >= 4).then(|| b.heap.wc_batch_with(any_stride.then_some(&b.strides)));
    if b.heap
        .copy_slots_skip_fast_into(
            to,
            from,
            count_,
            &skip,
            copy_flags,
            false,
            &mut sc.pins,
            &mut sc.unpins,
        )
        .is_err()
    {
        return false;
    }
    let noted_image = &mut sc.noted;
    // Ensure no untracked image descriptor is ever propagated in binding 2
    // (`heap.image`): any destination slot that did not copy a live image
    // tracked in `rev` must hold the image null in binding 2.
    if any_image {
        for (i, img) in noted_image.iter().enumerate() {
            if img.is_none() {
                b.heap.clear_image_slot(to + i as u32);
            }
        }
    }
    if any_stride {
        b.strides.copy_slots(to, from, count_);
    }
    // Settle WC stores before `copy_retire_check` and before dropping
    // `texture_map` shards.
    drop(wc);
    if fixed(FIX_COPY) && any_noted_image {
        copy_retire_check(b, to, gen0, noted_image);
    }
    // The destinations whose image is gone (refused or dying) name none in
    // the reverse map either (it would note the image again on a copy).
    if had_effects && let Some(shards) = texture_map.as_mut() {
        drop_dead_images(shards, to, noted_image);
    }
    // Update the slots' kinds and last seen records while still holding the
    // reverse-map shards so a concurrent `write_view` cannot see a stale
    // `was_image == false` after `b.heap.copy_slots` wrote an image into `to`.
    let saved = &sc.saved;
    let mut touch_accel = any_accel;
    for (i, &(k, s)) in saved.iter().enumerate() {
        let slot_meta = &t.slots[second + i];
        let prev = slot_meta.kind.load(std::sync::atomic::Ordering::Acquire);
        if prev != k {
            slot_meta
                .kind
                .store(k, std::sync::atomic::Ordering::Release);
            if (k | prev) & HAS_ACCEL != 0 {
                touch_accel = true;
            }
        }
        slot_meta.seen.store(s, Relaxed);
    }
    drop(texture_map);
    // vk-w20a: the destinations left for their keys' adopts.
    if !adopt_keys.is_empty() {
        adopt_keys.sort_unstable_by_key(|k| {
            use std::hash::{Hash, Hasher};
            let mut h = victory_mem::fxhash::FxHasher::default();
            k.hash(&mut h);
            h.finish()
        });
        adopt_keys.dedup();
        let table = crate::vk_tex::global();
        for key in adopt_keys {
            if let Some(tex) = table.lookup(&key) {
                crate::vk_tex::queue_adopt(key, &tex);
            }
        }
    }
    if touch_accel {
        crate::vkrt::copy_slots(to, from, count_);
    }
    crate::vk_tex::sparse_dup::copy_stamps(to, from, count_);
    // The copies name their ranges again; what they replaced is let go of.
    // Wave H7b: `copy_slots_skip_fast_into` already skipped unchanged slots
    // and populated `sc.pins` / `sc.unpins` directly with zero allocations.
    // Arch A Step 2 (`VICTORY_VK_CREATE_TIME_PIN`): the views' creates hold
    // the pins; the copy's ranges are only counted (and with the verifier
    // asked whether they are pinned), with no pair cancelling.
    if crate::create_pin::on() {
        let n = sc.pins.len() + sc.unpins.len();
        if n != 0 {
            crate::create_pin::skipped(n as u32);
            if crate::create_pin::verify_on() {
                for &r in sc.pins.iter() {
                    crate::create_pin::verify(b, r);
                }
            }
        }
    } else if !sc.pins.is_empty() || !sc.unpins.is_empty() {
        cancel_pin_pairs(&mut sc.pins, &mut sc.unpins);
        for &r in sc.pins.iter() {
            b.engine.pin(r);
        }
        for &r in sc.unpins.iter() {
            b.engine.unpin(r);
        }
    }
    // WP-M28: the copy named these textures for the first time (the map's
    // lock is let go).
    for (key, id) in sc.named.drain(..) {
        crate::vk_tex::on_named(key, id);
    }
    count(COPIED_SLOTS, u64::from(count_));
    true
}

/// vk-w20a: whether the copy's source slot `src` holds a young view's
/// descriptor that differs from what `dst` holds (the same bytes are no
/// change).
fn copy_young(b: &Backend, src: u32, dst: u32) -> bool {
    let Some(s) = b.heap.slot_bytes(src) else {
        return false;
    };
    // (`slot_eq`: the full slot on a wide heap, not its first 16 bytes.)
    b.views.young_bytes(&s) && !b.heap.slot_eq(src, dst)
}

/// vk-fix-slot-audit: copies whose destination's image was being retired
/// (its note refused, or its slots taken while the copy ran): the
/// destination got the image null.
pub(crate) static COPY_DYING: AtomicU64 = AtomicU64::new(0);

/// Counts (and logs the first few of) the copies [`COPY_DYING`] counts.
fn copy_dying(slot: u32, image: vk::Image) {
    let n = COPY_DYING.fetch_add(1, Relaxed);
    if n < 8 {
        tracing::info!(
            slot,
            image = format_args!("{:#x}", vk::Handle::as_raw(image)),
            "vk: a slot copy named an image being retired: the destination gets the image null (vk-fix-slot-audit)"
        );
    }
}

/// [`copy_views`]'s check after its stores, for the destinations it noted
/// (`noted[i]`: the image `to + i` was noted under): when a retire took its
/// slots since `gen0` (`ViewCache::take_gen`), a destination whose image is
/// dying in its shard may have been nulled by that retire before the copy
/// stored the image's descriptor there; it gets the image null and leaves
/// the index (`noted[i]` becomes `None`). Unchanged generation: nothing to do
/// (a retire bumps it between its takes and its nulls, so its nulls cannot
/// have landed before the stores).
fn copy_retire_check(b: &Backend, to: u32, gen0: u64, noted: &mut [Option<vk::Image>]) {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if b.views.take_gen() == gen0 {
        return;
    }
    for (i, img) in noted.iter_mut().enumerate() {
        let Some(image) = *img else { continue };
        let dst = to + i as u32;
        if b.views.slot_dying(dst, image) {
            b.heap.clear_image_slot(dst);
            b.views.slot_cleared(dst);
            *img = None;
            copy_dying(dst, image);
        }
    }
}

/// After [`copy_retire_check`]: a destination of the run `to..` the copy
/// gave an image in the reverse map but not in the heap (`noted[i]` is
/// `None`) keeps its entry (the key, for a later repoint) with no image.
fn drop_dead_images(
    shards: &mut [Option<RevGuard>; REV_SHARDS],
    to: u32,
    noted: &[Option<vk::Image>],
) {
    for (i, img) in noted.iter().enumerate() {
        if img.is_some() {
            continue;
        }
        let dst = to + i as u32;
        let Some(rev) = shards[rev_shard_of(dst)].as_deref_mut() else {
            continue;
        };
        if let Some(n) = rev.by_slot.named(&dst).filter(|n| n.image.is_some()) {
            let id = n.texture_id;
            rev.set(dst, n.showing(id, None));
        }
    }
}

/// The null kind slot `index` of the view heap holds (tests, the r1l log).
pub(crate) fn kind_at(index: u32) -> Option<NullKind> {
    kind_from(table(false).slots.get(index as usize)?.kind.load(Relaxed))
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
    use ash::vk::Handle;
    use victory_vk::desc::heap::{ADDRESSES_AT, STRIDES_BYTES};

    const MIB: usize = 1 << 20;

    // ---- pure helpers (CPU) ----

    // vk-lead 12-02 (WP-20b follow-up): a view at a shrunk image (levels from `first` on): mips
    // shift down; a view of finer levels starts at the finest held; only-missing levels see the
    // finest held alone; an unordered view of a missing level is refused; unshrunk is unchanged.
    #[test]
    fn vk_cpu_views_of_a_shrunk_texture_start_at_its_first_held_level() {
        let l = |base_mip, mips, storage| Look {
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            components: [vk::ComponentSwizzle::IDENTITY; 4],
            base_mip,
            mips,
            base_layer: 0,
            layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            storage,
        };
        let at = |base, mips, storage, first| {
            resident(l(base, mips, storage), first).map(|r| (r.base_mip, r.mips))
        };
        // A 10-mip texture.
        assert_eq!(at(0, 10, false, 0), Ok((0, 10)), "not shrunk");
        assert_eq!(at(3, 7, false, 2), Ok((1, 7)), "shifted");
        assert_eq!(at(0, 10, false, 2), Ok((0, 8)), "from the finest held");
        assert_eq!(at(1, 2, false, 4), Ok((0, 1)), "only missing levels");
        assert_eq!(at(4, 1, true, 4), Ok((0, 1)), "unordered at a held level");
        assert!(at(1, 1, true, 4).is_err(), "unordered at a missing level");
    }

    // P3, vk-lead 12-02: the 13-word sampler description is D3D12's
    // D3D12_SAMPLER_DESC: 0x55 is the anisotropic filter, bit 7 a comparison
    // sampler.
    #[test]
    fn vk_cpu_records_that_name_no_view_say_why() {
        // r1s (run 1137): a title record the mirror leaves unwritten is named by why.
        let tag = crate::descriptor::VIEW_TAG;
        assert_eq!(no_view_why([0; 3]), Some("zero"));
        assert_eq!(no_view_why([0x1234_5678, 1, 2]), Some("not ours"));
        // An entry far past any made, generation 7: gone.
        assert_eq!(no_view_why([tag, 0x0FFF_FFFF, 7]), Some("gone entry"));
        // A placed view (kind 2) with a shape index no view registered.
        assert_eq!(
            no_view_why([tag, 0, (2 << 30) | 0x3FFF_FF00]),
            Some("unknown shape")
        );
        assert_eq!(no_view_why([tag, 0, 3 << 30]), Some("other kind"));
        // A constant (kind 1) always names a view.
        assert_eq!(no_view_why([tag, 0x1000, (1 << 30) | 0x100]), None);
        let mut r = [0u8; 32];
        r[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(unwritten_why(5, &r), "not ours");
        assert_eq!(unwritten_why(5, &r[..8]), "short");
    }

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
        // r1u (run 1142): by default a typed view is written as storage, the way
        // translated shaders read it (raw); texel with VICTORY_VK_TYPED_AS_RAW=0.
        let View::Placed(_, _, d) = &v else {
            unreachable!()
        };
        let words: &[u32; 10] = d[..10].try_into().unwrap();
        let base = u64::from(d[10]) | u64::from(d[11]) << 32;
        let Plan::Buffer { shape, len, .. } = buffer_plan_as(base, words, false, false) else {
            panic!("a typed buffer view is a buffer");
        };
        assert_eq!((shape, len), (Shape::Texel(Format::R32_SFLOAT), 256));
        let Plan::Buffer { shape, len, .. } = buffer_plan_as(base, words, false, true) else {
            panic!("a typed buffer view is a buffer");
        };
        assert_eq!((shape, len), (Shape::Storage, 256));
        let v = View::Placed(
            true,
            buffer_resource(0x1000),
            uav_words(0, 64, 0, 0, 41, at),
        );
        let View::Placed(_, _, d) = &v else {
            unreachable!()
        };
        let words: &[u32; 10] = d[..10].try_into().unwrap();
        assert!(matches!(
            buffer_plan_as(base, words, true, false),
            Plan::Buffer {
                shape: Shape::Texel(_),
                writable: true,
                ..
            }
        ));
        assert!(matches!(
            buffer_plan_as(base, words, true, true),
            Plan::Buffer {
                shape: Shape::Storage,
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

    // Run 1648 (XLAT-2 on, device lost on an invalid card read): the
    // address cache must follow the table, not the allocation it sits in.
    // A table whose mapping changed in the same allocation (as a freed
    // snapshot's memory coming back as a newer one) never answers from
    // what the older one cached.
    #[test]
    fn vk_cpu_addr_cache_follows_the_table_not_its_allocation() {
        use victory_mem::{ArenaId, Class, Home, Kind, Range, RangeTable};
        use victory_vk::addr::{AddrTable, ArenaVk};
        let title = 0x5_0000_0000u64;
        let ranges = |arena: Option<u32>| {
            let mut r = RangeTable::default();
            if let Some(id) = arena {
                r.insert(
                    Range::new(title, 0x10_0000),
                    Home {
                        class: Class::Section,
                        kind: Kind::CardOnly,
                        arena: ArenaId(id),
                        offset: 0,
                    },
                )
                .unwrap();
            }
            std::sync::Arc::new(r)
        };
        let obj = |n: u64| ArenaVk {
            buffer: vk::Buffer::from_raw(n),
            address: n << 32,
            size: 0x10_0000,
        };
        let mut t = AddrTable::new(ranges(Some(1)));
        t.add_arena(ArenaId(1), obj(1));
        t.add_arena(ArenaId(2), obj(2));
        let mut snap = std::sync::Arc::new(t);
        let at = std::sync::Arc::as_ptr(&snap);
        let first = resolve_cached(&snap, title + 0x100, 0x40);
        assert_eq!(first, Some((1 << 32 | 0x100, Class::Section)));
        // Cached: the same answer again.
        assert_eq!(
            resolve_cached(&snap, title + 0x200, 0x40).unwrap().0,
            1 << 32 | 0x200
        );
        // The home moves to arena 2 and arena 1 goes, in the same allocation.
        let t = std::sync::Arc::get_mut(&mut snap).unwrap();
        t.set_ranges(ranges(Some(2)));
        t.remove_arena(ArenaId(1)).unwrap();
        assert_eq!(std::sync::Arc::as_ptr(&snap), at, "same allocation");
        assert_eq!(
            resolve_cached(&snap, title + 0x100, 0x40),
            Some((2 << 32 | 0x100, Class::Section)),
            "never arena 1's address from the older table's entry"
        );
        // Unmapped (same allocation again): no translation at all.
        std::sync::Arc::get_mut(&mut snap)
            .unwrap()
            .set_ranges(ranges(None));
        assert_eq!(resolve_cached(&snap, title + 0x100, 0x40), None);
        // An arena's object replaced in place: the new object's address.
        let t = std::sync::Arc::get_mut(&mut snap).unwrap();
        t.set_ranges(ranges(Some(2)));
        assert_eq!(resolve_cached(&snap, title, 4).unwrap().0, 2 << 32);
        std::sync::Arc::get_mut(&mut snap)
            .unwrap()
            .add_arena(ArenaId(2), obj(3));
        assert_eq!(resolve_cached(&snap, title, 4).unwrap().0, 3 << 32);
    }

    // XLAT-2: every plain buffer outcome packs whole (round trip through the
    // cache), one with a strides address that isn't its title address is
    // refused, and the checker counts agreement and differences by kind.
    #[test]
    fn vk_cpu_xlat2_packs_translations_and_checks_them() {
        use xlat2::{At, DenseXlat, Pack};
        let title = 0x3_0000_1000u64;
        let all = [
            Xlat {
                desc: BufferDesc::Cbv {
                    address: 0xAB_0000,
                    len: 256,
                },
                raw: code(NullKind::Uniform),
                stride: 0,
                address: 0,
                title,
                texel: None,
            },
            Xlat {
                desc: BufferDesc::Storage {
                    address: 0xAC_0000,
                    len: 4096,
                    writable: true,
                },
                raw: code(NullKind::Storage) | HAS_STRIDE,
                stride: 16,
                address: title,
                title,
                texel: None,
            },
            Xlat {
                desc: BufferDesc::Texel {
                    address: 0xAD_0000,
                    len: 1024,
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    writable: false,
                },
                raw: code(NullKind::UniformTexel) | HAS_STRIDE,
                stride: 4,
                address: title,
                title,
                texel: None,
            },
            // Wave 11B: a typed view's storage descriptor with its texel one.
            Xlat {
                desc: BufferDesc::Storage {
                    address: 0xAF_0000,
                    len: 512,
                    writable: true,
                },
                raw: code(NullKind::Storage) | HAS_TEXEL | HAS_STRIDE,
                stride: 4,
                address: title,
                title,
                texel: Some(vk::Format::R32_UINT),
            },
        ];
        let c = DenseXlat::new();
        for (n, x) in all.iter().enumerate() {
            let (s, l, w) = x.pack().expect("packs");
            assert_eq!((s, l), (title, x.card().1));
            assert_eq!(Xlat::unpack(s, l, w), Some(*x));
            assert!(c.put(At::Dense(n as u32), n as u64, 1, x));
            assert_eq!(
                c.get(At::Dense(n as u32), n as u64, |_, _, _| true),
                Some(*x)
            );
        }
        let odd = Xlat {
            address: title + 4,
            ..all[1]
        };
        assert_eq!(odd.pack(), None, "strides address is the title's");
        // Wave 11B: the texel descriptor is the storage one's range, access
        // and the kept format; a texel format kept with any other kind of
        // descriptor does not pack.
        assert_eq!(
            all[3].texel_desc(),
            Some(BufferDesc::Texel {
                address: 0xAF_0000,
                len: 512,
                format: vk::Format::R32_UINT,
                writable: true,
            })
        );
        assert_eq!(all[1].texel_desc(), None);
        let cbv_texel = Xlat {
            texel: Some(vk::Format::R32_UINT),
            ..all[0]
        };
        assert_eq!(cbv_texel.pack(), None, "texel only with a storage one");
        let texel_texel = Xlat {
            texel: Some(vk::Format::R32_UINT),
            ..all[2]
        };
        assert_eq!(texel_texel.pack(), None);
        // The checker: equal is ok; another descriptor, or none from the
        // full path, is bad and counted by the kept one's kind.
        let mut m = SyncMeters::default();
        xlat2_check([0; 3], &all[1], Some(&all[1]), &mut m);
        let moved = Xlat {
            desc: BufferDesc::Storage {
                address: 0xFF_0000,
                len: 4096,
                writable: true,
            },
            ..all[1]
        };
        xlat2_check([0; 3], &all[1], Some(&moved), &mut m);
        xlat2_check([0; 3], &all[0], None, &mut m);
        assert_eq!(m.x2[xlat2::CHECK_OK], 1);
        assert_eq!(m.x2[xlat2::CHECK_BAD], 2);
        assert_eq!(m.x2[xlat2::BAD_BY_KIND + 1], 1, "storage");
        assert_eq!(m.x2[xlat2::BAD_BY_KIND + 3], 1, "none from the full path");
    }

    // vk-desc-micro-opt: a pinned buffer translation (class B: its kind byte
    // says it pins) packs whole with its pin flag; the wide check takes a
    // slot that pins a range, names an image or holds a texel descriptor,
    // never one with a BDA record or an acceleration structure, and the
    // plain check (B4's card path) is unchanged.
    #[test]
    fn vk_cpu_xlat2_wide_keeps_pinned_and_takes_more_slots() {
        use xlat2::{At, DenseXlat, Pack};
        let title = 0x3_0000_2000u64;
        let pinned = Xlat {
            desc: BufferDesc::Storage {
                address: 0xAE_0000,
                len: 2048,
                writable: false,
            },
            raw: code(NullKind::Storage) | HAS_TITLE | HAS_STRIDE,
            stride: 4,
            address: title,
            title,
            texel: None,
        };
        let (s, l, w) = pinned.pack().expect("packs");
        assert_eq!((s, l), (title, 2048), "the pin's range is the span");
        assert_eq!(Xlat::unpack(s, l, w), Some(pinned));
        let c = DenseXlat::new();
        assert!(c.put(At::Dense(9), 9, 1, &pinned));
        assert_eq!(c.get(At::Dense(9), 9, |_, _, _| true), Some(pinned));
        for before in [
            0,
            code(NullKind::Storage) | HAS_TITLE,
            code(NullKind::Uniform) | HAS_TITLE,
            code(NullKind::SampledImage),
            code(NullKind::StorageImage) | HAS_TITLE,
            code(NullKind::Storage) | HAS_TEXEL | HAS_STRIDE,
        ] {
            assert!(xlat_ok_before(before, true), "{before:#x}");
        }
        for flag in [HAS_REC, HAS_ACCEL] {
            assert!(
                !xlat_ok_before(code(NullKind::Storage) | flag, true),
                "{flag:#x}"
            );
            assert!(
                !xlat_ok_before(code(NullKind::SampledImage) | flag, true),
                "{flag:#x}"
            );
        }
        for before in [
            code(NullKind::Storage) | HAS_TITLE,
            code(NullKind::SampledImage),
            code(NullKind::Storage) | HAS_TEXEL,
        ] {
            assert!(!xlat_ok_before(before, false), "{before:#x}");
            assert!(!xlat_plain_before(before), "{before:#x}");
        }
        assert!(xlat_ok_before(code(NullKind::Storage) | HAS_STRIDE, false));
        // Why a slow-path record skipped or did not fill the cache.
        assert_eq!(why_skip(code(NullKind::Storage) | HAS_TEXEL), 0);
        assert_eq!(why_skip(code(NullKind::Storage) | HAS_TITLE | HAS_TEXEL), 1);
        assert_eq!(why_skip(code(NullKind::StorageImage)), 2);
        assert_eq!(why_skip(code(NullKind::Storage) | HAS_REC), 3);
        assert_eq!(why_unkept(0, code(NullKind::Uniform)), 4);
        assert_eq!(why_unkept(1, code(NullKind::Storage) | HAS_TEXEL), 5);
        assert_eq!(why_unkept(1, code(NullKind::Storage) | HAS_TITLE), 6);
        assert_eq!(why_unkept(0, code(NullKind::Uniform) | HAS_TITLE), 6);
        assert_eq!(why_unkept(1, code(NullKind::Storage)), 7);
        assert_eq!(why_unkept(3, 0), 8);
    }

    // T2.1b: a texture view's outcome packs whole (descriptor bytes up to
    // the heap's 16, the image, resource, texture id, the swap count's low
    // bits, sampled or storage) and nothing it can't keep packs.
    #[test]
    fn vk_cpu_xlat2_texture_views_pack_whole() {
        use xlat2::{At, DenseXlat, Pack};
        let desc = |n: u8, len: u8| {
            let mut bytes = [0u8; victory_vk::desc::DESC_BYTES_MAX];
            for (i, b) in bytes.iter_mut().take(usize::from(len)).enumerate() {
                *b = n.wrapping_mul(31).wrapping_add(i as u8) | 1;
            }
            victory_vk::desc::DescBytes { bytes, len }
        };
        let x = |n: u64, unordered: bool, len: u8| TexXlat {
            resource: 0x7FF0_1234_5000 + n as usize * 0x40,
            texture_id: 1000 + n,
            swaps: (n as u32) * 3,
            image: vk::Handle::from_raw(0x0000_0201_DEAD_0000 + n * 0x100),
            bytes: desc(n as u8, len),
            unordered,
            is_handle: false,
            is_placed: false,
        };
        let all = [
            x(1, false, 4),
            x(2, true, 16),
            x(3, false, 16),
            x(4, true, 8),
        ];
        let c = DenseXlat::new();
        for (i, v) in all.iter().enumerate() {
            let (s, l, w) = v.pack().expect("packs");
            assert_eq!(TexXlat::unpack(s, l, w), Some(*v), "round trip {i}");
            assert!(c.put(At::Dense(i as u32), i as u64, 0, v));
            assert_eq!(
                c.get(At::Dense(i as u32), i as u64, |_, _, _| true),
                Some(*v)
            );
        }
        // The swap count is kept by its low 24 bits (with the image).
        let wide = TexXlat {
            swaps: 1 << 24 | 5,
            ..all[0]
        };
        let (s, l, w) = wide.pack().unwrap();
        let back = TexXlat::unpack(s, l, w).unwrap();
        assert_eq!(back.swaps, 5);
        assert_eq!(back, wide, "equal by the kept bits");
        // Bytes past the descriptor's length are not part of it.
        let mut tail = all[0];
        tail.bytes.bytes[20] = 0xAA;
        assert_eq!(tail, all[0]);
        let (s, l, w) = tail.pack().unwrap();
        assert_eq!(TexXlat::unpack(s, l, w).unwrap().bytes.bytes[20], 0);
        // Not kept: wider than the heap's stride, no texture, an id past u32.
        assert_eq!(x(5, false, 17).pack(), None);
        assert_eq!(
            TexXlat {
                texture_id: 0,
                ..all[0]
            }
            .pack(),
            None
        );
        assert_eq!(
            TexXlat {
                texture_id: 1 << 32,
                ..all[0]
            }
            .pack(),
            None
        );
        // Every field counts.
        assert_ne!(x(1, true, 4), all[0], "kind");
        assert_ne!(
            TexXlat {
                resource: 1,
                ..all[0]
            },
            all[0]
        );
        assert_ne!(TexXlat { swaps: 1, ..all[0] }, all[0]);
        assert_ne!(
            TexXlat {
                image: vk::Image::null(),
                ..all[0]
            },
            all[0]
        );
        assert_ne!(
            TexXlat {
                bytes: desc(9, 4),
                ..all[0]
            },
            all[0]
        );
        // Wave H6b: handle & placed flags round-trip through pack/unpack and
        // participate in equality.
        for (is_handle, is_placed) in [(true, false), (false, true), (true, true)] {
            let hp = TexXlat {
                is_handle,
                is_placed,
                ..all[0]
            };
            let (s, l, w) = hp.pack().expect("packs handle/placed");
            assert_eq!(TexXlat::unpack(s, l, w), Some(hp));
            assert_ne!(hp, all[0]);
        }
    }

    // T2.1b: the checker compares a texture hit with the full path's
    // outcome and the slot it left (kind byte, texture id), byte for byte.
    #[test]
    fn vk_cpu_xlat2_texture_check_catches_any_difference() {
        let kept = TexXlat {
            resource: 0x7FF0_0000_1000,
            texture_id: 42,
            swaps: 2,
            image: vk::Handle::from_raw(0x5000),
            bytes: victory_vk::desc::DescBytes {
                bytes: [7; victory_vk::desc::DESC_BYTES_MAX],
                len: 16,
            },
            unordered: false,
            is_handle: false,
            is_placed: false,
        };
        let raw = code(NullKind::SampledImage);
        let mut m = SyncMeters::default();
        xlat2_tex_check([0; 3], &kept, Some(&kept), raw, 42, &mut m);
        assert_eq!(m.x2[xlat2::TEX_CHECK_OK], 1);
        assert_eq!(m.x2[xlat2::TEX_CHECK_BAD], 0);
        let mut byte = kept;
        byte.bytes.bytes[15] = 8;
        let swapped = TexXlat { swaps: 3, ..kept };
        let moved = TexXlat {
            image: vk::Handle::from_raw(0x6000),
            ..kept
        };
        for full in [Some(&byte), Some(&swapped), Some(&moved), None] {
            xlat2_tex_check([0; 3], &kept, full, raw, 42, &mut m);
        }
        // The full path's slot: a storage kind, another texture.
        xlat2_tex_check(
            [0; 3],
            &kept,
            Some(&kept),
            code(NullKind::StorageImage),
            42,
            &mut m,
        );
        xlat2_tex_check([0; 3], &kept, Some(&kept), raw, 43, &mut m);
        assert_eq!(m.x2[xlat2::TEX_CHECK_OK], 1);
        assert_eq!(m.x2[xlat2::TEX_CHECK_BAD], 6);
        assert_eq!(m.x2[xlat2::CHECK_BAD], 6, "in the line's check_bad too");
        assert!(xlat2::TEX_CHECK_BAD < xlat2::N_COUNTS);
        // A slot a texture hit can take: no title range, texel, record or
        // acceleration structure (an image or a strided buffer before is
        // fine).
        assert!(tex_xlat_plain_before(0));
        assert!(tex_xlat_plain_before(code(NullKind::SampledImage)));
        assert!(tex_xlat_plain_before(code(NullKind::Storage) | HAS_STRIDE));
        for flag in [HAS_TITLE, HAS_TEXEL, HAS_REC, HAS_ACCEL] {
            assert!(!tex_xlat_plain_before(code(NullKind::StorageImage) | flag));
        }
    }

    // vk-desc-fast: the translated-record cache gives back what was put for a
    // key under the same owner only: another key (also one on the same
    // entry), another owner, or an owner taken again after another, misses.
    #[test]
    fn vk_cpu_xlat_cache_keeps_records_per_owner() {
        let x = |n: u64| Xlat {
            desc: BufferDesc::Storage {
                address: 0x1000 * n,
                len: 256,
                writable: false,
            },
            raw: code(NullKind::Storage) | HAS_STRIDE,
            stride: 16,
            address: 0x2000 * n,
            title: 0x2000 * n,
            texel: None,
        };
        let held = std::rc::Rc::new(());
        let mut c: xlat::Cache<Xlat, std::rc::Rc<()>> = xlat::Cache::default();
        // Nothing before an owner (and owner 0 is none).
        assert_eq!(c.get(0, 7), None);
        c.put(0, 7, x(1));
        assert_eq!(c.get(0, 7), None);
        c.own(0xA0, || held.clone());
        assert_eq!(c.get(0xA0, 7), None, "empty");
        c.put(0xA0, 7, x(1));
        assert_eq!(c.get(0xA0, 7), Some(x(1)));
        assert_eq!(c.get(0xA0, 8), None, "another key");
        assert_eq!(c.get(0xB0, 7), None, "another owner");
        // A put under an owner that is not the cache's is dropped.
        c.put(0xB0, 9, x(2));
        assert_eq!(c.get(0xB0, 9), None);
        // The holder keeps the owner alive while it owns the entries.
        assert_eq!(std::rc::Rc::strong_count(&held), 2);
        // Keys that land on one entry: the last put stands, the other misses.
        let mut collide = None;
        for k in 8..100_000u64 {
            c.put(0xA0, k, x(3));
            if c.get(0xA0, 7).is_none() {
                collide = Some(k);
                break;
            }
        }
        let k = collide.expect("some key shares key 7's entry");
        assert_eq!(c.get(0xA0, k), Some(x(3)));
        c.put(0xA0, 7, x(1));
        // A new owner drops everything, and taking the old one back does not
        // bring its entries back (its address may be another table's now).
        c.own(0xB0, || held.clone());
        assert_eq!(c.get(0xB0, 7), None);
        c.own(0xA0, || held.clone());
        assert_eq!(c.get(0xA0, 7), None);
        assert_eq!(std::rc::Rc::strong_count(&held), 2, "one holder at a time");
    }

    // vk-desc-fast: a cached record is written only over a slot whose kind
    // byte needs nothing let go of: no image (reverse map, image array), no
    // pinned title range, texel descriptor, BDA record or acceleration
    // structure. A buffer's strides entry is handled by the write.
    #[test]
    fn vk_cpu_xlat_writes_only_over_plain_slots() {
        assert!(xlat_plain_before(0), "never written");
        for k in [
            NullKind::Uniform,
            NullKind::Storage,
            NullKind::UniformTexel,
            NullKind::StorageTexel,
        ] {
            assert!(xlat_plain_before(code(k)), "{k:?}");
            assert!(xlat_plain_before(code(k) | HAS_STRIDE), "{k:?} strided");
            for flag in [HAS_TITLE, HAS_TEXEL, HAS_REC, HAS_ACCEL] {
                assert!(!xlat_plain_before(code(k) | flag), "{k:?} {flag:#x}");
            }
        }
        assert!(!xlat_plain_before(code(NullKind::SampledImage)));
        assert!(!xlat_plain_before(code(NullKind::StorageImage)));
    }

    // vk-desc-fast: a record key names its view exactly (the cache's key), and
    // a constant view's words always still name it (no `LIVE` read); an entry
    // past every made one does not.
    #[test]
    fn vk_cpu_xlat_keys_and_validity() {
        let tag = crate::descriptor::VIEW_TAG;
        let a = [tag, 0x1000, (1 << 30) | 0x100];
        let b = [tag, 0x1001, (1 << 30) | 0x100];
        assert_ne!(
            crate::descriptor::record_key(a),
            crate::descriptor::record_key(b)
        );
        assert!(crate::descriptor::record_still_names(a));
        assert!(!crate::descriptor::record_still_names([
            tag,
            0x0FFF_FFFF,
            7
        ]));
        assert!(!crate::descriptor::record_still_names([0x1234_5678, 1, 2]));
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

    // ---- P3b: samplers, formats, texture views, the reverse map (CPU) ----

    /// P4's `vkpipe::sampler_desc` as it was before P3b (its own mapping),
    /// kept here as the reference the shared function must equal.
    fn p4_static_sampler(s: &StaticSampler) -> Result<SamplerDesc, ()> {
        use vk::SamplerAddressMode as A;
        let address = |v: u32| match v {
            1 => Ok(A::REPEAT),
            2 => Ok(A::MIRRORED_REPEAT),
            3 => Ok(A::CLAMP_TO_EDGE),
            4 => Ok(A::CLAMP_TO_BORDER),
            5 => Ok(A::MIRROR_CLAMP_TO_EDGE),
            _ => Err(()),
        };
        let compare_op = |v: u32| match v {
            1..=8 => Ok(vk::CompareOp::from_raw(v as i32 - 1)),
            _ => Err(()),
        };
        let linear = |bit: u32| {
            if s.filter >> bit & 1 != 0 {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let reduction = s.filter >> 7 & 3;
        let anisotropic = s.filter & 0x40 != 0;
        Ok(SamplerDesc {
            mag: linear(2),
            min: linear(4),
            mip: if s.filter & 1 != 0 {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            },
            address: [
                address(s.address[0])?,
                address(s.address[1])?,
                address(s.address[2])?,
            ],
            mip_bias: s.mip_lod_bias.to_bits(),
            max_anisotropy: if anisotropic {
                s.max_anisotropy.max(1)
            } else {
                1
            },
            compare: if reduction == 1 {
                Some(compare_op(s.comparison)?)
            } else {
                None
            },
            min_lod: s.min_lod.to_bits(),
            max_lod: s.max_lod.to_bits(),
            border: match s.border {
                0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
                1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
                2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
                3 => vk::BorderColor::INT_OPAQUE_BLACK,
                4 => vk::BorderColor::INT_OPAQUE_WHITE,
                _ => return Err(()),
            },
            border_rgba: None,
            reduction: match reduction {
                2 => vk::SamplerReductionMode::MIN,
                3 => vk::SamplerReductionMode::MAX,
                _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            },
            unnormalized: false,
        })
    }

    // P3b, vk-lead 12-02: P4's immediate samplers go through the shared
    // mapping and give what they gave before, over the filters, address modes,
    // comparison functions, border colors and anisotropy counts of D3D12 (and
    // refuse what they refused); and a static and a dynamic sampler with the
    // same state are the same sampler.
    #[test]
    fn vk_cpu_static_samplers_share_the_one_mapping() {
        let filters = [
            0x00, 0x01, 0x04, 0x05, 0x10, 0x14, 0x15, 0x55, 0x95, 0x115, 0x195, 0x80, 0x100, 0x180,
        ];
        let addresses = [
            [1, 1, 1],
            [1, 2, 3],
            [4, 4, 4],
            [5, 3, 2],
            [0, 1, 1],
            [1, 6, 1],
            [1, 1, 7],
        ];
        let mut cases = 0;
        for filter in filters {
            for address in addresses {
                for comparison in [0, 1, 4, 8, 9] {
                    for border in 0..=5 {
                        for max_anisotropy in [0, 1, 8, 16] {
                            let s = StaticSampler {
                                filter,
                                address,
                                mip_lod_bias: -0.5,
                                max_anisotropy,
                                comparison,
                                border,
                                min_lod: 0.25,
                                max_lod: 9.0,
                            };
                            let shared = static_sampler_desc(&s).map_err(|_| ());
                            assert_eq!(shared, p4_static_sampler(&s), "{s:?}");
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 14 * 7 * 5 * 6 * 4);
        // One thing differs, for a filter D3D12 does not define (anisotropic
        // with the linear bits clear): the anisotropic filter's taps are linear.
        let odd = StaticSampler {
            filter: 0x40,
            address: [1, 1, 1],
            mip_lod_bias: 0.0,
            max_anisotropy: 4,
            comparison: 1,
            border: 0,
            min_lod: 0.0,
            max_lod: 1.0,
        };
        let d = static_sampler_desc(&odd).unwrap();
        assert_eq!(
            (d.mag, d.min, d.max_anisotropy),
            (vk::Filter::LINEAR, vk::Filter::LINEAR, 4)
        );
        // The 13-word record of the same state: the same sampler, where the
        // border color is the one the record names or no axis uses it.
        let fixed: [(u32, [f32; 4]); 3] = [
            (0, [0.0, 0.0, 0.0, 0.0]),
            (1, [0.0, 0.0, 0.0, 1.0]),
            (2, [1.0, 1.0, 1.0, 1.0]),
        ];
        for filter in filters {
            for address in [[1, 2, 3], [4, 1, 1], [5, 5, 4]] {
                for (border, rgba) in fixed {
                    let s = StaticSampler {
                        filter,
                        address,
                        mip_lod_bias: 0.5,
                        max_anisotropy: 8,
                        comparison: 3,
                        border,
                        min_lod: 0.0,
                        max_lod: 12.0,
                    };
                    let mut w = [0u32; 13];
                    w[0] = filter;
                    w[1..4].copy_from_slice(&address);
                    w[4] = 0.5f32.to_bits();
                    w[5] = 8;
                    w[6] = 3;
                    for (i, c) in rgba.iter().enumerate() {
                        w[7 + i] = c.to_bits();
                    }
                    w[12] = 12.0f32.to_bits();
                    let mut stat = static_sampler_desc(&s).unwrap();
                    let dynamic = sampler_desc(&sampler_of_d3d(&w));
                    if !address.contains(&4) {
                        stat.border = vk::BorderColor::FLOAT_TRANSPARENT_BLACK;
                    }
                    assert_eq!(stat, dynamic, "{s:?}");
                }
            }
        }
    }

    /// A 2-D resource description of the title's: `format`, `mips` and
    /// `flags`.
    fn plain_desc(format: u32, mips: u16, flags: u32) -> victory_decode::texture::Desc {
        victory_decode::texture::Desc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            layout: 0,
            flags,
        }
    }

    // P3b, vk-lead 12-02: a view names its format the way `vk_tex` made the
    // image with it (`pc_format`, then `fmt::from_dxgi`), never another way:
    // the console's 118-120 are 45-47 in both, and no format is the image's.
    #[test]
    fn vk_cpu_a_typeless_depth_buffer_is_a_depth_image_read_through_its_depth_plane() {
        // r1w (runs 1148/1149): an R32_TYPELESS / R16_TYPELESS resource with the
        // depth-stencil flag was made as a colour image (R32_SFLOAT / R16_UNORM),
        // so its D32/D16 view and clears named a colour image and the card wrote
        // at address 0. It is a depth image now, and its R32_FLOAT / R16_UNORM
        // shader views read the depth plane.
        for (typeless, depth, read) in [(39u32, 40u32, 41u32), (53, 55, 56)] {
            let (td, _) = crate::vk_tex::texture_desc(&plain_desc(typeless, 1, 2), 0x1000)
                .expect("a depth buffer's description");
            assert_eq!(td.dxgi, depth, "format {typeless}");
            assert!(
                td.usage
                    .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            );
            let image = fmt::from_dxgi(td.dxgi).unwrap();
            assert!(image.aspect.contains(vk::ImageAspectFlags::DEPTH));
            assert_eq!(
                view_format(td.dxgi, read, false),
                Ok((image.vk, vk::ImageAspectFlags::DEPTH)),
                "format {typeless} read as {read}"
            );
            // Without the flag it stays the colour member of its family.
            let (colour, _) =
                crate::vk_tex::texture_desc(&plain_desc(typeless, 1, 0), 0x1000).unwrap();
            assert_eq!(colour.dxgi, typeless);
        }
    }

    #[test]
    fn vk_cpu_view_formats_are_the_ones_the_image_was_made_with() {
        for format in [28u32, 29, 40, 45, 53, 67, 86, 98, 115, 118, 119, 120] {
            let Ok((td, _)) = crate::vk_tex::texture_desc(&plain_desc(format, 1, 0), 0x1000) else {
                continue;
            };
            assert_eq!(td.dxgi, view_dxgi(td.dxgi, format), "format {format}");
            assert_eq!(td.dxgi, victory_decode::format::pc_format(format));
            assert_eq!(view_dxgi(td.dxgi, 0), td.dxgi, "no format: the image's own");
            // The image's Vulkan format is the one a view of it names.
            let image = fmt::from_dxgi(td.dxgi).expect("a mapped format").vk;
            let (view, _) = view_format(td.dxgi, format, false).expect("the format's own view");
            assert_eq!(view, image, "format {format}");
        }
        // The console's depth formats stand in as they do for the image.
        assert_eq!([118, 119, 120].map(|f| view_dxgi(45, f)), [45, 46, 47]);
    }

    /// A colour image of `dxgi`: 2-D, `size` square, `mips` mips, `layers` layers.
    fn image_2d(dxgi: u32, size: u32, mips: u32, layers: u32) -> tex::TextureDesc {
        tex::TextureDesc {
            dxgi,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: size,
                height: size,
                depth: 1,
            },
            mips,
            layers,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            source: None,
        }
    }

    /// A shader view's ten words: format, dimension, component mapping, a
    /// pad, then the dimension's fields.
    fn srv_look(format: u32, dimension: u32, mapping: u32, fields: [u32; 6]) -> [u32; 10] {
        let mut w = [0u32; 10];
        w[..4].copy_from_slice(&[format, dimension, mapping, 0]);
        w[4..].copy_from_slice(&fields);
        w
    }

    /// An unordered view's: format, dimension, then the fields.
    fn uav_look(format: u32, dimension: u32, fields: [u32; 8]) -> [u32; 10] {
        let mut w = [0u32; 10];
        w[..2].copy_from_slice(&[format, dimension]);
        w[2..].copy_from_slice(&fields);
        w
    }

    // P3b, vk-lead 12-02: a shader view's record becomes a Vulkan view of the
    // image: its type, its mips and layers (-1 for the rest, counts past the
    // end cut, 0 and starts past the end refused), its format within the
    // image's family and its component mapping.
    #[test]
    fn vk_cpu_texture_looks_decode_the_view_records() {
        use vk::ImageViewType as V;
        const DEFAULT: u32 = 0x1688;
        let rgba = image_2d(28, 256, 9, 1);
        let l = look(
            Some(&srv_look(28, 4, DEFAULT, [0, ALL, 0, 0, 0, 0])),
            false,
            &rgba,
        )
        .unwrap();
        assert_eq!(
            l,
            Look {
                view_type: V::TYPE_2D,
                format: vk::Format::R8G8B8A8_UNORM,
                components: [vk::ComponentSwizzle::IDENTITY; 4],
                base_mip: 0,
                mips: 9,
                base_layer: 0,
                layers: 1,
                aspect: vk::ImageAspectFlags::COLOR,
                storage: false
            }
        );
        // The view cache's key is the look, over an image.
        let key = l.view_desc(vk::Image::from_raw(7));
        assert_eq!(
            (key.image.as_raw(), key.mips, key.twin, key.ring),
            (7, 9, false, None)
        );
        // Mips: from 2, three of them; past the end cut; none, or none left, refused.
        let mips = |first: u32, count: u32| {
            look(
                Some(&srv_look(28, 4, DEFAULT, [first, count, 0, 0, 0, 0])),
                false,
                &rgba,
            )
            .map(|l| (l.base_mip, l.mips))
        };
        assert_eq!(mips(2, 3), Ok((2, 3)));
        assert_eq!(mips(7, 5), Ok((7, 2)));
        assert!(mips(9, 1).is_err() && mips(0, 0).is_err());
        // A format of the family: sRGB reads the same image; another family does not.
        let srgb = look(
            Some(&srv_look(29, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
            false,
            &rgba,
        );
        assert_eq!(srgb.unwrap().format, vk::Format::R8G8B8A8_SRGB);
        assert!(
            look(
                Some(&srv_look(91, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
                false,
                &rgba
            )
            .is_err()
        );
        assert!(
            look(
                Some(&srv_look(56, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
                false,
                &rgba
            )
            .is_err()
        );
        // Components: the default and none are the identity; a swizzle and
        // the constants are carried.
        let comps = |m: u32| {
            look(Some(&srv_look(28, 4, m, [0, 1, 0, 0, 0, 0])), false, &rgba)
                .unwrap()
                .components
        };
        use vk::ComponentSwizzle as C;
        assert_eq!(comps(0), [C::IDENTITY; 4]);
        assert_eq!(comps(DEFAULT), [C::IDENTITY; 4]);
        assert_eq!(
            comps(0x1000 | 3 | 2 << 3 | 1 << 6 | 3 << 9),
            [C::A, C::B, C::G, C::IDENTITY]
        );
        assert_eq!(
            comps(0x1000 | 1 << 3 | 2 << 6 | 5 << 9),
            [C::IDENTITY, C::IDENTITY, C::IDENTITY, C::ONE]
        );
        // (Component 1 reads source 0, 2 is zero, 3 reads source 0.)
        assert_eq!(comps(0x1000 | 4 << 6), [C::IDENTITY, C::R, C::ZERO, C::R]);
        // Arrays: the faces, -1 for the rest, a start past the end, none.
        let array = image_2d(28, 256, 3, 7);
        let layers = |first: u32, count: u32| {
            look(
                Some(&srv_look(28, 5, DEFAULT, [0, ALL, first, count, 0, 0])),
                false,
                &array,
            )
            .map(|l| (l.view_type, l.base_layer, l.layers))
        };
        assert_eq!(layers(1, 3), Ok((V::TYPE_2D_ARRAY, 1, 3)));
        assert_eq!(layers(2, ALL), Ok((V::TYPE_2D_ARRAY, 2, 5)));
        assert_eq!(layers(5, 9), Ok((V::TYPE_2D_ARRAY, 5, 2)));
        assert!(layers(7, 1).is_err() && layers(0, 0).is_err());
        // A plain 2-D view of an array shows its first layer.
        let one = look(
            Some(&srv_look(28, 4, DEFAULT, [0, ALL, 0, 0, 0, 0])),
            false,
            &array,
        );
        assert_eq!(one.map(|l| (l.view_type, l.layers)), Ok((V::TYPE_2D, 1)));
        // Cubes: six faces of a square image, a cube array in whole cubes.
        let cube = |dimension: u32, fields: [u32; 6], image: &tex::TextureDesc| {
            look(
                Some(&srv_look(28, dimension, DEFAULT, fields)),
                false,
                image,
            )
            .map(|l| (l.view_type, l.base_layer, l.layers))
        };
        assert_eq!(cube(9, [0, ALL, 0, 0, 0, 0], &array), Ok((V::CUBE, 0, 6)));
        assert!(cube(9, [0, ALL, 0, 0, 0, 0], &image_2d(28, 256, 3, 5)).is_err());
        let wide = tex::TextureDesc {
            extent: vk::Extent3D {
                width: 512,
                height: 256,
                depth: 1,
            },
            ..image_2d(28, 256, 3, 12)
        };
        assert!(cube(9, [0, ALL, 0, 0, 0, 0], &wide).is_err(), "not square");
        assert_eq!(
            cube(10, [0, ALL, 0, 1, 0, 0], &image_2d(28, 64, 2, 12)),
            Ok((V::CUBE_ARRAY, 0, 6))
        );
        assert_eq!(
            cube(10, [0, ALL, 0, ALL, 0, 0], &image_2d(28, 64, 2, 14)),
            Ok((V::CUBE_ARRAY, 0, 12))
        );
        // 1-D and 3-D images, and a dimension that is not the image's.
        let line = tex::TextureDesc {
            image_type: vk::ImageType::TYPE_1D,
            extent: vk::Extent3D {
                width: 64,
                height: 1,
                depth: 1,
            },
            layers: 4,
            ..image_2d(28, 64, 7, 4)
        };
        assert_eq!(
            look(
                Some(&srv_look(28, 3, DEFAULT, [0, ALL, 1, 2, 0, 0])),
                false,
                &line
            )
            .map(|l| (l.view_type, l.base_layer, l.layers)),
            Ok((V::TYPE_1D_ARRAY, 1, 2))
        );
        assert!(
            look(
                Some(&srv_look(28, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
                false,
                &line
            )
            .is_err()
        );
        let volume = tex::TextureDesc {
            image_type: vk::ImageType::TYPE_3D,
            extent: vk::Extent3D {
                width: 32,
                height: 32,
                depth: 32,
            },
            layers: 1,
            ..image_2d(28, 32, 6, 1)
        };
        assert_eq!(
            look(
                Some(&srv_look(28, 8, DEFAULT, [1, ALL, 0, 0, 0, 0])),
                false,
                &volume
            )
            .map(|l| (l.view_type, l.base_mip, l.mips, l.layers)),
            Ok((V::TYPE_3D, 1, 5, 1))
        );
        assert!(
            look(
                Some(&srv_look(28, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
                false,
                &volume
            )
            .is_err()
        );
        // Multisampled: the multisample dimensions only, and the other way round.
        let ms = tex::TextureDesc {
            samples: vk::SampleCountFlags::TYPE_4,
            ..image_2d(28, 64, 1, 1)
        };
        assert_eq!(
            look(Some(&srv_look(28, 6, DEFAULT, [0; 6])), false, &ms).map(|l| l.view_type),
            Ok(V::TYPE_2D)
        );
        assert!(
            look(
                Some(&srv_look(28, 4, DEFAULT, [0, 1, 0, 0, 0, 0])),
                false,
                &ms
            )
            .is_err()
        );
        assert!(look(Some(&srv_look(28, 6, DEFAULT, [0; 6])), false, &rgba).is_err());
        assert!(look(Some(&uav_look(28, 4, [0; 8])), true, &ms).is_err());
        // No description: the resource's own, every mip and layer.
        assert_eq!(
            look(None, false, &array).map(|l| (l.view_type, l.mips, l.layers)),
            Ok((V::TYPE_2D_ARRAY, 3, 7))
        );
        assert_eq!(
            look(None, false, &rgba).map(|l| (l.view_type, l.mips, l.layers)),
            Ok((V::TYPE_2D, 9, 1))
        );
        // A buffer view (dimension 1) or an acceleration structure is no texture view.
        assert!(look(Some(&srv_look(28, 1, DEFAULT, [0; 6])), false, &rgba).is_err());
        assert!(look(Some(&srv_look(28, 11, DEFAULT, [0; 6])), false, &rgba).is_err());
    }

    // P3b, vk-lead 12-02: an unordered view is one mip of a texture that
    // allows it (a storage format of one sample, whole 3-D slices), with
    // the identity mapping; a texture's flags decide which views exist.
    #[test]
    fn vk_cpu_unordered_texture_looks_are_one_mip_of_a_storage_texture() {
        use vk::ImageViewType as V;
        let rgba = image_2d(28, 256, 9, 1);
        let l = look(
            Some(&uav_look(28, 4, [3, 0, 0, 0, 0, 0, 0, 0])),
            true,
            &rgba,
        )
        .unwrap();
        assert_eq!(
            (l.view_type, l.base_mip, l.mips, l.layers, l.storage),
            (V::TYPE_2D, 3, 1, 1, true)
        );
        assert_eq!(l.components, [vk::ComponentSwizzle::IDENTITY; 4]);
        let array = image_2d(28, 64, 4, 6);
        assert_eq!(
            look(
                Some(&uav_look(28, 5, [1, 2, 3, 0, 0, 0, 0, 0])),
                true,
                &array
            )
            .map(|l| (l.view_type, l.base_mip, l.mips, l.base_layer, l.layers)),
            Ok((V::TYPE_2D_ARRAY, 1, 1, 2, 3))
        );
        // No description: mip 0, every layer.
        assert_eq!(
            look(None, true, &array).map(|l| (l.view_type, l.mips, l.layers)),
            Ok((V::TYPE_2D_ARRAY, 1, 6))
        );
        // The flags: no storage, no unordered view; no sampling, no shader view.
        let sampled_only = tex::TextureDesc {
            usage: vk::ImageUsageFlags::SAMPLED,
            ..rgba.clone()
        };
        assert!(look(Some(&uav_look(28, 4, [0; 8])), true, &sampled_only).is_err());
        assert!(
            look(
                Some(&srv_look(28, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
                false,
                &sampled_only
            )
            .is_ok()
        );
        let storage_only = tex::TextureDesc {
            usage: vk::ImageUsageFlags::STORAGE,
            ..rgba.clone()
        };
        assert!(
            look(
                Some(&srv_look(28, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
                false,
                &storage_only
            )
            .is_err()
        );
        // A 3-D texture: the whole slices only.
        let volume = tex::TextureDesc {
            image_type: vk::ImageType::TYPE_3D,
            extent: vk::Extent3D {
                width: 16,
                height: 16,
                depth: 16,
            },
            layers: 1,
            ..image_2d(28, 16, 5, 1)
        };
        let slices = |mip: u32, first: u32, size: u32| {
            look(
                Some(&uav_look(28, 8, [mip, first, size, 0, 0, 0, 0, 0])),
                true,
                &volume,
            )
            .map(|l| (l.view_type, l.base_mip, l.mips))
        };
        assert_eq!(slices(1, 0, ALL), Ok((V::TYPE_3D, 1, 1)));
        assert_eq!(
            slices(1, 0, 8),
            Ok((V::TYPE_3D, 1, 1)),
            "mip 1 has 8 slices"
        );
        assert!(slices(1, 1, ALL).is_err() && slices(0, 0, 4).is_err());
        // A multisampled dimension, a buffer: not views of ours.
        assert!(look(Some(&uav_look(28, 6, [0; 8])), true, &rgba).is_err());
        assert!(look(Some(&uav_look(28, 1, [0; 8])), true, &rgba).is_err());
    }

    // P3b, vk-lead 12-02: a depth-stencil image is read as the plane the
    // view's format names (R24_X8 and R32_X8X24 the depth, X24_G8 and X32_G8
    // the stencil; the console's 119 and 120 after `pc_format`), in the
    // image's own Vulkan format; no unordered view, no colour format.
    #[test]
    fn vk_cpu_depth_stencil_looks_name_their_plane() {
        use vk::ImageAspectFlags as A;
        let depth = |dxgi: u32| tex::TextureDesc {
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ..image_2d(dxgi, 128, 1, 1)
        };
        let plane = |image: u32, view: u32| {
            look(
                Some(&srv_look(view, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
                false,
                &depth(image),
            )
            .map(|l| (l.format, l.aspect))
        };
        let d24s8 = vk::Format::D24_UNORM_S8_UINT;
        assert_eq!(plane(45, 46), Ok((d24s8, A::DEPTH)));
        assert_eq!(plane(45, 47), Ok((d24s8, A::STENCIL)));
        // The console's 16-bit depth with stencil is the 24-bit image.
        assert_eq!(plane(45, 119), Ok((d24s8, A::DEPTH)));
        assert_eq!(plane(45, 120), Ok((d24s8, A::STENCIL)));
        assert_eq!(plane(44, 46), Ok((d24s8, A::DEPTH)));
        let d32s8 = vk::Format::D32_SFLOAT_S8_UINT;
        assert_eq!(plane(20, 21), Ok((d32s8, A::DEPTH)));
        assert_eq!(plane(20, 22), Ok((d32s8, A::STENCIL)));
        assert_eq!(plane(40, 41), Ok((vk::Format::D32_SFLOAT, A::DEPTH)));
        assert_eq!(plane(40, 40), Ok((vk::Format::D32_SFLOAT, A::DEPTH)));
        assert_eq!(plane(55, 56), Ok((vk::Format::D16_UNORM, A::DEPTH)));
        // No format: the image's own, as depth.
        let own = look(None, false, &depth(45)).unwrap();
        assert_eq!((own.format, own.aspect), (d24s8, A::DEPTH));
        // A colour format of a depth image, a depth format of a colour one, a
        // storage view of depth: refused.
        assert!(plane(45, 28).is_err() && plane(40, 46).is_err());
        let colour = image_2d(28, 128, 1, 1);
        assert!(
            look(
                Some(&srv_look(46, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
                false,
                &colour
            )
            .is_err()
        );
        let storage_depth = tex::TextureDesc {
            usage: vk::ImageUsageFlags::STORAGE,
            ..depth(45)
        };
        assert!(look(Some(&uav_look(46, 4, [0; 8])), true, &storage_depth).is_err());
        // The R32 typeless family casts (run 1019): R9G9B9E5 and R32_UINT read an R32 image.
        let r32 = image_2d(39, 16, 1, 1);
        let cast = |view: u32| {
            look(
                Some(&srv_look(view, 4, 0x1688, [0, 1, 0, 0, 0, 0])),
                false,
                &r32,
            )
            .map(|l| l.format)
        };
        assert_eq!(cast(67), Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32));
        assert_eq!(cast(42), Ok(vk::Format::R32_UINT));
        assert!(cast(28).is_err());
    }

    /// A reverse-map entry for the tests: texture `key`, written at `id`,
    /// showing image `image` (none: a null).
    fn named(key: usize, id: u64, image: Option<u64>, unordered: bool) -> Named {
        Named::new(
            TexKey::Resource(key),
            View::Shader(key, None),
            unordered,
            id,
            image.map(vk::Image::from_raw),
        )
    }

    // Wave 27A: the reverse map with its entries split (hot parts and views
    // apart) answers exactly as with whole entries, through any mix of
    // writes, same-key rewrites, removes, copies (overlapping runs too),
    // re-points (another texture, another image), retires (image gone, key
    // kept) and key drops.
    #[test]
    fn vk_cpu_w27a_split_rev_matches_whole_entries() {
        let mut whole = Rev {
            by_slot: SlotMap::with_mode(0, false),
            ..Rev::default()
        };
        let mut split = Rev {
            by_slot: SlotMap::with_mode(0, true),
            ..Rev::default()
        };
        const SLOTS: u32 = 300;
        let keys: Vec<TexKey> = (0..10usize)
            .map(TexKey::Resource)
            .chain((0..4u64).map(|a| TexKey::Placed {
                address: 0x1000 * (a + 1),
                desc: [a as u32; 14],
            }))
            .collect();
        let mut x = 0x0bad_5eed_1234_5678u64;
        let mut next = |n: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        for step in 0..30_000u32 {
            let key = keys[next(keys.len() as u64) as usize];
            match next(12) {
                0..=5 => {
                    let slot = next(u64::from(SLOTS)) as u32;
                    let v = next(3) as u32;
                    let view = View::Shader(next(4) as usize, Some([v; 10]));
                    let id = next(4);
                    let image = (next(3) != 0).then(|| vk::Image::from_raw(1 + next(6)));
                    let n = Named::new(key, view, next(2) == 0, id, image);
                    assert_eq!(
                        whole.set(slot, n.clone()),
                        split.set(slot, n),
                        "set at {step}"
                    );
                }
                6 | 7 => {
                    let slot = next(u64::from(SLOTS)) as u32;
                    assert_eq!(whole.remove(slot), split.remove(slot), "remove at {step}");
                }
                8 => {
                    let count = 1 + next(8) as u32;
                    let from = next(u64::from(SLOTS - count)) as u32;
                    let to = next(u64::from(SLOTS - count)) as u32;
                    assert_eq!(
                        whole.copy(to, from, count),
                        split.copy(to, from, count),
                        "copy at {step}"
                    );
                }
                9 => {
                    // A re-point: every slot of the key onto another
                    // texture's image (the record decoded again).
                    let (id, image) = (5 + next(3), Some(vk::Image::from_raw(10 + next(3))));
                    // As `repoint`: the key's texture first, then its slots.
                    for rev in [&mut whole, &mut split] {
                        if let Some(ent) = rev.by_key.get_mut(&key) {
                            ent.id = id;
                        }
                        for slot in rev.slots_of(&key) {
                            let n = rev.by_slot.named(&slot).expect("slot of the key");
                            rev.set(slot, n.showing(id, image));
                        }
                    }
                }
                10 => {
                    // A retire: the slots showing an image show none.
                    for rev in [&mut whole, &mut split] {
                        for slot in rev.slots_of(&key) {
                            if let Some(n) = rev.by_slot.named(&slot).filter(|n| n.image.is_some())
                            {
                                let id = n.texture_id;
                                rev.set(slot, n.showing(id, None));
                            }
                        }
                    }
                }
                _ => {
                    let mut a = whole.drop_key_slots(&key);
                    let mut b = split.drop_key_slots(&key);
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b, "drop at {step}");
                }
            }
            assert_eq!(whole.by_slot.len(), split.by_slot.len(), "len at {step}");
            if step % 50 == 0 {
                for s in 0..SLOTS {
                    assert_eq!(
                        whole.by_slot.named(&s),
                        split.by_slot.named(&s),
                        "slot {s} at {step}"
                    );
                    assert_eq!(whole.by_slot.get(&s), split.by_slot.get(&s));
                }
                for k in &keys {
                    assert_eq!(whole.slots_of(k), split.slots_of(k), "{k:?} at {step}");
                    assert_eq!(whole.has_pending(k), split.has_pending(k));
                }
                let ids: Vec<(TexKey, u64)> = keys.iter().map(|&k| (k, 0)).collect();
                assert_eq!(whole.counts(&ids), split.counts(&ids));
            }
        }
        assert!(split.by_slot.stats[3] > 0, "same views were kept in place");
        // Leave the process's key counts as they were.
        for k in &keys {
            whole.drop_key(k);
            split.drop_key(k);
        }
    }

    // vk-desc-micro-opt: the free-list `SlotMap` holds what a map would
    // through any mix of inserts, overwrites and removes (holes reused, its
    // length the live entries, iteration and `into_iter` every live entry
    // once), with and without the page-aligned key.
    #[test]
    fn vk_cpu_slot_map_matches_a_map() {
        let paged = REV_SHARDS.trailing_zeros() as u8;
        for (shift, split) in [(0u8, false), (0, true), (paged, false), (paged, true)] {
            let mut m = SlotMap::with_mode(shift, split);
            let mut model: HashMap<u32, u64> = HashMap::new();
            let mut x = 0x1234_5678u64;
            for step in 0..20_000u64 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Slots of a few pages of one shard (a shard's map holds its
                // own pages only: the key drops the shard bits), so holes
                // are reused.
                let slot = if shift == 0 {
                    ((x >> 33) % 512) as u32
                } else {
                    ((x >> 33) % 4) as u32 * (REV_SHARDS << REV_PAGE_SHIFT) as u32
                        + ((x >> 40) % (1 << REV_PAGE_SHIFT)) as u32
                };
                if (x >> 20) % 3 == 0 {
                    let got = m.remove(&slot).map(|n| n.texture_id);
                    assert_eq!(got, model.remove(&slot), "remove {slot} at {step}");
                } else {
                    let got = m.get(&slot).map(|n| n.texture_id);
                    m.insert(slot, named(slot as usize, step, None, false));
                    assert_eq!(got, model.insert(slot, step), "insert {slot} at {step}");
                }
                assert_eq!(m.len(), model.len());
            }
            for (&slot, &id) in &model {
                assert_eq!(m.get(&slot).map(|n| n.texture_id), Some(id));
                assert_eq!(m[&slot].texture_id, id);
            }
            let mut seen: Vec<(u32, u64)> = m.iter().map(|(s, n)| (s, n.texture_id)).collect();
            seen.sort_unstable();
            let mut want: Vec<(u32, u64)> = model.iter().map(|(&s, &i)| (s, i)).collect();
            want.sort_unstable();
            assert_eq!(seen, want);
            let mut owned: Vec<(u32, u64)> =
                m.into_iter().map(|(s, n)| (s, n.texture_id)).collect();
            owned.sort_unstable();
            assert_eq!(owned, want);
        }
    }

    // P3b, vk-lead 12-02: the reverse map (key -> slots) follows every write
    // of a texture view, the writes that take a slot away, and copies (which
    // also tell the view cache's index what to note and clear); a key no slot
    // names has no slots, which is all `repoint` looks at.
    #[test]
    fn vk_cpu_reverse_map_follows_writes_nulls_and_copies() {
        let (a, b) = (TexKey::Resource(0xa0), TexKey::Resource(0xb0));
        let mut rev = Rev::default();
        // Writes: slots of two keys, kept in order; a slot moves keys when rewritten.
        rev.set(12, named(0xa0, 1, Some(5), false));
        rev.set(10, named(0xa0, 1, Some(5), true));
        rev.set(11, named(0xb0, 2, Some(6), false));
        assert_eq!(rev.slots_of(&a), vec![10, 12]);
        assert_eq!(rev.slots_of(&b), vec![11]);
        rev.set(10, named(0xb0, 2, Some(6), false));
        assert_eq!(rev.slots_of(&a), vec![12]);
        assert_eq!(rev.slots_of(&b), vec![10, 11]);
        // Nulls and buffers take slots away; the last one takes the key.
        assert!(rev.remove(12).is_some() && rev.remove(12).is_none());
        assert!(rev.slots_of(&a).is_empty() && !rev.by_key.contains_key(&a));
        // A key nothing names has no slots (`repoint` of it does nothing).
        assert!(rev.slots_of(&TexKey::Resource(0xdead)).is_empty());
        // A null written for want of a texture keeps the slot, pending, until
        // the texture's image is written there.
        rev.set(20, named(0xa0, 0, None, false));
        assert!(rev.has_pending(&a) && !rev.has_pending(&b));
        rev.set(20, named(0xa0, 1, Some(5), false));
        assert!(!rev.has_pending(&a));
        // Another texture of the key: the slots of the one that went are not
        // the new one's.
        rev.set(21, named(0xa0, 1, Some(5), false));
        assert_eq!(rev.slots_of(&a), vec![20, 21]);
        rev.set(22, named(0xa0, 9, Some(7), false));
        assert_eq!(rev.slots_of(&a), vec![22]);
        assert_eq!(rev.by_slot.len(), 3, "slots 10, 11 of b and 22 of a");

        // Copies: sources first, so the runs may overlap; each copied image
        // slot is noted for the view cache, a source with no image clears.
        let mut rev = Rev::default();
        rev.set(10, named(0xa0, 1, Some(5), false));
        rev.set(11, named(0xb0, 2, Some(6), true));
        let ops = rev.copy(20, 10, 2).0;
        assert_eq!(
            ops,
            vec![
                IndexOp::Note(vk::Image::from_raw(5), 20, NullKind::SampledImage),
                IndexOp::Note(vk::Image::from_raw(6), 21, NullKind::StorageImage)
            ]
        );
        assert_eq!(rev.slots_of(&a), vec![10, 20]);
        assert_eq!(rev.slots_of(&b), vec![11, 21]);
        // Overlapping, the destination above the source: 10, 11 go to 11, 12.
        rev.copy(11, 10, 2);
        assert_eq!(rev.slots_of(&a), vec![10, 11, 20]);
        assert_eq!(rev.slots_of(&b), vec![12, 21]);
        // A destination that held a texture and whose source holds none is let go of.
        let ops = rev.copy(20, 40, 2).0;
        assert_eq!(ops, vec![IndexOp::Clear(20), IndexOp::Clear(21)]);
        assert_eq!(rev.slots_of(&a), vec![10, 11]);
        assert_eq!(rev.slots_of(&b), vec![12]);
        // Copying nothing from nothing does nothing.
        assert!(rev.copy(100, 200, 5).0.is_empty());
        // A pending source copies as pending: its destination clears the index.
        rev.set(30, named(0xa0, 0, None, false));
        assert_eq!(rev.copy(31, 30, 1).0, vec![IndexOp::Clear(31)]);
        assert!(rev.has_pending(&a));
        // A released key's slots all go at once.
        assert_eq!(rev.drop_key(&a), 4);
        assert!(rev.slots_of(&a).is_empty());
        assert_eq!(rev.by_slot.len(), 1);
    }

    /// The presence bit of every slot of `slots` is whether `rev` has an
    /// entry for it (`rev` a tracked shard map holding these slots alone).
    fn assert_presence(rev: &Rev, slots: impl IntoIterator<Item = u32>, what: &str) {
        for s in slots {
            assert_eq!(
                rev_maybe_present(s),
                rev.by_slot.get(&s).is_some(),
                "slot {s}: {what}"
            );
        }
    }

    /// vk-desc-sync-opt: a shard map's entries are mirrored in
    /// `REV_PRESENT` through every change (set, a set that moves the slot's
    /// key, one that drops another texture's slots, remove, copy, a dropped
    /// key, a re-insert), and the map let go whole clears them; a map of the
    /// tests' own (`Rev::default`) leaves them alone. Slots of two pages of
    /// one shard near the table's end, which no other test uses.
    #[test]
    fn vk_cpu_rev_presence_bits_follow_the_entries() {
        let page = 1_199_872u32; // 128-aligned, shard (page >> 7) & 63
        let other = page + (REV_SHARDS as u32) * 128; // the same shard
        assert_eq!(rev_shard_of(page), rev_shard_of(other));
        assert!(other + 128 <= TITLE_SLOTS);
        let all = || (page..page + 128).chain(other..other + 128);
        let mut rev = Rev::sharded();
        assert_presence(&rev, all(), "empty");
        rev.set(page + 3, named(0x1a0, 1, Some(5), false));
        rev.set(page + 64, named(0x1a0, 1, Some(5), true));
        rev.set(other + 1, named(0x1b0, 2, None, false));
        assert_presence(&rev, all(), "three sets");
        // Rewritten with another key, then the key's other texture takes
        // the slots of the one that went.
        rev.set(page + 3, named(0x1b0, 2, Some(6), false));
        rev.set(page + 4, named(0x1a0, 9, Some(7), false));
        assert!(rev.by_slot.get(&(page + 64)).is_none());
        assert_presence(&rev, all(), "moved keys");
        assert!(rev.remove(page + 3).is_some() && rev.remove(page + 3).is_none());
        assert_presence(&rev, all(), "removed");
        rev.set(page + 3, named(0x1b0, 2, Some(6), false));
        assert_presence(&rev, all(), "re-inserted");
        // A copy within the page and one over slots of nothing.
        rev.copy(page + 10, page + 3, 2);
        rev.copy(other + 1, page + 100, 1);
        assert_presence(&rev, all(), "copies");
        rev.drop_key(&TexKey::Resource(0x1b0));
        assert_presence(&rev, all(), "dropped key");
        assert!(rev.by_slot.len() > 0);
        // Let go whole (as `release_slots`, under the lock).
        let gone = std::mem::replace(&mut rev, Rev::sharded());
        gone.by_slot.untrack_all();
        assert!(all().all(|s| !rev_maybe_present(s)), "let go whole");
        // A test's own map: no bits.
        let mut own = Rev::default();
        own.set(page + 5, named(0x1a0, 1, Some(5), false));
        assert!(!rev_maybe_present(page + 5));
        own.remove(page + 5);
        // Past the table: always maybe (the lock is taken).
        assert!(rev_maybe_present(TITLE_SLOTS + 7));
    }

    /// vk-desc-sync-opt: writers of the global shards on several threads,
    /// each on its own slots of one presence word (one shard): under the
    /// shard's lock every bit of the word is exactly its slot's entry (no
    /// RMW lost to a neighbour's), and without the lock a writer always sees
    /// its own last insert (`Acquire` after its `Release`) and never a bit
    /// of a slot it removed.
    #[test]
    fn vk_cpu_rev_presence_bits_hold_under_concurrent_writers() {
        let word = 1_199_488u32; // 64-aligned; no other test uses it
        assert_eq!(word % 64, 0);
        const THREADS: u32 = 8;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mine: Vec<u32> = (0..64 / THREADS).map(|k| word + t * 8 + k).collect();
                    let mut held = [false; 8];
                    let mut x = 0x9E37_79B9u32 ^ t;
                    for round in 0..4000u32 {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        let k = (x % 8) as usize;
                        let slot = mine[k];
                        {
                            let mut rev = rev_slot(slot);
                            if x & 0x100 != 0 {
                                rev.set(slot, named(0x2000 + slot as usize, 1, Some(9), false));
                                held[k] = true;
                            } else {
                                rev.remove(slot);
                                held[k] = false;
                            }
                            if round % 64 == 0 {
                                for s in word..word + 64 {
                                    assert_eq!(
                                        rev_maybe_present(s),
                                        rev.by_slot.get(&s).is_some(),
                                        "slot {s} under its shard's lock"
                                    );
                                }
                            }
                        }
                        // Only this thread writes its slots (a `release_slots`
                        // of another test may clear them: never set them).
                        if !held[k] {
                            assert!(!rev_maybe_present(slot), "slot {slot} removed");
                        } else if !rev_maybe_present(slot) {
                            assert!(rev_slot(slot).by_slot.get(&slot).is_none());
                        }
                    }
                    for &slot in &mine {
                        rev_slot(slot).remove(slot);
                        assert!(!rev_maybe_present(slot));
                    }
                });
            }
        });
    }

    /// vk-repoint-res-cut: under a shard's lock, its bit in each bucket's
    /// `KEY_SHARDS` word is exactly "the shard references the bucket", and
    /// every key of the bucket in the shard's `by_key` is a reference.
    fn assert_key_shards(rev: &Rev, keys: &[TexKey], what: &str) {
        let s = rev.shard.expect("a global shard") as usize;
        for k in keys {
            let b = key_ref_bucket(k);
            let bit = KEY_SHARDS[b].load(std::sync::atomic::Ordering::SeqCst) >> s & 1;
            let refs = rev.bucket_refs[b];
            assert_eq!(
                bit,
                u64::from(refs > 0),
                "{what}: shard {s} bucket {b} refs {refs}"
            );
            let mine = keys
                .iter()
                .filter(|o| key_ref_bucket(o) == b && rev.by_key.contains_key(o))
                .count();
            assert!(
                refs as usize >= mine,
                "{what}: shard {s} bucket {b} refs {refs} < {mine}"
            );
        }
    }

    /// vk-repoint-res-cut: keys of aligned resource addresses (as the
    /// title's objects are) spread over the buckets; the low bits of FxHash
    /// put 4,096 of them, 4 KiB apart, in one bucket (run 1794).
    #[test]
    fn vk_cpu_aligned_keys_spread_over_the_buckets() {
        for step in [0x10usize, 0x40, 0x1000, 0x10000] {
            let buckets: std::collections::HashSet<usize> = (0..4096usize)
                .map(|i| key_ref_bucket(&TexKey::Resource(0x7ff6_1000_0000 + i * step)))
                .collect();
            // 4,096 keys into 65,536 buckets: ~3,970 distinct when random.
            assert!(
                buckets.len() > 3800,
                "step {step:#x}: {} buckets",
                buckets.len()
            );
        }
    }

    /// Three 128-slot pages, each its own shard (pages 9000-9002: shards
    /// 40-42), that no other test uses.
    const KS_PAGE: u32 = 9000 * 128;

    /// vk-repoint-res-cut: the shard bits follow every change of the global
    /// shards' keys (set, a set that moves the slot's key, one that drops
    /// another texture's slots, remove, copy, a dropped key, a writer's hold
    /// with and without an entry after it), and a map let go whole clears
    /// its bits.
    #[test]
    fn vk_cpu_key_shard_bits_follow_the_keys() {
        let (p0, p1) = (KS_PAGE, KS_PAGE + 128);
        assert_ne!(rev_shard_of(p0), rev_shard_of(p1));
        let ka = 0x5ee0_0a00usize;
        let kb = 0x5ee0_0b00usize;
        let keys = [TexKey::Resource(ka), TexKey::Resource(kb)];
        let check = |slot: u32, what: &str| assert_key_shards(&rev_slot(slot), &keys, what);
        rev_slot(p0).set(p0 + 1, named(ka, 1, Some(5), false));
        rev_slot(p0).set(p0 + 2, named(ka, 1, Some(5), false));
        rev_slot(p1).set(p1 + 1, named(kb, 2, None, false));
        check(p0, "set p0");
        check(p1, "set p1");
        assert!(KEY_SHARDS[key_ref_bucket(&keys[0])].load(Relaxed) >> rev_shard_of(p0) & 1 == 1);
        // Moved to the other key, then back with another texture of `ka`.
        rev_slot(p0).set(p0 + 1, named(kb, 2, Some(6), false));
        check(p0, "moved key");
        rev_slot(p0).set(p0 + 3, named(ka, 9, Some(7), false));
        check(p0, "another texture of the key");
        // A writer's hold over a slot it then names, and one it does not.
        {
            let mut rev = rev_slot(p1);
            let h = rev.hold(&keys[0]);
            assert!(h.is_some());
            assert_key_shards(&rev, &keys, "held");
            let b = key_ref_bucket(&keys[0]);
            assert_eq!(
                KEY_SHARDS[b].load(Relaxed) >> rev_shard_of(p1) & 1,
                1,
                "held: bit set"
            );
            rev.set(p1 + 2, named(ka, 9, Some(7), false));
            rev.unhold(h);
            assert_key_shards(&rev, &keys, "held and named");
            let h = rev.hold(&keys[1]);
            rev.unhold(h);
            assert_key_shards(&rev, &keys, "held, nothing named");
        }
        // A copy across the two shards.
        {
            let mut shards = rev_masked(1 << rev_shard_of(p0) | 1 << rev_shard_of(p1));
            copy_sharded(&mut shards, p1 + 10, p0 + 1, 3);
            assert_key_shards(
                shards[rev_shard_of(p0)].as_deref().unwrap(),
                &keys,
                "copy p0",
            );
            assert_key_shards(
                shards[rev_shard_of(p1)].as_deref().unwrap(),
                &keys,
                "copy p1",
            );
        }
        // Removes and a dropped key (`p0 + 2` went when `ka`'s other
        // texture took the key; `p0 + 3` holds it now).
        assert!(rev_slot(p0).remove(p0 + 2).is_none());
        assert!(rev_slot(p0).remove(p0 + 3).is_some());
        check(p0, "removed");
        rev_slot(p1).drop_key(&keys[1]);
        check(p1, "dropped key");
        for s in [p0, p1] {
            let mut rev = rev_slot(s);
            for k in &keys {
                rev.drop_key(k);
            }
            assert_key_shards(&rev, &keys, "all gone");
            assert!(keys.iter().all(|k| rev.slots_of(k).is_empty()));
        }
        // A test's own map never touches the words.
        let mut own = Rev::sharded();
        assert!(own.hold(&keys[0]).is_none());
        own.set(p0 + 5, named(ka, 1, Some(5), false));
        own.remove(p0 + 5);
        own.by_slot.untrack_all();
    }

    /// vk-repoint-res-cut: `lock_key_shards` holds the shards that name the
    /// key (and only shards whose bit is set), and none for a bucket no
    /// shard references.
    #[test]
    fn vk_cpu_lock_key_shards_takes_only_the_keys_shards() {
        if !repoint_mask_on() {
            return;
        }
        let (p0, p1) = (KS_PAGE + 2 * 128, KS_PAGE + 2 * 128 + 5 * 128);
        let (s0, s1) = (rev_shard_of(p0), rev_shard_of(p1));
        assert_ne!(s0, s1);
        let k = 0x5ee0_1c00usize;
        let key = TexKey::Resource(k);
        let b = key_ref_bucket(&key);
        rev_slot(p0).set(p0, named(k, 1, Some(5), false));
        rev_slot(p1).set(p1, named(k, 1, Some(5), false));
        {
            let held = lock_key_shards(b).expect("two shards name the key");
            assert!(held[s0].is_some() && held[s1].is_some());
            let word = KEY_SHARDS[b].load(std::sync::atomic::Ordering::SeqCst);
            for (i, g) in held.iter().enumerate() {
                if let Some(g) = g {
                    // Held: its bit cannot clear while held, and was set
                    // when the shards were picked (unless it references
                    // nothing now, which only a writer's hold could undo).
                    assert!(word >> i & 1 == 1 || g.bucket_refs[b] == 0, "shard {i}");
                }
            }
        }
        rev_slot(p0).remove(p0);
        rev_slot(p1).remove(p1);
        assert_key_shards(&rev_slot(p0), &[key], "removed p0");
        assert_key_shards(&rev_slot(p1), &[key], "removed p1");
    }

    /// vk-repoint-res-cut: the pair `repoint` relies on ([`KEY_SHARDS`]).
    /// Writers on four shards name a key's current image the way
    /// `texture_view_fast` does (shard lock, hold, `SeqCst` image read,
    /// entry, unhold; sometimes the entry goes again), copiers copy their
    /// slots into a fifth and sixth shard the way `copy_views` does, and a
    /// swapper stores a new image (`SeqCst`) and re-points the key under
    /// `lock_key_shards` the way `repoint` does. After every re-point, no
    /// slot in any shard names an image older than the one it re-pointed
    /// to: a writer that read the old image was always seen and waited for,
    /// a copied stale entry always found.
    #[test]
    fn vk_cpu_repoint_never_misses_a_racing_writer_or_copy() {
        repoint_race(false);
    }

    /// vk-record-wave3 (`VICTORY_VK_REV_RW`): the same race with each copy's
    /// source shard held for reading, as `copy_views` holds it, so the four
    /// copiers read the writers' shards beside each other.
    #[test]
    fn vk_cpu_repoint_never_misses_a_racing_writer_or_copy_with_read_sources() {
        repoint_race(true);
    }

    /// vk-record-wave3: [`rev_masked_rw`] writes the destination shards and
    /// reads the source-only ones (a shard of both is written); two readers
    /// share a shard, a writer waits for them, and the waits are counted.
    /// `serial_`: it asserts on whole global shards and the global counters.
    #[test]
    fn serial_rev_masked_rw_reads_only_source_shards() {
        let (a, b, c) = (3usize, 4usize, 5usize);
        let held = rev_masked_rw(1 << b | 1 << c, 1 << a | 1 << b, 1 << b | 1 << c);
        for (i, g) in held.iter().enumerate() {
            match i {
                _ if i == a => assert!(matches!(g, Some(RevGuard::R(_))), "source-only shard {i}"),
                _ if i == b || i == c => assert!(matches!(g, Some(RevGuard::W(_))), "shard {i}"),
                _ => assert!(g.is_none(), "shard {i}"),
            }
        }
        // A second reader of `a` gets in; a writer of `a` does not.
        assert!(rev_shards()[a].try_read().is_ok());
        assert!(rev_shards()[a].try_write().is_err());
        assert!(rev_shards()[b].try_read().is_err());
        drop(held);
        assert!(rev_shards()[a].try_write().is_ok());
        // A take that waits is counted (for the 10 s line), by its role.
        let _ = take_copy_locks();
        let reader = rev_read(a);
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..COPY_LOCK_FLUSH {
                    drop(rev_masked_rw(1 << c, 0, 1 << c));
                }
                // `a` as a destination: it waits for the reader.
                drop(rev_masked_rw(1 << a, 0, 1 << a));
                for _ in 1..COPY_LOCK_FLUSH {
                    drop(rev_masked_rw(1 << c, 0, 1 << c));
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            drop(reader);
        });
        let st = take_copy_locks();
        assert_eq!(st[CL_CALLS], 2 * u64::from(COPY_LOCK_FLUSH), "{st:?}");
        assert!(st[CL_W_WAITED] >= 1 && st[CL_DST_WAITED] >= 1, "{st:?}");
        assert!(st[CL_WAIT_NS] >= 10_000_000, "{st:?}");
    }

    fn repoint_race(read_sources: bool) {
        use std::sync::atomic::Ordering::SeqCst;
        if !repoint_mask_on() {
            return;
        }
        // Pages 9008-9015: shards 48-55 (writers 48-51, copies 52-55); the
        // read-source run on pages 9016-9023 (shards 56-63) with its own key,
        // so the two runs can run at once.
        let base = if read_sources { 9016 } else { 9008 };
        let page = |i: u32| (base + i) * 128;
        let writers: Vec<u32> = (0..4).map(|i| page(i) + 7).collect();
        let copies: Vec<u32> = (4..8).map(|i| page(i) + 9).collect();
        let shards: std::collections::BTreeSet<usize> = writers
            .iter()
            .chain(&copies)
            .map(|&s| rev_shard_of(s))
            .collect();
        assert_eq!(shards.len(), 8);
        let k = if read_sources {
            0x5ee0_d100usize
        } else {
            0x5ee0_d000usize
        };
        let key = TexKey::Resource(k);
        let bucket = key_ref_bucket(&key);
        let cur = AtomicU64::new(1);
        let stop = std::sync::atomic::AtomicBool::new(false);
        const ROUNDS: u64 = 4000;
        std::thread::scope(|s| {
            for (w, &slot) in writers.iter().enumerate() {
                let (cur, stop) = (&cur, &stop);
                s.spawn(move || {
                    let mut x = 0x2545_F491u32 ^ w as u32;
                    while !stop.load(Relaxed) {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        let mut rev = rev_slot(slot);
                        if x % 8 == 0 {
                            rev.remove(slot);
                            continue;
                        }
                        let held = rev.hold(&key);
                        let img = cur.load(SeqCst);
                        rev.set(slot, named(k, 1, Some(img), false));
                        rev.unhold(held);
                    }
                });
            }
            for (c, &dst) in copies.iter().enumerate() {
                let (stop, writers) = (&stop, &writers);
                s.spawn(move || {
                    let mut i = c;
                    while !stop.load(Relaxed) {
                        i = (i + 1) % writers.len();
                        let src = writers[i];
                        let (sm, dm) = (1u64 << rev_shard_of(src), 1u64 << rev_shard_of(dst));
                        let mut held = if read_sources {
                            rev_masked_rw(dm, sm, dm)
                        } else {
                            rev_masked(sm | dm)
                        };
                        copy_sharded(&mut held, dst, src, 1);
                    }
                });
            }
            // A failed assert below stops the other threads (the scope
            // joins them before the panic goes on).
            struct StopOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
            impl Drop for StopOnDrop<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Relaxed);
                }
            }
            let _stop = StopOnDrop(&stop);
            let mut checked = 0;
            for round in 2..ROUNDS + 2 {
                cur.store(round, SeqCst);
                if let Some(mut held) = lock_key_shards(bucket) {
                    for rev in held.iter_mut().flatten() {
                        for slot in rev.slots_of(&key) {
                            let Some(n) = rev.by_slot.named(&slot) else {
                                continue;
                            };
                            let id = n.texture_id;
                            rev.set(slot, n.showing(id, Some(vk::Image::from_raw(round))));
                        }
                    }
                }
                // Every slot of the test, each under its shard's lock.
                for &slot in writers.iter().chain(&copies) {
                    let rev = rev_slot(slot);
                    if let Some(n) = rev.by_slot.get(&slot) {
                        let img = n.image.map_or(0, |i| i.as_raw());
                        assert!(
                            img >= round,
                            "round {round}: slot {slot} (shard {}) names stale image {img}",
                            rev_shard_of(slot)
                        );
                    }
                }
                checked += 1;
            }
            stop.store(true, Relaxed);
            assert_eq!(checked, ROUNDS);
        });
        for &slot in writers.iter().chain(&copies) {
            rev_slot(slot).remove(slot);
        }
    }

    /// WP-M25: how many slots name a texture (the audit's read-only question).
    #[test]
    fn vk_cpu_rev_counts_the_slots_that_name_a_texture() {
        let (a, b) = (TexKey::Resource(0xa0), TexKey::Resource(0xb0));
        let mut rev = Rev::default();
        rev.set(10, named(0xa0, 1, Some(5), false));
        rev.set(11, named(0xa0, 1, Some(5), true));
        rev.set(12, named(0xb0, 2, Some(6), false));
        // A slot that waits for a texture (a null; the key's texture is not
        // known yet) is a name too.
        rev.set(30, named(0xc0, 0, None, false));
        let c = TexKey::Resource(0xc0);
        assert_eq!(
            rev.counts(&[(a, 1), (b, 2), (c, 77), (TexKey::Resource(0xdead), 3)]),
            vec![2, 1, 1, 0]
        );
        // The slots were written against texture 1: another texture of the
        // key (a re-creation under the same key) is not named by them.
        assert_eq!(rev.counts(&[(a, 9), (b, 2)]), vec![0, 1]);
        // A slot rewritten with something else stops naming it.
        rev.remove(10);
        rev.remove(11);
        assert_eq!(rev.counts(&[(a, 1)]), vec![0]);
        assert!(rev.counts(&[]).is_empty());
    }

    /// WP-M28: `set` says when a write gives a texture its first name (the
    /// caller then tells `vk_tex::on_named`, outside the map's lock).
    #[test]
    fn vk_cpu_rev_set_reports_the_first_name_of_a_texture() {
        let mut rev = Rev::default();
        // A first slot names the texture; a second slot of it, and a rewrite
        // of a slot with the same texture, do not.
        assert!(rev.set(10, named(0xa0, 1, Some(5), false)));
        assert!(!rev.set(11, named(0xa0, 1, Some(5), true)));
        assert!(!rev.set(10, named(0xa0, 1, Some(5), false)));
        // Another key is its own.
        assert!(rev.set(12, named(0xb0, 2, Some(6), false)));
        assert!(!rev.set(12, named(0xb0, 2, Some(6), false)));
        // A slot that waits for a texture (id 0) names none.
        assert!(!rev.set(20, named(0xc0, 0, None, false)));
        // Another texture of a key (a re-creation under the same key) is
        // named by its first slot, and the slots of the one that went are gone.
        assert!(rev.set(13, named(0xa0, 9, Some(7), false)));
        assert_eq!(rev.slots_of(&TexKey::Resource(0xa0)), vec![13]);
        assert!(!rev.set(14, named(0xa0, 9, Some(7), false)));
        // A texture whose last slot was taken away (a null written over it)
        // is named again by the next write.
        rev.remove(13);
        rev.remove(14);
        assert!(rev.set(15, named(0xa0, 9, Some(7), false)));
        // A slot taken from one texture by another (12 was b's only slot): a
        // already has a name, so it is not new; b has none left and is named
        // again by its next write.
        assert!(!rev.set(12, named(0xa0, 9, Some(7), false)));
        assert!(rev.set(16, named(0xb0, 2, Some(6), false)));
        // The same texture of a key the map knows as waiting (id 0): its
        // slots are counted as names, so the texture's own write is not new.
        assert!(!rev.set(21, named(0xc0, 5, Some(8), false)));
    }

    /// vk-desc-sync-fast: a copy's pins and unpins cancel as multisets; the
    /// pages' net counts are those of the whole lists.
    #[test]
    fn vk_cpu_copy_pins_cancel_their_unpins_as_multisets() {
        let r = |s: u64, e: u64| Range { start: s, end: e };
        let mut pins = vec![r(0, 64), r(128, 256), r(0, 64), r(512, 600)];
        let mut unpins = vec![r(0, 64), r(300, 400), r(512, 600), r(512, 600)];
        let net = |p: &[Range], u: &[Range]| {
            let mut m = std::collections::BTreeMap::<Range, i32>::new();
            p.iter().for_each(|x| *m.entry(*x).or_default() += 1);
            u.iter().for_each(|x| *m.entry(*x).or_default() -= 1);
            m.retain(|_, v| *v != 0);
            m
        };
        let before = net(&pins, &unpins);
        cancel_pin_pairs(&mut pins, &mut unpins);
        assert_eq!(net(&pins, &unpins), before);
        assert_eq!(pins, vec![r(0, 64), r(128, 256)]);
        assert_eq!(unpins, vec![r(300, 400), r(512, 600)]);
        let (mut p, mut u) = (vec![r(1, 2)], vec![]);
        cancel_pin_pairs(&mut p, &mut u);
        assert_eq!((p, u), (vec![r(1, 2)], vec![]));
    }

    /// WP-M28: a copy reports the textures it names for the first time. A
    /// copy's sources already name theirs, so a plain copy reports none; one
    /// whose run overlaps itself and overwrites a texture's only slot names it
    /// again at its new slot.
    #[test]
    fn vk_cpu_rev_copy_reports_the_textures_it_names_first() {
        let (a, b) = (TexKey::Resource(0xa0), TexKey::Resource(0xb0));
        let mut rev = Rev::default();
        rev.set(10, named(0xa0, 1, Some(5), false));
        rev.set(11, named(0xb0, 2, Some(6), true));
        let (ops, first) = rev.copy(20, 10, 2);
        assert_eq!(ops.len(), 2);
        assert!(first.is_empty(), "both were named already: {first:?}");
        assert_eq!(rev.slots_of(&a), vec![10, 20]);
        // Nothing copied, nothing reported.
        assert!(rev.copy(100, 200, 5).1.is_empty());
        // 10, 11 go to 11, 12: slot 11 of texture b is taken by a, and b's
        // copy lands at 12 (slot 21 still names b: not new).
        let (_, first) = rev.copy(11, 10, 2);
        assert!(first.is_empty(), "{first:?}");
        // With no other slot, b's copy to 12 is its first name again.
        let mut rev = Rev::default();
        rev.set(10, named(0xa0, 1, Some(5), false));
        rev.set(11, named(0xb0, 2, Some(6), true));
        let (_, first) = rev.copy(11, 10, 2);
        assert_eq!(first, vec![(b, 2)]);
        assert_eq!(rev.slots_of(&a), vec![10, 11]);
        assert_eq!(rev.slots_of(&b), vec![12]);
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
            gone_entries: n.gone_entries - before.gone_entries,
            unknown_shapes: n.unknown_shapes - before.unknown_shapes,
            other_kinds: n.other_kinds - before.other_kinds,
            not_ours: n.not_ours - before.not_ours,
            texels: n.texels - before.texels,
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
        // r1u: typed views are storage descriptors unless VICTORY_VK_TYPED_AS_RAW=0.
        // r1v: with the texel array, storage here and a texel descriptor in binding 1.
        let (typed_srv, typed_uav) = if typed_as_raw() || b.heap.has_texel_array() {
            (NullKind::Storage, NullKind::Storage)
        } else {
            (NullKind::UniformTexel, NullKind::StorageTexel)
        };
        assert_eq!(kind_at(6), Some(typed_srv));
        assert_eq!(kind_at(8), Some(typed_uav));
        if b.heap.has_texel_array() {
            let texel_null = b.heap.texel_slot_bytes(3);
            assert_eq!(got.texels, 2, "the two typed views: {got:?}");
            for s in [6, 8] {
                assert_ne!(b.heap.texel_slot_bytes(s), texel_null, "slot {s}'s texel");
                assert_ne!(b.heap.texel_slot_bytes(s), b.heap.slot_bytes(s), "slot {s}");
            }
        }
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

    /// Ranges [`take_cpu_writes`] adds to the engine's (the vk child has no
    /// xmem protector, so its CPU watches are inert): what a fault would
    /// have reported.
    pub(super) static INJECTED_CPU_WRITES: Mutex<Vec<Range>> = Mutex::new(Vec::new());

    // vk-lead 12-02 (H08, run 1118): a placed heap in memory the kernel does
    // not watch (the title's heaps sit in section views) gets the engine's CPU
    // watch, not the untracked warning; the ranges the watch reports are read
    // after the take and their records mirrored; a range outside the heap is
    // cut to it. On the old code the heap was untracked and nothing mirrored.
    #[test]
    fn gpu_vk_a_heap_the_kernel_cannot_watch_is_synced_from_the_engines_cpu_watch() {
        if !in_vk("gpu_vk_a_heap_the_kernel_cannot_watch_is_synced_from_the_engines_cpu_watch") {
            return;
        }
        let b = backend();
        // Not write-watched: the kernel watch is not there for this heap.
        let mem = victory_vk::platform::host_alloc(MIB, false).expect("heap memory");
        let base = mem.ptr as usize;
        let before = counts();
        let views = make_heap(0, 256, true, Some(base));
        assert_eq!(
            since(before).untracked_heaps,
            0,
            "a placed heap the kernel cannot watch is watched by the engine"
        );
        let cpu = make_heap(0, 16, false, None);
        let data = (title() + 0x60000) as u64;
        create_cbv(cpu.handle(0), data, 256);
        crate::descriptor::sync_heaps();

        // A raw record and no report: not seen (the watch is the only source).
        let before = counts();
        write_raw(views.handle(50), record_at(cpu.handle(0)));
        crate::descriptor::sync_heaps();
        assert_eq!(since(before).raw_slots, 0);
        assert_eq!(b.heap.title_of(50), None);

        // The watch reports the slot's unit (and a range past the heap's end,
        // which is cut): mirrored by the queue's Execute, as the title's
        // lists are submitted (run 1119: nothing called the sync under vk).
        let slot_at = views.handle(50) as u64;
        INJECTED_CPU_WRITES.lock().unwrap().extend([
            Range::new(slot_at & !0xfff, 0x1000),
            Range::new(base as u64 + 256 * 32, 0x1000),
        ]);
        let q = crate::queue::for_tests::queue(0);
        let before = counts();
        crate::queue::for_tests::execute_lists(q, &[]);
        let got = since(before);
        assert_eq!((got.raw_slots, got.written), (1, 1), "{got:?}");
        assert_eq!(b.heap.title_of(50), range(data, 256));

        // Reported again, unchanged: looked at, not mirrored.
        INJECTED_CPU_WRITES
            .lock()
            .unwrap()
            .push(Range::new(slot_at & !0xfff, 0x1000));
        let before = counts();
        crate::descriptor::sync_heaps();
        assert_eq!(since(before).raw_slots, 0);

        assert_eq!(release(q), 0);
        drop((views, cpu));
        victory_vk::platform::host_free(mem);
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

    // ---- P3b: textures, on the card ----

    /// `CreateCommittedResource` of a 64 x 64 RGBA8 texture of `mips` mips
    /// with the resource `flags` (4: unordered access), through the device's
    /// table.
    fn committed_texture(mips: u16, flags: u32) -> This {
        let heap = [1u32, 0, 0, 0, 0];
        let mut desc = [0u32; 14];
        desc[0] = 3;
        desc[4] = 64;
        desc[6] = 64;
        desc[7] = 1 | u32::from(mips) << 16;
        desc[8] = 28;
        desc[9] = 1;
        desc[12] = flags;
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(
                This,
                *const [u32; 5],
                u32,
                *const [u32; 14],
                u32,
                *const std::ffi::c_void,
                *const Iid,
                *mut This,
            ) -> HRESULT,
        >(dev(), 0xd8);
        assert_eq!(
            create(dev(), &heap, 0, &desc, 0, std::ptr::null(), &iid, &mut out),
            S_OK
        );
        out
    }

    fn make_srv(resource: This, words: [u32; 10], handle: u64) {
        slot::<extern "system" fn(This, This, *const [u32; 10], u64)>(dev(), 0x90)(
            dev(),
            resource,
            &words,
            handle,
        );
    }

    fn make_uav(resource: This, words: [u32; 10], handle: u64) {
        slot::<extern "system" fn(This, This, This, *const [u32; 10], u64)>(dev(), 0x98)(
            dev(),
            resource,
            std::ptr::null(),
            &words,
            handle,
        );
    }

    /// The default shader view of a 2-D texture: format 28, mip 0, one mip.
    fn srv_2d() -> [u32; 10] {
        srv_look(28, 4, 0x1688, [0, 1, 0, 0, 0, 0])
    }

    /// The default unordered view of a 2-D texture: format 28, mip 0.
    fn uav_2d() -> [u32; 10] {
        uav_look(28, 4, [0; 8])
    }

    /// The image of the texture the table made for `resource`.
    fn image_of(resource: This) -> vk::Image {
        let key = TexKey::Resource(resource as usize);
        let t = crate::vk_tex::global()
            .lookup(&key)
            .expect("the texture was made for its view");
        t.texture().image
    }

    /// The prelude (the images' first transition) goes out, and is waited for:
    /// a texture is not retired with its creation still queued.
    fn flush_prelude(b: &'static Backend) {
        use victory_vk::submit::QueueKind;
        let h = b.submit.handle();
        let e = h
            .run_item(
                QueueKind::Graphics,
                victory_mem::GpuEpoch::default(),
                &mut |dev, cb| b.prelude.record(dev, cb),
            )
            .expect("the prelude runs");
        assert!(
            h.wait_epoch(e, 10_000_000_000).expect("the wait"),
            "the prelude finished (10 s)"
        );
    }

    /// `forget_image` as `tex::retire` calls it, for the slots it names (sorted).
    fn index_of(b: &Backend, image: vk::Image) -> Vec<(u32, NullKind)> {
        let mut slots =
            b.views
                .forget_image(image, b.submit.retire(), b.submit.handle().submitted());
        slots.sort_by_key(|&(s, _)| s);
        slots
    }

    // P3b, vk-lead 12-02: a committed texture's shader and unordered views,
    // made through the device's table, write that image's descriptors: each
    // slot is of its kind, the view cache's index has it (`forget_image` names
    // the slot and its kind), the reverse map keeps it under the texture's
    // key, and `textures_pending` does not move. A slot that names an image
    // and is written with a buffer lets go of the image first; a view the
    // texture cannot show is a null, counted apart.
    #[test]
    fn gpu_vk_texture_views_land_in_the_heap_and_the_view_index() {
        if !in_vk("gpu_vk_texture_views_land_in_the_heap_and_the_view_index") {
            return;
        }
        let b = backend();
        let base = title() + 7 * MIB;
        let heap = make_heap(0, 256, true, Some(base));
        let data = (base + 0x20000) as u64;
        let resource = committed_texture(1, 4);
        let key = TexKey::Resource(resource as usize);
        // Slot 10 holds a buffer first, so the texture has something to let go of.
        create_cbv(heap.handle(10), data, 256);
        assert_eq!(b.heap.title_of(10), range(data, 256));
        let (before, tex_before) = (counts(), tex_counts());
        make_srv(resource, srv_2d(), heap.handle(10));
        make_uav(resource, uav_2d(), heap.handle(11));
        make_srv(resource, srv_2d(), heap.handle(13));
        let got = since(before);
        assert_eq!(
            (got.textures_pending, got.written, got.nulls, got.refused),
            (0, 0, 0, 0),
            "{got:?}"
        );
        let tex_got = tex_counts();
        assert_eq!(tex_got.views - tex_before.views, 3, "{tex_got:?}");
        assert_eq!(tex_got.unsupported, tex_before.unsupported);
        assert_eq!(
            b.heap.title_of(10),
            None,
            "the buffer it replaced is let go of"
        );
        assert_eq!(kind_at(10), Some(NullKind::SampledImage));
        assert_eq!(kind_at(11), Some(NullKind::StorageImage));
        let image = image_of(resource);
        {
            let rev = rev();
            assert_eq!(rev.slots_of(&key), vec![10, 11, 13]);
            for s in [10, 11, 13] {
                assert_eq!(rev.by_slot[&s].image, Some(image));
            }
        }
        // A view the texture cannot show: a format of another family. A null
        // of its kind, kept in the map without an image, counted as unsupported.
        let before = counts();
        let unsupported = tex_counts().unsupported;
        make_srv(
            resource,
            srv_look(91, 4, 0x1688, [0, 1, 0, 0, 0, 0]),
            heap.handle(12),
        );
        assert_eq!(since(before).textures_pending, 0);
        assert_eq!(tex_counts().unsupported, unsupported + 1);
        assert_eq!(kind_at(12), Some(NullKind::SampledImage));
        assert_eq!(rev().by_slot[&12].image, None);
        // The buffer comes back to slot 10: the texture lets go of it.
        create_cbv(heap.handle(10), data, 256);
        assert_eq!(b.heap.title_of(10), range(data, 256));
        assert_eq!(kind_at(10), Some(NullKind::Uniform));
        assert_eq!(rev().slots_of(&key), vec![11, 12, 13]);
        // The view cache's index names the slots still on the image, with their
        // kinds, and not slot 10 or the null at 12.
        assert_eq!(
            index_of(b, image),
            vec![(11, NullKind::StorageImage), (13, NullKind::SampledImage)]
        );
        // (`forget_image` is what the texture's retire does; its callers null.)
        for (s, k) in [(11, NullKind::StorageImage), (13, NullKind::SampledImage)] {
            let _ = b.heap.write_null(s, k);
        }
        flush_prelude(b);
        drop(heap);
        release(resource);
        vvl_clean();
    }

    // P3b, vk-lead 12-02 (D4): releasing the texture retires it in vk-mem's
    // order: the slots naming it (the views and a copy of one, which the copy
    // noted) are the ones `forget_image` returns for nulling before the image
    // goes, so none of them keeps a descriptor of it, and the reverse map's
    // entries for the key go with the next sweep. A copy over a slot that held
    // a texture takes it away.
    #[test]
    fn gpu_vk_releasing_a_texture_nulls_its_slots_copies_included() {
        if !in_vk("gpu_vk_releasing_a_texture_nulls_its_slots_copies_included") {
            return;
        }
        let b = backend();
        let base = title() + 8 * MIB;
        let heap = make_heap(0, 256, true, Some(base));
        let data = (base + 0x20000) as u64;
        let resource = committed_texture(1, 4);
        let key = TexKey::Resource(resource as usize);
        make_srv(resource, srv_2d(), heap.handle(10));
        make_uav(resource, uav_2d(), heap.handle(11));
        let image = image_of(resource);
        flush_prelude(b);
        // The copy of the two slots, inside the heap: the destinations name
        // the image too (kinds, the map, the index).
        let before = counts();
        copy_simple(2, heap.handle(20), heap.handle(10), 0);
        let got = since(before);
        assert_eq!(
            (got.copied_slots, got.textures_pending, got.written),
            (2, 0, 0)
        );
        assert_eq!(kind_at(20), Some(NullKind::SampledImage));
        assert_eq!(kind_at(21), Some(NullKind::StorageImage));
        assert_eq!(rev().slots_of(&key), vec![10, 11, 20, 21]);
        // A buffer copied over slot 21: the texture lets go of it.
        create_cbv(heap.handle(30), data, 256);
        copy_simple(1, heap.handle(21), heap.handle(30), 0);
        assert_eq!(b.heap.title_of(21), range(data, 256));
        assert_eq!(rev().slots_of(&key), vec![10, 11, 20]);
        // The release: the views of the image leave the view cache with it.
        let views = b.views.counts().0;
        let retired = crate::vk_tex::counters();
        let pruned = tex_counts().pruned;
        release(resource);
        let after = crate::vk_tex::counters();
        assert_eq!(after.retired, retired.retired + 1, "{after:?}");
        assert_eq!(after.dead_depth, 0, "the drain ran in the release");
        assert_eq!(
            b.views.counts().0,
            views - 2,
            "the image's two views were retired with it"
        );
        // `tex::retire` took every slot out of the index (and nulled them): it
        // has none left to give.
        assert_eq!(index_of(b, image), vec![]);
        // The reverse map forgot the key at the release (`forget_key`, step 3
        // of `Textures::release`, WP-20b), counted with the pruned: no sweep
        // is needed, and a texture made under the same key adopts nothing.
        assert!(rev().slots_of(&key).is_empty());
        assert_eq!(tex_counts().pruned, pruned + 3);
        drop(heap);
        vvl_clean();
    }

    // P3b, vk-lead 12-02 (WP-20b): `repoint` decodes the slots of a key again
    // against another image: each moves in the view cache's index to the new
    // image (so the old one's forget finds none), holds the new image's
    // descriptor, and a slot that waited for a texture (a null) is filled. A
    // key no slot names is left alone.
    #[test]
    fn gpu_vk_repoint_moves_the_slots_to_another_image() {
        if !in_vk("gpu_vk_repoint_moves_the_slots_to_another_image") {
            return;
        }
        let b = backend();
        let base = title() + 9 * MIB;
        let heap = make_heap(0, 256, true, Some(base));
        let (a, c) = (committed_texture(1, 4), committed_texture(1, 4));
        let (key_a, key_c) = (TexKey::Resource(a as usize), TexKey::Resource(c as usize));
        make_srv(a, srv_2d(), heap.handle(20));
        make_uav(a, uav_2d(), heap.handle(21));
        make_srv(c, srv_2d(), heap.handle(30));
        let (image_a, image_c) = (image_of(a), image_of(c));
        assert_ne!(image_a, image_c);
        // A slot of `a` that waits for its texture: a null in the map.
        let waiting = Named::new(
            key_a,
            View::Shader(a as usize, Some(srv_2d())),
            false,
            0,
            None,
        );
        assert!(b.heap.write_null(22, NullKind::SampledImage).is_ok());
        rev().set(22, waiting);
        flush_prelude(b);

        let texture_c = crate::vk_tex::global()
            .lookup(&key_c)
            .expect("the texture of c");
        // A key no slot names: nothing happens.
        let (counted, mapped) = (tex_counts(), rev().by_slot.len());
        repoint(TexKey::Resource(0xdead_0000), &texture_c);
        assert_eq!((tex_counts(), rev().by_slot.len()), (counted, mapped));
        assert_eq!(rev().by_slot[&20].image, Some(image_a));
        // vk-fix-slot-audit: the views the re-point writes are made first
        // (the UAV of slot 21: c's own slot 30 made the SRV one), once; the
        // re-point then makes none.
        let cur = texture_c.texture();
        let made = prepare_views(key_a, cur.image, &cur.desc, cur.first_level, false);
        assert_eq!(made, 1, "the storage view of c's image");
        assert_eq!(
            prepare_views(key_a, cur.image, &cur.desc, cur.first_level, false),
            0,
            "made already"
        );
        drop(cur);
        let views_before = b.views.counts().0;
        // The slots of `a` go to the image of `c`.
        repoint(key_a, &texture_c);
        assert_eq!(
            b.views.counts().0,
            views_before,
            "no view made by the re-point"
        );
        let counted_after = tex_counts();
        assert_eq!(counted_after.repoints, counted.repoints + 1);
        assert_eq!(counted_after.repointed_slots, counted.repointed_slots + 3);
        {
            let rev = rev();
            assert_eq!(rev.slots_of(&key_a), vec![20, 21, 22]);
            for s in [20, 21, 22] {
                let n = &rev.by_slot[&s];
                assert_eq!((n.image, n.texture_id), (Some(image_c), texture_c.id()));
            }
        }
        // The old image's index has none of them; the new one's has them and
        // its own slot.
        assert_eq!(index_of(b, image_a), vec![]);
        assert_eq!(
            index_of(b, image_c),
            vec![
                (20, NullKind::SampledImage),
                (21, NullKind::StorageImage),
                (22, NullKind::SampledImage),
                (30, NullKind::SampledImage)
            ]
        );
        for (s, k) in [
            (20, NullKind::SampledImage),
            (21, NullKind::StorageImage),
            (22, NullKind::SampledImage),
            (30, NullKind::SampledImage),
        ] {
            let _ = b.heap.write_null(s, k);
        }
        drop(texture_c);
        drop(heap);
        release(a);
        release(c);
        vvl_clean();
    }

    /// The image array's word of `slot` is a null.
    fn image_null_at(b: &Backend, slot: u32) -> bool {
        let (_, nulls) = b.heap.image_array_words().expect("the image array");
        let w = b
            .heap
            .image_slot_shadow_word(slot)
            .expect("a slot of the heap");
        w == 0 || nulls.contains(&w)
    }

    // vk-fix-slot-audit (playtest-house-20261209: device lost reading an image
    // destroyed 14-19 s before). A retire takes its image's slots out of the
    // view index, then nulls them; a `CopyDescriptors` of one of them in
    // between read the reverse map (which never forgets a retired image) and
    // noted the copy under the image *after* the take: an index entry no
    // retire takes again, on a slot holding the image's descriptor, which was
    // then destroyed. Now the take leaves the image dying (a checked note is
    // refused) and the copy gives the destination the image null, in the map
    // too. The other order (the copy noted first, the retire's null landed
    // before the copy's store) is caught by the check after the stores.
    #[test]
    fn gpu_vk_a_copy_racing_a_retire_never_keeps_the_dying_image() {
        if !in_vk("gpu_vk_a_copy_racing_a_retire_never_keeps_the_dying_image") {
            return;
        }
        let b = backend();
        let base = title() + 10 * MIB;
        let heap = make_heap(0, 256, true, Some(base));
        let resource = committed_texture(1, 4);
        let key = TexKey::Resource(resource as usize);
        flush_prelude(b);
        for unfixed in [true, false] {
            UNFIXED[FIX_COPY].store(unfixed, Relaxed);
            make_srv(resource, srv_2d(), heap.handle(10));
            let image = image_of(resource);
            assert!(!image_null_at(b, 10));
            // The image's retire (`tex::retire_image`), between its take and
            // its nulls.
            let (slots, tomb) =
                b.views
                    .forget_image_held(image, b.submit.retire(), b.submit.handle().submitted());
            assert_eq!(slots, vec![(10, NullKind::SampledImage)]);
            // The title copies slot 10, still holding the descriptor, to 20.
            copy_simple(1, heap.handle(20), heap.handle(10), 0);
            let (held, listed) = (!image_null_at(b, 20), b.views.slot_image(20));
            if unfixed {
                // The bug: 20 holds the dying image, listed where no retire
                // looks again (the retire's take is done: `slots` above).
                assert!(held, "before the fix the copy keeps the descriptor");
                assert_eq!(listed, Some((image, NullKind::SampledImage)));
            } else {
                assert!(!held, "the copy of a dying image is the image null");
                assert_eq!(listed, None, "and not in the index");
                assert_eq!(rev().by_slot[&20].image, None, "nor in the map");
                assert_eq!(rev().by_slot[&20].key, key, "the key stays for a repoint");
            }
            // The retire's nulls, then the image is gone.
            for s in [10, 20] {
                let _ = b.heap.write_null(s, NullKind::SampledImage);
                b.views.slot_cleared(s);
            }
            tomb.lift();
        }
        UNFIXED[FIX_COPY].store(false, Relaxed);
        // The other order: the copy noted 30 before the take, and its store
        // landed after the retire's null of 30.
        make_srv(resource, srv_2d(), heap.handle(10));
        let image = image_of(resource);
        let bytes = b.views.image_descriptors(image)[0];
        b.views.note_slot(image, 30, NullKind::SampledImage);
        let gen0 = b.views.take_gen();
        let (slots, tomb) =
            b.views
                .forget_image_held(image, b.submit.retire(), b.submit.handle().submitted());
        // (The sync may have decoded slot 20's copied record again since: it
        // names the texture, so 20 is the image's too.)
        let slots: Vec<u32> = slots.into_iter().map(|(s, _)| s).collect();
        assert!(slots.contains(&10) && slots.contains(&30), "{slots:?}");
        let _ = b.heap.write_null(30, NullKind::SampledImage);
        b.heap.write_image(30, &bytes).expect("the copy's store");
        let mut noted = vec![Some(image)];
        copy_retire_check(b, 30, gen0, &mut noted);
        assert_eq!(noted, vec![None]);
        assert!(
            image_null_at(b, 30),
            "the check nulls what the retire missed"
        );
        assert_eq!(b.views.slot_image(30), None);
        // An unchanged generation: nothing to check (a copy beside no retire).
        let mut kept = vec![Some(image)];
        copy_retire_check(b, 30, b.views.take_gen(), &mut kept);
        assert_eq!(kept, vec![Some(image)]);
        let _ = b.heap.write_null(10, NullKind::SampledImage);
        tomb.lift();
        drop(heap);
        release(resource);
        vvl_clean();
    }

    // vk-fix-slot-audit: `Rev::set` drops the slots of a key's other texture
    // from the reverse map only; such a slot stayed in the view index. When
    // the title then wrote a buffer view over it, `leave_image` (keyed on the
    // map's entry) left the index alone, and the image's retire later nulled
    // the slot's binding 0, the buffer's descriptor (and let its pin go
    // unaccounted). Now the index lets go of any image-kind slot written with
    // a non-image, under the slot's shard lock.
    #[test]
    fn gpu_vk_a_slot_the_map_dropped_leaves_the_index_when_overwritten() {
        if !in_vk("gpu_vk_a_slot_the_map_dropped_leaves_the_index_when_overwritten") {
            return;
        }
        let b = backend();
        let base = title() + 11 * MIB;
        let heap = make_heap(0, 256, true, Some(base));
        let data = (base + 0x20000) as u64;
        let resource = committed_texture(1, 4);
        let key = TexKey::Resource(resource as usize);
        flush_prelude(b);
        for unfixed in [true, false] {
            UNFIXED[FIX_LEAVE].store(unfixed, Relaxed);
            make_srv(resource, srv_2d(), heap.handle(10));
            let image = image_of(resource);
            let id = crate::vk_tex::global()
                .lookup(&key)
                .expect("the texture")
                .id();
            assert_eq!(
                b.views.slot_image(10),
                Some((image, NullKind::SampledImage))
            );
            // Another texture of the key names slot 11 (same shard): the map
            // drops slot 10, the index keeps it.
            rev().set(
                11,
                Named::new(
                    key,
                    View::Shader(resource as usize, Some(srv_2d())),
                    false,
                    id + 1_000_000,
                    None,
                ),
            );
            assert!(!rev().by_slot.contains_key(&10));
            assert_eq!(
                b.views.slot_image(10),
                Some((image, NullKind::SampledImage))
            );
            // The title writes a buffer view over slot 10.
            create_cbv(heap.handle(10), data, 256);
            assert_eq!(kind_at(10), Some(NullKind::Uniform));
            assert!(image_null_at(b, 10));
            let taken = index_of(b, image);
            if unfixed {
                // The bug: the image's retire would null the buffer's slot.
                assert_eq!(taken, vec![(10, NullKind::SampledImage)]);
            } else {
                assert_eq!(taken, vec![], "the buffer's slot is no image's");
            }
        }
        UNFIXED[FIX_LEAVE].store(false, Relaxed);
        drop(heap);
        release(resource);
        vvl_clean();
    }

    // vk-fix-slot-audit: the slot audit's classes on facts read together (run
    // 1822's audit read the map and the heap 100-300 ms apart). A depth
    // texture's unordered view names its twin, not the current image: not
    // "not current" (1822's 316). A slot holding a live view the index does
    // not list it under is "unindexed" (the image's retire would miss it);
    // one holding no live view is "dangling".
    #[test]
    fn vk_cpu_slot_audit_classes() {
        use slot_audit::{Books, Class, Snap, classify};
        let (cur, twin, old, other) = (
            vk::Image::from_raw(0x100),
            vk::Image::from_raw(0x200),
            vk::Image::from_raw(0x300),
            vk::Image::from_raw(0x400),
        );
        let (w_cur, w_twin, w_old, w_other) = (0x11u64, 0x22, 0x33, 0x44);
        let live: HashMap<u64, vk::Image> =
            [(w_cur, cur), (w_twin, twin), (w_old, old), (w_other, other)].into();
        let words_of: HashMap<vk::Image, Vec<u64>> = [
            (cur, vec![w_cur]),
            (twin, vec![w_twin]),
            (old, vec![w_old]),
            (other, vec![w_other]),
        ]
        .into();
        let current: HashMap<u64, Option<(vk::Image, Vec<vk::Image>)>> =
            [(7, Some((cur, vec![twin]))), (9, None)].into();
        let books = Books {
            live: &live,
            words_of: &words_of,
            current: &current,
            nulls: [0xAA, 0xBB],
        };
        let key = TexKey::Resource(0x1000);
        let snap = |entry: Option<(TexKey, u64, Option<vk::Image>)>,
                    mapped: u64,
                    indexed: Option<vk::Image>| Snap {
            slot: 5,
            entry,
            mapped,
            shadow: mapped,
            indexed,
        };
        let c = |s: Snap| classify(&s, &books);
        // Sound: the current image, a twin, a null.
        assert_eq!(c(snap(Some((key, 7, Some(cur))), w_cur, Some(cur))), vec![]);
        assert_eq!(
            c(snap(Some((key, 7, Some(twin))), w_twin, Some(twin))),
            vec![]
        );
        assert_eq!(c(snap(Some((key, 7, None)), 0xAA, None)), vec![]);
        assert_eq!(c(snap(None, 0, None)), vec![]);
        // An old image of the texture (a repoint missed it): not current.
        assert_eq!(
            c(snap(Some((key, 7, Some(old))), w_old, Some(old))),
            vec![Class::NotCurrent]
        );
        // A texture that is gone.
        assert_eq!(
            c(snap(Some((key, 9, Some(cur))), w_cur, Some(cur))),
            vec![Class::NotCurrent]
        );
        // The map names one image, the heap holds another's view.
        assert_eq!(
            c(snap(Some((key, 7, Some(cur))), w_other, Some(other))),
            vec![Class::Wrong]
        );
        // No map entry: untracked; harmless while the index lists it.
        assert_eq!(c(snap(None, w_cur, Some(cur))), vec![Class::Untracked]);
        // Not under its image in the index: the image's retire misses it.
        assert_eq!(
            c(snap(None, w_cur, None)),
            vec![Class::Untracked, Class::Unindexed]
        );
        assert_eq!(
            c(snap(Some((key, 7, Some(cur))), w_cur, Some(other))),
            vec![Class::Unindexed]
        );
        // A descriptor of no live view.
        assert_eq!(
            c(snap(None, 0x99, None)),
            vec![Class::Untracked, Class::Dangling]
        );
        // The heap and the shadow differ.
        let mut s = snap(Some((key, 7, Some(cur))), w_cur, Some(cur));
        s.shadow = 0xAA;
        assert_eq!(c(s), vec![Class::Diverged]);
    }

    // vk-take-pin-batch: a key's slot set across the list/hash boundary
    // behaves as a plain set (inserts twice, removes of absent slots, growth
    // past `KEY_SET_BIG` and shrinking back), checked against a BTreeSet.
    #[test]
    fn vk_cpu_key_slot_set_big_matches_a_plain_set() {
        use std::collections::BTreeSet;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut saw_big = false;
        for round in 0..40 {
            let mut set = KeySlotSet::default();
            let mut want = BTreeSet::new();
            // Rounds alternate between a pool that stays small and one that
            // grows well past the threshold.
            let pool = if round % 2 == 0 { 20 } else { 400 };
            for _ in 0..3000 {
                let s = rnd(pool) as u32;
                if rnd(3) == 0 {
                    set.remove(s);
                    want.remove(&s);
                } else {
                    set.insert(s);
                    want.insert(s);
                }
                saw_big |= matches!(set, KeySlotSet::Big(_));
                assert_eq!(set.len(), want.len());
                assert_eq!(set.is_empty(), want.is_empty());
            }
            assert_eq!(
                set.to_sorted_vec(),
                want.iter().copied().collect::<Vec<_>>()
            );
            let mut each = Vec::new();
            set.for_each(|s| each.push(s));
            each.sort_unstable();
            assert_eq!(each, want.iter().copied().collect::<Vec<_>>());
            // Emptied whole, it is `Empty` again.
            for s in want.clone() {
                set.remove(s);
            }
            assert!(set.is_empty() && matches!(set, KeySlotSet::Empty));
        }
        assert!(saw_big, "the large pool never made a Big set");
    }

    // WP-M17: a slot filled before a grow reads the new image after it (a
    // class B texture made with only its tail mapped; `slot_after_grow.rs`).
    mod slot_after_grow;
}
