//! The title builder's own geometry formats, decoded on the CPU for the
//! card's builder: meshlet-compressed indices (`IndexFormat == 53`) as
//! `R16_UINT` and 24-24-16 quantised positions (`VertexFormat == 16`) as
//! `R32G32B32_SFLOAT` (formats worked out from
//! `XboxBvhBuilder.dll::LoadTriangles`; LARP (GPL-3.0) `crates/larp-gpu/src/bvh.rs`
//! `packed_indices` reads the same layout).
//!
//! `VICTORY_VK_RT_DECODE_CACHE` (default on; `=0` the old per-build decode):
//! a source buffer is checked rather than decoded again. Its bytes (exactly
//! those the decode reads, and the parameters it reads them with) are hashed
//! (XXH3-128); a decoded copy of the same bytes, kept in a long-lived block
//! (`victory_vk::rt::decoded`), is given to the build instead of a new
//! decode into the recording's scratch. The hash is taken before a decode,
//! so a source the title changes while it is read is decoded again at the
//! next build (its stored hash is of the older bytes). The checks of what
//! may be read keep their old answers, with fewer `VirtualQuery` walks (one
//! per contiguous span instead of up to 256 KiB past the vertex indices).
//! The hash is also the build's content: a BLAS build whose descriptors and
//! decoded sources match the structure already at its address need not run
//! (`VICTORY_VK_RT_SKIP_SAME`, `host::build_blas_batch`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use victory_vk::device::Device;
use victory_vk::rt::BuildScratch;
use victory_vk::rt::decoded::{DecodeArena, DecodedBlock};

use super::{
    R_DECODE, R_DECODE_BAR, R_DECODE_FALLBACK, R_DECODE_FINAL_HIT, R_DECODE_HIT, R_DECODE_MISS,
    R_DECODE_NS, R_HYBRID_REHYDRATE, R_VQ, R_VQ_HYBRID, R_VQ_MEMO, rt10,
};

// ---------------------------------------------------------------------------
// Hybrid B3 geometry slab hooks (zero-VirtualQuery + FINAL fast path)
// ---------------------------------------------------------------------------

/// Result of querying a `[addr, addr + max_bytes)` range inside a `HYBRID_B`
/// geometry slab (`hybrid_geom`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridReadable {
    /// `[addr, addr + len)` is host-committed and readable (`len` stops at any
    /// unallocated or non-finals-decommitted hole).
    Committed(u64),
    /// `[addr, addr + len)` is valid `HYBRID_B` geometry, but at least one
    /// 64 KiB page inside `[addr, addr + len)` is `finals_decommit`ed
    /// (`decommitted_kind == 2`, `decommitted_4k != 0`) and must be rehydrated
    /// via [`HybridGeomHooks::ensure_readable`] before CPU reads.
    DecommittedFinal(u64),
}

/// Lock-free callbacks registered once by `victory-hle::modules::xmem::hybrid_geom`
/// so `vkrt::decode` can query `HYBRID_B` slabs without `VirtualQuery`, trust
/// cached `FINAL` decodes without host reads/hashing, rehydrate `finals_decommit`ed
/// geometry on `DecodeCache` miss, and guard leaf CPU reads against concurrent
/// `MEM_DECOMMIT`.
#[derive(Clone, Copy)]
pub struct HybridGeomHooks {
    pub readable_len: fn(addr: u64, max_bytes: usize) -> Option<HybridReadable>,
    pub ensure_readable: fn(addr: u64, len: usize) -> bool,
    pub final_stamp: fn(addr: u64, len: usize) -> Option<u64>,
    pub with_read_guard: fn(&mut dyn FnMut()),
}

static HYBRID_HOOKS: OnceLock<HybridGeomHooks> = OnceLock::new();

/// Registers the `HYBRID_B` geometry slab callbacks (once per process).
pub fn register_hybrid_geom_hooks(hooks: HybridGeomHooks) {
    let _ = HYBRID_HOOKS.set(hooks);
}

#[cfg(test)]
thread_local! {
    static TEST_HYBRID_HOOKS: std::cell::Cell<Option<HybridGeomHooks>> =
        const { std::cell::Cell::new(None) };
    static TEST_FINAL_DCACHE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn hybrid_hooks() -> Option<HybridGeomHooks> {
    #[cfg(test)]
    if let Some(h) = TEST_HYBRID_HOOKS.get() {
        return Some(h);
    }
    HYBRID_HOOKS.get().copied()
}

/// `VICTORY_VK_RT_HYBRID_FAST` (default ON; `=0` off): query `HYBRID_B` slab
/// metadata directly instead of falling through to `VirtualQuery`, and
/// synchronously rehydrate `finals_decommit`ed pages on read/decode.
fn hybrid_fast_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_HYBRID_FAST")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// `VICTORY_VK_RT_FINAL_DCACHE` (default ON; `=0` off): trust cached
/// `DecodeCache` entries for `FINAL` `HYBRID_B` geometry via lock-free
/// per-page generation stamps (zero `VirtualQuery`, zero host RAM read,
/// zero `XxHash3_128`, zero rehydration).
fn final_dcache_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FINAL_DCACHE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_FINAL_DCACHE")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

fn hybrid_probe(addr: u64, max_bytes: u64) -> Option<HybridReadable> {
    if !hybrid_fast_on() || addr == 0 || max_bytes == 0 {
        return None;
    }
    let hooks = hybrid_hooks()?;
    let len = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    (hooks.readable_len)(addr, len)
}

fn hybrid_ensure_readable(addr: u64, len: u64) -> bool {
    let Some(hooks) = hybrid_hooks() else {
        return false;
    };
    let Ok(len) = usize::try_from(len) else {
        return false;
    };
    if len == 0 {
        return false;
    }
    rt10(R_HYBRID_REHYDRATE, 1);
    (hooks.ensure_readable)(addr, len)
}

fn hybrid_final_stamp(addr: u64, len: u64) -> Option<u64> {
    if !final_dcache_on() || addr == 0 || len == 0 {
        return None;
    }
    let hooks = hybrid_hooks()?;
    let len = usize::try_from(len).ok()?;
    (hooks.final_stamp)(addr, len)
}

/// Runs `f` while holding `hybrid_geom::DECOMMIT_LOCK.read()` when `is_hybrid`
/// is true. `f` must ONLY perform leaf CPU reads/hashes/decodes — NEVER
/// `ensure_readable`, Vulkan allocations, or locks that wait on `vk-pipe-submit`.
fn with_hybrid_read_guard<R>(is_hybrid: bool, f: impl FnOnce() -> R) -> R {
    if !is_hybrid {
        return f();
    }
    let Some(hooks) = hybrid_hooks() else {
        return f();
    };
    let mut f = Some(f);
    let mut out = None;
    (hooks.with_read_guard)(&mut || {
        if let Some(cb) = f.take() {
            out = Some(cb());
        }
    });
    out.expect("HybridGeomHooks::with_read_guard must invoke its closure")
}

/// `VICTORY_VK_RT_DECODE_CACHE` (default on).
pub(super) fn cache_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_DECODE_CACHE", on)
}

/// `VICTORY_VK_RT_DECODE_MB` (default 64; 32 on 16 GB mid-VRAM cards): bytes
/// of decoded blocks kept (host-visible memory, the builder's input).
fn cache_cap() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        let default_mb = if victory_vk::mem::mid_vram() { 32 } else { 64 };
        std::env::var("VICTORY_VK_RT_DECODE_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default_mb)
    }) << 20
}

// ---------------------------------------------------------------------------
// What may be read
// ---------------------------------------------------------------------------

/// The 12 `f32` of a geometry's `Transform3x4` at title address `va`, if
/// all 48 bytes can be read and every value is finite and at most `1e10` in
/// magnitude (a matrix of garbage leaves the geometry inactive).
pub(super) fn read_transform3x4(va: u64) -> Option<[f32; 12]> {
    if va != 0 && hybrid_probe(va, 48).is_some() {
        for _ in 0..3 {
            let attempt = with_hybrid_read_guard(true, || match hybrid_probe(va, 48) {
                Some(HybridReadable::Committed(n)) if n >= 48 => {
                    rt10(R_VQ_HYBRID, 1);
                    let mut m = [0f32; 12];
                    for (i, x) in m.iter_mut().enumerate() {
                        // SAFETY: 48 bytes at `va` are committed and protected by `DECOMMIT_LOCK.read()`.
                        *x = unsafe { (va as *const f32).add(i).read_unaligned() };
                    }
                    Ok(Some(m))
                }
                Some(HybridReadable::DecommittedFinal(n)) if n >= 48 => Err(()),
                _ => Ok(None),
            });
            match attempt {
                Ok(Some(m)) => {
                    return m
                        .iter()
                        .all(|x| x.is_finite() && x.abs() <= 1e10)
                        .then_some(m);
                }
                Ok(None) => return None,
                Err(()) => {
                    if !hybrid_ensure_readable(va, 48) {
                        return None;
                    }
                }
            }
        }
        return None;
    }
    if readable_len(va, 48) < 48 {
        return None;
    }
    let mut m = [0f32; 12];
    for (i, x) in m.iter_mut().enumerate() {
        // SAFETY: 48 bytes at `va` are readable (checked above).
        *x = unsafe { (va as *const f32).add(i).read_unaligned() };
    }
    m.iter()
        .all(|x| x.is_finite() && x.abs() <= 1e10)
        .then_some(m)
}

/// `VICTORY_VK_RT_FAST_COMMIT` (on by default; `=0` off): check
/// `victory_mem::committed::known_committed` (O(log n), no syscall) before
/// asking Windows with `VirtualQuery` in [`readable_len`]. Dense city frames
/// refit ~120 BLAS/frame (~247k decodes / 10 s), where `VirtualProtect`
/// write-guard fragmentation caused ~642k `VirtualQuery` calls / 10 s (~1.2 s
/// CPU). `known_committed` tracks committed, readable title spans only and
/// removes pages before `VirtualFree` or unreadable `VirtualProtect`.
fn fast_commit_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_FAST_COMMIT")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// Readable byte length starting at `addr` (up to `max_bytes`): committed,
/// not `PAGE_NOACCESS` or `PAGE_GUARD`, region by region.
pub(super) fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    if let Some(hr) = hybrid_probe(addr, max_bytes) {
        match hr {
            HybridReadable::Committed(len) => {
                rt10(R_VQ_HYBRID, 1);
                return len;
            }
            HybridReadable::DecommittedFinal(len) => {
                if len == 0 || !hybrid_ensure_readable(addr, len) {
                    return 0;
                }
                if let Some(HybridReadable::Committed(n)) = hybrid_probe(addr, len) {
                    rt10(R_VQ_HYBRID, 1);
                    return n;
                }
                return 0;
            }
        }
    }
    if fast_commit_on() && victory_mem::committed::known_committed(addr, max_bytes) {
        rt10(R_VQ_MEMO, 1);
        return max_bytes;
    }
    let mut total = 0u64;
    let mut cur = addr;
    let mut calls = 0u64;
    let mut memo_hits = 0u64;
    while total < max_bytes {
        // Wave 16A: a region this batch already asked about.
        match memo_lookup(cur) {
            Some(Some(region_end)) => {
                memo_hits += 1;
                let avail = (region_end - cur).min(max_bytes - total);
                total += avail;
                cur += avail;
                continue;
            }
            Some(None) => {
                memo_hits += 1;
                break;
            }
            None => {}
        }
        let mut mbi = MemBasicInfo::default();
        calls += 1;
        // SAFETY: plain VirtualQuery into stack struct.
        let got = unsafe {
            VirtualQuery(
                cur as *const std::ffi::c_void,
                &mut mbi,
                size_of::<MemBasicInfo>(),
            )
        };
        if got == 0 {
            break;
        }
        let region_start = mbi.base_address as u64;
        let region_end = region_start.saturating_add(mbi.region_size as u64);
        let prot = mbi.protect;
        let readable = mbi.state == MEM_COMMIT
            && (prot & PAGE_NOACCESS) == 0
            && (prot & PAGE_GUARD) == 0
            && region_end > cur;
        memo_note(region_start, region_end, readable);
        if !readable {
            break;
        }
        let avail = (region_end - cur).min(max_bytes - total);
        total += avail;
        cur += avail;
    }
    rt10(R_VQ, calls);
    if memo_hits > 0 {
        rt10(R_VQ_MEMO, memo_hits);
    }
    total
}

// Wave 16A (`VICTORY_VK_W16A_OPT`): the `VirtualQuery` answers of one BLAS
// batch, by region (`[start, end)`, all pages alike, as `VirtualQuery` gives
// them), so the batch's many sources in one region ask once. Kept only while
// a [`MemoScope`] lives on this thread (one `build_blas_batch`'s decode
// loop): an answer is used within the batch it was asked in, as the plain
// check's is used right after it.
thread_local! {
    static MEMO: std::cell::RefCell<Option<Vec<(u64, u64, bool)>>> =
        const { std::cell::RefCell::new(None) };
}

/// At most this many regions are remembered per batch (a short scan).
const MEMO_CAP: usize = 512;

/// `Some(Some(end))`: `at` is in a remembered readable region ending at
/// `end`; `Some(None)`: in a remembered unreadable one; `None`: not known.
fn memo_lookup(at: u64) -> Option<Option<u64>> {
    MEMO.with(|m| {
        let m = m.borrow();
        let (_, end, ok) = m
            .as_ref()?
            .iter()
            .find(|&&(s, e, _)| s <= at && at < e)
            .copied()?;
        Some(ok.then_some(end))
    })
}

fn memo_note(start: u64, end: u64, readable: bool) {
    if end <= start {
        return;
    }
    MEMO.with(|m| {
        if let Some(v) = m.borrow_mut().as_mut()
            && v.len() < MEMO_CAP
        {
            v.push((start, end, readable));
        }
    });
}

/// The memo of one batch on this thread: on from [`MemoScope::begin`] until
/// dropped.
pub(super) struct MemoScope(bool);

impl MemoScope {
    /// `on`: remember the batch's answers (`VICTORY_VK_W16A_OPT`); off: as
    /// before, every check asks.
    pub(super) fn begin(on: bool) -> MemoScope {
        if on {
            MEMO.with(|m| *m.borrow_mut() = Some(Vec::with_capacity(16)));
        }
        MemoScope(on)
    }
}

impl Drop for MemoScope {
    fn drop(&mut self) {
        if self.0 {
            MEMO.with(|m| *m.borrow_mut() = None);
        }
    }
}

pub(super) fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

/// The bits of `1e10` as an `f32`: components farther than this (or
/// non-finite) become NaN so Vulkan AS builds treat the triangle as
/// inactive rather than hanging/corrupting BVH bounds.
const FAR_BITS: u32 = 0x5015_02F9;
const NAN_BITS: u32 = 0x7FC0_0000;

fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// Counts one CPU decode of title geometry and its time (on drop).
struct DecodeTimer(std::time::Instant);

impl Drop for DecodeTimer {
    fn drop(&mut self) {
        rt10(R_DECODE, 1);
        rt10(R_DECODE_NS, self.0.elapsed().as_nanos() as u64);
    }
}

// ---------------------------------------------------------------------------
// Meshlet indices (format 53)
// ---------------------------------------------------------------------------

/// The old layout check (`VICTORY_VK_RT_DECODE_CACHE=0`).
pub(super) struct MeshletLayout {
    ib: u64,
    num_meshlets: u32,
    tris: u32,
    packed_tris_off: u64,
    vertex_indices_off: u64,
    /// Vertex indices (u16s) a triangle may name.
    max_vi_u16s: u64,
}

pub(super) fn meshlet_layout(ib_va: u64, icount: u32) -> Option<MeshletLayout> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let max_vi_u16s = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) / 2;
    if max_vi_u16s == 0 {
        return None;
    }
    Some(MeshletLayout {
        ib,
        num_meshlets,
        tris,
        packed_tris_off,
        vertex_indices_off,
        max_vi_u16s,
    })
}

/// The new layout check (`VICTORY_VK_RT_DECODE_CACHE`): the same answers,
/// the vertex indices bounded by the furthest meshlet's base (+ the 7-bit
/// local index) instead of a 256 KiB walk, so their span is known and
/// hashed whole.
pub(super) fn meshlet_src(ib_va: u64, icount: u32) -> Option<MeshletLayout> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let mut furthest = 0u32;
    for m in 0..u64::from(num_meshlets) {
        // SAFETY: the records `[12, packed_tris_off)` are readable.
        let (m0, m1) = unsafe {
            let mp = (ib + 12 + m * 16) as *const u32;
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        furthest = furthest.max(meshlet_base(m0, m1));
    }
    let want = u64::from(furthest) + 0x80;
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let avail = readable_len(vi_addr, want * 2) / 2;
    if avail == 0 {
        return None;
    }
    Some(MeshletLayout {
        ib,
        num_meshlets,
        tris,
        packed_tris_off,
        vertex_indices_off,
        max_vi_u16s: avail.min(want),
    })
}

/// A meshlet record's first vertex index (17 bits).
fn meshlet_base(m0: u32, m1: u32) -> u32 {
    ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF)
}

/// # Safety
/// `l` is a readable layout ([`meshlet_layout`] / [`meshlet_src`]).
unsafe fn meshlet_triangle(l: &MeshletLayout, packed: u32) -> Option<[u64; 3]> {
    let i0_loc = packed & 0x7F;
    let i1_loc = (packed >> 7) & 0x7F;
    let i2_loc = (packed >> 14) & 0x7F;
    let meshlet_id = (packed >> 21) & 0x7FF;
    if meshlet_id >= l.num_meshlets {
        return None;
    }
    let m_off = 12u64 + u64::from(meshlet_id) * 16;
    // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
    let (m0, m1) = unsafe {
        let mp = (l.ib + m_off) as *const u32;
        (mp.read_unaligned(), mp.add(1).read_unaligned())
    };
    let base_vi = meshlet_base(m0, m1);
    let max_loc = i0_loc.max(i1_loc).max(i2_loc);
    if u64::from(base_vi + max_loc) >= l.max_vi_u16s {
        return None;
    }
    Some([
        u64::from(base_vi + i0_loc),
        u64::from(base_vi + i1_loc),
        u64::from(base_vi + i2_loc),
    ])
}

/// Decodes `l`'s triangles into `out` (`l.tris * 3` u16s): a triangle that
/// names no readable index or a vertex past `vertex_count` is `0 0 0`.
///
/// # Safety
/// `l` is readable; `out` holds `l.tris * 3` u16s.
pub(super) unsafe fn meshlet_into(l: &MeshletLayout, vertex_count: u32, flip: bool, out: *mut u16) {
    let packed_ptr = (l.ib + l.packed_tris_off) as *const u32;
    let vi_ptr = (l.ib + l.vertex_indices_off) as *const u16;
    for t in 0..l.tris as usize {
        // SAFETY: the layout check verified all packed triangles readable.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        // SAFETY: `l` is verified readable; `out` has `l.tris * 3` u16s.
        let (v0, v1, v2) = if let Some(v) = unsafe { meshlet_triangle(l, packed) } {
            let (mut a, b, mut c) = unsafe {
                (
                    vi_ptr.add(v[0] as usize).read_unaligned(),
                    vi_ptr.add(v[1] as usize).read_unaligned(),
                    vi_ptr.add(v[2] as usize).read_unaligned(),
                )
            };
            if flip {
                std::mem::swap(&mut a, &mut c);
            }
            if u32::from(a) < vertex_count
                && u32::from(b) < vertex_count
                && u32::from(c) < vertex_count
            {
                (a, b, c)
            } else {
                (0, 0, 0)
            }
        } else {
            (0, 0, 0)
        };
        // SAFETY: `t * 3 + 2 < l.tris * 3`.
        unsafe {
            out.add(t * 3).write(v0);
            out.add(t * 3 + 1).write(v1);
            out.add(t * 3 + 2).write(v2);
        }
    }
}

/// The hash of what [`meshlet_into`] reads of `l` (the header, the meshlet
/// records, the packed triangles it decodes and the vertex indices they may
/// name) and the parameters it reads them with.
///
/// # Safety
/// `l` is from [`meshlet_src`] (its vertex-index span is readable).
pub(super) unsafe fn meshlet_hash(
    l: &MeshletLayout,
    icount: u32,
    vertex_count: u32,
    flip: bool,
) -> u128 {
    let head_len = l.packed_tris_off + u64::from(l.tris) * 4;
    // SAFETY: `[ib, vertex_indices_off)` and the vertex-index span are readable.
    let (head, vi) = unsafe {
        (
            std::slice::from_raw_parts(l.ib as *const u8, head_len as usize),
            std::slice::from_raw_parts(
                (l.ib + l.vertex_indices_off) as *const u8,
                (l.max_vi_u16s * 2) as usize,
            ),
        )
    };
    let seed = u64::from(icount)
        ^ u64::from(vertex_count).rotate_left(24)
        ^ (u64::from(flip) << 63)
        ^ l.max_vi_u16s.rotate_left(40)
        ^ 0x4d45_5348;
    let h = twox_hash::XxHash3_128::oneshot_with_seed(seed, head);
    twox_hash::XxHash3_128::oneshot_with_seed(h as u64 ^ (h >> 64) as u64, vi) ^ h.rotate_left(17)
}

// ---------------------------------------------------------------------------
// Quantised positions (format 16)
// ---------------------------------------------------------------------------

/// A readable quantised vertex buffer: 8 bytes a vertex at `stride`, its
/// 32-byte header (bias, swizzle, scale) at `vb - 0x20`.
pub(super) struct QuantSrc {
    vb: u64,
    vcount: u32,
    stride: u64,
    /// Bytes from `vb` the vertices span.
    vbytes: u64,
    bias: [f32; 3],
    swizzle: u32,
    scale: [f32; 3],
}

/// `split`: the header and the vertices checked apart (the old two walks,
/// `VICTORY_VK_RT_DECODE_CACHE=0`) or as one span.
pub(super) fn quant_src(vb_va: u64, vcount: u32, stride: u64, split: bool) -> Option<QuantSrc> {
    let stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(stride)?
        .checked_add(8)?;
    let readable = if split {
        title_readable(vb_va - 0x20, 0x20) && title_readable(vb_va, vbytes)
    } else {
        title_readable(vb_va - 0x20, vbytes.checked_add(0x20)?)
    };
    if !readable {
        return None;
    }
    // SAFETY: the header is readable.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }
    Some(QuantSrc {
        vb: vb_va,
        vcount,
        stride,
        vbytes,
        bias,
        swizzle,
        scale,
    })
}

/// `VICTORY_VK_RT_DECODE_SIMD` (default ON; `=0` off): decode quant24
/// vertex buffers 8 vertices at a time with AVX2+FMA (`_mm256_fmadd_ps`,
/// bit-for-bit identical to scalar `f32::mul_add`).
fn decode_simd_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_DECODE_SIMD")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// Cached runtime detection for AVX2 + FMA (`quant_into_avx2`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Pre-swizzled `(scale, bias)` pairs matching `q.swizzle`.
#[inline(always)]
fn quant_swizzled_params(q: &QuantSrc) -> ([usize; 3], [f32; 3], [f32; 3]) {
    let order: [usize; 3] = match q.swizzle {
        0 => [2, 1, 0],
        1 => [1, 2, 0],
        _ => [0, 1, 2],
    };
    let s = [q.scale[order[0]], q.scale[order[1]], q.scale[order[2]]];
    let b = [q.bias[order[0]], q.bias[order[1]], q.bias[order[2]]];
    (order, s, b)
}

/// Decodes `q` into `out` (`q.vcount * 3` f32s).
///
/// # Safety
/// `q` is readable; `out` holds `q.vcount * 3` f32s.
pub(super) unsafe fn quant_into(q: &QuantSrc, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    if decode_simd_on() && q.vcount >= 8 && has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2+FMA; `q` and `out` satisfy
        // the caller's contract.
        unsafe { quant_into_avx2(q, out) };
        return;
    }
    // SAFETY: `q` and `out` satisfy the caller's contract.
    unsafe { quant_into_scalar(q, out, 0) };
}

/// Scalar quant24 decode starting at vertex `start` (`q.vcount` total).
///
/// # Safety
/// `q` is readable; `out` holds `q.vcount * 3` f32s; `start <= q.vcount`.
unsafe fn quant_into_scalar(q: &QuantSrc, out: *mut f32, start: usize) {
    let (order, _, _) = quant_swizzled_params(q);
    for i in start..q.vcount as usize {
        // SAFETY: the vertices are readable.
        let (w0, w1) = unsafe {
            let p = (q.vb + (i as u64) * q.stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let v = [
            q.scale[0].mul_add(q0 as f32, q.bias[0]),
            q.scale[1].mul_add(q1 as f32, q.bias[1]),
            q.scale[2].mul_add(q2 as f32, q.bias[2]),
        ];
        let pos = sane_position([v[order[0]], v[order[1]], v[order[2]]]);
        // SAFETY: `i * 3 + 2 < vcount * 3`.
        unsafe {
            out.add(i * 3).write(pos[0]);
            out.add(i * 3 + 1).write(pos[1]);
            out.add(i * 3 + 2).write(pos[2]);
        }
    }
}

/// AVX2+FMA quant24 decode: 8 vertices per iteration, bit-for-bit identical to
/// [`quant_into_scalar`] (uses `_mm256_fmadd_ps` for IEEE-754 FMA parity and
/// branchless `|c| > FAR_BITS` NaN replacement).
///
/// # Safety
/// Caller verified AVX2+FMA support; `q` is readable; `out` holds `q.vcount * 3` f32s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quant_into_avx2(q: &QuantSrc, out: *mut f32) {
    use std::arch::x86_64::*;
    let (order, _, _) = quant_swizzled_params(q);
    let n = q.vcount as usize;
    let chunks = n / 8;

    let s0 = _mm256_set1_ps(q.scale[0]);
    let s1 = _mm256_set1_ps(q.scale[1]);
    let s2 = _mm256_set1_ps(q.scale[2]);
    let b0 = _mm256_set1_ps(q.bias[0]);
    let b1 = _mm256_set1_ps(q.bias[1]);
    let b2 = _mm256_set1_ps(q.bias[2]);

    let mask_ff = _mm256_set1_epi32(0xFF);
    let mask_ffff = _mm256_set1_epi32(0xFFFF);
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    let far = _mm256_set1_epi32(FAR_BITS as i32);
    let nan = _mm256_set1_ps(f32::from_bits(NAN_BITS));

    let tight = q.stride == 8;
    for chunk in 0..chunks {
        let base_v = chunk * 8;
        let (w0, w1) = if tight {
            // SAFETY: 64 contiguous bytes at `vb + base_v * 8` are readable.
            let (lo, hi) = unsafe {
                let p = (q.vb + (base_v as u64) * 8) as *const __m256i;
                (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
            };
            // Deinterleave `[w0_0, w1_0, w0_1, w1_1, w0_2, w1_2, w0_3, w1_3]`
            // and `[w0_4, w1_4, w0_5, w1_5, w0_6, w1_6, w0_7, w1_7]` into
            // `w0 = [0,1,2,3,4,5,6,7]` and `w1 = [0,1,2,3,4,5,6,7]`.
            let lo_f = _mm256_castsi256_ps(lo);
            let hi_f = _mm256_castsi256_ps(hi);
            // Within each 128-bit lane:
            //   shuffle(0x88): [e0, e2, e4, e6] -> [w0_0, w0_1 | w0_2, w0_3]
            //   shuffle(0xDD): [e1, e3, e5, e7] -> [w1_0, w1_1 | w1_2, w1_3]
            let w0_a = _mm256_permute2f128_ps::<0x20>(lo_f, hi_f); // [v0,v1 | v4,v5]
            let w0_b = _mm256_permute2f128_ps::<0x31>(lo_f, hi_f); // [v2,v3 | v6,v7]
            let w0 = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(w0_a, w0_b));
            let w1 = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(w0_a, w0_b));
            (w0, w1)
        } else {
            let mut a = [0u32; 8];
            let mut b = [0u32; 8];
            for k in 0..8 {
                // SAFETY: each vertex at `vb + (base_v + k) * stride` is readable.
                unsafe {
                    let p = (q.vb + ((base_v + k) as u64) * q.stride) as *const u32;
                    a[k] = p.read_unaligned();
                    b[k] = p.add(1).read_unaligned();
                }
            }
            // SAFETY: stack arrays hold 8 u32s each.
            unsafe {
                (
                    _mm256_loadu_si256(a.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                )
            }
        };

        let q0 = _mm256_srli_epi32::<8>(w0);
        let q1 = _mm256_or_si256(
            _mm256_slli_epi32::<8>(_mm256_and_si256(w1, mask_ffff)),
            _mm256_and_si256(w0, mask_ff),
        );
        let q2 = _mm256_srli_epi32::<16>(w1);

        let v0 = _mm256_fmadd_ps(s0, _mm256_cvtepi32_ps(q0), b0);
        let v1 = _mm256_fmadd_ps(s1, _mm256_cvtepi32_ps(q1), b1);
        let v2 = _mm256_fmadd_ps(s2, _mm256_cvtepi32_ps(q2), b2);

        // Matches scalar `p.to_bits() & 0x7FFF_FFFF > FAR_BITS` (unsigned
        // integer compare; both operands have sign bit cleared so signed
        // `_mm256_cmpgt_epi32` is exact, and catches Inf/NaN too since
        // `0x7F80_0000 > 0x5015_02F9`).
        let bad0 = _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_castps_si256(v0), abs_mask), far);
        let bad1 = _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_castps_si256(v1), abs_mask), far);
        let bad2 = _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_castps_si256(v2), abs_mask), far);
        let bad = _mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(bad0, bad1), bad2));

        let vs = [v0, v1, v2];
        let x = _mm256_blendv_ps(vs[order[0]], nan, bad);
        let y = _mm256_blendv_ps(vs[order[1]], nan, bad);
        let z = _mm256_blendv_ps(vs[order[2]], nan, bad);

        // Extract to stack and store tightly-packed AoS `[x, y, z] * 8`.
        let mut xs = [0f32; 8];
        let mut ys = [0f32; 8];
        let mut zs = [0f32; 8];
        // SAFETY: stack arrays hold 8 f32s; `out + base_v * 3` holds 24 f32s.
        unsafe {
            _mm256_storeu_ps(xs.as_mut_ptr(), x);
            _mm256_storeu_ps(ys.as_mut_ptr(), y);
            _mm256_storeu_ps(zs.as_mut_ptr(), z);
            let dst = out.add(base_v * 3);
            for k in 0..8 {
                dst.add(k * 3).write(xs[k]);
                dst.add(k * 3 + 1).write(ys[k]);
                dst.add(k * 3 + 2).write(zs[k]);
            }
        }
    }
    let done = chunks * 8;
    if done < n {
        // SAFETY: `q` and `out` satisfy the caller's contract.
        unsafe { quant_into_scalar(q, out, done) };
    }
}

/// The hash of what [`quant_into`] reads of `q` (the header and the
/// vertices' span) and its count and stride.
///
/// # Safety
/// `q` is readable as one span (`quant_src(.., false)`).
pub(super) unsafe fn quant_hash(q: &QuantSrc) -> u128 {
    // SAFETY: `[vb - 0x20, vb + vbytes)` is readable.
    let bytes = unsafe {
        std::slice::from_raw_parts((q.vb - 0x20) as *const u8, (q.vbytes + 0x20) as usize)
    };
    let seed = u64::from(q.vcount) ^ q.stride.rotate_left(32) ^ 0x5155_414e;
    twox_hash::XxHash3_128::oneshot_with_seed(seed, bytes)
}

// ---------------------------------------------------------------------------
// Guarded HYBRID_B read / hash / decode helpers
// ---------------------------------------------------------------------------

/// Reads the 32-byte quantised header at `vb_va - 0x20` assuming `[vb_va - 0x20,
/// vb_va + vbytes)` is already verified committed (and guarded if `HYBRID_B`).
unsafe fn quant_header_unchecked(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    vbytes: u64,
) -> Option<QuantSrc> {
    // SAFETY: caller verified `[vb_va - 0x20, vb_va + vbytes)` is readable.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }
    Some(QuantSrc {
        vb: vb_va,
        vcount,
        stride,
        vbytes,
        bias,
        swizzle,
        scale,
    })
}

/// Verified `FINAL` stamp tuple: `(span_start, span_len, stamp)`.
type FinalSpan = (u64, u64, u64);

/// Reads and hashes a quantised vertex buffer living inside a `HYBRID_B` slab
/// while holding `DECOMMIT_LOCK.read()` only across the leaf memory access.
/// Synchronously rehydrates `DecommittedFinal` pages outside the read guard.
fn quant_hybrid_read_and_hash(
    vb_va: u64,
    vcount: u32,
    actual_stride: u64,
    vbytes: u64,
) -> Option<(QuantSrc, u128, Option<FinalSpan>)> {
    let span_start = vb_va - 0x20;
    let span_len = vbytes.checked_add(0x20)?;
    for _ in 0..3 {
        let stamp_before = hybrid_final_stamp(span_start, span_len);
        let attempt = with_hybrid_read_guard(true, || match hybrid_probe(span_start, span_len) {
            Some(HybridReadable::Committed(n)) if n >= span_len => {
                rt10(R_VQ_HYBRID, 1);
                // SAFETY: `[span_start, span_start + span_len)` is committed
                // and protected by `DECOMMIT_LOCK.read()`.
                let Some(q) =
                    (unsafe { quant_header_unchecked(vb_va, vcount, actual_stride, vbytes) })
                else {
                    return Ok(None);
                };
                // SAFETY: same committed span under `DECOMMIT_LOCK.read()`.
                let content = unsafe { quant_hash(&q) };
                Ok(Some((q, content)))
            }
            Some(HybridReadable::DecommittedFinal(n)) if n >= span_len => Err(()),
            _ => Ok(None),
        });
        match attempt {
            Ok(Some((q, content))) => {
                let final_span = stamp_before.and_then(|st| {
                    (hybrid_final_stamp(span_start, span_len) == Some(st))
                        .then_some((span_start, span_len, st))
                });
                return Some((q, content, final_span));
            }
            Ok(None) => return None,
            Err(()) => {
                if !hybrid_ensure_readable(span_start, span_len) {
                    return None;
                }
            }
        }
    }
    None
}

/// Reads the header of a quantised vertex buffer in a `HYBRID_B` slab without
/// hashing (`VICTORY_VK_RT_DECODE_CACHE=0`).
fn quant_hybrid_src(vb_va: u64, vcount: u32, actual_stride: u64, vbytes: u64) -> Option<QuantSrc> {
    let span_start = vb_va - 0x20;
    let span_len = vbytes.checked_add(0x20)?;
    for _ in 0..3 {
        let attempt = with_hybrid_read_guard(true, || match hybrid_probe(span_start, span_len) {
            Some(HybridReadable::Committed(n)) if n >= span_len => {
                rt10(R_VQ_HYBRID, 1);
                // SAFETY: committed and guarded.
                Ok(unsafe { quant_header_unchecked(vb_va, vcount, actual_stride, vbytes) })
            }
            Some(HybridReadable::DecommittedFinal(n)) if n >= span_len => Err(()),
            _ => Ok(None),
        });
        match attempt {
            Ok(res) => return res,
            Err(()) => {
                if !hybrid_ensure_readable(span_start, span_len) {
                    return None;
                }
            }
        }
    }
    None
}

/// Decodes a `HYBRID_B` quantised vertex buffer into an already-allocated
/// destination `dst`, holding `DECOMMIT_LOCK.read()` only across `quant_into`.
/// Returns `Some(verified_final_span)` on success.
///
/// # Safety
/// `dst` must hold `q.vcount * 3` `f32` values.
unsafe fn quant_hybrid_decode_into(
    q: &QuantSrc,
    dst: *mut f32,
    expected_stamp: Option<FinalSpan>,
) -> Option<Option<FinalSpan>> {
    let span_start = q.vb - 0x20;
    let span_len = q.vbytes + 0x20;
    for _ in 0..3 {
        let attempt = with_hybrid_read_guard(true, || match hybrid_probe(span_start, span_len) {
            Some(HybridReadable::Committed(n)) if n >= span_len => {
                // SAFETY: committed under `DECOMMIT_LOCK.read()`, `dst` sized by caller.
                unsafe { quant_into(q, dst) };
                Ok(true)
            }
            Some(HybridReadable::DecommittedFinal(n)) if n >= span_len => Err(()),
            _ => Ok(false),
        });
        match attempt {
            Ok(true) => {
                let verified = expected_stamp.and_then(|(s, l, st)| {
                    (hybrid_final_stamp(s, l) == Some(st)).then_some((s, l, st))
                });
                return Some(verified);
            }
            Ok(false) => return None,
            Err(()) => {
                if !hybrid_ensure_readable(span_start, span_len) {
                    return None;
                }
            }
        }
    }
    None
}

/// Reads and hashes a meshlet index buffer living inside a `HYBRID_B` slab
/// while holding `DECOMMIT_LOCK.read()` only across the leaf memory accesses.
/// Returns `(layout, content_hash, total_span, verified_final_span)`.
fn meshlet_hybrid_read_and_hash(
    ib: u64,
    icount: u32,
    vertex_count: u32,
    flip: bool,
) -> Option<(MeshletLayout, u128, u64, Option<FinalSpan>)> {
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 {
        return None;
    }
    for _ in 0..5 {
        let attempt: Result<Option<(MeshletLayout, u128, u64, Option<FinalSpan>)>, (u64, u64)> =
            with_hybrid_read_guard(true, || {
                match hybrid_probe(ib, 12) {
                    Some(HybridReadable::Committed(n)) if n >= 12 => {
                        rt10(R_VQ_HYBRID, 1);
                    }
                    Some(HybridReadable::DecommittedFinal(n)) if n >= 12 => {
                        return Err((ib, 12));
                    }
                    _ => return Ok(None),
                }
                let s0 = hybrid_final_stamp(ib, 12);
                // SAFETY: 12 bytes at `ib` are committed and guarded.
                let (w0, w1) = unsafe {
                    let p = ib as *const u32;
                    (p.read_unaligned(), p.add(1).read_unaligned())
                };
                let num_meshlets = w0 & 0x1_FFFF;
                let num_packed_tris = w1;
                let tris = req_tris.min(num_packed_tris);
                if num_meshlets == 0 || tris == 0 {
                    return Ok(None);
                }
                let Some(packed_tris_off) = 12u64.checked_add(u64::from(num_meshlets) * 16) else {
                    return Ok(None);
                };
                let Some(vertex_indices_off) =
                    packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)
                else {
                    return Ok(None);
                };
                match hybrid_probe(ib, vertex_indices_off) {
                    Some(HybridReadable::Committed(n)) if n >= vertex_indices_off => {
                        rt10(R_VQ_HYBRID, 1);
                    }
                    Some(HybridReadable::DecommittedFinal(n)) if n >= vertex_indices_off => {
                        return Err((ib, vertex_indices_off));
                    }
                    _ => return Ok(None),
                }
                let s1 = hybrid_final_stamp(ib, vertex_indices_off);
                let mut furthest = 0u32;
                for m in 0..u64::from(num_meshlets) {
                    // SAFETY: `[12, packed_tris_off)` is committed and guarded.
                    let (m0, m1) = unsafe {
                        let mp = (ib + 12 + m * 16) as *const u32;
                        (mp.read_unaligned(), mp.add(1).read_unaligned())
                    };
                    furthest = furthest.max(meshlet_base(m0, m1));
                }
                let want = u64::from(furthest) + 0x80;
                let Some(vi_addr) = ib.checked_add(vertex_indices_off) else {
                    return Ok(None);
                };
                let avail = match hybrid_probe(vi_addr, want * 2) {
                    Some(HybridReadable::Committed(n)) => {
                        rt10(R_VQ_HYBRID, 1);
                        n / 2
                    }
                    Some(HybridReadable::DecommittedFinal(n)) => {
                        if n / 2 == 0 {
                            return Ok(None);
                        }
                        return Err((vi_addr, n));
                    }
                    _ => return Ok(None),
                };
                if avail == 0 {
                    return Ok(None);
                }
                let max_vi_u16s = avail.min(want);
                let Some(total_span) = vertex_indices_off.checked_add(max_vi_u16s * 2) else {
                    return Ok(None);
                };
                // Only stamp `FINAL` when the full wanted vertex-index span was
                // readable (not truncated by an adjacent unallocated hole that
                // could later be allocated).
                let full_stamp_before = if avail >= want && s0.is_some() && s1.is_some() {
                    hybrid_final_stamp(ib, total_span)
                } else {
                    None
                };
                let l = MeshletLayout {
                    ib,
                    num_meshlets,
                    tris,
                    packed_tris_off,
                    vertex_indices_off,
                    max_vi_u16s,
                };
                // SAFETY: `[ib, ib + total_span)` is committed and guarded.
                let content = unsafe { meshlet_hash(&l, icount, vertex_count, flip) };
                let final_span = full_stamp_before.and_then(|st| {
                    (hybrid_final_stamp(ib, 12) == s0
                        && hybrid_final_stamp(ib, vertex_indices_off) == s1
                        && hybrid_final_stamp(ib, total_span) == Some(st))
                    .then_some((ib, total_span, st))
                });
                Ok(Some((l, content, total_span, final_span)))
            });
        match attempt {
            Ok(res) => return res,
            Err((need_addr, need_len)) => {
                if !hybrid_ensure_readable(need_addr, need_len) {
                    return None;
                }
            }
        }
    }
    None
}

/// Reads the meshlet layout in a `HYBRID_B` slab without hashing
/// (`VICTORY_VK_RT_DECODE_CACHE=0`).
fn meshlet_hybrid_layout(ib: u64, icount: u32) -> Option<(MeshletLayout, u64)> {
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 {
        return None;
    }
    for _ in 0..5 {
        let attempt: Result<Option<(MeshletLayout, u64)>, (u64, u64)> =
            with_hybrid_read_guard(true, || {
                match hybrid_probe(ib, 12) {
                    Some(HybridReadable::Committed(n)) if n >= 12 => {
                        rt10(R_VQ_HYBRID, 1);
                    }
                    Some(HybridReadable::DecommittedFinal(n)) if n >= 12 => {
                        return Err((ib, 12));
                    }
                    _ => return Ok(None),
                }
                // SAFETY: 12 bytes at `ib` are committed and guarded.
                let (w0, w1) = unsafe {
                    let p = ib as *const u32;
                    (p.read_unaligned(), p.add(1).read_unaligned())
                };
                let num_meshlets = w0 & 0x1_FFFF;
                let num_packed_tris = w1;
                let tris = req_tris.min(num_packed_tris);
                if num_meshlets == 0 || tris == 0 {
                    return Ok(None);
                }
                let Some(packed_tris_off) = 12u64.checked_add(u64::from(num_meshlets) * 16) else {
                    return Ok(None);
                };
                let Some(vertex_indices_off) =
                    packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)
                else {
                    return Ok(None);
                };
                match hybrid_probe(ib, vertex_indices_off) {
                    Some(HybridReadable::Committed(n)) if n >= vertex_indices_off => {
                        rt10(R_VQ_HYBRID, 1);
                    }
                    Some(HybridReadable::DecommittedFinal(n)) if n >= vertex_indices_off => {
                        return Err((ib, vertex_indices_off));
                    }
                    _ => return Ok(None),
                }
                let Some(vi_addr) = ib.checked_add(vertex_indices_off) else {
                    return Ok(None);
                };
                let max_vi_u16s = match hybrid_probe(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) {
                    Some(HybridReadable::Committed(n)) => {
                        rt10(R_VQ_HYBRID, 1);
                        n / 2
                    }
                    Some(HybridReadable::DecommittedFinal(n)) => {
                        if n / 2 == 0 {
                            return Ok(None);
                        }
                        return Err((vi_addr, n));
                    }
                    _ => return Ok(None),
                };
                if max_vi_u16s == 0 {
                    return Ok(None);
                }
                let Some(total_span) = vertex_indices_off.checked_add(max_vi_u16s * 2) else {
                    return Ok(None);
                };
                Ok(Some((
                    MeshletLayout {
                        ib,
                        num_meshlets,
                        tris,
                        packed_tris_off,
                        vertex_indices_off,
                        max_vi_u16s,
                    },
                    total_span,
                )))
            });
        match attempt {
            Ok(res) => return res,
            Err((need_addr, need_len)) => {
                if !hybrid_ensure_readable(need_addr, need_len) {
                    return None;
                }
            }
        }
    }
    None
}

/// Decodes a `HYBRID_B` meshlet index buffer into an already-allocated `dst`,
/// holding `DECOMMIT_LOCK.read()` only across `meshlet_into`.
///
/// # Safety
/// `dst` must hold `l.tris * 3` `u16` values.
unsafe fn meshlet_hybrid_decode_into(
    l: &MeshletLayout,
    total_span: u64,
    vertex_count: u32,
    flip: bool,
    dst: *mut u16,
    expected_stamp: Option<FinalSpan>,
) -> Option<Option<FinalSpan>> {
    for _ in 0..3 {
        let attempt = with_hybrid_read_guard(true, || match hybrid_probe(l.ib, total_span) {
            Some(HybridReadable::Committed(n)) if n >= total_span => {
                // SAFETY: `[l.ib, l.ib + total_span)` is committed under `DECOMMIT_LOCK.read()`.
                unsafe { meshlet_into(l, vertex_count, flip, dst) };
                Ok(true)
            }
            Some(HybridReadable::DecommittedFinal(n)) if n >= total_span => Err(()),
            _ => Ok(false),
        });
        match attempt {
            Ok(true) => {
                let verified = expected_stamp.and_then(|(s, len, st)| {
                    (hybrid_final_stamp(s, len) == Some(st)).then_some((s, len, st))
                });
                return Some(verified);
            }
            Ok(false) => return None,
            Err(()) => {
                if !hybrid_ensure_readable(l.ib, total_span) {
                    return None;
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The cache
// ---------------------------------------------------------------------------

/// A source buffer and the parameters its decode takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SrcKey {
    Vb {
        va: u64,
        vcount: u32,
        stride: u64,
    },
    Ib {
        va: u64,
        icount: u32,
        vcount: u32,
        flip: bool,
    },
}

struct Kept<T> {
    content: u128,
    block: T,
    /// Triangles (an index buffer's).
    tris: u32,
    last: u64,
    /// Decoded with Wave 16A's card memory asked for (the BAR arena; or the
    /// host arena when it had no room): a lookup takes only blocks decoded
    /// under the switch's present state, so each lap of an A/B reads its own
    /// arena's blocks.
    bar: bool,
    /// Verified `HYBRID_B` `FINAL` span `(span_start, span_len, stamp)`: when
    /// `hybrid_final_stamp(span_start, span_len) == Some(stamp)`, this cached
    /// decode is valid with ZERO host-RAM read and ZERO `XxHash3_128`.
    final_span: Option<FinalSpan>,
}

/// Device-agnostic cache map (generic over `T` so CPU unit tests can exercise
/// the exact `FINAL` fast path and invalidation logic without a Vulkan device).
struct DecodeMap<T> {
    map: Mutex<HashMap<SrcKey, Kept<T>>>,
    tick: AtomicU64,
}

impl<T: Clone> DecodeMap<T> {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            tick: AtomicU64::new(0),
        }
    }

    /// Lock-free `FINAL` stamp fast path: if `key` is cached for `bar` with a
    /// verified `final_span` whose `hybrid_final_stamp` still matches, returns
    /// `(block, tris, content)` without reading host RAM or hashing.
    fn get_final(&self, key: SrcKey, bar: bool) -> Option<(T, u32, u128)> {
        if !final_dcache_on() {
            return None;
        }
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let k = map.get_mut(&key).filter(|k| k.bar == bar)?;
        let (span_start, span_len, saved_stamp) = k.final_span?;
        if hybrid_final_stamp(span_start, span_len) == Some(saved_stamp) {
            k.last = tick;
            Some((k.block.clone(), k.tris, k.content))
        } else {
            None
        }
    }

    fn get_or_upgrade_final(
        &self,
        key: SrcKey,
        content: u128,
        bar: bool,
        final_span: Option<FinalSpan>,
    ) -> Option<(T, u32)> {
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let k = map
            .get_mut(&key)
            .filter(|k| k.content == content && k.bar == bar)?;
        k.last = tick;
        k.final_span = final_span;
        Some((k.block.clone(), k.tris))
    }

    fn put(
        &self,
        key: SrcKey,
        content: u128,
        block: T,
        tris: u32,
        bar: bool,
        final_span: Option<FinalSpan>,
    ) {
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let old = self.map.lock().unwrap_or_else(|e| e.into_inner()).insert(
            key,
            Kept {
                content,
                block,
                tris,
                last: tick,
                bar,
                final_span,
            },
        );
        // The old block goes back outside the lock (its recordings may
        // still hold it).
        drop(old);
    }

    fn evict_lru_quarter(&self) -> Vec<Kept<T>> {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let mut by_age: Vec<(u64, SrcKey)> = map.iter().map(|(k, v)| (v.last, *k)).collect();
        by_age.sort_unstable_by_key(|e| e.0);
        let n = by_age.len().div_ceil(4);
        by_age[..n]
            .iter()
            .filter_map(|(_, k)| map.remove(k))
            .collect()
    }

    fn len(&self) -> usize {
        self.map.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Decoded sources by buffer, checked by their content hash (or `FINAL` stamp).
pub(super) struct DecodeCache {
    entries: DecodeMap<Arc<DecodedBlock>>,
    arena: DecodeArena,
    /// Wave 16A (`VICTORY_VK_W16A_OPT`): blocks in card memory the host
    /// maps, so the builds read their decoded input at the card memory's
    /// speed instead of across the bus. A kept block of the other arena
    /// than the switch now wants is decoded again (an exact A/B).
    arena_bar: DecodeArena,
}

/// Whether new decoded blocks go to card memory (`VICTORY_VK_W16A_OPT`, and
/// the card has resizable-BAR memory). Kept in host memory on tight-VRAM cards
/// (<= 13 GiB) to save 64 MiB of BAR VRAM unless `VICTORY_VK_RT_DECODE_BAR=1`.
fn want_bar(dev: &Device) -> bool {
    static FORCE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let force = *FORCE.get_or_init(|| match std::env::var("VICTORY_VK_RT_DECODE_BAR") {
        Ok(v) if v.trim() == "1" || v.trim().eq_ignore_ascii_case("on") => Some(true),
        Ok(v) if v.trim() == "0" || v.trim().eq_ignore_ascii_case("off") => Some(false),
        _ => None,
    });
    if let Some(b) = force {
        return b && victory_vk::rt::bar_usable(dev);
    }
    super::w16a_opt() && !victory_vk::mem::tight_vram() && victory_vk::rt::bar_usable(dev)
}

impl DecodeCache {
    pub(super) fn new() -> DecodeCache {
        DecodeCache {
            entries: DecodeMap::new(),
            arena: DecodeArena::new(cache_cap()),
            arena_bar: DecodeArena::in_bar(cache_cap()),
        }
    }

    fn get_final(&self, key: SrcKey, bar: bool) -> Option<(Arc<DecodedBlock>, u32, u128)> {
        self.entries.get_final(key, bar)
    }

    fn get(&self, key: SrcKey, content: u128, bar: bool) -> Option<(Arc<DecodedBlock>, u32)> {
        self.entries.get_or_upgrade_final(key, content, bar, None)
    }

    fn get_or_upgrade_final(
        &self,
        key: SrcKey,
        content: u128,
        bar: bool,
        final_span: Option<FinalSpan>,
    ) -> Option<(Arc<DecodedBlock>, u32)> {
        self.entries
            .get_or_upgrade_final(key, content, bar, final_span)
    }

    fn put(
        &self,
        key: SrcKey,
        content: u128,
        block: Arc<DecodedBlock>,
        tris: u32,
        bar: bool,
        final_span: Option<FinalSpan>,
    ) {
        self.entries.put(key, content, block, tris, bar, final_span);
    }

    /// A block of `len` bytes in card memory if `bar` (else, or when that
    /// arena has none, in host memory, as before).
    fn alloc_in(&self, dev: &Device, len: u64, bar: bool) -> Option<DecodedBlock> {
        if bar && let Some(b) = self.alloc_from(&self.arena_bar, dev, len) {
            rt10(R_DECODE_BAR, 1);
            return Some(b);
        }
        self.alloc_from(&self.arena, dev, len)
    }

    /// A block of `len` bytes of `arena`: when the arena is full, the least
    /// recently used quarter of the kept sources is let go first (their
    /// blocks go back once no recording holds them).
    fn alloc_from(&self, arena: &DecodeArena, dev: &Device, len: u64) -> Option<DecodedBlock> {
        if len > arena.cap() / 4 {
            return None;
        }
        if let Some(b) = arena.alloc(dev, len) {
            return Some(b);
        }
        let dropped = self.entries.evict_lru_quarter();
        drop(dropped);
        arena.alloc(dev, len)
    }

    /// `(sources kept, bytes of chunks, bytes of blocks in use)`, both
    /// arenas.
    pub(super) fn held(&self) -> (usize, u64, u64) {
        let n = self.entries.len();
        let (bytes, used, _) = self.arena.held();
        let (bar_bytes, bar_used, _) = self.arena_bar.held();
        (n, bytes + bar_bytes, used + bar_used)
    }
}

/// The decoder of one BLAS batch.
pub(super) struct Decoder<'a> {
    pub dev: &'a Device,
    pub scratch: &'a mut BuildScratch,
    /// The cache, with `VICTORY_VK_RT_DECODE_CACHE`.
    pub cache: Option<&'a DecodeCache>,
    /// The cached blocks the batch's builds read: the recording holds them
    /// until it has run.
    pub blocks: Vec<Arc<DecodedBlock>>,
}

impl Decoder<'_> {
    /// The card address of `vb`'s positions decoded, and with the cache its
    /// content hash.
    pub(super) fn quant24_vb(
        &mut self,
        vb_va: u64,
        vcount: u32,
        stride: u64,
    ) -> Option<(vk::DeviceAddress, Option<u128>)> {
        let _t = DecodeTimer(std::time::Instant::now());
        let actual_stride = (stride & 0x7FFF).max(8);
        if vb_va < 0x20 || vcount == 0 {
            return None;
        }
        let vbytes = u64::from(vcount.saturating_sub(1))
            .checked_mul(actual_stride)?
            .checked_add(8)?;
        let span_start = vb_va - 0x20;
        let span_len = vbytes.checked_add(0x20)?;

        let Some(cache) = self.cache else {
            if hybrid_probe(span_start, span_len).is_some() {
                let q = quant_hybrid_src(vb_va, vcount, actual_stride, vbytes)?;
                let (at, ptr) = self
                    .scratch
                    .stage(self.dev, u64::from(vcount) * 12, 16)
                    .ok()?;
                // SAFETY: `ptr` holds `vcount * 12` bytes.
                unsafe { quant_hybrid_decode_into(&q, ptr.cast(), None) }?;
                return Some((at, None));
            }
            let q = quant_src(vb_va, vcount, stride, true)?;
            let (at, ptr) = self
                .scratch
                .stage(self.dev, u64::from(vcount) * 12, 16)
                .ok()?;
            // SAFETY: `q` readable; `ptr` holds `vcount * 12` bytes.
            unsafe { quant_into(&q, ptr.cast()) };
            return Some((at, None));
        };

        let key = SrcKey::Vb {
            va: vb_va,
            vcount,
            stride,
        };
        let bar = want_bar(self.dev);
        // Fast path: `FINAL` `HYBRID_B` geometry already cached with matching
        // page-generation stamp — ZERO VirtualQuery, ZERO host read, ZERO hash,
        // ZERO rehydration!
        if let Some((b, _, content)) = cache.get_final(key, bar) {
            rt10(R_DECODE_HIT, 1);
            rt10(R_DECODE_FINAL_HIT, 1);
            let at = b.address;
            self.blocks.push(b);
            return Some((at, Some(content)));
        }

        if hybrid_probe(span_start, span_len).is_some() {
            let (q, content, final_span) =
                quant_hybrid_read_and_hash(vb_va, vcount, actual_stride, vbytes)?;
            if let Some((b, _)) = cache.get_or_upgrade_final(key, content, bar, final_span) {
                rt10(R_DECODE_HIT, 1);
                let at = b.address;
                self.blocks.push(b);
                return Some((at, Some(content)));
            }
            rt10(R_DECODE_MISS, 1);
            let bytes = u64::from(vcount) * 12;
            let at = match cache.alloc_in(self.dev, bytes, bar) {
                Some(b) => {
                    // SAFETY: `b` holds `bytes` (`vcount * 3` f32s).
                    let verified_span =
                        unsafe { quant_hybrid_decode_into(&q, b.ptr().cast(), final_span) }?;
                    let b = Arc::new(b);
                    cache.put(key, content, b.clone(), 0, bar, verified_span);
                    let at = b.address;
                    self.blocks.push(b);
                    at
                }
                None => {
                    rt10(R_DECODE_FALLBACK, 1);
                    let (at, ptr) = self.scratch.stage(self.dev, bytes, 16).ok()?;
                    // SAFETY: as above, into the scratch.
                    unsafe { quant_hybrid_decode_into(&q, ptr.cast(), None) }?;
                    at
                }
            };
            return Some((at, Some(content)));
        }

        let q = quant_src(vb_va, vcount, stride, false)?;
        // SAFETY: `q` readable as one span.
        let content = unsafe { quant_hash(&q) };
        if let Some((b, _)) = cache.get(key, content, bar) {
            rt10(R_DECODE_HIT, 1);
            let at = b.address;
            self.blocks.push(b);
            return Some((at, Some(content)));
        }
        rt10(R_DECODE_MISS, 1);
        let bytes = u64::from(vcount) * 12;
        let at = match cache.alloc_in(self.dev, bytes, bar) {
            Some(b) => {
                // SAFETY: `q` readable; the block holds `bytes`.
                unsafe { quant_into(&q, b.ptr().cast()) };
                let b = Arc::new(b);
                cache.put(key, content, b.clone(), 0, bar, None);
                let at = b.address;
                self.blocks.push(b);
                at
            }
            None => {
                rt10(R_DECODE_FALLBACK, 1);
                let (at, ptr) = self.scratch.stage(self.dev, bytes, 16).ok()?;
                // SAFETY: as above, into the scratch.
                unsafe { quant_into(&q, ptr.cast()) };
                at
            }
        };
        Some((at, Some(content)))
    }

    /// `VICTORY_VK_RT_TRANSFORM`: the card address of a copy of the geometry
    /// descriptor's `Transform3x4` at `va` (row-major 3x4 `f32`, 48 bytes)
    /// in the build's scratch (16-byte aligned, as `transformData` must be),
    /// for a matrix the card cannot read where it is. `None`: not readable
    /// whole, not finite or too large ([`read_transform3x4`]), or no scratch.
    pub(super) fn transform3x4(&mut self, va: u64) -> Option<vk::DeviceAddress> {
        let m = read_transform3x4(va)?;
        let (at, ptr) = self.scratch.stage(self.dev, 48, 16).ok()?;
        // SAFETY: the block holds 48 bytes, 16-byte aligned, host-mapped.
        unsafe { std::ptr::copy_nonoverlapping(m.as_ptr(), ptr.cast::<f32>(), 12) };
        Some(at)
    }

    /// The card address of `ib`'s indices decoded (`UINT16`), its triangle
    /// count, and with the cache its content hash.
    pub(super) fn meshlet_ib(
        &mut self,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip: bool,
    ) -> Option<(vk::DeviceAddress, u32, Option<u128>)> {
        if vertex_count == 0 {
            return None;
        }
        let _t = DecodeTimer(std::time::Instant::now());
        let ib = ib_va & !3;
        let req_tris = icount / 3;
        if ib == 0 || req_tris == 0 {
            return None;
        }

        let Some(cache) = self.cache else {
            if hybrid_probe(ib, 12).is_some() {
                let (l, total_span) = meshlet_hybrid_layout(ib, icount)?;
                let (at, ptr) = self
                    .scratch
                    .stage(self.dev, u64::from(l.tris) * 6, 16)
                    .ok()?;
                // SAFETY: `ptr` holds `l.tris * 3` u16s.
                unsafe {
                    meshlet_hybrid_decode_into(&l, total_span, vertex_count, flip, ptr.cast(), None)
                }?;
                return Some((at, l.tris, None));
            }
            let l = meshlet_layout(ib_va, icount)?;
            let (at, ptr) = self
                .scratch
                .stage(self.dev, u64::from(l.tris) * 6, 16)
                .ok()?;
            // SAFETY: `l` readable; `ptr` holds `tris * 3` u16s.
            unsafe { meshlet_into(&l, vertex_count, flip, ptr.cast()) };
            return Some((at, l.tris, None));
        };

        let key = SrcKey::Ib {
            va: ib_va,
            icount,
            vcount: vertex_count,
            flip,
        };
        let bar = want_bar(self.dev);
        // Fast path: `FINAL` `HYBRID_B` meshlet buffer already cached with
        // matching page-generation stamp — ZERO VirtualQuery, ZERO host read,
        // ZERO hash, ZERO rehydration!
        if let Some((b, tris, content)) = cache.get_final(key, bar) {
            rt10(R_DECODE_HIT, 1);
            rt10(R_DECODE_FINAL_HIT, 1);
            let at = b.address;
            self.blocks.push(b);
            return Some((at, tris, Some(content)));
        }

        if hybrid_probe(ib, 12).is_some() {
            let (l, content, total_span, final_span) =
                meshlet_hybrid_read_and_hash(ib, icount, vertex_count, flip)?;
            if let Some((b, tris)) = cache.get_or_upgrade_final(key, content, bar, final_span) {
                rt10(R_DECODE_HIT, 1);
                let at = b.address;
                self.blocks.push(b);
                return Some((at, tris, Some(content)));
            }
            rt10(R_DECODE_MISS, 1);
            let bytes = u64::from(l.tris) * 6;
            let at = match cache.alloc_in(self.dev, bytes, bar) {
                Some(b) => {
                    // SAFETY: `b` holds `bytes` (`l.tris * 3` u16s).
                    let verified_span = unsafe {
                        meshlet_hybrid_decode_into(
                            &l,
                            total_span,
                            vertex_count,
                            flip,
                            b.ptr().cast(),
                            final_span,
                        )
                    }?;
                    let b = Arc::new(b);
                    cache.put(key, content, b.clone(), l.tris, bar, verified_span);
                    let at = b.address;
                    self.blocks.push(b);
                    at
                }
                None => {
                    rt10(R_DECODE_FALLBACK, 1);
                    let (at, ptr) = self.scratch.stage(self.dev, bytes, 16).ok()?;
                    // SAFETY: as above, into the scratch.
                    unsafe {
                        meshlet_hybrid_decode_into(
                            &l,
                            total_span,
                            vertex_count,
                            flip,
                            ptr.cast(),
                            None,
                        )
                    }?;
                    at
                }
            };
            return Some((at, l.tris, Some(content)));
        }

        let l = meshlet_src(ib_va, icount)?;
        // SAFETY: `l` is from `meshlet_src`.
        let content = unsafe { meshlet_hash(&l, icount, vertex_count, flip) };
        if let Some((b, tris)) = cache.get(key, content, bar) {
            rt10(R_DECODE_HIT, 1);
            let at = b.address;
            self.blocks.push(b);
            return Some((at, tris, Some(content)));
        }
        rt10(R_DECODE_MISS, 1);
        let bytes = u64::from(l.tris) * 6;
        let at = match cache.alloc_in(self.dev, bytes, bar) {
            Some(b) => {
                // SAFETY: `l` readable; the block holds `bytes`.
                unsafe { meshlet_into(&l, vertex_count, flip, b.ptr().cast()) };
                let b = Arc::new(b);
                cache.put(key, content, b.clone(), l.tris, bar, None);
                let at = b.address;
                self.blocks.push(b);
                at
            }
            None => {
                rt10(R_DECODE_FALLBACK, 1);
                let (at, ptr) = self.scratch.stage(self.dev, bytes, 16).ok()?;
                // SAFETY: as above, into the scratch.
                unsafe { meshlet_into(&l, vertex_count, flip, ptr.cast()) };
                at
            }
        };
        Some((at, l.tris, Some(content)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wave 16A: with a batch's memo on, the readability checks answer as
    /// `VirtualQuery` does (a readable heap span, a part of it, an
    /// unreadable low page), asking again answers the same from the memo,
    /// and with the memo off nothing is remembered.
    #[test]
    fn the_batch_memo_answers_as_virtual_query_does() {
        let buf = vec![0u8; 1 << 20];
        let at = buf.as_ptr() as u64;
        let ask = || {
            (
                readable_len(at, 1 << 20),
                readable_len(at + 4096, 1000),
                readable_len(0x1000, 64),
            )
        };
        let plain = ask();
        assert_eq!(plain.0, 1 << 20);
        assert_eq!(plain.1, 1000);
        assert_eq!(plain.2, 0);
        {
            let _m = MemoScope::begin(true);
            let first = ask();
            assert!(matches!(memo_lookup(at), Some(Some(end)) if end > at));
            assert_eq!(memo_lookup(0x1000), Some(None));
            let again = ask();
            assert_eq!(first, plain);
            assert_eq!(again, plain);
        }
        assert_eq!(memo_lookup(at), None, "the memo ends with its scope");
        let _off = MemoScope::begin(false);
        assert_eq!(ask(), plain);
        assert_eq!(memo_lookup(at), None, "off: nothing remembered");
    }

    /// A meshlet index buffer: `meshlets` records of `(base, count)`, the
    /// packed triangles, then `vis` vertex indices, in a heap buffer.
    fn meshlet_buffer(meshlets: &[(u32, u32)], tris: &[[u32; 4]], vis: &[u16]) -> Vec<u32> {
        let mut w = vec![
            meshlets.len() as u32 | 0xABC0_0000 & !0x1_FFFF,
            tris.len() as u32,
            0,
        ];
        for &(base, n) in meshlets {
            // base bit 16 in m0 bit 14, low 16 bits in m1.
            w.extend([((base >> 16) & 1) << 14 | n << 20, base & 0xFFFF, 7, 9]);
        }
        for &[a, b, c, m] in tris {
            w.push(a | b << 7 | c << 14 | m << 21);
        }
        let mut bytes: Vec<u16> = vis.to_vec();
        if bytes.len() % 2 == 1 {
            bytes.push(0xEEEE);
        }
        for p in bytes.chunks(2) {
            w.push(u32::from(p[0]) | u32::from(p[1]) << 16);
        }
        w
    }

    fn decode_with(l: &MeshletLayout, vcount: u32, flip: bool) -> Vec<u16> {
        let mut out = vec![0xFFFFu16; l.tris as usize * 3];
        // SAFETY: a heap buffer; `out` holds `tris * 3`.
        unsafe { meshlet_into(l, vcount, flip, out.as_mut_ptr()) };
        out
    }

    #[test]
    fn the_new_meshlet_check_decodes_exactly_as_the_old_one() {
        let vis: Vec<u16> = (0..300u16).map(|i| (i * 7) % 250).collect();
        let tris = [
            [0, 1, 2, 0],
            [3, 4, 5, 1],
            [127, 0, 1, 1],
            // A meshlet past the records: 0 0 0.
            [0, 1, 2, 9],
            // Near the end of the furthest meshlet's span.
            [120, 121, 122, 2],
            [10, 11, 12, 2],
        ];
        let buf = meshlet_buffer(&[(0, 64), (100, 64), (150, 64)], &tris, &vis);
        let ib = buf.as_ptr() as u64;
        for icount in [3, 9, 18, 30] {
            let old = meshlet_layout(ib, icount).unwrap();
            let new = meshlet_src(ib, icount).unwrap();
            assert_eq!(old.tris, new.tris);
            // The furthest base 150 + 128 bounds the new span (inside the 300).
            assert_eq!(new.max_vi_u16s, 150 + 128);
            for (vcount, flip) in [(250, false), (250, true), (40, false)] {
                assert_eq!(
                    decode_with(&old, vcount, flip),
                    decode_with(&new, vcount, flip),
                    "icount {icount} vcount {vcount} flip {flip}"
                );
            }
        }
        let l = meshlet_src(ib, 18).unwrap();
        let d = decode_with(&l, 250, false);
        assert_eq!(
            &d[..6],
            &[vis[0], vis[1], vis[2], vis[103], vis[104], vis[105]]
        );
        assert_eq!(&d[9..12], &[0, 0, 0]);
        let d = decode_with(&l, 250, true);
        assert_eq!(&d[..3], &[vis[2], vis[1], vis[0]]);
    }

    #[test]
    fn a_meshlet_hash_changes_with_every_byte_the_decode_reads_and_not_others() {
        let vis: Vec<u16> = (0..200u16).collect();
        let tris = [[0, 1, 2, 0], [3, 4, 5, 1], [6, 7, 8, 1]];
        let mut buf = meshlet_buffer(&[(0, 64), (50, 64)], &tris, &vis);
        // Room after the indices that no triangle can name.
        buf.extend([0u32; 64]);
        let ib = buf.as_ptr() as u64;
        let hash = |buf: &Vec<u32>, icount| {
            let l = meshlet_src(buf.as_ptr() as u64, icount).unwrap();
            // SAFETY: from `meshlet_src`.
            unsafe { meshlet_hash(&l, icount, 200, false) }
        };
        let h0 = hash(&buf, 9);
        assert_eq!(h0, hash(&buf, 9));
        let l = meshlet_src(ib, 9).unwrap();
        // Parameters are part of it.
        // SAFETY: from `meshlet_src`.
        unsafe {
            assert_ne!(h0, meshlet_hash(&l, 9, 199, false));
            assert_ne!(h0, meshlet_hash(&l, 9, 200, true));
        }
        // Every word the decode reads: header, records, triangles, indices.
        let vi_word = 3 + 2 * 4 + 3;
        for at in [1, 3, 3 + 4 + 1, 3 + 2 * 4 + 2, vi_word, vi_word + 50] {
            let mut b = buf.clone();
            b[at] ^= 0x10;
            assert_ne!(h0, hash(&b, 9), "word {at}");
        }
        // A triangle past the count asked for is not read.
        assert_eq!(hash(&buf, 6), {
            let mut b = buf.clone();
            b[3 + 2 * 4 + 2] ^= 0x10;
            hash(&b, 6)
        });
        // Past the furthest base + 128 vertex indices: not read.
        let past = vi_word + (50 + 128) / 2 + 1;
        let mut b = buf.clone();
        b[past] ^= 0x10;
        assert_eq!(h0, hash(&b, 9));
    }

    fn quant_buffer(swizzle: u32, verts: &[(u32, u32, u32)], stride_words: usize) -> Vec<u32> {
        let mut w = vec![
            1.5f32.to_bits(),
            (-2.0f32).to_bits(),
            0.25f32.to_bits(),
            swizzle,
            0.001f32.to_bits(),
            0.002f32.to_bits(),
            0.5f32.to_bits(),
            0,
        ];
        for &(a, b, c) in verts {
            w.push(a << 8 | (b & 0xFF));
            w.push((b >> 8) & 0xFFFF | c << 16);
            w.extend(std::iter::repeat_n(0xDEAD_BEEF, stride_words - 2));
        }
        w
    }

    /// The old loop, as it was, for the comparison.
    fn old_quant(vb: u64, vcount: u32, stride: u64) -> Vec<f32> {
        let actual = (stride & 0x7FFF).max(8);
        let h = (vb - 0x20) as *const u32;
        // SAFETY: a heap buffer.
        let (bias, swizzle, scale) = unsafe {
            (
                [
                    f32::from_bits(*h),
                    f32::from_bits(*h.add(1)),
                    f32::from_bits(*h.add(2)),
                ],
                *h.add(3),
                [
                    f32::from_bits(*h.add(4)),
                    f32::from_bits(*h.add(5)),
                    f32::from_bits(*h.add(6)),
                ],
            )
        };
        let mut out = Vec::new();
        for i in 0..vcount as u64 {
            // SAFETY: a heap buffer.
            let (w0, w1) = unsafe {
                let p = (vb + i * actual) as *const u32;
                (*p, *p.add(1))
            };
            let q0 = w0 >> 8;
            let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
            let q2 = w1 >> 16;
            let a = scale[0].mul_add(q0 as f32, bias[0]);
            let b = scale[1].mul_add(q1 as f32, bias[1]);
            let c = scale[2].mul_add(q2 as f32, bias[2]);
            out.extend(sane_position(match swizzle {
                0 => [c, b, a],
                1 => [b, c, a],
                _ => [a, b, c],
            }));
        }
        out
    }

    #[test]
    fn quantised_positions_decode_as_before_with_either_check() {
        let verts = [
            (0, 0, 0),
            (0xFF_FFFF, 0x12_3456, 0xFFFF),
            (77, 0x80_0001, 3),
        ];
        for swizzle in [0, 1, 2, 7] {
            for stride_words in [2usize, 3, 6] {
                let buf = quant_buffer(swizzle, &verts, stride_words);
                let vb = buf.as_ptr() as u64 + 0x20;
                let stride = (stride_words * 4) as u64 | 0x8000;
                for split in [true, false] {
                    let q = quant_src(vb, 3, stride, split).unwrap();
                    let mut out = vec![0f32; 9];
                    // SAFETY: a heap buffer; `out` holds 9.
                    unsafe { quant_into(&q, out.as_mut_ptr()) };
                    let old = old_quant(vb, 3, stride);
                    assert_eq!(
                        out.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        old.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
        // A non-finite header is refused.
        let mut buf = quant_buffer(2, &verts, 2);
        buf[4] = f32::NAN.to_bits();
        assert!(quant_src(buf.as_ptr() as u64 + 0x20, 3, 8, false).is_none());
    }

    #[test]
    fn a_quantised_hash_covers_the_header_and_the_vertices_it_reads() {
        let verts = [(1, 2, 3), (4, 5, 6)];
        let buf = quant_buffer(0, &verts, 3);
        let hash = |b: &Vec<u32>, vcount| {
            let q = quant_src(b.as_ptr() as u64 + 0x20, vcount, 12, false).unwrap();
            // SAFETY: readable as one span.
            unsafe { quant_hash(&q) }
        };
        let h0 = hash(&buf, 2);
        for at in [0, 3, 6, 8, 9, 11, 12] {
            let mut b = buf.clone();
            b[at] ^= 1;
            assert_ne!(h0, hash(&b, 2), "word {at}");
        }
        // The stride padding after the last vertex is not read.
        let mut b = buf.clone();
        b[13] ^= 1;
        assert_eq!(h0, hash(&b, 2));
        assert_ne!(h0, hash(&buf, 1));
    }

    struct MockHybridState {
        base: u64,
        len: u64,
        decommitted_final: bool,
        final_stamp: Option<u64>,
        readable_calls: u64,
        ensure_calls: u64,
        guard_depth: u32,
        ensure_while_guarded: bool,
        fail_ensure: bool,
    }

    thread_local! {
        static MOCK_HYBRID: std::cell::RefCell<Option<MockHybridState>> =
            const { std::cell::RefCell::new(None) };
    }

    struct MockHybridGuard;

    impl MockHybridGuard {
        fn install(state: MockHybridState) -> Self {
            MOCK_HYBRID.with(|m| *m.borrow_mut() = Some(state));
            TEST_HYBRID_HOOKS.set(Some(HybridGeomHooks {
                readable_len: mock_readable_len,
                ensure_readable: mock_ensure_readable,
                final_stamp: mock_final_stamp,
                with_read_guard: mock_with_read_guard,
            }));
            Self
        }
    }

    impl Drop for MockHybridGuard {
        fn drop(&mut self) {
            TEST_HYBRID_HOOKS.set(None);
            TEST_FINAL_DCACHE.set(None);
            MOCK_HYBRID.with(|m| *m.borrow_mut() = None);
        }
    }

    fn mock_readable_len(addr: u64, max_bytes: usize) -> Option<HybridReadable> {
        MOCK_HYBRID.with(|m| {
            let mut m = m.borrow_mut();
            let s = m.as_mut()?;
            let end = s.base + s.len;
            if addr < s.base || addr >= end {
                return None;
            }
            s.readable_calls += 1;
            let avail = (end - addr).min(max_bytes as u64);
            if s.decommitted_final {
                Some(HybridReadable::DecommittedFinal(avail))
            } else {
                Some(HybridReadable::Committed(avail))
            }
        })
    }

    fn mock_ensure_readable(addr: u64, len: usize) -> bool {
        MOCK_HYBRID.with(|m| {
            let mut m = m.borrow_mut();
            let Some(s) = m.as_mut() else {
                return false;
            };
            if s.guard_depth > 0 {
                s.ensure_while_guarded = true;
            }
            s.ensure_calls += 1;
            if s.fail_ensure {
                return false;
            }
            let end = s.base + s.len;
            if addr < s.base || addr.saturating_add(len as u64) > end {
                return false;
            }
            s.decommitted_final = false;
            true
        })
    }

    fn mock_final_stamp(addr: u64, len: usize) -> Option<u64> {
        MOCK_HYBRID.with(|m| {
            let m = m.borrow();
            let s = m.as_ref()?;
            let end = s.base + s.len;
            if addr < s.base || addr.saturating_add(len as u64) > end {
                return None;
            }
            s.final_stamp
        })
    }

    fn mock_with_read_guard(f: &mut dyn FnMut()) {
        MOCK_HYBRID.with(|m| {
            if let Some(s) = m.borrow_mut().as_mut() {
                s.guard_depth += 1;
            }
        });
        f();
        MOCK_HYBRID.with(|m| {
            if let Some(s) = m.borrow_mut().as_mut() {
                s.guard_depth -= 1;
            }
        });
    }

    #[test]
    fn hybrid_readable_fast_path_and_decommitted_final_rehydration() {
        let buf = vec![0u8; 8192];
        let base = buf.as_ptr() as u64;
        let _g = MockHybridGuard::install(MockHybridState {
            base,
            len: 4096,
            decommitted_final: false,
            final_stamp: None,
            readable_calls: 0,
            ensure_calls: 0,
            guard_depth: 0,
            ensure_while_guarded: false,
            fail_ensure: false,
        });
        // Committed inside slab: returns exact clamped length without VirtualQuery.
        assert_eq!(readable_len(base, 4096), 4096);
        assert_eq!(readable_len(base + 1024, 8192), 3072);
        // Outside slab: falls through to normal VirtualQuery (buf is 8192 bytes).
        assert_eq!(readable_len(base + 4096, 4096), 4096);
        MOCK_HYBRID.with(|m| {
            let s = m.borrow();
            let s = s.as_ref().unwrap();
            assert_eq!(s.readable_calls, 2);
            assert_eq!(s.ensure_calls, 0);
        });

        // DecommittedFinal inside slab: triggers ensure_readable and returns readable len.
        MOCK_HYBRID.with(|m| m.borrow_mut().as_mut().unwrap().decommitted_final = true);
        assert_eq!(readable_len(base, 2048), 2048);
        MOCK_HYBRID.with(|m| {
            let s = m.borrow();
            let s = s.as_ref().unwrap();
            assert_eq!(s.ensure_calls, 1);
            assert!(!s.decommitted_final);
        });
    }

    #[test]
    fn decode_map_final_fast_path_skips_host_read_and_invalidates_on_stamp_change() {
        // Deliberately unmapped VA: any dereference would immediately crash.
        let unmapped_va = 0x10_0000_0000u64;
        let _g = MockHybridGuard::install(MockHybridState {
            base: unmapped_va,
            len: 65536,
            decommitted_final: true,
            final_stamp: Some(0xCAFE_BABE_1234_5678),
            readable_calls: 0,
            ensure_calls: 0,
            guard_depth: 0,
            ensure_while_guarded: false,
            fail_ensure: false,
        });

        let map: DecodeMap<u64> = DecodeMap::new();
        let key = SrcKey::Vb {
            va: unmapped_va + 0x20,
            vcount: 3,
            stride: 8,
        };
        let span = Some((unmapped_va, 0x38, 0xCAFE_BABE_1234_5678));
        map.put(key, 0xDEAD_BEEF, 42, 0, true, span);

        // Matching FINAL stamp hits immediately WITHOUT touching host VA,
        // WITHOUT calling readable_len, and WITHOUT rehydrating!
        assert_eq!(map.get_final(key, true), Some((42, 0, 0xDEAD_BEEF)));
        // Wrong BAR arena must miss.
        assert_eq!(map.get_final(key, false), None);
        MOCK_HYBRID.with(|m| {
            let s = m.borrow();
            let s = s.as_ref().unwrap();
            assert_eq!(s.readable_calls, 0);
            assert_eq!(s.ensure_calls, 0);
            assert!(s.decommitted_final);
        });

        // Switch off (`VICTORY_VK_RT_FINAL_DCACHE=0`): fast path bypassed.
        TEST_FINAL_DCACHE.set(Some(false));
        assert_eq!(map.get_final(key, true), None);
        TEST_FINAL_DCACHE.set(Some(true));

        // Stamp changes (e.g. realloc / free / write fault): must MISS!
        MOCK_HYBRID.with(|m| {
            m.borrow_mut().as_mut().unwrap().final_stamp = Some(0xCAFE_BABE_1234_5679);
        });
        assert_eq!(map.get_final(key, true), None);

        // Stamp becomes None (page no longer FINAL): must MISS!
        MOCK_HYBRID.with(|m| m.borrow_mut().as_mut().unwrap().final_stamp = None);
        assert_eq!(map.get_final(key, true), None);

        // Non-FINAL entry upgraded via get_or_upgrade_final hits FINAL fast path afterwards.
        let new_stamp = 0x1122_3344_5566_7788u64;
        MOCK_HYBRID.with(|m| m.borrow_mut().as_mut().unwrap().final_stamp = Some(new_stamp));
        assert_eq!(
            map.get_or_upgrade_final(key, 0xDEAD_BEEF, true, Some((unmapped_va, 0x38, new_stamp))),
            Some((42, 0))
        );
        assert_eq!(map.get_final(key, true), Some((42, 0, 0xDEAD_BEEF)));
    }

    #[test]
    fn hybrid_quant_meshlet_and_transform_rehydrate_outside_read_guard() {
        let verts = [(1, 2, 3), (4, 5, 6), (7, 8, 9)];
        let qbuf = quant_buffer(1, &verts, 3);
        let qbase = qbuf.as_ptr() as u64;
        let qlen = (qbuf.len() * 4) as u64;
        {
            let _g = MockHybridGuard::install(MockHybridState {
                base: qbase,
                len: qlen,
                decommitted_final: true,
                final_stamp: Some(0xABCD_0001),
                readable_calls: 0,
                ensure_calls: 0,
                guard_depth: 0,
                ensure_while_guarded: false,
                fail_ensure: false,
            });
            let vb_va = qbase + 0x20;
            let (q, content, final_span) = quant_hybrid_read_and_hash(vb_va, 3, 12, 32).unwrap();
            assert_eq!(final_span, Some((qbase, 0x20 + 32, 0xABCD_0001)));
            let mut out = vec![0f32; 9];
            // Re-decommit before decode to prove decode also rehydrates outside read guard.
            MOCK_HYBRID.with(|m| m.borrow_mut().as_mut().unwrap().decommitted_final = true);
            // SAFETY: `out` holds 9 f32s.
            let verified = unsafe { quant_hybrid_decode_into(&q, out.as_mut_ptr(), final_span) }
                .expect("decode succeeds after rehydrate");
            assert_eq!(verified, final_span);
            assert_eq!(
                out.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                old_quant(vb_va, 3, 12)
                    .iter()
                    .map(|f| f.to_bits())
                    .collect::<Vec<_>>()
            );
            let ref_src = quant_src(vb_va, 3, 12, false).unwrap();
            assert_eq!(content, unsafe { quant_hash(&ref_src) });
            MOCK_HYBRID.with(|m| {
                let s = m.borrow();
                let s = s.as_ref().unwrap();
                assert_eq!(s.ensure_calls, 2);
                assert!(
                    !s.ensure_while_guarded,
                    "must NEVER hold DECOMMIT_LOCK across rehydrate"
                );
                assert_eq!(s.guard_depth, 0);
            });
        }

        // Meshlet IB rehydration + FINAL stamp verification.
        let vis: Vec<u16> = (0..200u16).collect();
        let tris = [[0, 1, 2, 0], [3, 4, 5, 1]];
        let mbuf = meshlet_buffer(&[(0, 64), (50, 64)], &tris, &vis);
        let mbase = mbuf.as_ptr() as u64;
        let mlen = (mbuf.len() * 4) as u64;
        {
            let _g = MockHybridGuard::install(MockHybridState {
                base: mbase,
                len: mlen,
                decommitted_final: true,
                final_stamp: Some(0xABCD_0002),
                readable_calls: 0,
                ensure_calls: 0,
                guard_depth: 0,
                ensure_while_guarded: false,
                fail_ensure: false,
            });
            let (l, content, total_span, final_span) =
                meshlet_hybrid_read_and_hash(mbase, 6, 200, false).unwrap();
            assert_eq!(final_span, Some((mbase, total_span, 0xABCD_0002)));
            let mut out = vec![0u16; 6];
            // SAFETY: `out` holds 6 u16s.
            let verified = unsafe {
                meshlet_hybrid_decode_into(&l, total_span, 200, false, out.as_mut_ptr(), final_span)
            }
            .expect("meshlet decode succeeds");
            assert_eq!(verified, final_span);
            assert_eq!(out, vec![0, 1, 2, 53, 54, 55]);
            let ref_l = meshlet_src(mbase, 6).unwrap();
            assert_eq!(content, unsafe { meshlet_hash(&ref_l, 6, 200, false) });
            MOCK_HYBRID.with(|m| {
                let s = m.borrow();
                let s = s.as_ref().unwrap();
                assert_eq!(s.ensure_calls, 1);
                assert!(!s.ensure_while_guarded);
                assert_eq!(s.guard_depth, 0);
            });
        }

        // Transform3x4 rehydration outside read guard.
        let tx = [
            1.0f32, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 20.0, 0.0, 0.0, 1.0, 30.0,
        ];
        let tbase = tx.as_ptr() as u64;
        {
            let _g = MockHybridGuard::install(MockHybridState {
                base: tbase,
                len: 48,
                decommitted_final: true,
                final_stamp: None,
                readable_calls: 0,
                ensure_calls: 0,
                guard_depth: 0,
                ensure_while_guarded: false,
                fail_ensure: false,
            });
            assert_eq!(read_transform3x4(tbase), Some(tx));
            MOCK_HYBRID.with(|m| {
                let s = m.borrow();
                let s = s.as_ref().unwrap();
                assert_eq!(s.ensure_calls, 1);
                assert!(!s.ensure_while_guarded);
                assert_eq!(s.guard_depth, 0);
            });
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn quant_into_avx2_matches_scalar_bit_for_bit() {
        if !has_avx2_fma() {
            return;
        }
        // Build deterministic quant24 vertices covering zeros, max 24-bit,
        // mid values, and values exceeding FAR_BITS (1e10) -> NaN clamping.
        let make_verts = |vcount: usize, stride: usize| -> Vec<u8> {
            let mut buf = vec![0xA5u8; vcount.saturating_mul(stride).max(16)];
            for i in 0..vcount {
                let (w0, w1) = match i % 11 {
                    0 => (0u32, 0u32),
                    1 => (0xFFFF_FFFFu32, 0xFFFF_FFFFu32),
                    2 => (0x0000_00FFu32, 0x0000_FFFFu32),
                    3 => (0x1234_5678u32, 0x9ABC_DEF0u32),
                    4 => (0x8000_0001u32, 0x7FFF_0001u32),
                    _ => {
                        let a = (i as u32).wrapping_mul(0x9E37_79B9);
                        let b = (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x5555_AAAA;
                        (a, b)
                    }
                };
                let off = i * stride;
                buf[off..off + 4].copy_from_slice(&w0.to_le_bytes());
                buf[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            }
            buf
        };

        for swizzle in [0u32, 1, 2] {
            for stride in [8usize, 16, 24] {
                for vcount in [0usize, 1, 7, 8, 9, 15, 16, 17, 100] {
                    let src_bytes = make_verts(vcount, stride);
                    for (bias, scale) in [
                        ([-100.0f32, 25.5, -0.125], [1e-4f32, 2.5e-4, -3e-4]),
                        // Triggers FAR_BITS clamping for large quantized values.
                        ([0.0f32, 1.0, -1.0], [1000.0f32, -2000.0, 5000.0]),
                    ] {
                        let q = QuantSrc {
                            vb: src_bytes.as_ptr() as u64,
                            vcount: vcount as u32,
                            stride: stride as u64,
                            vbytes: (vcount.saturating_sub(1) * stride + 8) as u64,
                            bias,
                            swizzle,
                            scale,
                        };
                        let mut out_scalar = vec![0f32; vcount * 3];
                        let mut out_avx2 = vec![0f32; vcount * 3];
                        if vcount > 0 {
                            // SAFETY: buffers sized to `vcount * 3` f32s; `has_avx2_fma()` checked.
                            unsafe {
                                quant_into_scalar(&q, out_scalar.as_mut_ptr(), 0);
                                quant_into_avx2(&q, out_avx2.as_mut_ptr());
                            }
                        }
                        for idx in 0..vcount * 3 {
                            assert_eq!(
                                out_avx2[idx].to_bits(),
                                out_scalar[idx].to_bits(),
                                "mismatch swizzle={swizzle} stride={stride} vcount={vcount} idx={idx}"
                            );
                        }
                    }
                }
            }
        }
    }
}
