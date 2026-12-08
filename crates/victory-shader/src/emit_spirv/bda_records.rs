//! Stage 4A Phase 2: decode the title's own descriptor *records* on the GPU and
//! reach their buffers through 64-bit `PhysicalStorageBuffer` addresses.
//!
//! No `VkDescriptorSet` slot, `vkUpdateDescriptorSets`, `write_buffer_fast` or
//! `ViewCache` entry is needed for buffer and CBV views: the shader reads the
//! record the title (or `victory-gpu`'s `descriptor::record`) wrote into the
//! view heap, turns the title address in it into a host device address with a
//! flat page table and loads, stores or atomics through that.
//!
//! # What a record is (NOT an RDNA2 descriptor)
//!
//! The view heap holds 32-byte slots (`descriptor::increment`) of *our own*
//! records, never console descriptors (`victory-gpu/src/descriptor.rs`):
//!
//! ```text
//! d0  VIEW_TAG = "vVIE" = 0x4549_5676   (crate::emit::RECORD_VIEW_TAG)
//! d1  i, or payload bits 0..32
//! d2  generation, or payload bits 32..62;  bits 30..32 = kind
//!                                          (0 table entry, 1 CONSTANT, 2 PLACED)
//! d3  texture host index (not used here)
//! d4  \  buffer view inline (VICTORY_RECORD_BUFFERS=1, `descriptor::record`):
//! d5   | d4 = title address bits 0..32, d5 bits 0..8 = address bits 32..40,
//! d6   | d5 bits 8..32 = structure stride, d6 = bytes (min u32::MAX),
//! d7  /  d7 = record_buffer_check(d0, d1, d2)   (0 for any other view)
//! ```
//!
//! * **Buffer SRV/UAV** (`is_cbv == false`): the inline upper half
//!   `d4..d7`, valid only if `d0 == VIEW_TAG` and `d7 == check(d0, d1, d2)`.
//!   Anything else (a record without bytes, a stale half, a console
//!   descriptor the title placed) decodes to *size 0*: every access is
//!   invalid and reads 0, as a null view does.
//! * **CBV** (`is_cbv == true`): never inline in `d4..d7` (`buffer_range` is
//!   `None` for `View::Constant`); it is named whole in `d1/d2` by
//!   `constant_words`: `address = d1 | (d2 & 0x7FFF) << 32` (47 bits),
//!   `code = (d2 >> 15) & 0x7FFF`, `size = code < 0x4000 ? code :
//!   (code & 0x3FFF) << 8`, `kind = d2 >> 30` must be 1. A CBV `descriptor.rs`
//!   could not name whole (address >= 2^47, size >= 16 KiB and not a multiple
//!   of 256, size >= 4 MiB) is a table entry and decodes invalid here: the
//!   host counts those (see the wiring plan) and keeps the old descriptor path
//!   for them.
//!
//! # Header ABI (zero descriptor-set layout change)
//!
//! One `u64` push constant, **appended after the stage's existing push words**
//! (root-view addresses, user data, static-sampler word: nothing shifts), at
//! the first even word at or after their end ([`bda_header_push_word`]). It is
//! the device address of a 32-byte header the host keeps for the process
//! (`victory-vk` `bda.rs`, [`HEADER_BYTES`]):
//!
//! ```text
//! +0  u64 heap_base_bda   device address of slot 0 of the view heap's records;
//!                         the 2^21 slots (64 MiB) after it must be readable and
//!                         CONTIGUOUS (the host's record mirror); slots past the
//!                         title's heap read zeros
//! +8  u64 page_table_bda  u64[2^23]: title_page (= title address >> 16) ->
//!                         device address of that 64 KiB page, 0 = unmapped
//! +16 u64 sink_read_bda   4 KiB of zeros: every invalid load reads here
//! +24 u64 sink_write_bda  4 KiB of scratch (8-aligned): every invalid store
//!                         and atomic lands here
//! ```
//!
//! Push constants rather than a specialization constant, so pipeline caches
//! stay valid across runs (device addresses differ per run), and rather than a
//! root SRV (`t255` is bound only on shaders that index the heap). The host
//! writes the 8 bytes with every push block; `push_words()` grows by
//! `header_word + 2 - existing_end` when `layout.bda_records` is set.
//!
//! # Safety contract
//!
//! An access is *valid* iff the record decodes, `byte_offset + access <= size`,
//! the title page index is below 2^23, and its page-table entry is non-zero.
//! Invalid loads yield 0, invalid stores are dropped, invalid atomics do
//! nothing and yield 0. No path dereferences an address that was not in
//! range of a mapped page. Addresses are rounded down to a dword (a qword for
//! 64-bit atomics).
//!
//! # No control flow (the sink pages)
//!
//! Every access is **branch-free**: the device address is
//! `select(valid, host_bda, sink_bda)` and the load, store or atomic is
//! issued unconditionally, so a loop-header block, a discard split or a
//! non-uniform lane is never a problem (no `OpSelectionMerge`, no extra block,
//! `ctx.cur_label` never moves). A multi-dword access resolves **each dword on
//! its own** (page 0 and page 1 are looked up once, a dword past the end of
//! page 0 reads page 1), so a 4-aligned vector load that straddles a 64 KiB
//! title page is exact, and a vector that is only partly in range reads its
//! in-range dwords and zeros the rest, as a robust storage buffer does.

// Not every helper is called by every wiring step.
#![allow(dead_code)]

use super::EmitCtx;
use super::writer::spv;

/// Dword 0 of a view record of ours (`vVIE`); `descriptor.rs`'s `VIEW_TAG`.
pub(crate) const VIEW_TAG: u32 = crate::emit::RECORD_VIEW_TAG;
/// Bytes per host BDA mirror slot (`[addr_lo, addr_hi, size, stride]`, 16-aligned).
pub(crate) const RECORD_BYTES: u32 = 16;
/// `log2(RECORD_BYTES)`.
const RECORD_SHIFT: u32 = 4;
/// Slots a record read may reach (`SLOT_STRIDES_COUNT`): the slot is masked to it.
pub(crate) const HEAP_SLOTS: u32 = 1 << 21;
/// Title page size, as a shift (64 KiB).
pub(crate) const PAGE_SHIFT: u32 = 16;
/// Entries of the page table (2^23 pages = 512 GiB of title address space).
pub(crate) const PAGE_TABLE_ENTRIES: u64 = 1 << 23;
/// Bytes of the header the push pointer names (four `u64`s).
pub(crate) const HEADER_BYTES: u32 = 32;
/// Most dwords one access resolves at once (a vec4 of 64-bit elements).
pub(crate) const MAX_WORDS: u32 = 8;

// ---------------------------------------------------------------------------------------
// the pure decode (what the emitted code computes; also the host's reference)
// ---------------------------------------------------------------------------------------

/// A record's view, decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decoded {
    /// Title address of the view's first byte.
    pub addr: u64,
    /// Bytes the view reads (0: nothing).
    pub size: u32,
    /// Structure stride (0: not structured; always 0 for a CBV).
    pub stride: u32,
}

/// Decodes the four dwords of a host BDA mirror slot (`[addr_lo, addr_hi, size, stride]`),
/// exactly as [`emit_decode_heap_record`] does on the card. `None` is a record
/// with `size == 0` (cleared / null / texture / unmapped).
pub(crate) fn decode_record(w: [u32; 4]) -> Option<Decoded> {
    if w[2] == 0 {
        return None;
    }
    Some(Decoded {
        addr: u64::from(w[0]) | u64::from(w[1]) << 32,
        size: w[2],
        stride: w[3],
    })
}

/// The device address of `byte_offset` into `view` for an `access`-byte access,
/// or `None` where the card drops or zeroes it. `page(p)` is the page table.
#[cfg(test)]
pub(crate) fn resolve_host(
    view: Option<Decoded>,
    byte_offset: u32,
    access: u32,
    page: impl Fn(u64) -> u64,
) -> Option<u64> {
    let d = view?;
    if u64::from(byte_offset) + u64::from(access) > u64::from(d.size) {
        return None;
    }
    let eff = d.addr + u64::from(byte_offset);
    let p = eff >> PAGE_SHIFT;
    if p >= PAGE_TABLE_ENTRIES {
        return None;
    }
    let host = page(p);
    if host == 0 {
        return None;
    }
    let low = eff & 0xFFFC;
    // A multi-dword access must stay in the page.
    if access > 4 && low + u64::from(access) > 1 << PAGE_SHIFT {
        return None;
    }
    Some(host + low)
}

/// Dword `k` of an access starting at `byte_offset` of `view`, as
/// [`emit_resolve_words`] computes it: bounds per dword, and a dword past the
/// end of page 0 in page 1's entry (`page(p)` is the page table).
#[cfg(test)]
pub(crate) fn resolve_word_host(
    view: Option<Decoded>,
    byte_offset: u32,
    k: u32,
    page: impl Fn(u64) -> u64,
) -> Option<u64> {
    let d = view?;
    if u64::from(byte_offset) + u64::from(4 * k) + 4 > u64::from(d.size) {
        return None;
    }
    let eff = d.addr + u64::from(byte_offset);
    let low = (eff & 0xFFFC) + u64::from(4 * k);
    let p = (eff >> PAGE_SHIFT) + u64::from(low >> PAGE_SHIFT);
    if p >= PAGE_TABLE_ENTRIES {
        return None;
    }
    let host = page(p);
    (host != 0).then(|| host + (low & 0xFFFF))
}

// ---------------------------------------------------------------------------------------
// small emit helpers
// ---------------------------------------------------------------------------------------

fn bin(ctx: &mut EmitCtx<'_>, op: u16, ty: u32, a: u32, b: u32) -> u32 {
    ctx.w.emit_res(op, ty, &[a, b])
}

fn zext64(ctx: &mut EmitCtx<'_>, v: u32) -> u32 {
    let u64_ty = ctx.w.ty_u64();
    ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[v])
}

/// `ptr PhysicalStorageBuffer u32|u64` at device address `addr` (`wide`: u64).
fn psb_ptr(ctx: &mut EmitCtx<'_>, addr: u32, wide: bool) -> u32 {
    let blk_ptr_ty = if wide {
        ctx.ensure_bda_u64_ptr_ty()
    } else {
        ctx.ensure_bda_u32_ptr_ty()
    };
    let elem = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };
    let leaf_ty = ctx.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, elem);
    let blk = ctx
        .w
        .emit_res(spv::OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
    let zero = ctx.w.const_u32(0);
    ctx.w.emit_res(spv::OP_ACCESS_CHAIN, leaf_ty, &[blk, zero])
}

/// `u64` load at the 8-aligned device address `addr`.
fn load_u64_at(ctx: &mut EmitCtx<'_>, addr: u32) -> u32 {
    let ptr = psb_ptr(ctx, addr, true);
    let u64_ty = ctx.w.ty_u64();
    ctx.w
        .emit_res(spv::OP_LOAD, u64_ty, &[ptr, spv::MEM_OP_ALIGNED, 8])
}

/// `uvec4` (128-bit) load at device address `addr` with alignment `align` (4 or 16).
pub(crate) fn load_uvec4_at(ctx: &mut EmitCtx<'_>, addr: u32, align: u32) -> u32 {
    let blk_ptr_ty = ctx.ensure_bda_uvec4_ptr_ty();
    let u32_ty = ctx.w.ty_u32();
    let v4_ty = ctx.w.ty_vec(u32_ty, 4);
    let leaf_ty = ctx.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, v4_ty);
    let blk = ctx
        .w
        .emit_res(spv::OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
    let zero = ctx.w.const_u32(0);
    let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, leaf_ty, &[blk, zero]);
    ctx.w
        .emit_res(spv::OP_LOAD, v4_ty, &[ptr, spv::MEM_OP_ALIGNED, align])
}

// ---------------------------------------------------------------------------------------
// the header
// ---------------------------------------------------------------------------------------

/// First push-constant word of the `u64` header pointer: the first even word
/// at or after the end of the stage's existing push words (so nothing that
/// exists moves). `push_words()` must cover `this + 2` when `bda_records`.
pub(crate) fn bda_header_push_word(ctx: &EmitCtx<'_>) -> u32 {
    let l = ctx.layout;
    let end = l.push_base / 4
        + l.root_views.len() as u32 * 2
        + l.user_data_words
        + u32::from(!l.static_samplers.is_empty());
    (end + 1) & !1
}

/// The four `u64` ids of the header the push constants point to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BdaHeader {
    /// Device address of heap slot 0's record.
    pub heap_base: u32,
    /// Device address of the `u64[2^23]` page table.
    pub page_table: u32,
    /// Device address of 4 KiB of zeros (invalid loads read here).
    pub sink_read: u32,
    /// Device address of 4 KiB of scratch (invalid stores and atomics land here).
    pub sink_write: u32,
}

/// The header, read from the pointer in the push constants: four uniform,
/// always-cached `u64` loads, hoisted ONCE into `main`'s entry-block prologue
/// (`fn_prologue`) so they dominate the entire shader and are never reloaded
/// inside loops or per basic block.
pub(crate) fn emit_load_bda_header(ctx: &mut EmitCtx<'_>) -> Result<BdaHeader, String> {
    if let Some(h) = ctx.bda_hdr {
        return Ok(h);
    }
    let word = bda_header_push_word(ctx);
    if word + 2 > 64 {
        return Err("bda_records: no push words left for the header pointer".into());
    }
    let h = ctx.in_prologue(|ctx| {
        let hdr = ctx.load_push_u64(word * 4);
        let u64_ty = ctx.w.ty_u64();
        let at = |ctx: &mut EmitCtx<'_>, off: u64| {
            let a = if off == 0 {
                hdr
            } else {
                let c = ctx.w.const_u64(off);
                ctx.w.emit_res(spv::OP_I_ADD, u64_ty, &[hdr, c])
            };
            load_u64_at(ctx, a)
        };
        BdaHeader {
            heap_base: at(ctx, 0),
            page_table: at(ctx, 8),
            sink_read: at(ctx, 16),
            sink_write: at(ctx, 24),
        }
    });
    ctx.bda_hdr = Some(h);
    Ok(h)
}

// ---------------------------------------------------------------------------------------
// record decode + address resolve
// ---------------------------------------------------------------------------------------

/// A decoded record as SPIR-V ids.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodedIds {
    /// `u64` title address of the first byte (garbage where `size == 0`).
    pub addr: u32,
    /// `u32` bytes; 0 for a record that does not decode.
    pub size: u32,
    /// `u32` structure stride (0 for none, a CBV or a bad record).
    pub stride: u32,
}

/// Loads the 16-byte unified host mirror record `[addr_lo, addr_hi, size, stride]`
/// at heap slot `slot_u32` in a single 128-bit `OpLoad uvec4 Aligned 16`, with
/// dominator-scoped CSE across the shader (`EmitCtx::bda_decoded`).
/// `size == 0` is the "does not decode" answer, so `GetDimensions` can use it.
pub(crate) fn emit_decode_heap_record(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    slot_u32: u32,
    _is_cbv: bool,
) -> DecodedIds {
    if let Some(entries) = ctx.bda_decoded.get(&slot_u32) {
        for &(def_blk, dec) in entries {
            if ctx.dominates(def_blk, ctx.cur_blk) {
                return dec;
            }
        }
    }
    let (t32, t64) = (ctx.w.ty_u32(), ctx.w.ty_u64());
    let mask = ctx.w.const_u32(HEAP_SLOTS - 1);
    let slot = bin(ctx, spv::OP_BITWISE_AND, t32, slot_u32, mask);
    let sh = ctx.w.const_u32(RECORD_SHIFT);
    let rec_off = bin(ctx, spv::OP_SHIFT_LEFT_LOGICAL, t32, slot, sh);
    let rec_off64 = zext64(ctx, rec_off);
    let rec = bin(ctx, spv::OP_I_ADD, t64, heap_base_bda, rec_off64);
    let v = load_uvec4_at(ctx, rec, 16);
    let d0 = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, t32, &[v, 0]);
    let d1 = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, t32, &[v, 1]);
    let size = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, t32, &[v, 2]);
    let stride = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, t32, &[v, 3]);
    let lo64 = zext64(ctx, d0);
    let hi64 = zext64(ctx, d1);
    let s32 = ctx.w.const_u64(32);
    let hi64 = bin(ctx, spv::OP_SHIFT_LEFT_LOGICAL, t64, hi64, s32);
    let addr = bin(ctx, spv::OP_BITWISE_OR, t64, lo64, hi64);
    let dec = DecodedIds { addr, size, stride };
    ctx.bda_decoded
        .entry(slot_u32)
        .or_default()
        .push((ctx.cur_blk, dec));
    dec
}

/// Looks up one 64 KiB title page in the flat page table, returning
/// `(host_page_bda, valid_bool)` with dominator-scoped CSE (`EmitCtx::bda_pages`).
fn emit_lookup_page(ctx: &mut EmitCtx<'_>, page_table_bda: u32, page_u64: u32) -> (u32, u32) {
    if let Some(entries) = ctx.bda_pages.get(&page_u64) {
        for &(def_blk, res) in entries {
            if ctx.dominates(def_blk, ctx.cur_blk) {
                return res;
            }
        }
    }
    let (t64, tb) = (ctx.w.ty_u64(), ctx.w.ty_bool());
    let limit = ctx.w.const_u64(PAGE_TABLE_ENTRIES);
    let ok = bin(ctx, spv::OP_U_LESS_THAN, tb, page_u64, limit);
    let zero64 = ctx.w.const_u64(0);
    let idx = ctx.w.emit_res(spv::OP_SELECT, t64, &[ok, page_u64, zero64]);
    let c3 = ctx.w.const_u64(3);
    let byte = bin(ctx, spv::OP_SHIFT_LEFT_LOGICAL, t64, idx, c3);
    let entry = bin(ctx, spv::OP_I_ADD, t64, page_table_bda, byte);
    let host = load_u64_at(ctx, entry);
    let mapped = bin(ctx, spv::OP_I_NOT_EQUAL, tb, host, zero64);
    let valid = bin(ctx, spv::OP_LOGICAL_AND, tb, ok, mapped);
    let res = (host, valid);
    ctx.bda_pages
        .entry(page_u64)
        .or_default()
        .push((ctx.cur_blk, res));
    res
}

/// Where an access lands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Resolved {
    /// `bool`: the access is in range and its page is mapped.
    pub valid: u32,
    /// `u64` device address (meaningful only where `valid`).
    pub host_bda: u32,
}

/// Where a whole-access (aligned span) lands.
pub(crate) fn emit_resolve_access(
    ctx: &mut EmitCtx<'_>,
    page_table_bda: u32,
    view: DecodedIds,
    byte_offset_u32: u32,
    access_bytes: u32,
) -> Resolved {
    emit_resolve_access_aligned(ctx, page_table_bda, view, byte_offset_u32, access_bytes, 4)
}

/// `view` + `byte_offset` through the page table: bounds, title page, host
/// address. `access_bytes` is the constant size of the access (4 per dword);
/// `align` (4 or 8) is what the offset in the page is rounded down to (8 for a
/// 64-bit atomic). A span over 4 bytes must not leave its page, so use this
/// for 16-byte rows (a CBV's) and 8-aligned qwords; the per-dword
/// [`emit_resolve_words`] is for everything else.
pub(crate) fn emit_resolve_access_aligned(
    ctx: &mut EmitCtx<'_>,
    page_table_bda: u32,
    view: DecodedIds,
    byte_offset_u32: u32,
    access_bytes: u32,
    align: u32,
) -> Resolved {
    debug_assert!(align == 4 || align == 8);
    let (t64, tb) = (ctx.w.ty_u64(), ctx.w.ty_bool());
    let off64 = zext64(ctx, byte_offset_u32);
    let size64 = zext64(ctx, view.size);
    let acc = ctx.w.const_u64(u64::from(access_bytes));
    let end = bin(ctx, spv::OP_I_ADD, t64, off64, acc);
    let in_bounds = bin(ctx, spv::OP_U_LESS_THAN_EQUAL, tb, end, size64);
    let eff = bin(ctx, spv::OP_I_ADD, t64, view.addr, off64);
    let s16 = ctx.w.const_u64(u64::from(PAGE_SHIFT));
    let page = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t64, eff, s16);
    let (host_page, page_valid) = emit_lookup_page(ctx, page_table_bda, page);
    // Aligned offset in the page; a multi-dword access must not leave it.
    let m = ctx.w.const_u64(if align == 8 { 0xFFF8 } else { 0xFFFC });
    let low = bin(ctx, spv::OP_BITWISE_AND, t64, eff, m);
    let host_bda = bin(ctx, spv::OP_I_ADD, t64, host_page, low);
    let mut valid = bin(ctx, spv::OP_LOGICAL_AND, tb, in_bounds, page_valid);
    if access_bytes > 4 {
        let a = ctx.w.const_u64(u64::from(access_bytes));
        let span = bin(ctx, spv::OP_I_ADD, t64, low, a);
        let page_end = ctx.w.const_u64(1 << PAGE_SHIFT);
        let fits = bin(ctx, spv::OP_U_LESS_THAN_EQUAL, tb, span, page_end);
        valid = bin(ctx, spv::OP_LOGICAL_AND, tb, valid, fits);
    }
    Resolved { valid, host_bda }
}

/// One dword of a multi-dword access.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WordAt {
    /// `bool`: the dword is in range and its page is mapped.
    pub valid: u32,
    /// `u64` device address (meaningful only where `valid`).
    pub addr: u32,
}

/// `nwords` (1..=[`MAX_WORDS`]) consecutive dwords from `byte_offset` of
/// `view`, each resolved on its own: bounds per dword, and a dword past the
/// end of its title page reads the *next* page's entry (looked up once, with
/// the first's). Only words with `(word_mask >> k) & 1 != 0` emit per-word
/// address math. Where `nwords == 1` this is [`emit_resolve_access`] for 4
/// bytes. Exactly [`resolve_word_host`] on the host.
pub(crate) fn emit_resolve_words_masked(
    ctx: &mut EmitCtx<'_>,
    page_table_bda: u32,
    view: DecodedIds,
    byte_offset_u32: u32,
    nwords: u32,
    word_mask: u32,
) -> Vec<WordAt> {
    debug_assert!((1..=MAX_WORDS).contains(&nwords));
    if nwords == 1 {
        let r = emit_resolve_access(ctx, page_table_bda, view, byte_offset_u32, 4);
        return vec![WordAt {
            valid: r.valid,
            addr: r.host_bda,
        }];
    }
    let (t64, tb) = (ctx.w.ty_u64(), ctx.w.ty_bool());
    let off64 = zext64(ctx, byte_offset_u32);
    let size64 = zext64(ctx, view.size);
    let eff = bin(ctx, spv::OP_I_ADD, t64, view.addr, off64);
    let s16 = ctx.w.const_u64(u64::from(PAGE_SHIFT));
    let page0 = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t64, eff, s16);
    let one = ctx.w.const_u64(1);
    let page1 = bin(ctx, spv::OP_I_ADD, t64, page0, one);
    let (host0, ok0) = emit_lookup_page(ctx, page_table_bda, page0);
    let (host1, ok1) = emit_lookup_page(ctx, page_table_bda, page1);
    let m = ctx.w.const_u64(0xFFFC);
    let low = bin(ctx, spv::OP_BITWISE_AND, t64, eff, m);
    // Page 0 reads at `host0 + low + 4k`; the dwords past its end at
    // `host1 + (low + 4k - 64 KiB)`.
    let host0_low = bin(ctx, spv::OP_I_ADD, t64, host0, low);
    let back = ctx.w.const_u64(0u64.wrapping_sub(1 << PAGE_SHIFT));
    let low_back = bin(ctx, spv::OP_I_ADD, t64, low, back);
    let host1_low = bin(ctx, spv::OP_I_ADD, t64, host1, low_back);
    let page_end = ctx.w.const_u64(1 << PAGE_SHIFT);
    let mut out = Vec::with_capacity(nwords as usize);
    for k in 0..nwords {
        if word_mask >> k & 1 == 0 {
            out.push(WordAt { valid: 0, addr: 0 });
            continue;
        }
        let c4k4 = ctx.w.const_u64(u64::from(4 * k + 4));
        let end = bin(ctx, spv::OP_I_ADD, t64, off64, c4k4);
        let in_bounds = bin(ctx, spv::OP_U_LESS_THAN_EQUAL, tb, end, size64);
        if k == 0 {
            // `low = eff & 0xFFFC` is always strictly below 64 KiB (`page_end`),
            // so dword 0 always lives in page 0.
            let valid = bin(ctx, spv::OP_LOGICAL_AND, tb, in_bounds, ok0);
            out.push(WordAt {
                valid,
                addr: host0_low,
            });
        } else {
            let c4k = ctx.w.const_u64(u64::from(4 * k));
            let lowk = bin(ctx, spv::OP_I_ADD, t64, low, c4k);
            let in0 = bin(ctx, spv::OP_U_LESS_THAN, tb, lowk, page_end);
            let a0 = bin(ctx, spv::OP_I_ADD, t64, host0_low, c4k);
            let a1 = bin(ctx, spv::OP_I_ADD, t64, host1_low, c4k);
            let addr = ctx.w.emit_res(spv::OP_SELECT, t64, &[in0, a0, a1]);
            let page_valid = ctx.w.emit_res(spv::OP_SELECT, tb, &[in0, ok0, ok1]);
            let valid = bin(ctx, spv::OP_LOGICAL_AND, tb, in_bounds, page_valid);
            out.push(WordAt { valid, addr });
        }
    }
    out
}

pub(crate) fn emit_resolve_words(
    ctx: &mut EmitCtx<'_>,
    page_table_bda: u32,
    view: DecodedIds,
    byte_offset_u32: u32,
    nwords: u32,
) -> Vec<WordAt> {
    emit_resolve_words_masked(ctx, page_table_bda, view, byte_offset_u32, nwords, u32::MAX)
}

// ---------------------------------------------------------------------------------------
// branch-free accesses
// ---------------------------------------------------------------------------------------

/// `select(valid, addr, sink)`: the device address an access really uses.
fn pick(ctx: &mut EmitCtx<'_>, valid: u32, addr: u32, sink: u32) -> u32 {
    let t64 = ctx.w.ty_u64();
    ctx.w.emit_res(spv::OP_SELECT, t64, &[valid, addr, sink])
}

/// `u32` load at `addr` (4-aligned).
fn load_u32_at(ctx: &mut EmitCtx<'_>, addr: u32) -> u32 {
    let ptr = psb_ptr(ctx, addr, false);
    let t32 = ctx.w.ty_u32();
    ctx.w
        .emit_res(spv::OP_LOAD, t32, &[ptr, spv::MEM_OP_ALIGNED, 4])
}

/// Resolves slot `slot`'s span of `access_bytes` (a 16-byte-aligned row).
fn resolve_slot(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    access_bytes: u32,
    is_cbv: bool,
) -> Resolved {
    let view = emit_decode_heap_record(ctx, hdr.heap_base, slot, is_cbv);
    emit_resolve_access(ctx, hdr.page_table, view, byte_offset, access_bytes)
}

/// `count` (1..=4) consecutive dwords at `byte_offset` of the view at `slot`,
/// resolved as one span (one page-table load); each is 0 where the access is
/// invalid. `byte_offset` is rounded down to a dword and the span must lie in
/// one 64 KiB title page (a 16-byte row at a 16-aligned offset always does): for
/// anything else use [`emit_bda_heap_load_words`].
pub(crate) fn emit_bda_heap_load_dwords(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    count: u32,
    is_cbv: bool,
) -> Vec<u32> {
    debug_assert!((1..=4).contains(&count));
    let r = resolve_slot(ctx, hdr, slot, byte_offset, 4 * count, is_cbv);
    let base = pick(ctx, r.valid, r.host_bda, hdr.sink_read);
    if count == 4 {
        let v = load_uvec4_at(ctx, base, 4);
        let t32 = ctx.w.ty_u32();
        return (0..4u32)
            .map(|k| ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, t32, &[v, k]))
            .collect();
    }
    let t64 = ctx.w.ty_u64();
    (0..count)
        .map(|k| {
            let a = if k == 0 {
                base
            } else {
                let off = ctx.w.const_u64(u64::from(4 * k));
                ctx.w.emit_res(spv::OP_I_ADD, t64, &[base, off])
            };
            load_u32_at(ctx, a)
        })
        .collect()
}

/// `nwords` (1..=[`MAX_WORDS`]) dwords from `byte_offset` of the buffer view at
/// `slot`, emitting loads only for bits set in `word_mask`; 0 where invalid.
pub(crate) fn emit_bda_heap_load_words_masked(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    nwords: u32,
    word_mask: u32,
) -> Vec<u32> {
    let view = emit_decode_heap_record(ctx, hdr.heap_base, slot, false);
    let words =
        emit_resolve_words_masked(ctx, hdr.page_table, view, byte_offset, nwords, word_mask);
    words
        .into_iter()
        .enumerate()
        .map(|(k, w)| {
            if word_mask >> k & 1 == 0 {
                0
            } else {
                let a = pick(ctx, w.valid, w.addr, hdr.sink_read);
                load_u32_at(ctx, a)
            }
        })
        .collect()
}

/// `nwords` (1..=[`MAX_WORDS`]) dwords from `byte_offset` of the buffer view at
/// `slot`, each exact ([`emit_resolve_words`]); 0 where invalid.
pub(crate) fn emit_bda_heap_load_words(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    nwords: u32,
) -> Vec<u32> {
    emit_bda_heap_load_words_masked(ctx, hdr, slot, byte_offset, nwords, u32::MAX)
}

/// `u32` load at `byte_offset` of the buffer (or CBV) view at heap slot `slot`;
/// 0 where invalid.
pub(crate) fn emit_bda_heap_load_u32(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    is_cbv: bool,
) -> u32 {
    emit_bda_heap_load_dwords(ctx, hdr, slot, byte_offset, 1, is_cbv)[0]
}

/// Stores `values` (`(dword index from byte_offset, value id)`) into the
/// (writable) buffer view at `slot`; a dword out of range or in an unmapped
/// page is dropped (it lands on the sink page). A CBV is never stored to.
pub(crate) fn emit_bda_heap_store_words(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    values: &[(u32, u32)],
) {
    let Some(&(last, _)) = values.iter().max_by_key(|(i, _)| *i) else {
        return;
    };
    let view = emit_decode_heap_record(ctx, hdr.heap_base, slot, false);
    let mut word_mask = 0u32;
    for &(i, _) in values {
        word_mask |= 1u32 << i;
    }
    let words =
        emit_resolve_words_masked(ctx, hdr.page_table, view, byte_offset, last + 1, word_mask);
    for &(i, value) in values {
        let w = words[i as usize];
        let a = pick(ctx, w.valid, w.addr, hdr.sink_write);
        let ptr = psb_ptr(ctx, a, false);
        ctx.w
            .emit_void(spv::OP_STORE, &[ptr, value, spv::MEM_OP_ALIGNED, 4]);
    }
}

/// `u32` store at `byte_offset` of the (writable) buffer view at `slot`;
/// dropped where invalid. A CBV is never stored to.
pub(crate) fn emit_bda_heap_store_u32(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    value: u32,
) {
    emit_bda_heap_store_words(ctx, hdr, slot, byte_offset, &[(0, value)]);
}

/// A 32-bit integer atomic (`dx.op.atomicBinOp`'s codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BdaAtomic {
    Add,
    And,
    Or,
    Xor,
    SMin,
    SMax,
    UMin,
    UMax,
    Xchg,
}

impl BdaAtomic {
    /// `dx.op.atomicBinOp` op code 0..=8 (the order `buffer_atomic` maps).
    pub(crate) fn from_dx(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Add,
            1 => Self::And,
            2 => Self::Or,
            3 => Self::Xor,
            4 => Self::SMin,
            5 => Self::SMax,
            6 => Self::UMin,
            7 => Self::UMax,
            8 => Self::Xchg,
            _ => return None,
        })
    }

    fn opcode(self) -> u16 {
        match self {
            Self::Add => spv::OP_ATOMIC_I_ADD,
            Self::And => spv::OP_ATOMIC_AND,
            Self::Or => spv::OP_ATOMIC_OR,
            Self::Xor => spv::OP_ATOMIC_XOR,
            Self::SMin => spv::OP_ATOMIC_S_MIN,
            Self::SMax => spv::OP_ATOMIC_S_MAX,
            Self::UMin => spv::OP_ATOMIC_U_MIN,
            Self::UMax => spv::OP_ATOMIC_U_MAX,
            Self::Xchg => spv::OP_ATOMIC_EXCHANGE,
        }
    }
}

/// Resolves the one dword (or, `wide`, the 8-aligned qword) an atomic works on
/// and returns `(valid, sink-selected pointer)`.
fn atomic_ptr(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    wide: bool,
) -> (u32, u32) {
    let view = emit_decode_heap_record(ctx, hdr.heap_base, slot, false);
    let r = if wide {
        emit_resolve_access_aligned(ctx, hdr.page_table, view, byte_offset, 8, 8)
    } else {
        emit_resolve_access(ctx, hdr.page_table, view, byte_offset, 4)
    };
    let a = pick(ctx, r.valid, r.host_bda, hdr.sink_write);
    (r.valid, psb_ptr(ctx, a, wide))
}

/// `valid ? old : 0` (an atomic that did not run yields 0).
fn zero_if_invalid(ctx: &mut EmitCtx<'_>, valid: u32, old: u32, wide: bool) -> u32 {
    let ty = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };
    let zero = if wide {
        ctx.w.const_u64(0)
    } else {
        ctx.w.const_u32(0)
    };
    ctx.w.emit_res(spv::OP_SELECT, ty, &[valid, old, zero])
}

/// `op` on the dword (`wide`: the qword, 64-bit `value`) at `byte_offset` of
/// the view at `slot`; returns the old value, or 0 where invalid (the atomic
/// then runs on the sink page, which nothing reads).
pub(crate) fn emit_bda_heap_atomic(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    op: BdaAtomic,
    value: u32,
    wide: bool,
) -> u32 {
    let (valid, ptr) = atomic_ptr(ctx, hdr, slot, byte_offset, wide);
    let ty = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };
    let scope = ctx.w.const_u32(spv::SCOPE_DEVICE);
    let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
    let old = ctx.w.emit_res(op.opcode(), ty, &[ptr, scope, sem, value]);
    zero_if_invalid(ctx, valid, old, wide)
}

/// [`emit_bda_heap_atomic`] on a dword.
pub(crate) fn emit_bda_heap_atomic_u32(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    op: BdaAtomic,
    value: u32,
) -> u32 {
    emit_bda_heap_atomic(ctx, hdr, slot, byte_offset, op, value, false)
}

/// `atomicCompareExchange` on the dword (`wide`: qword) at `byte_offset` of the
/// view at `slot`; returns the old value, or 0 where invalid.
pub(crate) fn emit_bda_heap_cmpxchg(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    compare: u32,
    new: u32,
    wide: bool,
) -> u32 {
    let (valid, ptr) = atomic_ptr(ctx, hdr, slot, byte_offset, wide);
    let ty = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };
    let scope = ctx.w.const_u32(spv::SCOPE_DEVICE);
    let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
    let old = ctx.w.emit_res(
        spv::OP_ATOMIC_COMPARE_EXCHANGE,
        ty,
        &[ptr, scope, sem, sem, new, compare],
    );
    zero_if_invalid(ctx, valid, old, wide)
}

/// [`emit_bda_heap_cmpxchg`] on a dword.
pub(crate) fn emit_bda_heap_cmpxchg_u32(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    compare: u32,
    new: u32,
) -> u32 {
    emit_bda_heap_cmpxchg(ctx, hdr, slot, byte_offset, compare, new, false)
}

// ---------------------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn unified_record(addr: u64, size: u32, stride: u32) -> [u32; 4] {
        [addr as u32, (addr >> 32) as u32, size, stride]
    }

    #[test]
    fn tag_and_constants_match_victory_gpu() {
        assert_eq!(VIEW_TAG, u32::from_le_bytes(*b"vVIE"));
        assert_eq!(RECORD_BYTES, 16);
        assert_eq!(1 << RECORD_SHIFT, RECORD_BYTES);
        assert_eq!(HEAP_SLOTS, crate::emit::SLOT_STRIDES_COUNT);
        assert_eq!(
            PAGE_TABLE_ENTRIES * 8,
            64 << 20,
            "64 MiB page table (512 GiB of title address space)"
        );
    }

    #[test]
    fn unified_records_decode_exactly() {
        for &(addr, size, stride) in &[
            (0x2_0000_0000u64, 256u32, 0u32),
            (0x35_c754_980, 4096, 16),
            (0x7FFF_FFFF_FFFF, 0x3FFF, 0),
            (0xFF_FFFF_FFF0, u32::MAX, 0xFF_FFFF),
            (0x1_0000_0000_0000, 64, 128),
        ] {
            let w = unified_record(addr, size, stride);
            assert_eq!(
                decode_record(w),
                Some(Decoded { addr, size, stride }),
                "{addr:#x} {size} {stride}"
            );
        }
        // Cleared / null / zero-size records decode to None.
        assert_eq!(decode_record([0; 4]), None);
        assert_eq!(decode_record(unified_record(0x1000, 0, 16)), None);
    }

    #[test]
    fn resolve_bounds_pages_and_straddles() {
        let table = |p: u64| match p {
            0x10 => 0xAAAA_0000_0000u64,
            0x11 => 0xBBBB_0000_0000,
            _ => 0,
        };
        let view = Decoded {
            addr: 0x10_0100,
            size: 0x1_0000,
            stride: 0,
        };
        let some = Some(view);
        assert_eq!(resolve_host(some, 0, 4, table), Some(0xAAAA_0000_0100));
        // Past the page: the next page's own address, not a contiguous one.
        assert_eq!(resolve_host(some, 0xFF00, 4, table), Some(0xBBBB_0000_0000));
        // Last dword in, first dword out.
        assert_eq!(resolve_host(some, 0xFFFC, 4, table), Some(0xBBBB_0000_00FC));
        assert_eq!(resolve_host(some, 0x1_0000, 4, table), None);
        assert_eq!(
            resolve_host(some, u32::MAX - 1, 4, table),
            None,
            "no overflow"
        );
        // Unmapped page, size 0, page index past the table.
        assert_eq!(
            resolve_host(
                Some(Decoded {
                    addr: 0x12_0000,
                    ..view
                }),
                0,
                4,
                table
            ),
            None
        );
        assert_eq!(
            resolve_host(Some(Decoded { size: 0, ..view }), 0, 4, table),
            None
        );
        // (the title's heaps at 0x20_0000_0000 and 0x28_0000_0000 are inside the 512 GiB table)
        for inside in [0x20_0000_0000u64, 0x28_0000_0000] {
            assert!(
                resolve_host(
                    Some(Decoded {
                        addr: inside,
                        ..view
                    }),
                    0,
                    4,
                    |_| 1
                )
                .is_some()
            );
        }
        let far = Decoded {
            addr: 1 << 39,
            ..view
        };
        assert_eq!(resolve_host(Some(far), 0, 4, |_| 1), None);
        assert_eq!(resolve_host(None, 0, 4, table), None);
        // A whole 16-byte span that would straddle a page is invalid (rows are
        // 16-aligned, so it never does); a vec4 read dword by dword is exact:
        // two dwords in page 0x10, two in page 0x11.
        let near = Decoded {
            addr: 0x10_FFF8,
            size: 64,
            stride: 0,
        };
        assert_eq!(resolve_host(Some(near), 0, 16, table), None);
        assert_eq!(
            resolve_host(Some(near), 0, 4, table),
            Some(0xAAAA_0000_FFF8)
        );
        let words: Vec<_> = (0..4)
            .map(|k| resolve_word_host(Some(near), 0, k, table))
            .collect();
        assert_eq!(
            words,
            [
                Some(0xAAAA_0000_FFF8),
                Some(0xAAAA_0000_FFFC),
                Some(0xBBBB_0000_0000),
                Some(0xBBBB_0000_0004)
            ]
        );
        // A vector only partly in range: the in-range dwords are read.
        let short = Decoded { size: 8, ..near };
        assert!(resolve_word_host(Some(short), 0, 1, table).is_some());
        assert_eq!(resolve_word_host(Some(short), 0, 2, table), None);
        // The second page unmapped: only that page's dwords are invalid.
        let one_page = |p: u64| if p == 0x10 { 0xAAAA_0000_0000 } else { 0 };
        assert!(resolve_word_host(Some(near), 0, 1, one_page).is_some());
        assert_eq!(resolve_word_host(Some(near), 0, 2, one_page), None);
    }

    #[test]
    fn header_is_four_qwords() {
        assert_eq!(HEADER_BYTES, 32);
        assert!(MAX_WORDS >= 8, "a vec4 of 64-bit elements");
    }
}
