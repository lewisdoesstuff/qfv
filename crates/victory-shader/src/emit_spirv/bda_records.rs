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
use super::resources::emit_bda_load_u32;
use super::writer::spv;

/// Dword 0 of a view record of ours (`vVIE`); `descriptor.rs`'s `VIEW_TAG`.
pub(crate) const VIEW_TAG: u32 = crate::emit::RECORD_VIEW_TAG;
/// Bytes per heap slot (`descriptor::increment(0)`).
pub(crate) const RECORD_BYTES: u32 = 32;
/// Slots a record read may reach (`SLOT_STRIDES_COUNT`): the slot is masked to it.
pub(crate) const HEAP_SLOTS: u32 = 1 << 21;
/// `KIND_SHIFT` of `descriptor.rs`: the kind sits in the top two bits of d2.
pub(crate) const KIND_SHIFT: u32 = 30;
/// `CONSTANT`: a constant buffer view named whole in its record.
pub(crate) const KIND_CONSTANT: u32 = 1;
/// `CONSTANT_ADDRESS_BITS`: address bits of a CBV record; 15 size bits above.
pub(crate) const CONSTANT_ADDRESS_BITS: u32 = 47;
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

/// Decodes the eight dwords of a record as a CBV (`is_cbv`) or a buffer view,
/// exactly as [`emit_decode_heap_record`] does on the card. `None` is a record
/// the card reads as size 0.
pub(crate) fn decode_record(w: [u32; 8], is_cbv: bool) -> Option<Decoded> {
    if w[0] != VIEW_TAG {
        return None;
    }
    if is_cbv {
        if w[2] >> KIND_SHIFT != KIND_CONSTANT {
            return None;
        }
        let code = (w[2] >> 15) & 0x7FFF;
        let size = if code < 0x4000 { code } else { (code & 0x3FFF) << 8 };
        return Some(Decoded {
            addr: u64::from(w[1]) | u64::from(w[2] & 0x7FFF) << 32,
            size,
            stride: 0,
        });
    }
    if w[7] != crate::emit::record_buffer_check(w[0], w[1], w[2]) {
        return None;
    }
    Some(Decoded {
        addr: u64::from(w[4]) | u64::from(w[5] & 0xFF) << 32,
        size: w[6],
        stride: w[5] >> 8,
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
    let blk = ctx.w.emit_res(spv::OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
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

/// `record_buffer_check(d0, d1, d2)` (`emit/shader.rs`): murmur3's finalizer.
fn emit_record_check(ctx: &mut EmitCtx<'_>, d0: u32, d1: u32, d2: u32) -> u32 {
    let t = ctx.w.ty_u32();
    let c = |ctx: &mut EmitCtx<'_>, v: u32| ctx.w.const_u32(v);
    let (m1, m2) = (c(ctx, 0x9E37_79B1), c(ctx, 0x85EB_CA77));
    let x1 = bin(ctx, spv::OP_I_MUL, t, d1, m1);
    let x2 = bin(ctx, spv::OP_I_MUL, t, d2, m2);
    let h = bin(ctx, spv::OP_I_ADD, t, d0, x1);
    let h = bin(ctx, spv::OP_I_ADD, t, h, x2);
    let (s16, s13) = (c(ctx, 16), c(ctx, 13));
    let hs = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t, h, s16);
    let h = bin(ctx, spv::OP_BITWISE_XOR, t, h, hs);
    let m = c(ctx, 0x85EB_CA6B);
    let h = bin(ctx, spv::OP_I_MUL, t, h, m);
    let hs = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t, h, s13);
    let h = bin(ctx, spv::OP_BITWISE_XOR, t, h, hs);
    let m = c(ctx, 0xC2B2_AE35);
    let h = bin(ctx, spv::OP_I_MUL, t, h, m);
    let hs = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t, h, s16);
    bin(ctx, spv::OP_BITWISE_XOR, t, h, hs)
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
/// always-cached `u64` loads (dead ones go with the shader's own dead code).
/// One set per SPIR-V block (`EmitCtx::bda_hdr`), so a block with many heap
/// accesses loads it once; a later block loads it again (dominance).
pub(crate) fn emit_load_bda_header(ctx: &mut EmitCtx<'_>) -> Result<BdaHeader, String> {
    if let Some((label, h)) = ctx.bda_hdr {
        if label == ctx.cur_label {
            return Ok(h);
        }
    }
    let word = bda_header_push_word(ctx);
    if word + 2 > 64 {
        return Err("bda_records: no push words left for the header pointer".into());
    }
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
    let h = BdaHeader {
        heap_base: at(ctx, 0),
        page_table: at(ctx, 8),
        sink_read: at(ctx, 16),
        sink_write: at(ctx, 24),
    };
    ctx.bda_hdr = Some((ctx.cur_label, h));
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

/// Loads the record at heap slot `slot` and decodes it ([`decode_record`]).
/// Only the dwords the kind needs are read (3 for a CBV, 7 for a buffer).
/// `size == 0` is the "does not decode" answer, so `GetDimensions` can use it.
pub(crate) fn emit_decode_heap_record(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    slot_u32: u32,
    is_cbv: bool,
) -> DecodedIds {
    let (t32, t64, tb) = (ctx.w.ty_u32(), ctx.w.ty_u64(), ctx.w.ty_bool());
    let c = |ctx: &mut EmitCtx<'_>, v: u32| ctx.w.const_u32(v);
    // The record's address: slot masked into the 2^21 slots the host backs.
    let mask = c(ctx, HEAP_SLOTS - 1);
    let slot = bin(ctx, spv::OP_BITWISE_AND, t32, slot_u32, mask);
    let c32 = c(ctx, RECORD_BYTES);
    let rec_off = bin(ctx, spv::OP_I_MUL, t32, slot, c32);
    let rec_off64 = zext64(ctx, rec_off);
    let rec = bin(ctx, spv::OP_I_ADD, t64, heap_base_bda, rec_off64);
    let dw = |ctx: &mut EmitCtx<'_>, k: u32| {
        let off = ctx.w.const_u32(4 * k);
        emit_bda_load_u32(ctx, rec, off)
    };
    let d0 = dw(ctx, 0);
    let d1 = dw(ctx, 1);
    let d2 = dw(ctx, 2);
    let tag = c(ctx, VIEW_TAG);
    let tag_ok = bin(ctx, spv::OP_I_EQUAL, tb, d0, tag);
    let zero = c(ctx, 0);
    let (addr, size, stride, ok);
    if is_cbv {
        // `constant_words`: address d1 | (d2 & 0x7FFF) << 32; 15 size bits above.
        let m15 = c(ctx, 0x7FFF);
        let hi = bin(ctx, spv::OP_BITWISE_AND, t32, d2, m15);
        let (lo64, hi64) = (zext64(ctx, d1), zext64(ctx, hi));
        let s32 = ctx.w.const_u64(32);
        let hi64 = bin(ctx, spv::OP_SHIFT_LEFT_LOGICAL, t64, hi64, s32);
        addr = bin(ctx, spv::OP_BITWISE_OR, t64, lo64, hi64);
        let s15 = c(ctx, 15);
        let code = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t32, d2, s15);
        let code = bin(ctx, spv::OP_BITWISE_AND, t32, code, m15);
        let c4000 = c(ctx, 0x4000);
        let small = bin(ctx, spv::OP_U_LESS_THAN, tb, code, c4000);
        let m14 = c(ctx, 0x3FFF);
        let units = bin(ctx, spv::OP_BITWISE_AND, t32, code, m14);
        let s8 = c(ctx, 8);
        let big = bin(ctx, spv::OP_SHIFT_LEFT_LOGICAL, t32, units, s8);
        let raw = ctx.w.emit_res(spv::OP_SELECT, t32, &[small, code, big]);
        let s30 = c(ctx, KIND_SHIFT);
        let kind = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t32, d2, s30);
        let one = c(ctx, KIND_CONSTANT);
        let kind_ok = bin(ctx, spv::OP_I_EQUAL, tb, kind, one);
        ok = bin(ctx, spv::OP_LOGICAL_AND, tb, tag_ok, kind_ok);
        size = ctx.w.emit_res(spv::OP_SELECT, t32, &[ok, raw, zero]);
        stride = zero;
    } else {
        let d4 = dw(ctx, 4);
        let d5 = dw(ctx, 5);
        let d6 = dw(ctx, 6);
        let d7 = dw(ctx, 7);
        let check = emit_record_check(ctx, d0, d1, d2);
        let check_ok = bin(ctx, spv::OP_I_EQUAL, tb, d7, check);
        ok = bin(ctx, spv::OP_LOGICAL_AND, tb, tag_ok, check_ok);
        let ff = c(ctx, 0xFF);
        let hi = bin(ctx, spv::OP_BITWISE_AND, t32, d5, ff);
        let (lo64, hi64) = (zext64(ctx, d4), zext64(ctx, hi));
        let s32 = ctx.w.const_u64(32);
        let hi64 = bin(ctx, spv::OP_SHIFT_LEFT_LOGICAL, t64, hi64, s32);
        addr = bin(ctx, spv::OP_BITWISE_OR, t64, lo64, hi64);
        let s8 = c(ctx, 8);
        let st = bin(ctx, spv::OP_SHIFT_RIGHT_LOGICAL, t32, d5, s8);
        size = ctx.w.emit_res(spv::OP_SELECT, t32, &[ok, d6, zero]);
        stride = ctx.w.emit_res(spv::OP_SELECT, t32, &[ok, st, zero]);
    }
    DecodedIds { addr, size, stride }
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
    let limit = ctx.w.const_u64(PAGE_TABLE_ENTRIES);
    let page_ok = bin(ctx, spv::OP_U_LESS_THAN, tb, page, limit);
    // Never index past the table: an out-of-range page reads entry 0 (unmapped).
    let zero64 = ctx.w.const_u64(0);
    let idx = ctx.w.emit_res(spv::OP_SELECT, t64, &[page_ok, page, zero64]);
    let c8 = ctx.w.const_u64(8);
    let byte = bin(ctx, spv::OP_I_MUL, t64, idx, c8);
    let entry = bin(ctx, spv::OP_I_ADD, t64, page_table_bda, byte);
    let host_page = load_u64_at(ctx, entry);
    let mapped = bin(ctx, spv::OP_I_NOT_EQUAL, tb, host_page, zero64);
    // Aligned offset in the page; a multi-dword access must not leave it.
    let m = ctx.w.const_u64(if align == 8 { 0xFFF8 } else { 0xFFFC });
    let low = bin(ctx, spv::OP_BITWISE_AND, t64, eff, m);
    let host_bda = bin(ctx, spv::OP_I_ADD, t64, host_page, low);
    let mut valid = bin(ctx, spv::OP_LOGICAL_AND, tb, in_bounds, page_ok);
    valid = bin(ctx, spv::OP_LOGICAL_AND, tb, valid, mapped);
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
/// the first's). Where `nwords == 1` this is [`emit_resolve_access`] for 4
/// bytes. Exactly [`resolve_word_host`] on the host.
pub(crate) fn emit_resolve_words(
    ctx: &mut EmitCtx<'_>,
    page_table_bda: u32,
    view: DecodedIds,
    byte_offset_u32: u32,
    nwords: u32,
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
    let limit = ctx.w.const_u64(PAGE_TABLE_ENTRIES);
    let zero64 = ctx.w.const_u64(0);
    let c8 = ctx.w.const_u64(8);
    // (host page address, page index in the table, mapped) of one page.
    let page_of = |ctx: &mut EmitCtx<'_>, page: u32| {
        let ok = bin(ctx, spv::OP_U_LESS_THAN, tb, page, limit);
        let idx = ctx.w.emit_res(spv::OP_SELECT, t64, &[ok, page, zero64]);
        let byte = bin(ctx, spv::OP_I_MUL, t64, idx, c8);
        let entry = bin(ctx, spv::OP_I_ADD, t64, page_table_bda, byte);
        let host = load_u64_at(ctx, entry);
        let mapped = bin(ctx, spv::OP_I_NOT_EQUAL, tb, host, zero64);
        let valid = bin(ctx, spv::OP_LOGICAL_AND, tb, ok, mapped);
        (host, valid)
    };
    let (host0, ok0) = page_of(ctx, page0);
    let (host1, ok1) = page_of(ctx, page1);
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
        let c4k = ctx.w.const_u64(u64::from(4 * k));
        let c4k4 = ctx.w.const_u64(u64::from(4 * k + 4));
        let end = bin(ctx, spv::OP_I_ADD, t64, off64, c4k4);
        let in_bounds = bin(ctx, spv::OP_U_LESS_THAN_EQUAL, tb, end, size64);
        let lowk = bin(ctx, spv::OP_I_ADD, t64, low, c4k);
        let in0 = bin(ctx, spv::OP_U_LESS_THAN, tb, lowk, page_end);
        let a0 = bin(ctx, spv::OP_I_ADD, t64, host0_low, c4k);
        let a1 = bin(ctx, spv::OP_I_ADD, t64, host1_low, c4k);
        let addr = ctx.w.emit_res(spv::OP_SELECT, t64, &[in0, a0, a1]);
        let page_valid = ctx.w.emit_res(spv::OP_SELECT, tb, &[in0, ok0, ok1]);
        let valid = bin(ctx, spv::OP_LOGICAL_AND, tb, in_bounds, page_valid);
        out.push(WordAt { valid, addr });
    }
    out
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
    let t64 = ctx.w.ty_u64();
    let base = pick(ctx, r.valid, r.host_bda, hdr.sink_read);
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
/// `slot`, each exact ([`emit_resolve_words`]); 0 where invalid.
pub(crate) fn emit_bda_heap_load_words(
    ctx: &mut EmitCtx<'_>,
    hdr: &BdaHeader,
    slot: u32,
    byte_offset: u32,
    nwords: u32,
) -> Vec<u32> {
    let view = emit_decode_heap_record(ctx, hdr.heap_base, slot, false);
    let words = emit_resolve_words(ctx, hdr.page_table, view, byte_offset, nwords);
    words
        .into_iter()
        .map(|w| {
            let a = pick(ctx, w.valid, w.addr, hdr.sink_read);
            load_u32_at(ctx, a)
        })
        .collect()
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
    let words = emit_resolve_words(ctx, hdr.page_table, view, byte_offset, last + 1);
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
    use crate::emit::record_buffer_check;

    // Verbatim from `victory-gpu/src/descriptor.rs` (the host side of the
    // records; `victory-shader` cannot depend on `victory-gpu`), so a change
    // of a bit position there fails here.
    const VIEW_TAG_GPU: u32 = u32::from_le_bytes(*b"vVIE");
    fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
        [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
    }
    fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
        if address >> CONSTANT_ADDRESS_BITS != 0 {
            return None;
        }
        let code = if size < 1 << 14 {
            u64::from(size)
        } else if size % 256 == 0 && size >> 8 < 1 << 14 {
            1 << 14 | u64::from(size >> 8)
        } else {
            return None;
        };
        Some(kind_words(1, code << CONSTANT_ADDRESS_BITS | address))
    }
    /// `descriptor::record` with `VICTORY_RECORD_BUFFERS=1`.
    fn buffer_record(i: u32, g: u32, inline: Option<((u64, u64), u32)>) -> [u32; 8] {
        let mut w = [VIEW_TAG_GPU, i, g, 0, 0, 0, 0, 0];
        if let Some(((address, len), stride)) = inline {
            w[4] = address as u32;
            w[5] = (address >> 32) as u32 & 0xFF | stride << 8;
            w[6] = len.min(u64::from(u32::MAX)) as u32;
            w[7] = record_buffer_check(VIEW_TAG_GPU, i, g);
        }
        w
    }
    fn cbv_record(address: u64, size: u32) -> Option<[u32; 8]> {
        let [a, b] = constant_words(address, size)?;
        Some([VIEW_TAG_GPU, a, b, 0, 0, 0, 0, 0])
    }

    #[test]
    fn tag_and_constants_match_victory_gpu() {
        assert_eq!(VIEW_TAG, VIEW_TAG_GPU);
        assert_eq!(RECORD_BYTES, 32);
        assert_eq!(HEAP_SLOTS, crate::emit::SLOT_STRIDES_COUNT);
        assert_eq!(PAGE_TABLE_ENTRIES * 8, 64 << 20, "64 MiB page table (512 GiB of title address space)");
    }

    #[test]
    fn cbv_records_decode_exactly() {
        for &(addr, size) in &[
            (0x2_0000_0000u64, 256u32),
            (0x35_c754_980, 1),
            (0x7FFF_FFFF_FFFF, 0x3FFF),
            (0x1000, 0x4000),
            (0x1000, 0x4100),
            (0x1_0000, 0x3F_FF00),
            (0, 0),
        ] {
            let w = cbv_record(addr, size).expect("nameable");
            assert_eq!(
                decode_record(w, true),
                Some(Decoded { addr, size, stride: 0 }),
                "{addr:#x} {size}"
            );
            // A CBV record is no buffer view.
            assert_eq!(decode_record(w, false), None);
        }
        // What `constant_words` refuses stays undecoded (a table entry, kind 0).
        assert!(cbv_record(1 << 47, 256).is_none());
        assert!(cbv_record(0x1000, 0x4001).is_none());
        assert!(cbv_record(0x1000, 4 << 20).is_none());
        let entry = [VIEW_TAG_GPU, 7, 3, 0, 0, 0, 0, 0];
        assert_eq!(decode_record(entry, true), None);
    }

    #[test]
    fn buffer_records_decode_exactly() {
        let at = 0x35_c754_980u64; // a 40-bit title address
        let w = buffer_record(9, 5, Some(((at, 4096), 16)));
        assert_eq!(
            decode_record(w, false),
            Some(Decoded { addr: at, size: 4096, stride: 16 })
        );
        // 40-bit top byte, max stride (24 bits), size clamp.
        let top = 0xFF_FFFF_FFF0u64;
        let w = buffer_record(1, 1, Some(((top, 1 << 40), 0xFF_FFFF)));
        assert_eq!(
            decode_record(w, false),
            Some(Decoded { addr: top, size: u32::MAX, stride: 0xFF_FFFF })
        );
        // No inline half (a view `buffer_range` has none for): reads as null.
        assert_eq!(decode_record(buffer_record(2, 1, None), false), None);
        // A stale or foreign upper half, or another view's tag.
        let mut bad = buffer_record(3, 1, Some(((at, 64), 0)));
        bad[7] ^= 1;
        assert_eq!(decode_record(bad, false), None);
        let mut other = buffer_record(3, 1, Some(((at, 64), 0)));
        other[0] = 0x1234;
        assert_eq!(decode_record(other, false), None);
        // Changing d1 or d2 breaks the check (the upper half belongs to the lower).
        let mut moved = buffer_record(3, 1, Some(((at, 64), 0)));
        moved[1] += 1;
        assert_eq!(decode_record(moved, false), None);
    }

    #[test]
    fn resolve_bounds_pages_and_straddles() {
        let table = |p: u64| match p {
            0x10 => 0xAAAA_0000_0000u64,
            0x11 => 0xBBBB_0000_0000,
            _ => 0,
        };
        let view = Decoded { addr: 0x10_0100, size: 0x1_0000, stride: 0 };
        let some = Some(view);
        assert_eq!(resolve_host(some, 0, 4, table), Some(0xAAAA_0000_0100));
        // Past the page: the next page's own address, not a contiguous one.
        assert_eq!(resolve_host(some, 0xFF00, 4, table), Some(0xBBBB_0000_0000));
        // Last dword in, first dword out.
        assert_eq!(resolve_host(some, 0xFFFC, 4, table), Some(0xBBBB_0000_00FC));
        assert_eq!(resolve_host(some, 0x1_0000, 4, table), None);
        assert_eq!(resolve_host(some, u32::MAX - 1, 4, table), None, "no overflow");
        // Unmapped page, size 0, page index past the table.
        assert_eq!(resolve_host(Some(Decoded { addr: 0x12_0000, ..view }), 0, 4, table), None);
        assert_eq!(resolve_host(Some(Decoded { size: 0, ..view }), 0, 4, table), None);
        // (the title's heaps at 0x20_0000_0000 and 0x28_0000_0000 are inside the 512 GiB table)
        for inside in [0x20_0000_0000u64, 0x28_0000_0000] {
            assert!(resolve_host(Some(Decoded { addr: inside, ..view }), 0, 4, |_| 1).is_some());
        }
        let far = Decoded { addr: 1 << 39, ..view };
        assert_eq!(resolve_host(Some(far), 0, 4, |_| 1), None);
        assert_eq!(resolve_host(None, 0, 4, table), None);
        // A whole 16-byte span that would straddle a page is invalid (rows are
        // 16-aligned, so it never does); a vec4 read dword by dword is exact:
        // two dwords in page 0x10, two in page 0x11.
        let near = Decoded { addr: 0x10_FFF8, size: 64, stride: 0 };
        assert_eq!(resolve_host(Some(near), 0, 16, table), None);
        assert_eq!(resolve_host(Some(near), 0, 4, table), Some(0xAAAA_0000_FFF8));
        let words: Vec<_> = (0..4).map(|k| resolve_word_host(Some(near), 0, k, table)).collect();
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
