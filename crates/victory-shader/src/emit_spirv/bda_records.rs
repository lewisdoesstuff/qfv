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
//! the device address of a 16-byte header the host keeps for the process:
//!
//! ```text
//! +0  u64 heap_base_bda   device address of slot 0 of the view heap's records;
//!                         the 2^21 slots (64 MiB) after it must be readable and
//!                         CONTIGUOUS (one Class A/C arena, or the host's record
//!                         mirror); slots past the title's heap read zeros
//! +8  u64 page_table_bda  u64[2^21]: title_page (= title address >> 16) ->
//!                         device address of that 64 KiB page, 0 = unmapped
//! ```
//!
//! Push constants rather than a specialization constant, so pipeline caches
//! stay valid across runs (device addresses differ per run), and rather than a
//! root SRV (`t255` is bound only on shaders that index the heap). The host
//! writes the 8 bytes once per command buffer; `push_words()` must grow by
//! `header_word + 2 - existing_end` when `layout.bda_records` is set.
//!
//! # Safety contract
//!
//! An access is *valid* iff the record decodes, `byte_offset + access <= size`,
//! the title page index is below 2^21, and its page-table entry is non-zero.
//! Invalid loads yield 0, invalid stores are dropped, invalid atomics do
//! nothing and yield 0. No path dereferences an address that was not in
//! range of a mapped page. Addresses are rounded down to a dword, so an
//! aligned dword access never straddles a 64 KiB page (multi-dword accesses
//! that would straddle one are invalid; see [`emit_bda_heap_load_dwords`]).
//!
//! The guard is a structured `OpSelectionMerge` diamond that splits the
//! current SPIR-V block; `ctx.cur_label` is moved to the merge block. Do not
//! call these from a block that is a loop *header* (its `OpLoopMerge` would
//! land in the merge block); loop-header heap reads need the branch-free
//! "sink page" variant (`select(valid, bda, sink_bda)`), noted in the wiring
//! plan.

// Not called until the `dx.op` handlers are wired (integration step).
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
/// Entries of the page table (2^21 pages = 128 GiB of title address space).
pub(crate) const PAGE_TABLE_ENTRIES: u64 = 1 << 21;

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

/// `(heap_base_bda, page_table_bda)` as `u64` ids, read from the header the
/// push constants point to. Two dependent but uniform, always-cached loads.
pub(crate) fn emit_load_bda_header(ctx: &mut EmitCtx<'_>) -> Result<(u32, u32), String> {
    let word = bda_header_push_word(ctx);
    if word + 2 > 64 {
        return Err("bda_records: no push words left for the header pointer".into());
    }
    let hdr = ctx.load_push_u64(word * 4);
    let u64_ty = ctx.w.ty_u64();
    let heap = load_u64_at(ctx, hdr);
    let c8 = ctx.w.const_u64(8);
    let pt_addr = ctx.w.emit_res(spv::OP_I_ADD, u64_ty, &[hdr, c8]);
    let table = load_u64_at(ctx, pt_addr);
    Ok((heap, table))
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

/// `view` + `byte_offset` through the page table: bounds, title page, host
/// address. `access_bytes` is the constant size of the access (4 per dword).
pub(crate) fn emit_resolve_access(
    ctx: &mut EmitCtx<'_>,
    page_table_bda: u32,
    view: DecodedIds,
    byte_offset_u32: u32,
    access_bytes: u32,
) -> Resolved {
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
    // Dword-aligned offset in the page; a multi-dword access must not leave it.
    let m = ctx.w.const_u64(0xFFFC);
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

// ---------------------------------------------------------------------------------------
// guarded accesses
// ---------------------------------------------------------------------------------------

/// Runs `body` only where `valid`, in a structured `then` block, and joins the
/// `u32` it returns with 0 by an `OpPhi` (or just joins, for `None`). Moves
/// `ctx.cur_label` to the merge block.
fn guarded(
    ctx: &mut EmitCtx<'_>,
    valid: u32,
    body: impl FnOnce(&mut EmitCtx<'_>) -> Option<u32>,
) -> Option<u32> {
    let from = ctx.cur_label;
    let (then, merge) = (ctx.w.alloc_id(), ctx.w.alloc_id());
    ctx.w.emit_void(spv::OP_SELECTION_MERGE, &[merge, 0]);
    ctx.w
        .emit_void(spv::OP_BRANCH_CONDITIONAL, &[valid, then, merge]);
    ctx.w.label(then);
    ctx.cur_label = then;
    let v = body(ctx);
    let then_end = ctx.cur_label;
    ctx.w.emit_void(spv::OP_BRANCH, &[merge]);
    ctx.w.label(merge);
    ctx.cur_label = merge;
    v.map(|v| {
        let t32 = ctx.w.ty_u32();
        let zero = ctx.w.const_u32(0);
        ctx.w.emit_res(spv::OP_PHI, t32, &[v, then_end, zero, from])
    })
}

/// Resolves slot `slot`'s access at `byte_offset` of `access_bytes`.
fn resolve_slot(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    page_table_bda: u32,
    slot: u32,
    byte_offset: u32,
    access_bytes: u32,
    is_cbv: bool,
) -> Resolved {
    let view = emit_decode_heap_record(ctx, heap_base_bda, slot, is_cbv);
    emit_resolve_access(ctx, page_table_bda, view, byte_offset, access_bytes)
}

/// `count` (1..=4) consecutive dwords at `byte_offset` of the view at `slot`,
/// resolved once; each is 0 where the access is invalid. `byte_offset` is
/// rounded down to a dword. Use it for 16-byte-aligned vector loads; for
/// anything else call [`emit_bda_heap_load_u32`] per dword (a multi-dword
/// access that would straddle a 64 KiB page is invalid here).
pub(crate) fn emit_bda_heap_load_dwords(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    page_table_bda: u32,
    slot: u32,
    byte_offset: u32,
    count: u32,
    is_cbv: bool,
) -> Vec<u32> {
    debug_assert!((1..=4).contains(&count));
    let r = resolve_slot(
        ctx,
        heap_base_bda,
        page_table_bda,
        slot,
        byte_offset,
        4 * count,
        is_cbv,
    );
    let (t32, t64) = (ctx.w.ty_u32(), ctx.w.ty_u64());
    let mut out = Vec::with_capacity(count as usize);
    // One diamond per dword keeps every phi trivial; the resolve above is shared.
    for k in 0..count {
        let host = r.host_bda;
        let v = guarded(ctx, r.valid, |ctx| {
            let off = ctx.w.const_u64(u64::from(4 * k));
            let a = ctx.w.emit_res(spv::OP_I_ADD, t64, &[host, off]);
            let ptr = psb_ptr(ctx, a, false);
            Some(
                ctx.w
                    .emit_res(spv::OP_LOAD, t32, &[ptr, spv::MEM_OP_ALIGNED, 4]),
            )
        });
        out.push(v.unwrap_or(0));
    }
    out
}

/// `u32` load at `byte_offset` of the buffer (or CBV) view at heap slot `slot`;
/// 0 where invalid. See the module docs for the header ids.
pub(crate) fn emit_bda_heap_load_u32(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    page_table_bda: u32,
    slot: u32,
    byte_offset: u32,
    is_cbv: bool,
) -> u32 {
    emit_bda_heap_load_dwords(
        ctx,
        heap_base_bda,
        page_table_bda,
        slot,
        byte_offset,
        1,
        is_cbv,
    )[0]
}

/// `u32` store at `byte_offset` of the (writable) buffer view at `slot`;
/// dropped where invalid. A CBV is never stored to.
pub(crate) fn emit_bda_heap_store_u32(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    page_table_bda: u32,
    slot: u32,
    byte_offset: u32,
    value: u32,
) {
    let r = resolve_slot(ctx, heap_base_bda, page_table_bda, slot, byte_offset, 4, false);
    guarded(ctx, r.valid, |ctx| {
        let ptr = psb_ptr(ctx, r.host_bda, false);
        ctx.w
            .emit_void(spv::OP_STORE, &[ptr, value, spv::MEM_OP_ALIGNED, 4]);
        None
    });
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

/// `op` on the dword at `byte_offset` of the view at `slot`; returns the old
/// value, or 0 (and does nothing) where invalid.
pub(crate) fn emit_bda_heap_atomic_u32(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    page_table_bda: u32,
    slot: u32,
    byte_offset: u32,
    op: BdaAtomic,
    value: u32,
) -> u32 {
    let r = resolve_slot(ctx, heap_base_bda, page_table_bda, slot, byte_offset, 4, false);
    guarded(ctx, r.valid, |ctx| {
        let t32 = ctx.w.ty_u32();
        let ptr = psb_ptr(ctx, r.host_bda, false);
        let scope = ctx.w.const_u32(spv::SCOPE_DEVICE);
        let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
        Some(ctx.w.emit_res(op.opcode(), t32, &[ptr, scope, sem, value]))
    })
    .unwrap_or(0)
}

/// `atomicCompareExchange` on the dword at `byte_offset` of the view at
/// `slot`; returns the old value, or 0 (and does nothing) where invalid.
pub(crate) fn emit_bda_heap_cmpxchg_u32(
    ctx: &mut EmitCtx<'_>,
    heap_base_bda: u32,
    page_table_bda: u32,
    slot: u32,
    byte_offset: u32,
    compare: u32,
    new: u32,
) -> u32 {
    let r = resolve_slot(ctx, heap_base_bda, page_table_bda, slot, byte_offset, 4, false);
    guarded(ctx, r.valid, |ctx| {
        let t32 = ctx.w.ty_u32();
        let ptr = psb_ptr(ctx, r.host_bda, false);
        let scope = ctx.w.const_u32(spv::SCOPE_DEVICE);
        let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
        Some(ctx.w.emit_res(
            spv::OP_ATOMIC_COMPARE_EXCHANGE,
            t32,
            &[ptr, scope, sem, sem, new, compare],
        ))
    })
    .unwrap_or(0)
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
        assert_eq!(PAGE_TABLE_ENTRIES * 8, 16 << 20, "16 MiB page table");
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
        let far = Decoded { addr: 1 << 37, ..view };
        assert_eq!(resolve_host(Some(far), 0, 4, |_| 1), None);
        assert_eq!(resolve_host(None, 0, 4, table), None);
        // A vec4 that would straddle a page is invalid; an aligned one is not.
        let near = Decoded { addr: 0x10_FFF8, size: 64, stride: 0 };
        assert_eq!(resolve_host(Some(near), 0, 16, table), None);
        assert_eq!(resolve_host(Some(near), 0, 4, table), Some(0xAAAA_0000_FFF8));
    }
}
