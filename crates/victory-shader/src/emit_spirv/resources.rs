//! Resource handles, push constants, root views, buffer/CBV loads/stores/atomics,
//! and Stage 4A Phase 2 64-bit BDA (`PhysicalStorageBuffer`) record decoding.
//!
//! Handles are symbolic: `createHandleFromBinding` / `createHandleFromHeap` /
//! `annotateHandle` only fill `EmitCtx::handles`; the consuming op (`cbufferLoadLegacy`,
//! `rawBufferLoad`, ...) picks the Vulkan access path from the recorded [`HandleKind`]:
//!
//! - user data (`b0`, space 0): push-constant words after the root-view addresses;
//! - root views (space 1): a 64-bit device address from the push block (BDA,
//!   `PhysicalStorageBuffer`), or a bounded SSBO at set 2 binding `push_base / 8 + slot`;
//! - heap views: set 0 binding 0, one mutable descriptor array, read as SSBO
//!   (`Block { u32[] }`), UBO (`Block { uvec4[4096] }`) or texel buffer (typed buffers).
//!
//! Buffer data is always moved as 32-bit words; 64-bit elements are two words (low first),
//! so no 8/16/64-bit storage capabilities are needed. Only 64-bit atomics use a separate
//! `u64[]` view of the same binding.

use super::writer::{ImageTypeKey, spv};
use super::{EmitCtx, HEAP_SET, HandleKind, ROOT_VIEW_SET, SpirvRootViewKind};
use crate::emit::bitcode::{Const, Op, Ty, TypeDef, V};

/// victory-shader's register spaces (`emit/shader.rs`).
const USER_DATA_SPACE: u32 = 0;
const SAMPLER_SPACE: u32 = 0;
const ROOT_CBV_SPACE: u32 = 1;

/// `dxil::ResourceClass`.
const CLASS_SRV: u32 = 0;
const CLASS_UAV: u32 = 1;
const CLASS_CBV: u32 = 2;
const CLASS_SAMPLER: u32 = 3;

/// `dxil::ResourceKind` values this module cares about (low byte of props word 0).
const KIND_TYPED_BUFFER: u32 = 10;
const KIND_STRUCTURED_BUFFER: u32 = 12;
/// Props word 0 bit: the resource is a UAV.
const PROPS_UAV: u32 = 0x1000;

/// Capabilities the writer's `spv` table has with the wrong value (or lacks); the real
/// SPIR-V numbers.
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM: u32 = 5306;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM: u32 = 5308;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM: u32 = 5311;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM: u32 = 5312;
const DEC_ALIASED: u32 = 20;

/// Largest uniform buffer (64 KiB) in `uvec4` rows.
const UBO_ROWS: u32 = 4096;

/// Bookkeeping keys in `EmitCtx::bounded_vars` (real bindings are `0..32`).
/// `binding + WIDE_VIEW` is the `u64[]` view of bounded binding `binding`.
const WIDE_VIEW: u32 = 0x100;
pub(crate) const HEAP_WIDE_VAR: u32 = 0xFFFF_0010;
const MARK_STRIDE4: u32 = 0xFFFF_0001;
const MARK_STRIDE8: u32 = 0xFFFF_0002;
const MARK_STRIDE16: u32 = 0xFFFF_0003;
/// H19: the `uvec4[]` runtime array's `ArrayStride 16` (another type than the UBO's rows).
const MARK_STRIDE16_RT: u32 = 0xFFFF_0004;
/// H19: the `Block { uvec4[] }[]` view of set 0 binding 0 (heap CBV rows, `cbv_vec4`).
pub(crate) const HEAP_V4_VAR: u32 = 0xFFFF_0011;

// ---------------------------------------------------------------------------------------
// dispatch
// ---------------------------------------------------------------------------------------

/// `dx.op.<base>` or `dx.op.<base>.<overload>`.
fn is_op(fname: &str, base: &str) -> bool {
    fname
        .strip_prefix("dx.op.")
        .and_then(|r| r.strip_prefix(base))
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

pub(crate) fn try_emit_dx_op(
    ctx: &mut EmitCtx<'_>,
    inst_v: V,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<Option<u32>>, String> {
    let need = |n: usize| -> Result<(), String> {
        if args.len() < n {
            Err(format!(
                "`{fname}`: expected {n} operands, got {}",
                args.len()
            ))
        } else {
            Ok(())
        }
    };
    match opcode {
        217 if is_op(fname, "createHandleFromBinding") => {
            need(4)?;
            create_handle_from_binding(ctx, inst_v, args).map(|id| Some(Some(id)))
        }
        218 if is_op(fname, "createHandleFromHeap") => {
            need(4)?;
            create_handle_from_heap(ctx, inst_v, args).map(|id| Some(Some(id)))
        }
        216 if is_op(fname, "annotateHandle") => {
            need(3)?;
            annotate_handle(ctx, inst_v, args).map(|id| Some(Some(id)))
        }
        59 if is_op(fname, "cbufferLoadLegacy") => {
            need(3)?;
            cbuffer_load_legacy(ctx, fname, ret_ty, args).map(|id| Some(Some(id)))
        }
        139 if is_op(fname, "rawBufferLoad") => {
            need(6)?;
            buffer_load(ctx, fname, ret_ty, args, true).map(|id| Some(Some(id)))
        }
        68 if is_op(fname, "bufferLoad") => {
            need(4)?;
            buffer_load(ctx, fname, ret_ty, args, false).map(|id| Some(Some(id)))
        }
        140 if is_op(fname, "rawBufferStore") => {
            need(10)?;
            buffer_store(ctx, fname, args)?;
            Ok(Some(None))
        }
        69 if is_op(fname, "bufferStore") => {
            need(9)?;
            buffer_store(ctx, fname, args)?;
            Ok(Some(None))
        }
        78 if is_op(fname, "atomicBinOp") => {
            need(7)?;
            buffer_atomic(ctx, fname, ret_ty, args, false)
        }
        79 if is_op(fname, "atomicCompareExchange") => {
            need(7)?;
            buffer_atomic(ctx, fname, ret_ty, args, true)
        }
        72 if is_op(fname, "getDimensions") => {
            need(2)?;
            buffer_get_dimensions(ctx, fname, ret_ty, args)
        }
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------

/// Fields of a constant aggregate (`ResBind`, `ResourceProperties`) as `u32`s.
fn const_fields(ctx: &EmitCtx<'_>, v: V, what: &str) -> Result<Vec<u32>, String> {
    let m = ctx.m();
    let V::Const(i) = v else {
        return Err(format!("{what}: operand is not a constant"));
    };
    let Const::Aggregate(ids) = &m.consts[i as usize].1 else {
        return Err(format!("{what}: constant is not an aggregate"));
    };
    ids.iter()
        .map(|&c| match m.consts[c as usize].1 {
            Const::Int(n) => Ok(n as u32),
            Const::Undef => Ok(0),
            _ => Err(format!("{what}: non-integer field")),
        })
        .collect()
}

fn is_undef(ctx: &EmitCtx<'_>, v: V) -> bool {
    matches!(v, V::Const(i) if matches!(ctx.m().consts[i as usize].1, Const::Undef))
}

fn lookup_handle(ctx: &EmitCtx<'_>, h: V, fname: &str) -> Result<HandleKind, String> {
    ctx.handles
        .get(&h)
        .cloned()
        .ok_or_else(|| format!("`{fname}`: handle operand {h:?} has no decoded provenance"))
}

/// Sets `dec` on `target` once per `marker` (the writer dedups types, not decorations).
fn decorate_once(ctx: &mut EmitCtx<'_>, marker: u32, target: u32, dec: u32, lits: &[u32]) {
    if ctx.bounded_vars.insert(marker, 1).is_none() {
        ctx.w.decorate(target, dec, lits);
    }
}

fn mark_nu(ctx: &mut EmitCtx<'_>, id: u32, nu: bool) -> u32 {
    if nu {
        ctx.w.decorate(id, spv::DEC_NON_UNIFORM, &[]);
    }
    id
}

fn iadd(ctx: &mut EmitCtx<'_>, a: u32, b: u32) -> u32 {
    let t = ctx.w.ty_u32();
    ctx.w.emit_res(spv::OP_I_ADD, t, &[a, b])
}

fn iadd_const(ctx: &mut EmitCtx<'_>, a: u32, k: u32) -> u32 {
    if k == 0 {
        return a;
    }
    let c = ctx.w.const_u32(k);
    iadd(ctx, a, c)
}

fn bitcast(ctx: &mut EmitCtx<'_>, ty: u32, v: u32) -> u32 {
    ctx.w.emit_res(spv::OP_BITCAST, ty, &[v])
}

/// Scalar element class of a buffer access.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Elem {
    F32,
    I32,
    I64,
    F64,
}

impl Elem {
    fn words(self) -> u32 {
        match self {
            Elem::F32 | Elem::I32 => 1,
            Elem::I64 | Elem::F64 => 2,
        }
    }
}

fn elem_of(ctx: &EmitCtx<'_>, ty: Ty) -> Result<Elem, String> {
    match &ctx.m().types[ty.0 as usize] {
        TypeDef::Float => Ok(Elem::F32),
        TypeDef::Int(32) => Ok(Elem::I32),
        TypeDef::Int(64) => Ok(Elem::I64),
        TypeDef::Double => Ok(Elem::F64),
        other => Err(format!("unsupported buffer element type {other:?}")),
    }
}

fn elem_spv(ctx: &mut EmitCtx<'_>, e: Elem) -> u32 {
    match e {
        Elem::F32 => ctx.w.ty_f32(),
        Elem::I32 => ctx.w.ty_u32(),
        Elem::I64 => ctx.w.ty_u64(),
        Elem::F64 => ctx.w.ty_float(64),
    }
}

/// Element type of the first field of a `ResRet` / `CBufRet` struct, and the field count.
fn ret_elem(ctx: &EmitCtx<'_>, ret_ty: Ty, fname: &str) -> Result<(Elem, usize), String> {
    match &ctx.m().types[ret_ty.0 as usize] {
        TypeDef::Struct(_, fields) if !fields.is_empty() => {
            Ok((elem_of(ctx, fields[0])?, fields.len()))
        }
        _ => Err(format!("`{fname}`: return type is not a struct")),
    }
}

/// Builds one element from its 32-bit words (low word first).
fn pack_elem(ctx: &mut EmitCtx<'_>, e: Elem, w: &[u32]) -> u32 {
    match e {
        Elem::I32 => w[0],
        Elem::F32 => {
            let f = ctx.w.ty_f32();
            bitcast(ctx, f, w[0])
        }
        Elem::I64 | Elem::F64 => {
            let u64_ty = ctx.w.ty_u64();
            let lo = ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[w[0]]);
            let hi = ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[w[1]]);
            let c32 = ctx.w.const_u64(32);
            let hi = ctx
                .w
                .emit_res(spv::OP_SHIFT_LEFT_LOGICAL, u64_ty, &[hi, c32]);
            let v = ctx.w.emit_res(spv::OP_BITWISE_OR, u64_ty, &[lo, hi]);
            if e == Elem::F64 {
                let f = ctx.w.ty_float(64);
                bitcast(ctx, f, v)
            } else {
                v
            }
        }
    }
}

/// Splits one element into its 32-bit words (low word first).
fn unpack_elem(ctx: &mut EmitCtx<'_>, e: Elem, v: u32) -> Vec<u32> {
    let u32_ty = ctx.w.ty_u32();
    match e {
        Elem::I32 => vec![v],
        Elem::F32 => vec![bitcast(ctx, u32_ty, v)],
        Elem::I64 | Elem::F64 => {
            let u64_ty = ctx.w.ty_u64();
            let u = if e == Elem::F64 {
                bitcast(ctx, u64_ty, v)
            } else {
                v
            };
            let lo = ctx.w.emit_res(spv::OP_U_CONVERT, u32_ty, &[u]);
            let c32 = ctx.w.const_u64(32);
            let sh = ctx
                .w
                .emit_res(spv::OP_SHIFT_RIGHT_LOGICAL, u64_ty, &[u, c32]);
            let hi = ctx.w.emit_res(spv::OP_U_CONVERT, u32_ty, &[sh]);
            vec![lo, hi]
        }
    }
}

// ---------------------------------------------------------------------------------------
// BDA (PhysicalStorageBuffer) helpers (Stage 4A Phase 2)
// ---------------------------------------------------------------------------------------

/// `base + zext(byte_offset)` as a `u64` device address.
fn bda_addr(ctx: &mut EmitCtx<'_>, base_addr_u64: u32, byte_offset_u32: u32) -> u32 {
    let u64_ty = ctx.w.ty_u64();
    let off = ctx
        .w
        .emit_res(spv::OP_U_CONVERT, u64_ty, &[byte_offset_u32]);
    ctx.w.emit_res(spv::OP_I_ADD, u64_ty, &[base_addr_u64, off])
}

fn bda_addr_const(ctx: &mut EmitCtx<'_>, addr: u32, delta: u32) -> u32 {
    if delta == 0 {
        return addr;
    }
    let u64_ty = ctx.w.ty_u64();
    let c = ctx.w.const_u64(u64::from(delta));
    ctx.w.emit_res(spv::OP_I_ADD, u64_ty, &[addr, c])
}

/// `ptr PhysicalStorageBuffer u32|u64` at the device address `addr`.
fn bda_ptr(ctx: &mut EmitCtx<'_>, addr: u32, wide: bool) -> u32 {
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

/// Safe power-of-two alignment for a vectorized BDA access, bounded to `[4, max_align]`.
fn bda_align(ctx: &EmitCtx<'_>, raw_align: Option<V>, max_align: u32) -> u32 {
    let a = raw_align.and_then(|v| ctx.const_u32_val(v)).unwrap_or(4);
    if a >= 16 && max_align >= 16 {
        16
    } else if a >= 8 && max_align >= 8 {
        8
    } else {
        4
    }
}

/// `uvec2` (64-bit) load at device address `addr` with alignment `align` (4 or 8).
fn load_uvec2_at(ctx: &mut EmitCtx<'_>, addr: u32, align: u32) -> u32 {
    let blk_ptr_ty = ctx.ensure_bda_uvec2_ptr_ty();
    let u32_ty = ctx.w.ty_u32();
    let v2_ty = ctx.w.ty_vec(u32_ty, 2);
    let leaf_ty = ctx.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, v2_ty);
    let blk = ctx
        .w
        .emit_res(spv::OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
    let zero = ctx.w.const_u32(0);
    let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, leaf_ty, &[blk, zero]);
    ctx.w
        .emit_res(spv::OP_LOAD, v2_ty, &[ptr, spv::MEM_OP_ALIGNED, align])
}

/// `uvec4` (128-bit) load at device address `addr` with alignment `align` (4 or 16).
fn load_uvec4_at(ctx: &mut EmitCtx<'_>, addr: u32, align: u32) -> u32 {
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

/// `uvec2` (64-bit) store of `value` at device address `addr` with alignment `align` (4 or 8).
fn store_uvec2_at(ctx: &mut EmitCtx<'_>, addr: u32, align: u32, value: u32) {
    let blk_ptr_ty = ctx.ensure_bda_uvec2_ptr_ty();
    let u32_ty = ctx.w.ty_u32();
    let v2_ty = ctx.w.ty_vec(u32_ty, 2);
    let leaf_ty = ctx.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, v2_ty);
    let blk = ctx
        .w
        .emit_res(spv::OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
    let zero = ctx.w.const_u32(0);
    let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, leaf_ty, &[blk, zero]);
    ctx.w
        .emit_void(spv::OP_STORE, &[ptr, value, spv::MEM_OP_ALIGNED, align]);
}

/// `uvec4` (128-bit) store of `value` at device address `addr` with alignment `align` (4 or 16).
fn store_uvec4_at(ctx: &mut EmitCtx<'_>, addr: u32, align: u32, value: u32) {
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
        .emit_void(spv::OP_STORE, &[ptr, value, spv::MEM_OP_ALIGNED, align]);
}

/// `u32` load at `base_addr_u64 + byte_offset_u32` (4-byte aligned).
#[allow(dead_code)]
pub(crate) fn emit_bda_load_u32(
    ctx: &mut EmitCtx<'_>,
    base_addr_u64: u32,
    byte_offset_u32: u32,
) -> u32 {
    let addr = bda_addr(ctx, base_addr_u64, byte_offset_u32);
    let ptr = bda_ptr(ctx, addr, false);
    let u32_ty = ctx.w.ty_u32();
    ctx.w
        .emit_res(spv::OP_LOAD, u32_ty, &[ptr, spv::MEM_OP_ALIGNED, 4])
}

/// `u32` store of `value` at `base_addr_u64 + byte_offset_u32` (4-byte aligned).
#[allow(dead_code)]
pub(crate) fn emit_bda_store_u32(
    ctx: &mut EmitCtx<'_>,
    base_addr_u64: u32,
    byte_offset_u32: u32,
    value: u32,
) {
    let addr = bda_addr(ctx, base_addr_u64, byte_offset_u32);
    let ptr = bda_ptr(ctx, addr, false);
    ctx.w
        .emit_void(spv::OP_STORE, &[ptr, value, spv::MEM_OP_ALIGNED, 4]);
}

// ---------------------------------------------------------------------------------------
// descriptor variables
// ---------------------------------------------------------------------------------------

/// `struct Block { elem[] }` (fresh type; `elem` is `u32` or `u64`).
fn ssbo_block(ctx: &mut EmitCtx<'_>, wide: bool) -> u32 {
    let elem = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };
    let rt = ctx.w.ty_runtime_array(elem);
    let (marker, stride) = if wide {
        (MARK_STRIDE8, 8)
    } else {
        (MARK_STRIDE4, 4)
    };
    decorate_once(ctx, marker, rt, spv::DEC_ARRAY_STRIDE, &[stride]);
    let blk = ctx.w.ty_struct(&[rt]);
    ctx.w.decorate(blk, spv::DEC_BLOCK, &[]);
    ctx.w.member_decorate(blk, 0, spv::DEC_OFFSET, &[0]);
    blk
}

/// Bounded root-view SSBO at set 2 `binding` (`wide`: its `u64[]` view, for 64-bit atomics).
fn ensure_bounded_var(ctx: &mut EmitCtx<'_>, binding: u32, wide: bool, read_only: bool) -> u32 {
    let key = binding + if wide { WIDE_VIEW } else { 0 };
    if let Some(&v) = ctx.bounded_vars.get(&key) {
        return v;
    }
    let blk = ssbo_block(ctx, wide);
    let ptr_ty = ctx.w.ty_ptr(spv::SC_STORAGE_BUFFER, blk);
    let var = ctx.w.global_var(ptr_ty, spv::SC_STORAGE_BUFFER, None);
    ctx.w
        .decorate(var, spv::DEC_DESCRIPTOR_SET, &[ROOT_VIEW_SET]);
    ctx.w.decorate(var, spv::DEC_BINDING, &[binding]);
    ctx.w.decorate(var, DEC_ALIASED, &[]);
    if read_only {
        ctx.w.decorate(var, spv::DEC_NON_WRITABLE, &[]);
    }
    ctx.bounded_vars.insert(key, var);
    var
}

fn heap_array_var(ctx: &mut EmitCtx<'_>, storage_class: u32, elem_block: u32) -> u32 {
    let arr = ctx.w.ty_runtime_array(elem_block);
    let ptr_ty = ctx.w.ty_ptr(storage_class, arr);
    let var = ctx.w.global_var(ptr_ty, storage_class, None);
    ctx.w.decorate(var, spv::DEC_DESCRIPTOR_SET, &[HEAP_SET]);
    ctx.w.decorate(var, spv::DEC_BINDING, &[0]);
    ctx.w.capability(spv::CAP_RUNTIME_DESCRIPTOR_ARRAY);
    var
}

const HEAP_SSBO_BLK: u32 = 0xFFFF_0020;

/// Set 0 binding 0 as `Block { u32[] }[]` storage buffers (raw / structured views).
pub(crate) fn ensure_heap_ssbo_var(ctx: &mut EmitCtx<'_>) -> u32 {
    if let Some(v) = ctx.heap_ssbo_var {
        return v;
    }
    let blk = ssbo_block(ctx, false);
    ctx.bounded_vars.insert(HEAP_SSBO_BLK, blk);
    let var = heap_array_var(ctx, spv::SC_STORAGE_BUFFER, blk);
    ctx.w.decorate(var, DEC_ALIASED, &[]);
    ctx.heap_ssbo_var = Some(var);
    var
}

/// The `Block { u64[] }[]` view of set 0 binding 0 (64-bit atomics).
fn ensure_heap_ssbo_wide_var(ctx: &mut EmitCtx<'_>) -> u32 {
    if let Some(&v) = ctx.bounded_vars.get(&HEAP_WIDE_VAR) {
        return v;
    }
    let blk = ssbo_block(ctx, true);
    let var = heap_array_var(ctx, spv::SC_STORAGE_BUFFER, blk);
    ctx.w.decorate(var, DEC_ALIASED, &[]);
    ctx.bounded_vars.insert(HEAP_WIDE_VAR, var);
    var
}

/// H19 (`SpirvLayout::cbv_vec4`): set 0 binding 0 as `Block { uvec4[] }[]` storage buffers
/// (stride 16, `NonWritable`): heap CBV rows, one 16-byte load each. The same storage
/// descriptor as [`ensure_heap_ssbo_var`]'s `u32[]` view (Vulkan lets several variables of
/// one set and binding take the descriptor's type each; the heap's `u64[]` view does too).
/// Not `Aliased`: a constant buffer does not change while a program reads it (D3D12), and
/// nothing is written through this view, so its loads may be cached and reordered (the
/// microbench's mode 5, `victory_vk::bench_cbv`). [`without_read_only_heap`] takes `NonWritable` back
/// where it does harm.
fn ensure_heap_ssbo_v4_var(ctx: &mut EmitCtx<'_>) -> u32 {
    if let Some(&v) = ctx.bounded_vars.get(&HEAP_V4_VAR) {
        return v;
    }
    let u32_ty = ctx.w.ty_u32();
    let v4 = ctx.w.ty_vec(u32_ty, 4);
    let rt = ctx.w.ty_runtime_array(v4);
    decorate_once(ctx, MARK_STRIDE16_RT, rt, spv::DEC_ARRAY_STRIDE, &[16]);
    let blk = ctx.w.ty_struct(&[rt]);
    ctx.w.decorate(blk, spv::DEC_BLOCK, &[]);
    ctx.w.member_decorate(blk, 0, spv::DEC_OFFSET, &[0]);
    let var = heap_array_var(ctx, spv::SC_STORAGE_BUFFER, blk);
    ctx.w.decorate(var, spv::DEC_NON_WRITABLE, &[]);
    ctx.bounded_vars.insert(HEAP_V4_VAR, var);
    var
}

/// Whether the program both writes buffers of the heap and reads such through the `u32[]` view,
/// with constant buffer rows read through the `uvec4[]` one: [`without_read_only_heap`]'s case.
pub(crate) fn heap_rows_beside_writes(ctx: &EmitCtx<'_>) -> bool {
    ctx.heap_read && ctx.heap_written && ctx.bounded_vars.contains_key(&HEAP_V4_VAR)
}

/// When a program never writes to or performs atomics on the heap (`!ctx.heap_written`),
/// replaces `Aliased` with `NonWritable` on `HEAP_SSBO_VAR` (`u32[]` view of set 0 binding 0).
/// Safe against NVIDIA 595.99's `NonWritable` bug because that bug only triggers when a shader
/// both reads and writes set 0 binding 0 (`ctx.heap_read && ctx.heap_written`).
pub(crate) fn mark_heap_ssbo_read_only(mut words: Vec<u32>, var: u32) -> Vec<u32> {
    let mut at = 5;
    let mut aliased_at = None;
    let mut binding_at = None;
    let mut has_nw = false;
    while at < words.len() {
        let (op, len) = (words[at] as u16, (words[at] >> 16) as usize);
        if op == spv::OP_FUNCTION || len == 0 {
            break;
        }
        if op == spv::OP_DECORATE && words[at + 1] == var {
            match words[at + 2] {
                DEC_ALIASED => aliased_at = Some(at),
                spv::DEC_NON_WRITABLE => has_nw = true,
                spv::DEC_BINDING => binding_at = Some(at + len),
                _ => {}
            }
        }
        at += len;
    }
    if let Some(pos) = aliased_at {
        if has_nw {
            words.drain(pos..pos + 3);
        } else {
            words[pos + 2] = spv::DEC_NON_WRITABLE;
        }
    } else if !has_nw {
        let ins = binding_at.unwrap_or(at);
        let word0 = (3u32 << 16) | u32::from(spv::OP_DECORATE);
        words.splice(ins..ins, [word0, var, spv::DEC_NON_WRITABLE]);
    }
    words
}

/// Takes `NonWritable` from the heap's `uvec4[]` view in a finished module, where the program
/// both writes buffers of the heap and reads such through the other views. NVIDIA's compiler
/// (595.99) takes the word for the whole binding: a read through the `u32[]` view may then give
/// what the buffer held before a write of the same invocation (`ssa::card`'s made-up programs
/// show it, in 5 of 150). Done last, for the passes may know that constant buffers stay as they
/// are.
pub(crate) fn without_read_only_heap(mut words: Vec<u32>) -> Vec<u32> {
    // (decoration, target, and its literal: every one stands before the first function)
    let mut marks = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (op, len) = (words[at] as u16, (words[at] >> 16) as usize);
        if op == spv::OP_FUNCTION || len == 0 {
            break;
        }
        if op == spv::OP_DECORATE {
            let literal = (len > 3).then(|| words[at + 3]);
            marks.push((at, words[at + 1], words[at + 2], literal));
        }
        at += len;
    }
    let has = |var, kind, literal| {
        marks
            .iter()
            .any(|m| (m.1, m.2, m.3) == (var, kind, literal))
    };
    let last_first = marks.iter().rev();
    for &(at, var, kind, _) in last_first {
        if kind == spv::DEC_NON_WRITABLE
            && has(var, spv::DEC_DESCRIPTOR_SET, Some(HEAP_SET))
            && has(var, spv::DEC_BINDING, Some(0))
        {
            words.drain(at..at + 3);
        }
    }
    words
}

/// Set 0 binding 0 as `Block { uvec4[4096] }[]` uniform buffers (CBVs).
pub(crate) fn ensure_heap_ubo_var(ctx: &mut EmitCtx<'_>) -> u32 {
    if let Some(v) = ctx.heap_ubo_var {
        return v;
    }
    let u32_ty = ctx.w.ty_u32();
    let v4 = ctx.w.ty_vec(u32_ty, 4);
    let rows = ctx.w.ty_array(v4, UBO_ROWS);
    decorate_once(ctx, MARK_STRIDE16, rows, spv::DEC_ARRAY_STRIDE, &[16]);
    let blk = ctx.w.ty_struct(&[rows]);
    ctx.w.decorate(blk, spv::DEC_BLOCK, &[]);
    ctx.w.member_decorate(blk, 0, spv::DEC_OFFSET, &[0]);
    let var = heap_array_var(ctx, spv::SC_UNIFORM, blk);
    ctx.w.decorate(var, DEC_ALIASED, &[]);
    ctx.heap_ubo_var = Some(var);
    var
}

/// Set 0 binding 1 as an array of `texture buffer` images (typed buffers; r1v).
fn ensure_heap_texel_var(ctx: &mut EmitCtx<'_>, sampled_ty: u32, uav: bool) -> (u32, u32) {
    let key = ImageTypeKey {
        sampled_ty,
        dim: spv::DIM_BUFFER,
        depth: 0,
        arrayed: 0,
        ms: 0,
        sampled: if uav { 2 } else { 1 },
        format: spv::FMT_UNKNOWN,
    };
    let img_ty = ctx.w.ty_image(key);
    if let Some(&v) = ctx.heap_image_vars.get(&key) {
        return (v, img_ty);
    }
    let arr = ctx.w.ty_runtime_array(img_ty);
    let ptr = ctx.w.ty_ptr(spv::SC_UNIFORM_CONSTANT, arr);
    let var = ctx.w.global_var(ptr, spv::SC_UNIFORM_CONSTANT, None);
    ctx.w.decorate(var, spv::DEC_DESCRIPTOR_SET, &[HEAP_SET]);
    ctx.w
        .decorate(var, spv::DEC_BINDING, &[ctx.layout.texel_binding]);
    ctx.w.capability(spv::CAP_RUNTIME_DESCRIPTOR_ARRAY);
    ctx.w.capability(if uav {
        CAP_IMAGE_BUFFER
    } else {
        CAP_SAMPLED_BUFFER
    });
    if uav {
        ctx.w.capability(spv::CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        ctx.w
            .capability(spv::CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    }
    ctx.heap_image_vars.insert(key, var);
    (var, img_ty)
}

// ---------------------------------------------------------------------------------------
// handles
// ---------------------------------------------------------------------------------------

fn create_handle_from_binding(ctx: &mut EmitCtx<'_>, inst_v: V, args: &[V]) -> Result<u32, String> {
    let f = const_fields(ctx, args[1], "createHandleFromBinding ResBind")?;
    if f.len() < 4 {
        return Err("createHandleFromBinding: malformed ResBind".into());
    }
    let (reg, space, class) = (f[0], f[2], f[3] & 0xFF);
    let kind = match (space, class) {
        (USER_DATA_SPACE, CLASS_CBV) => HandleKind::UserData,
        (SAMPLER_SPACE, CLASS_SAMPLER) => {
            let slot = ctx
                .layout
                .static_samplers
                .iter()
                .find(|&&(r, _)| r == reg)
                .map(|&(_, s)| s)
                .ok_or_else(|| format!("static sampler s{reg} is not in the layout"))?;
            HandleKind::StaticSampler { slot }
        }
        (ROOT_CBV_SPACE, c @ (CLASS_SRV | CLASS_UAV | CLASS_CBV)) => {
            let kind = match c {
                CLASS_SRV => SpirvRootViewKind::Srv,
                CLASS_UAV => SpirvRootViewKind::Uav,
                _ => SpirvRootViewKind::Cbv,
            };
            let push_slot = ctx
                .layout
                .root_views
                .iter()
                .position(|&(r, k)| r == reg && k == kind)
                .ok_or_else(|| format!("root view {kind:?} register {reg} is not in the layout"))?
                as u32;
            let bounded = push_slot < 32
                && (ctx.layout.bounded >> push_slot) & 1 != 0
                && kind != SpirvRootViewKind::Cbv;
            // Wave 30: an SRV/UAV read through its address with a room check.
            let room_at = if bounded {
                None
            } else {
                ctx.layout.room_at(push_slot)
            };
            HandleKind::RootView {
                reg,
                kind,
                push_slot,
                bounded,
                room_at,
            }
        }
        _ => {
            return Err(format!(
                "createHandleFromBinding: unsupported binding (space {space}, class {class}, register {reg})"
            ));
        }
    };
    ctx.handles.insert(inst_v, kind);
    Ok(ctx.w.const_u32(0))
}

fn create_handle_from_heap(ctx: &mut EmitCtx<'_>, inst_v: V, args: &[V]) -> Result<u32, String> {
    let index_spv = ctx.val(args[1])?;
    let sampler = ctx
        .const_u32_val(args[2])
        .ok_or("createHandleFromHeap: sampler-heap flag is not constant")?
        != 0;
    // an unknown flag is taken as non-uniform (always safe)
    let non_uniform = ctx.const_u32_val(args[3]).is_none_or(|n| n != 0);
    let kind = if sampler {
        HandleKind::HeapSampler {
            index_spv,
            non_uniform,
        }
    } else {
        let clamped = if in_memory_run(ctx, args[1]) {
            index_spv
        } else if crate::emit::bindless::live() {
            bindless_clamp(ctx, index_spv)
        } else if ctx.layout.view_heap_limit != 0 {
            let u32_ty = ctx.w.ty_u32();
            let lim = ctx.w.const_u32(ctx.layout.view_heap_limit);
            ctx.w.glsl_op(u32_ty, spv::GLSL_U_MIN, &[index_spv, lim])
        } else {
            index_spv
        };
        HandleKind::HeapView {
            index_spv: clamped,
            non_uniform,
            props: None,
        }
    };
    ctx.handles.insert(inst_v, kind);
    Ok(index_spv)
}

/// Whether `index` is a view of title memory by address (`emit/lower/memory.rs`), which the
/// lowering has clamped to the last slot of their run (`memory_view_limit`). The run lies
/// past the null slot every other index is clamped to (`view_heap_limit`): clamped to that as
/// well, each of them read null and wrote nothing.
fn in_memory_run(ctx: &EmitCtx<'_>, index: V) -> bool {
    /// `dx.op.binary`'s `UMin`.
    const U_MIN: u32 = 40;
    let last = crate::emit::memory_view_limit();
    let V::Inst(i) = index else { return false };
    let m = ctx.m();
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return false;
    };
    last > ctx.layout.view_heap_limit
        && m.funcs[*f as usize].name == "dx.op.binary.i32"
        && ctx.const_u32_val(args[0]) == Some(U_MIN)
        && args[2..]
            .iter()
            .any(|&a| ctx.const_u32_val(a) == Some(last))
}

/// `VICTORY_VK_BINDLESS_VIEWS=1` (`emit/lower/bindless.rs`): a view index at or past
/// `VT_DESC_BASE` is a view table descriptor, kept below `VT_DESC_END`; any other is clamped
/// to the null slot as without the switch (`view_heap_limit`), so a view index the program
/// computes past the title's heap still reads null, not the memory path's run.
fn bindless_clamp(ctx: &mut EmitCtx<'_>, index: u32) -> u32 {
    use crate::emit::shader::{VT_DESC_BASE, VT_DESC_END};
    let u32_ty = ctx.w.ty_u32();
    let bool_ty = ctx.w.ty_bool();
    let base = ctx.w.const_u32(VT_DESC_BASE);
    let in_table = ctx
        .w
        .emit_res(spv::OP_U_GREATER_THAN_EQUAL, bool_ty, &[index, base]);
    let last = ctx.w.const_u32(VT_DESC_END - 1);
    let table = ctx.w.glsl_op(u32_ty, spv::GLSL_U_MIN, &[index, last]);
    let slot = if ctx.layout.view_heap_limit != 0 {
        let lim = ctx.w.const_u32(ctx.layout.view_heap_limit);
        ctx.w.glsl_op(u32_ty, spv::GLSL_U_MIN, &[index, lim])
    } else {
        index
    };
    ctx.w
        .emit_res(spv::OP_SELECT, u32_ty, &[in_table, table, slot])
}

#[cfg(test)]
#[path = "bindless_tests.rs"]
mod bindless_tests;
#[cfg(test)]
#[path = "memory_view_tests.rs"]
mod memory_view_tests;

fn annotate_handle(ctx: &mut EmitCtx<'_>, inst_v: V, args: &[V]) -> Result<u32, String> {
    let mut kind = lookup_handle(ctx, args[1], "annotateHandle")?;
    if let HandleKind::HeapView { props, .. } = &mut kind {
        let p = const_fields(ctx, args[2], "annotateHandle ResourceProperties")?;
        if p.len() < 2 {
            return Err("annotateHandle: malformed ResourceProperties".into());
        }
        *props = Some((p[0], p[1]));
    }
    ctx.handles.insert(inst_v, kind);
    ctx.val(args[1])
}

// ---------------------------------------------------------------------------------------
// constant buffer loads
// ---------------------------------------------------------------------------------------

/// A push-constant word at a dynamic index (clamped into the 64-word block).
fn load_push_dyn(ctx: &mut EmitCtx<'_>, idx: u32) -> u32 {
    let var = ctx.ensure_push_var();
    let u32_ty = ctx.w.ty_u32();
    let ptr_ty = ctx.w.ty_ptr(spv::SC_PUSH_CONSTANT, u32_ty);
    let zero = ctx.w.const_u32(0);
    let ptr = ctx
        .w
        .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, zero, idx]);
    ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[ptr])
}

fn cbuffer_load_legacy(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
) -> Result<u32, String> {
    let handle = lookup_handle(ctx, args[1], fname)?;
    let (elem, n) = ret_elem(ctx, ret_ty, fname)?;
    if elem.words() * n as u32 != 4 {
        return Err(format!(
            "`{fname}`: unsupported CBufRet shape ({n} x {elem:?})"
        ));
    }
    let row_const = ctx.const_u32_val(args[2]);
    // the row's four dwords
    let mut words = [0u32; 4];
    match handle {
        HandleKind::UserData => {
            let base = ctx.layout.push_base / 4 + ctx.layout.root_views.len() as u32 * 2;
            let limit = ctx.push_words();
            match row_const {
                Some(row) => {
                    let first = base.saturating_add(row.saturating_mul(4));
                    for (k, w) in words.iter_mut().enumerate() {
                        let idx = first.saturating_add(k as u32);
                        *w = if idx < limit {
                            ctx.load_push_u32(idx)
                        } else {
                            ctx.w.const_u32(0)
                        };
                    }
                }
                None => {
                    let row = ctx.val(args[2])?;
                    let u32_ty = ctx.w.ty_u32();
                    let c4 = ctx.w.const_u32(4);
                    let r4 = ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[row, c4]);
                    let first = iadd_const(ctx, r4, base);
                    let max_idx = ctx.w.const_u32(limit.saturating_sub(1));
                    for (k, w) in words.iter_mut().enumerate() {
                        let idx = iadd_const(ctx, first, k as u32);
                        let clamped = ctx.w.glsl_op(u32_ty, spv::GLSL_U_MIN, &[idx, max_idx]);
                        *w = load_push_dyn(ctx, clamped);
                    }
                }
            }
        }
        HandleKind::RootView {
            kind: SpirvRootViewKind::Cbv,
            push_slot,
            ..
        } => {
            let base = ctx.load_push_u64(ctx.layout.push_base + push_slot * 8);
            let row16 = match row_const {
                Some(row) => ctx.w.const_u32(row.wrapping_mul(16)),
                None => {
                    let row = ctx.val(args[2])?;
                    let u32_ty = ctx.w.ty_u32();
                    let c16 = ctx.w.const_u32(16);
                    ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[row, c16])
                }
            };
            let addr = bda_addr(ctx, base, row16);
            // H19 (`root_cbv_a16`): `Aligned 16`, one 128-bit load (the host binds every
            // root CBV on 16 bytes: `vklist::root_cbv_at`); else `Aligned 4`.
            let align = if ctx.layout.root_cbv_a16 { 16 } else { 4 };
            let v = load_uvec4_at(ctx, addr, align);
            let u32_ty = ctx.w.ty_u32();
            for (k, w) in words.iter_mut().enumerate() {
                *w = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[v, k as u32]);
            }
        }
        HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } if ctx.layout.cbv_ssbo && ctx.layout.cbv_vec4 => {
            // H19: one access chain and one 16-byte load a row from binding 0's `uvec4[]`
            // view (the host binds heap CBVs on 16 bytes and whole rows:
            // `victory_vk::desc::cbv_vec4::cbv_range`). No branch.
            let var = ensure_heap_ssbo_v4_var(ctx);
            let u32_ty = ctx.w.ty_u32();
            let v4 = ctx.w.ty_vec(u32_ty, 4);
            let ptr_ty = ctx.w.ty_ptr(spv::SC_STORAGE_BUFFER, v4);
            let heap_idx = if non_uniform {
                ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
                ctx.w.capability(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM);
                let c = ctx.w.emit_res(spv::OP_COPY_OBJECT, u32_ty, &[index_spv]);
                mark_nu(ctx, c, true)
            } else {
                index_spv
            };
            let zero = ctx.w.const_u32(0);
            let row = match row_const {
                Some(row) => ctx.w.const_u32(row),
                None => ctx.val(args[2])?,
            };
            let ptr = ctx
                .w
                .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, heap_idx, zero, row]);
            mark_nu(ctx, ptr, non_uniform);
            let v = ctx.w.emit_res(spv::OP_LOAD, v4, &[ptr]);
            mark_nu(ctx, v, non_uniform);
            for (k, w) in words.iter_mut().enumerate() {
                *w = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[v, k as u32]);
            }
        }
        HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } if ctx.layout.cbv_ssbo => {
            let var = ensure_heap_ssbo_var(ctx);
            let u32_ty = ctx.w.ty_u32();
            let ptr_ty = ctx.w.ty_ptr(spv::SC_STORAGE_BUFFER, u32_ty);
            let heap_idx = if non_uniform {
                ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
                ctx.w.capability(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM);
                let c = ctx.w.emit_res(spv::OP_COPY_OBJECT, u32_ty, &[index_spv]);
                mark_nu(ctx, c, true)
            } else {
                index_spv
            };
            let zero = ctx.w.const_u32(0);
            let base = match row_const {
                Some(row) => ctx.w.const_u32(row.wrapping_mul(4)),
                None => {
                    let row = ctx.val(args[2])?;
                    let c4 = ctx.w.const_u32(4);
                    ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[row, c4])
                }
            };
            for (k, w) in words.iter_mut().enumerate() {
                let idx = iadd_const(ctx, base, k as u32);
                let ptr = ctx
                    .w
                    .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, heap_idx, zero, idx]);
                mark_nu(ctx, ptr, non_uniform);
                let v = ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[ptr]);
                mark_nu(ctx, v, non_uniform);
                *w = v;
            }
        }
        HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } => {
            let var = ensure_heap_ubo_var(ctx);
            let u32_ty = ctx.w.ty_u32();
            let v4 = ctx.w.ty_vec(u32_ty, 4);
            let ptr_ty = ctx.w.ty_ptr(spv::SC_UNIFORM, v4);
            let heap_idx = if non_uniform {
                ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
                ctx.w.capability(CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM);
                let c = ctx.w.emit_res(spv::OP_COPY_OBJECT, u32_ty, &[index_spv]);
                mark_nu(ctx, c, true)
            } else {
                index_spv
            };
            let zero = ctx.w.const_u32(0);
            let row = ctx.val(args[2])?;
            let ptr = ctx
                .w
                .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, heap_idx, zero, row]);
            mark_nu(ctx, ptr, non_uniform);
            let v = ctx.w.emit_res(spv::OP_LOAD, v4, &[ptr]);
            mark_nu(ctx, v, non_uniform);
            for (k, w) in words.iter_mut().enumerate() {
                *w = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[v, k as u32]);
            }
        }
        other => {
            return Err(format!(
                "`{fname}`: cannot read a constant buffer through {other:?}"
            ));
        }
    }
    let mut parts = Vec::with_capacity(n);
    for c in 0..n {
        let w = c * elem.words() as usize;
        parts.push(pack_elem(ctx, elem, &words[w..w + elem.words() as usize]));
    }
    let ret_spv = ctx.spv_ty(ret_ty)?;
    Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, ret_spv, &parts))
}

// ---------------------------------------------------------------------------------------
// raw / structured buffer access
// ---------------------------------------------------------------------------------------

/// How a buffer's words are reached for one op.
#[derive(Clone, Copy)]
enum Access {
    /// Storage buffer (bounded root view or heap SSBO); `widx0` is the first word's index
    /// (`byte >> 2`, or `byte >> 3` for the 64-bit view).
    Ssbo {
        var: u32,
        heap_idx: Option<u32>,
        nu: bool,
        widx0: u32,
        wide: bool,
        /// A bounded root view (set 2; T3.4 P3 clamps its loads).
        bounded: bool,
    },
    /// 64-bit device address of the first word.
    Bda { addr0: u32, wide: bool },
    /// Wave 30: a room-checked root view. `addr0` is the first word's device address,
    /// `idx0` its index (`byte >> 2`, or `>> 3` for the 64-bit view, as a bounded
    /// view's), `len` the view's length in those units (the room word, halved for the
    /// 64-bit view) and `sink` the stage's sink address: word `idx0 + delta` is reached
    /// at its own address when `idx0 + delta < len`, else at the sink (a load then gives
    /// 0, a store or atomic lands in the sink), as robustBufferAccess2 treats a bounded
    /// descriptor (D3). No access ever reaches past the room, a null view (room 0)
    /// included.
    BdaRoom {
        addr0: u32,
        idx0: u32,
        len: u32,
        sink: u32,
        wide: bool,
    },
}

impl Access {
    /// Whether it is to a buffer of the view heap (set 0 binding 0).
    fn of_heap(&self) -> bool {
        matches!(
            self,
            Access::Ssbo {
                heap_idx: Some(_),
                ..
            }
        )
    }
}

/// Byte offset of an access: `index * stride + elementOffset` (stride 1 for raw views).
fn byte_offset(
    ctx: &mut EmitCtx<'_>,
    handle: &HandleKind,
    index: V,
    elem_off: V,
) -> Result<u32, String> {
    let stride = match handle {
        HandleKind::HeapView {
            props: Some((p0, p1)),
            ..
        } if p0 & 0xFF == KIND_STRUCTURED_BUFFER && *p1 > 1 => *p1,
        _ => 1,
    };
    let off_const = if is_undef(ctx, elem_off) {
        Some(0)
    } else {
        ctx.const_u32_val(elem_off)
    };
    if let (Some(i), Some(o)) = (ctx.const_u32_val(index), off_const) {
        return Ok(ctx.w.const_u32(i.wrapping_mul(stride).wrapping_add(o)));
    }
    let u32_ty = ctx.w.ty_u32();
    let mut at = ctx.val(index)?;
    if stride > 1 {
        let c = ctx.w.const_u32(stride);
        at = ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[at, c]);
    }
    if off_const != Some(0) {
        let off = ctx.val(elem_off)?;
        at = iadd(ctx, at, off);
    }
    Ok(at)
}

/// Resolves `handle` to its memory at `byte` (`wide`: 64-bit element view, for atomics).
fn begin_access(
    ctx: &mut EmitCtx<'_>,
    handle: &HandleKind,
    byte: u32,
    wide: bool,
    fname: &str,
) -> Result<Access, String> {
    let u32_ty = ctx.w.ty_u32();
    let shift = if wide { 3 } else { 2 };
    match *handle {
        HandleKind::RootView {
            kind,
            bounded: true,
            push_slot,
            ..
        } => {
            let binding = ctx.layout.push_base / 8 + push_slot;
            if binding >= 32 {
                return Err(format!(
                    "`{fname}`: bounded root view binding {binding} is past the set"
                ));
            }
            let var = ensure_bounded_var(ctx, binding, wide, kind == SpirvRootViewKind::Srv);
            let c = ctx.w.const_u32(shift);
            let widx0 = ctx
                .w
                .emit_res(spv::OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[byte, c]);
            Ok(Access::Ssbo {
                var,
                heap_idx: None,
                nu: false,
                widx0,
                wide,
                bounded: true,
            })
        }
        HandleKind::RootView {
            bounded: false,
            push_slot,
            room_at: Some(room_at),
            ..
        } => {
            let sink_at = ctx
                .layout
                .sink_at()
                .ok_or_else(|| format!("`{fname}`: a room-checked root view without a sink"))?;
            let base = ctx.load_push_u64(ctx.layout.push_base + push_slot * 8);
            let sink = ctx.load_push_u64(sink_at);
            let words = ctx.load_push_u32(room_at / 4);
            let addr0 = bda_addr(ctx, base, byte);
            let c = ctx.w.const_u32(shift);
            let idx0 = ctx
                .w
                .emit_res(spv::OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[byte, c]);
            let len = if wide {
                let one = ctx.w.const_u32(1);
                ctx.w
                    .emit_res(spv::OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[words, one])
            } else {
                words
            };
            Ok(Access::BdaRoom {
                addr0,
                idx0,
                len,
                sink,
                wide,
            })
        }
        HandleKind::RootView {
            bounded: false,
            push_slot,
            ..
        } => {
            let base = ctx.load_push_u64(ctx.layout.push_base + push_slot * 8);
            let addr0 = bda_addr(ctx, base, byte);
            Ok(Access::Bda { addr0, wide })
        }
        HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } => {
            let var = if wide {
                ensure_heap_ssbo_wide_var(ctx)
            } else {
                ensure_heap_ssbo_var(ctx)
            };
            let heap_idx = if non_uniform {
                ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
                ctx.w.capability(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM);
                let c = ctx.w.emit_res(spv::OP_COPY_OBJECT, u32_ty, &[index_spv]);
                mark_nu(ctx, c, true)
            } else {
                index_spv
            };
            let c = ctx.w.const_u32(shift);
            let widx0 = ctx
                .w
                .emit_res(spv::OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[byte, c]);
            Ok(Access::Ssbo {
                var,
                heap_idx: Some(heap_idx),
                nu: non_uniform,
                widx0,
                wide,
                bounded: false,
            })
        }
        ref other => Err(format!(
            "`{fname}`: cannot access a buffer through {other:?}"
        )),
    }
}

/// Pointer to the access's word (or 64-bit element) number `delta`.
fn word_ptr(ctx: &mut EmitCtx<'_>, a: &Access, delta: u32) -> u32 {
    match *a {
        Access::Ssbo {
            var,
            heap_idx,
            nu,
            widx0,
            wide,
            ..
        } => {
            let idx = iadd_const(ctx, widx0, delta);
            let elem = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };
            let ptr_ty = ctx.w.ty_ptr(spv::SC_STORAGE_BUFFER, elem);
            let zero = ctx.w.const_u32(0);
            let ptr = match heap_idx {
                Some(h) => ctx
                    .w
                    .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, h, zero, idx]),
                None => ctx
                    .w
                    .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, zero, idx]),
            };
            mark_nu(ctx, ptr, nu)
        }
        Access::Bda { addr0, wide } => {
            let step = if wide { 8 } else { 4 };
            let addr = bda_addr_const(ctx, addr0, delta * step);
            bda_ptr(ctx, addr, wide)
        }
        Access::BdaRoom { .. } => room_ptr(ctx, a, delta).0,
    }
}

/// Wave 30: the pointer word `delta` of a room-checked root view is reached through
/// (its own address inside the room, else the sink) and whether it is inside.
fn room_ptr(ctx: &mut EmitCtx<'_>, a: &Access, delta: u32) -> (u32, u32) {
    let Access::BdaRoom {
        addr0,
        idx0,
        len,
        sink,
        wide,
    } = *a
    else {
        unreachable!("room_ptr of another access");
    };
    let (bool_ty, u64_ty) = (ctx.w.ty_bool(), ctx.w.ty_u64());
    let idx = iadd_const(ctx, idx0, delta);
    let inside = ctx.w.emit_res(spv::OP_U_LESS_THAN, bool_ty, &[idx, len]);
    let step = if wide { 8 } else { 4 };
    let own = bda_addr_const(ctx, addr0, delta * step);
    let addr = ctx.w.emit_res(spv::OP_SELECT, u64_ty, &[inside, own, sink]);
    (bda_ptr(ctx, addr, wide), inside)
}

/// T3.4 P3: word `delta` of a bounded root view as `robustBufferAccess2` reads it, without
/// robustness: zero past the view's end (`OpArrayLength`), the read itself at word 0 then.
// shortcut: a view shorter than one word (length 0) still reads its word 0; Vulkan binds no
// empty range, and the title's bounded views are whole structures.
fn clamped_load(ctx: &mut EmitCtx<'_>, var: u32, widx0: u32, delta: u32) -> u32 {
    const OP_ARRAY_LENGTH: u16 = 68;
    let (u32_ty, bool_ty) = (ctx.w.ty_u32(), ctx.w.ty_bool());
    let idx = iadd_const(ctx, widx0, delta);
    let len = ctx.w.emit_res(OP_ARRAY_LENGTH, u32_ty, &[var, 0]);
    let inside = ctx.w.emit_res(spv::OP_U_LESS_THAN, bool_ty, &[idx, len]);
    let zero = ctx.w.const_u32(0);
    let at = ctx.w.emit_res(spv::OP_SELECT, u32_ty, &[inside, idx, zero]);
    let ptr_ty = ctx.w.ty_ptr(spv::SC_STORAGE_BUFFER, u32_ty);
    let ptr = ctx
        .w
        .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, zero, at]);
    let v = ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[ptr]);
    ctx.narrow_clamped += 1;
    ctx.w.emit_res(spv::OP_SELECT, u32_ty, &[inside, v, zero])
}

fn load_word(ctx: &mut EmitCtx<'_>, a: &Access, delta: u32) -> u32 {
    if let Access::Ssbo {
        bounded: true,
        var,
        widx0,
        wide,
        ..
    } = *a
    {
        if !wide && super::options::robust_narrow() {
            return clamped_load(ctx, var, widx0, delta);
        }
        ctx.narrow_unclamped = true;
    }
    let u32_ty = ctx.w.ty_u32();
    if let Access::BdaRoom { .. } = *a {
        // Wave 30: zero past the room (the load itself reads the sink then).
        let (ptr, inside) = room_ptr(ctx, a, delta);
        let v = ctx
            .w
            .emit_res(spv::OP_LOAD, u32_ty, &[ptr, spv::MEM_OP_ALIGNED, 4]);
        let zero = ctx.w.const_u32(0);
        return ctx.w.emit_res(spv::OP_SELECT, u32_ty, &[inside, v, zero]);
    }
    let ptr = word_ptr(ctx, a, delta);
    match *a {
        Access::Ssbo { nu, .. } => {
            let v = ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[ptr]);
            mark_nu(ctx, v, nu)
        }
        Access::Bda { .. } | Access::BdaRoom { .. } => {
            ctx.w
                .emit_res(spv::OP_LOAD, u32_ty, &[ptr, spv::MEM_OP_ALIGNED, 4])
        }
    }
}

fn store_word(ctx: &mut EmitCtx<'_>, a: &Access, delta: u32, value: u32) {
    // (P3: a store past a bounded view's end is dropped only by robustness)
    if matches!(a, Access::Ssbo { bounded: true, .. }) {
        ctx.narrow_unclamped = true;
    }
    // (Wave 30: a store past a room-checked view's room lands in the sink)
    let ptr = word_ptr(ctx, a, delta);
    match *a {
        Access::Ssbo { .. } => ctx.w.emit_void(spv::OP_STORE, &[ptr, value]),
        Access::Bda { .. } | Access::BdaRoom { .. } => ctx
            .w
            .emit_void(spv::OP_STORE, &[ptr, value, spv::MEM_OP_ALIGNED, 4]),
    }
}

/// Props kind of a heap view (`None` props: an unannotated view is taken as raw).
fn heap_kind(handle: &HandleKind) -> Option<(u32, bool)> {
    match handle {
        HandleKind::HeapView {
            props: Some((p0, _)),
            ..
        } => Some((p0 & 0xFF, p0 & PROPS_UAV != 0)),
        _ => None,
    }
}

fn mask_of(ctx: &EmitCtx<'_>, v: V, fname: &str) -> Result<u32, String> {
    ctx.const_u32_val(v)
        .map(|m| m & 0xF)
        .ok_or_else(|| format!("`{fname}`: component mask is not constant"))
}

fn buffer_load(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
    raw: bool,
) -> Result<u32, String> {
    let handle = lookup_handle(ctx, args[1], fname)?;
    let (elem, n_fields) = ret_elem(ctx, ret_ty, fname)?;
    if n_fields != 5 {
        return Err(format!(
            "`{fname}`: ResRet has {n_fields} fields, expected 5"
        ));
    }
    let mask = if raw {
        mask_of(ctx, args[4], fname)?
    } else {
        0xF
    };
    let ret_spv = ctx.spv_ty(ret_ty)?;
    let e_ty = elem_spv(ctx, elem);
    let null = ctx.w.const_null(e_ty);
    let mut parts = [null; 5];

    if let Some((KIND_TYPED_BUFFER, uav)) = heap_kind(&handle) {
        let HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } = handle
        else {
            unreachable!()
        };
        let sampled = match elem {
            Elem::F32 | Elem::I32 => e_ty,
            _ => return Err(format!("`{fname}`: typed buffer of 64-bit elements")),
        };
        let (var, img_ty) = ensure_heap_texel_var(ctx, sampled, uav);
        let img = load_texel_image(ctx, var, img_ty, index_spv, non_uniform);
        let coord = ctx.val(args[2])?;
        let v4 = ctx.w.ty_vec(sampled, 4);
        let texel = ctx.w.emit_res(
            if uav {
                spv::OP_IMAGE_READ
            } else {
                spv::OP_IMAGE_FETCH
            },
            v4,
            &[img, coord],
        );
        mark_nu(ctx, texel, non_uniform);
        for (c, p) in parts.iter_mut().take(4).enumerate() {
            if mask >> c & 1 != 0 {
                *p = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, sampled, &[texel, c as u32]);
            }
        }
        parts[4] = ctx.w.const_u32(0);
        return Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, ret_spv, &parts));
    }

    let byte = byte_offset(ctx, &handle, args[2], args[3])?;
    let wpe = elem.words();
    let access = begin_access(ctx, &handle, byte, false, fname)?;
    ctx.heap_read |= access.of_heap();
    if super::options::vec_bda()
        && wpe == 1
        && let Access::Bda { addr0, wide: false } = access
    {
        let raw_align = raw.then(|| args[5]);
        let u32_ty = ctx.w.ty_u32();
        match mask {
            0xF => {
                let align = bda_align(ctx, raw_align, 16);
                let vec = load_uvec4_at(ctx, addr0, align);
                for (c, part) in parts.iter_mut().take(4).enumerate() {
                    let w = ctx
                        .w
                        .emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[vec, c as u32]);
                    *part = pack_elem(ctx, elem, &[w]);
                }
                parts[4] = ctx.w.const_u32(0);
                return Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, ret_spv, &parts));
            }
            0x3 | 0x6 | 0xC | 0x7 => {
                let (first, off, max_align) = match mask {
                    0x3 | 0x7 => (0usize, 0u32, 8u32),
                    0x6 => (1usize, 4u32, 4u32),
                    _ => (2usize, 8u32, 8u32),
                };
                let align = bda_align(ctx, raw_align, max_align);
                let addr = bda_addr_const(ctx, addr0, off);
                let vec = load_uvec2_at(ctx, addr, align);
                for k in 0..2u32 {
                    let w = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[vec, k]);
                    parts[first + k as usize] = pack_elem(ctx, elem, &[w]);
                }
                if mask == 0x7 {
                    let w = load_word(ctx, &access, 2);
                    parts[2] = pack_elem(ctx, elem, &[w]);
                }
                parts[4] = ctx.w.const_u32(0);
                return Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, ret_spv, &parts));
            }
            _ => {}
        }
    }
    // `VICTORY_SHADER_VEC_SSBO`: vectorize Wave 30 room-checked root views (`Access::BdaRoom`)
    // behind a single wrap-free bounds check (`len >= need && idx0 <= len - need`).
    // Uses `PhysicalStorageBuffer` with explicit `Aligned 4|8|16` bounded by DXIL `raw_align`
    // and sub-offset alignment, so unaligned bases can never emit misaligned `LDG.E.128/64`.
    // Partial-OOB and full-OOB fall back to exact per-word `load_word` (returning 0 past `len`).
    //
    // `HEAP_SSBO_VAR` (`Access::Ssbo { heap_idx: Some(_), .. }`) is intentionally NOT vectorized
    // via `Block { uvec4[] }` / `Block { uvec2[] }`: `BufferDesc::Storage` descriptors carry
    // raw 4B-aligned title VAs (410k-513k `misaligned_ssbo_ro` per run, e.g. `0x3a9f56f14`) and
    // SPIR-V provides no descriptor base VA to test dynamically.
    if super::options::vec_ssbo()
        && wpe == 1
        && !ctx.cur_blk_is_loop_header
        && let Access::BdaRoom {
            addr0,
            idx0,
            len,
            wide: false,
            ..
        } = access
    {
        let raw_align = raw.then(|| args[5]);
        let shape = match mask {
            0xF => Some((0u32, 4u32, 0u32, 16u32)),
            0x3 => Some((0u32, 2u32, 0u32, 8u32)),
            0x6 => Some((1u32, 2u32, 4u32, 4u32)),
            0xC => Some((2u32, 2u32, 8u32, 8u32)),
            0x7 => Some((0u32, 3u32, 0u32, 8u32)),
            0xE => Some((1u32, 3u32, 4u32, 4u32)),
            _ => None,
        };
        if let Some((start, count, byte_off, max_align)) = shape {
            let need = start + count;
            let u32_ty = ctx.w.ty_u32();
            let bool_ty = ctx.w.ty_bool();
            let need_c = ctx.w.const_u32(need);
            let len_ok = ctx
                .w
                .emit_res(spv::OP_U_GREATER_THAN_EQUAL, bool_ty, &[len, need_c]);
            let limit = ctx.w.emit_res(spv::OP_I_SUB, u32_ty, &[len, need_c]);
            let idx_ok = ctx
                .w
                .emit_res(spv::OP_U_LESS_THAN_EQUAL, bool_ty, &[idx0, limit]);
            let all_ok = ctx
                .w
                .emit_res(spv::OP_LOGICAL_AND, bool_ty, &[len_ok, idx_ok]);

            let (then_lbl, else_lbl, merge_lbl) =
                (ctx.w.alloc_id(), ctx.w.alloc_id(), ctx.w.alloc_id());
            ctx.w.emit_void(spv::OP_SELECTION_MERGE, &[merge_lbl, 0]);
            ctx.w
                .emit_void(spv::OP_BRANCH_CONDITIONAL, &[all_ok, then_lbl, else_lbl]);

            // Fast path: all `count` consecutive dwords are provably in bounds.
            ctx.w.label(then_lbl);
            let align = bda_align(ctx, raw_align, max_align);
            let addr = bda_addr_const(ctx, addr0, byte_off);
            let mut fast_words = [0u32; 4];
            if count == 4 {
                let vec = load_uvec4_at(ctx, addr, align);
                for k in 0..4 {
                    fast_words[k as usize] =
                        ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[vec, k]);
                }
            } else if count == 3 {
                let vec = load_uvec2_at(ctx, addr, align);
                fast_words[0] = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[vec, 0]);
                fast_words[1] = ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[vec, 1]);
                let tail_addr = bda_addr_const(ctx, addr0, byte_off + 8);
                let tail_ptr = bda_ptr(ctx, tail_addr, false);
                fast_words[2] =
                    ctx.w
                        .emit_res(spv::OP_LOAD, u32_ty, &[tail_ptr, spv::MEM_OP_ALIGNED, 4]);
            } else {
                let vec = load_uvec2_at(ctx, addr, align);
                for k in 0..2 {
                    fast_words[k as usize] =
                        ctx.w.emit_res(spv::OP_COMPOSITE_EXTRACT, u32_ty, &[vec, k]);
                }
            }
            ctx.w.emit_void(spv::OP_BRANCH, &[merge_lbl]);

            // Slow path: partial-OOB or full-OOB; exact per-word sink-clamped loads.
            ctx.w.label(else_lbl);
            let mut slow_words = [0u32; 4];
            for k in 0..count {
                slow_words[k as usize] = load_word(ctx, &access, start + k);
            }
            ctx.w.emit_void(spv::OP_BRANCH, &[merge_lbl]);

            ctx.w.label(merge_lbl);
            ctx.cur_label = merge_lbl;
            // All OpPhi instructions must precede any non-OpPhi instruction (e.g. pack_elem bitcasts).
            let mut merged_words = [0u32; 4];
            for k in 0..count {
                merged_words[k as usize] = ctx.w.emit_res(
                    spv::OP_PHI,
                    u32_ty,
                    &[
                        fast_words[k as usize],
                        then_lbl,
                        slow_words[k as usize],
                        else_lbl,
                    ],
                );
            }
            for k in 0..count {
                parts[(start + k) as usize] = pack_elem(ctx, elem, &[merged_words[k as usize]]);
            }
            parts[4] = ctx.w.const_u32(0);
            return Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, ret_spv, &parts));
        }
    }
    for c in 0..4u32 {
        if mask >> c & 1 == 0 {
            continue;
        }
        let mut w = [0u32; 2];
        for (k, slot) in w.iter_mut().enumerate().take(wpe as usize) {
            *slot = load_word(ctx, &access, c * wpe + k as u32);
        }
        parts[c as usize] = pack_elem(ctx, elem, &w[..wpe as usize]);
    }
    // the status word: every access is fully mapped
    parts[4] = ctx.w.const_u32(0);
    Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, ret_spv, &parts))
}

fn buffer_store(ctx: &mut EmitCtx<'_>, fname: &str, args: &[V]) -> Result<(), String> {
    let handle = lookup_handle(ctx, args[1], fname)?;
    let vals = &args[4..8];
    let mask = mask_of(ctx, args[8], fname)?;
    let elem = elem_of(ctx, ctx.val_ty(vals[0]))?;

    if let Some((KIND_TYPED_BUFFER, uav)) = heap_kind(&handle) {
        let HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } = handle
        else {
            unreachable!()
        };
        if !uav {
            return Err(format!("`{fname}`: store to a read-only typed buffer"));
        }
        let sampled = match elem {
            Elem::F32 | Elem::I32 => elem_spv(ctx, elem),
            _ => return Err(format!("`{fname}`: typed buffer of 64-bit elements")),
        };
        let (var, img_ty) = ensure_heap_texel_var(ctx, sampled, true);
        let img = load_texel_image(ctx, var, img_ty, index_spv, non_uniform);
        let coord = ctx.val(args[2])?;
        let mut comps = Vec::with_capacity(4);
        for &v in vals {
            comps.push(ctx.val(v)?);
        }
        let v4 = ctx.w.ty_vec(sampled, 4);
        let texel = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, v4, &comps);
        ctx.w.emit_void(spv::OP_IMAGE_WRITE, &[img, coord, texel]);
        return Ok(());
    }

    let byte = byte_offset(ctx, &handle, args[2], args[3])?;
    let wpe = elem.words();
    let access = begin_access(ctx, &handle, byte, false, fname)?;
    ctx.heap_written |= access.of_heap();
    if super::options::vec_bda()
        && wpe == 1
        && let Access::Bda { addr0, wide: false } = access
    {
        let raw_align = args.get(9).copied();
        let u32_ty = ctx.w.ty_u32();
        match mask {
            0xF => {
                let mut words = [0u32; 4];
                for (c, slot) in words.iter_mut().enumerate() {
                    let v = ctx.val(vals[c])?;
                    *slot = unpack_elem(ctx, elem, v)[0];
                }
                let v4_ty = ctx.w.ty_vec(u32_ty, 4);
                let vec = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, v4_ty, &words);
                let align = bda_align(ctx, raw_align, 16);
                store_uvec4_at(ctx, addr0, align, vec);
                return Ok(());
            }
            0x3 | 0x6 | 0xC => {
                let (first, off, max_align) = match mask {
                    0x3 => (0usize, 0u32, 8u32),
                    0x6 => (1usize, 4u32, 4u32),
                    _ => (2usize, 8u32, 8u32),
                };
                let v0 = ctx.val(vals[first])?;
                let v1 = ctx.val(vals[first + 1])?;
                let words = [unpack_elem(ctx, elem, v0)[0], unpack_elem(ctx, elem, v1)[0]];
                let v2_ty = ctx.w.ty_vec(u32_ty, 2);
                let vec = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, v2_ty, &words);
                let align = bda_align(ctx, raw_align, max_align);
                let addr = bda_addr_const(ctx, addr0, off);
                store_uvec2_at(ctx, addr, align, vec);
                return Ok(());
            }
            _ => {}
        }
    }
    if super::options::vec_ssbo()
        && wpe == 1
        && !ctx.cur_blk_is_loop_header
        && let Access::BdaRoom {
            addr0,
            idx0,
            len,
            wide: false,
            ..
        } = access
    {
        let raw_align = args.get(9).copied();
        let shape = match mask {
            0xF => Some((0u32, 4u32, 0u32, 16u32)),
            0x3 => Some((0u32, 2u32, 0u32, 8u32)),
            0x6 => Some((1u32, 2u32, 4u32, 4u32)),
            0xC => Some((2u32, 2u32, 8u32, 8u32)),
            _ => None,
        };
        if let Some((start, count, byte_off, max_align)) = shape {
            let mut words = [0u32; 4];
            for k in 0..count {
                let v = ctx.val(vals[(start + k) as usize])?;
                words[k as usize] = unpack_elem(ctx, elem, v)[0];
            }
            let u32_ty = ctx.w.ty_u32();
            let bool_ty = ctx.w.ty_bool();
            let need_c = ctx.w.const_u32(start + count);
            let len_ok = ctx
                .w
                .emit_res(spv::OP_U_GREATER_THAN_EQUAL, bool_ty, &[len, need_c]);
            let limit = ctx.w.emit_res(spv::OP_I_SUB, u32_ty, &[len, need_c]);
            let idx_ok = ctx
                .w
                .emit_res(spv::OP_U_LESS_THAN_EQUAL, bool_ty, &[idx0, limit]);
            let all_ok = ctx
                .w
                .emit_res(spv::OP_LOGICAL_AND, bool_ty, &[len_ok, idx_ok]);

            let (then_lbl, else_lbl, merge_lbl) =
                (ctx.w.alloc_id(), ctx.w.alloc_id(), ctx.w.alloc_id());
            ctx.w.emit_void(spv::OP_SELECTION_MERGE, &[merge_lbl, 0]);
            ctx.w
                .emit_void(spv::OP_BRANCH_CONDITIONAL, &[all_ok, then_lbl, else_lbl]);

            ctx.w.label(then_lbl);
            let align = bda_align(ctx, raw_align, max_align);
            let addr = bda_addr_const(ctx, addr0, byte_off);
            if count == 4 {
                let v4_ty = ctx.w.ty_vec(u32_ty, 4);
                let vec = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, v4_ty, &words);
                store_uvec4_at(ctx, addr, align, vec);
            } else {
                let v2_ty = ctx.w.ty_vec(u32_ty, 2);
                let vec = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_CONSTRUCT, v2_ty, &words[..2]);
                store_uvec2_at(ctx, addr, align, vec);
            }
            ctx.w.emit_void(spv::OP_BRANCH, &[merge_lbl]);

            ctx.w.label(else_lbl);
            for k in 0..count {
                store_word(ctx, &access, start + k, words[k as usize]);
            }
            ctx.w.emit_void(spv::OP_BRANCH, &[merge_lbl]);

            ctx.w.label(merge_lbl);
            ctx.cur_label = merge_lbl;
            return Ok(());
        }
    }
    for c in 0..4u32 {
        if mask >> c & 1 == 0 {
            continue;
        }
        let v = ctx.val(vals[c as usize])?;
        for (k, w) in unpack_elem(ctx, elem, v).into_iter().enumerate() {
            store_word(ctx, &access, c * wpe + k as u32, w);
        }
    }
    Ok(())
}

/// Loads the texel-buffer image at `heap[index]`.
fn load_texel_image(ctx: &mut EmitCtx<'_>, var: u32, img_ty: u32, index_spv: u32, nu: bool) -> u32 {
    let u32_ty = ctx.w.ty_u32();
    let idx = if nu {
        ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
        ctx.w.capability(CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM);
        ctx.w.capability(CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM);
        let c = ctx.w.emit_res(spv::OP_COPY_OBJECT, u32_ty, &[index_spv]);
        mark_nu(ctx, c, true)
    } else {
        index_spv
    };
    let ptr_ty = ctx.w.ty_ptr(spv::SC_UNIFORM_CONSTANT, img_ty);
    let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, idx]);
    mark_nu(ctx, ptr, nu);
    let img = ctx.w.emit_res(spv::OP_LOAD, img_ty, &[ptr]);
    mark_nu(ctx, img, nu)
}

// ---------------------------------------------------------------------------------------
// buffer atomics
// ---------------------------------------------------------------------------------------

/// `atomicBinOp` / `atomicCompareExchange` on a buffer (raw, structured, root view).
/// Image and typed-buffer handles return `Ok(None)` for `textures.rs`.
fn buffer_atomic(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
    compare: bool,
) -> Result<Option<Option<u32>>, String> {
    let handle = lookup_handle(ctx, args[1], fname)?;
    if let Some((kind, _)) = heap_kind(&handle) {
        if (1..=KIND_TYPED_BUFFER).contains(&kind) {
            return Ok(None);
        }
    }
    let elem = elem_of(ctx, ret_ty)?;
    let wide = match elem {
        Elem::I32 => false,
        Elem::I64 => {
            ctx.w.capability(spv::CAP_INT64_ATOMICS);
            true
        }
        _ => return Err(format!("`{fname}`: atomic on a non-integer element")),
    };
    // atomicBinOp:         [78, h, op, c0, c1, c2, value]
    // atomicCompareExchange: [79, h, c0, c1, c2, compare, new]
    let (c0, c1) = if compare {
        (args[2], args[3])
    } else {
        (args[3], args[4])
    };
    let byte = byte_offset(ctx, &handle, c0, c1)?;
    let access = begin_access(ctx, &handle, byte, wide, fname)?;
    ctx.heap_written |= access.of_heap();
    // (P3: an atomic on a bounded view keeps its stage robust)
    if matches!(access, Access::Ssbo { bounded: true, .. }) {
        ctx.narrow_unclamped = true;
    }
    let nu = matches!(access, Access::Ssbo { nu: true, .. });
    // Wave 30: past the room the atomic works on the sink and gives 0.
    let (ptr, inside) = if let Access::BdaRoom { .. } = access {
        let (p, i) = room_ptr(ctx, &access, 0);
        (p, Some(i))
    } else {
        (word_ptr(ctx, &access, 0), None)
    };
    let res_ty = elem_spv(ctx, elem);
    let scope = ctx.w.const_u32(spv::SCOPE_DEVICE);
    let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
    let id = if compare {
        let cmp = ctx.val(args[5])?;
        let new = ctx.val(args[6])?;
        ctx.w.emit_res(
            spv::OP_ATOMIC_COMPARE_EXCHANGE,
            res_ty,
            &[ptr, scope, sem, sem, new, cmp],
        )
    } else {
        let code = ctx
            .const_u32_val(args[2])
            .ok_or_else(|| format!("`{fname}`: atomic op code is not constant"))?;
        let op = match code {
            0 => spv::OP_ATOMIC_I_ADD,
            1 => spv::OP_ATOMIC_AND,
            2 => spv::OP_ATOMIC_OR,
            3 => spv::OP_ATOMIC_XOR,
            4 => spv::OP_ATOMIC_S_MIN,
            5 => spv::OP_ATOMIC_S_MAX,
            6 => spv::OP_ATOMIC_U_MIN,
            7 => spv::OP_ATOMIC_U_MAX,
            8 => spv::OP_ATOMIC_EXCHANGE,
            _ => return Err(format!("`{fname}`: unknown atomic op code {code}")),
        };
        let value = ctx.val(args[6])?;
        ctx.w.emit_res(op, res_ty, &[ptr, scope, sem, value])
    };
    mark_nu(ctx, id, nu);
    if let Some(inside) = inside {
        let zero = ctx.w.const_null(res_ty);
        return Ok(Some(Some(ctx.w.emit_res(
            spv::OP_SELECT,
            res_ty,
            &[inside, id, zero],
        ))));
    }
    Ok(Some(Some(id)))
}

fn buffer_get_dimensions(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<Option<u32>>, String> {
    let handle = lookup_handle(ctx, args[1], fname)?;
    let (stride, is_buf) = match &handle {
        HandleKind::HeapView { props, .. } => {
            let kind = props.map_or(11, |p| p.0 & 0xFF);
            if (1..=10).contains(&kind) {
                return Ok(None);
            }
            let s = if kind == 12 {
                props.map_or(4, |p| p.1.max(4))
            } else {
                1
            };
            (s, true)
        }
        HandleKind::RootView { .. } => (1, true),
        _ => (1, false),
    };
    if !is_buf {
        return Ok(None);
    }
    const OP_ARRAY_LENGTH: u16 = 68;
    let u32_ty = ctx.w.ty_u32();
    let zero = ctx.w.const_u32(0);
    let len = match handle {
        HandleKind::RootView {
            kind,
            bounded: true,
            push_slot,
            ..
        } => {
            let binding = ctx.layout.push_base / 8 + push_slot;
            let var = ensure_bounded_var(ctx, binding, false, kind == SpirvRootViewKind::Srv);
            let dwords = ctx.w.emit_res(OP_ARRAY_LENGTH, u32_ty, &[var, 0]);
            let c4 = ctx.w.const_u32(4);
            ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[dwords, c4])
        }
        HandleKind::RootView {
            bounded: false,
            room_at: Some(room_at),
            ..
        } => {
            // Wave 30: the room in bytes, as a bounded view's length (D3).
            let dwords = ctx.load_push_u32(room_at / 4);
            let c4 = ctx.w.const_u32(4);
            ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[dwords, c4])
        }
        HandleKind::HeapView {
            index_spv,
            non_uniform,
            ..
        } => {
            let heap = ensure_heap_ssbo_var(ctx);
            let blk = ctx.bounded_vars[&HEAP_SSBO_BLK];
            let blk_ptr_ty = ctx.w.ty_ptr(spv::SC_STORAGE_BUFFER, blk);
            if non_uniform {
                ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
                ctx.w.capability(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM);
            }
            let blk_ptr = ctx
                .w
                .emit_res(spv::OP_ACCESS_CHAIN, blk_ptr_ty, &[heap, index_spv]);
            mark_nu(ctx, blk_ptr, non_uniform);
            let dwords = ctx.w.emit_res(OP_ARRAY_LENGTH, u32_ty, &[blk_ptr, 0]);
            let c4 = ctx.w.const_u32(4);
            let bytes = ctx.w.emit_res(spv::OP_I_MUL, u32_ty, &[dwords, c4]);
            if stride > 1 {
                let sc = ctx.w.const_u32(stride);
                ctx.w.emit_res(spv::OP_U_DIV, u32_ty, &[bytes, sc])
            } else {
                bytes
            }
        }
        _ => zero,
    };
    let st_ty = ctx.spv_ty(ret_ty)?;
    let out = ctx
        .w
        .emit_res(spv::OP_COMPOSITE_CONSTRUCT, st_ty, &[len, zero, zero, zero]);
    Ok(Some(Some(out)))
}

#[cfg(test)]
mod ro_ssbo_tests {
    use super::*;

    fn deco_kinds(words: &[u32], target: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let (op, len) = (words[at] as u16, (words[at] >> 16) as usize);
            if op == spv::OP_FUNCTION || len == 0 {
                break;
            }
            if op == spv::OP_DECORATE && words[at + 1] == target {
                out.push(words[at + 2]);
            }
            at += len;
        }
        out
    }

    #[test]
    fn mark_heap_ssbo_read_only_replaces_aliased_with_non_writable() {
        let var = 7u32;
        let d3 = (3u32 << 16) | u32::from(spv::OP_DECORATE);
        let d4 = (4u32 << 16) | u32::from(spv::OP_DECORATE);
        let words = vec![
            0x0723_0203,
            0x0001_0500,
            0,
            16,
            0,
            d4,
            var,
            spv::DEC_DESCRIPTOR_SET,
            HEAP_SET,
            d4,
            var,
            spv::DEC_BINDING,
            0,
            d3,
            var,
            DEC_ALIASED,
            (5u32 << 16) | u32::from(spv::OP_FUNCTION),
            0,
            0,
            0,
            0,
        ];
        let out = mark_heap_ssbo_read_only(words, var);
        let kinds = deco_kinds(&out, var);
        assert!(kinds.contains(&spv::DEC_NON_WRITABLE), "{kinds:?}");
        assert!(!kinds.contains(&DEC_ALIASED), "{kinds:?}");
    }
}
