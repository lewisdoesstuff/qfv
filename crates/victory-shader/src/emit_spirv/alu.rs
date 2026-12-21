//! Core SSA ops (Bin, Cast, Cmp, Select, Extract, Gep, Load/Store, AtomicRmw,
//! CmpXchg, Phi, Term) and math `dx.op.*` intrinsics -> SPIR-V 1.6.
//!
//! Result IDs: an instruction's result is normally a fresh ID. A `Phi` may name
//! an instruction that comes later in block order (a loop back edge). `emit_phi`
//! then reserves that instruction's ID in `ctx.vals`, and `emit_into` gives the
//! defining instruction that reserved ID, so the phi and the definition agree.

use super::EmitCtx;
use super::writer::spv;
use crate::emit::bitcode::{Bin, Cast, Op, Rmw, Term, Ty, TypeDef, V, pred};

/// GLSL.std.450 hyperbolic functions (the writer's table stops before them).
const GLSL_SINH: u32 = 19;
const GLSL_COSH: u32 = 20;
const GLSL_TANH: u32 = 21;

/// The `TypeDef` behind a `bitcode::Ty`.
fn def_of<'a>(ctx: &EmitCtx<'a>, ty: Ty) -> &'a TypeDef {
    &ctx.m().types[ty.0 as usize]
}

fn is_float(def: &TypeDef) -> bool {
    matches!(def, TypeDef::Float | TypeDef::Double)
}

#[allow(dead_code)]
fn is_handle(def: &TypeDef) -> bool {
    matches!(def, TypeDef::Struct(Some(n), _) if n == "dx.types.Handle")
}

/// The ID a forward phi reference reserved for `inst`, if any.
fn reserved(ctx: &EmitCtx<'_>, inst: Option<u32>) -> Option<u32> {
    inst.and_then(|i| ctx.vals.get(&V::Inst(i)).copied())
}

/// Emits a value-producing instruction; uses the reserved ID when `inst` has one.
fn emit_into(ctx: &mut EmitCtx<'_>, inst: Option<u32>, opcode: u16, ty: u32, ops: &[u32]) -> u32 {
    match reserved(ctx, inst) {
        Some(id) => {
            ctx.w.emit_res_id(opcode, ty, id, ops);
            id
        }
        None => ctx.w.emit_res(opcode, ty, ops),
    }
}

/// Emits `GLSL.std.450` `ext_op` with the same reserved-ID rule as [`emit_into`].
fn emit_glsl(ctx: &mut EmitCtx<'_>, inst: Option<u32>, ty: u32, ext_op: u32, ops: &[u32]) -> u32 {
    let ext = ctx.w.glsl_ext();
    let mut all = Vec::with_capacity(ops.len() + 2);
    all.push(ext);
    all.push(ext_op);
    all.extend_from_slice(ops);
    emit_into(ctx, inst, spv::OP_EXT_INST, ty, &all)
}

/// Integer constant of `ty` (masked to its width). `i1` becomes a bool constant.
fn int_const(ctx: &mut EmitCtx<'_>, ty: Ty, v: u64) -> Result<u32, String> {
    let bits = match def_of(ctx, ty) {
        TypeDef::Int(b) => *b,
        _ => return Err(format!("integer constant of non-integer Ty({})", ty.0)),
    };
    Ok(match bits {
        1 => ctx.w.const_bool((v & 1) != 0),
        64 => ctx.w.const_u64(v),
        _ => {
            let masked = v & ((1u64 << bits) - 1);
            let t = ctx.spv_ty(ty)?;
            ctx.w.const_int32(t, masked as u32)
        }
    })
}

/// Float constant of `ty` (`f32` or `f64`).
fn float_const(ctx: &mut EmitCtx<'_>, ty: Ty, v: f64) -> u32 {
    match def_of(ctx, ty) {
        TypeDef::Double => ctx.w.const_f64(v.to_bits()),
        _ => ctx.w.const_f32((v as f32).to_bits()),
    }
}

/// `Int(1)` -> `Int(1)` unchanged; otherwise select 1 / 0 of type `ret`.
fn bool_to_ret(ctx: &mut EmitCtx<'_>, b: u32, ret: Ty) -> Result<u32, String> {
    if matches!(def_of(ctx, ret), TypeDef::Int(1)) {
        return Ok(b);
    }
    let rty = ctx.spv_ty(ret)?;
    let one = int_const(ctx, ret, 1)?;
    let zero = int_const(ctx, ret, 0)?;
    Ok(ctx.w.emit_res(spv::OP_SELECT, rty, &[b, one, zero]))
}

/// The label of `bitcode` block `b`.
#[allow(dead_code)]
fn block_label(ctx: &EmitCtx<'_>, b: usize) -> Result<u32, String> {
    ctx.block_labels
        .get(b)
        .copied()
        .ok_or_else(|| format!("branch to invalid block {b}"))
}

// ---------------------------------------------------------------------------
// Terminators and phis
// ---------------------------------------------------------------------------

/// Emits `OpPhi` into the ID pre-allocated for `phi_idx` by `emit_shader`.
#[allow(dead_code)]
pub(crate) fn emit_phi(ctx: &mut EmitCtx<'_>, phi_idx: u32) -> Result<(), String> {
    let m = ctx.m();
    let inst = &m.insts[phi_idx as usize];
    let Op::Phi(incoming) = &inst.op else {
        return Err(format!("emit_phi on non-phi instruction {phi_idx}"));
    };
    let phi_id = *ctx
        .vals
        .get(&V::Inst(phi_idx))
        .ok_or("phi has no pre-allocated result id")?;
    let rty = ctx.spv_ty(inst.ty)?;
    if incoming.is_empty() {
        return Err(format!("phi {phi_idx} has no incoming values"));
    }
    let mut ops = Vec::with_capacity(incoming.len() * 2);
    for &(v, block) in incoming {
        let id = phi_operand(ctx, v)?;
        ops.push(id);
        ops.push(block_label(ctx, block)?);
    }
    ctx.w.emit_res_id(spv::OP_PHI, rty, phi_id, &ops);
    Ok(())
}

/// The SPIR-V ID of a phi incoming value. Handles have no ID (they are tracked
/// symbolically), so they get a dummy `u32 0`. A not-yet-emitted instruction
/// gets its ID reserved now; `emit_into` gives it to that instruction later.
#[allow(dead_code)]
fn phi_operand(ctx: &mut EmitCtx<'_>, v: V) -> Result<u32, String> {
    let ty = ctx.val_ty(v);
    if is_handle(def_of(ctx, ty)) {
        return Ok(ctx.w.const_u32(0));
    }
    match v {
        V::Inst(i) => {
            if let Some(&id) = ctx.vals.get(&v) {
                return Ok(id);
            }
            if matches!(ctx.m().insts[i as usize].op, Op::Call(..)) {
                return Err(format!(
                    "phi forward reference to dx.op call V::Inst({i}) is not supported"
                ));
            }
            let id = ctx.w.alloc_id();
            ctx.vals.insert(v, id);
            Ok(id)
        }
        _ => ctx.val(v),
    }
}

/// Emits a block terminator. Structured-control merge instructions
/// (`OpSelectionMerge` / `OpLoopMerge`) are not emitted here.
#[allow(dead_code)]
pub(crate) fn emit_term(ctx: &mut EmitCtx<'_>, term: Term) -> Result<(), String> {
    match term {
        Term::Br(b) => {
            let l = block_label(ctx, b)?;
            ctx.w.emit_void(spv::OP_BRANCH, &[l]);
        }
        Term::CondBr(c, t, f) => {
            let cond = ctx.val(c)?;
            let tl = block_label(ctx, t)?;
            let fl = block_label(ctx, f)?;
            ctx.w.emit_void(spv::OP_BRANCH_CONDITIONAL, &[cond, tl, fl]);
        }
        Term::Ret => ctx.w.emit_void(spv::OP_RETURN, &[]),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Core SSA ops
// ---------------------------------------------------------------------------

pub(crate) fn emit_op(
    ctx: &mut EmitCtx<'_>,
    inst_idx: u32,
    ret_ty: Ty,
    op: &Op,
) -> Result<Option<u32>, String> {
    let me = Some(inst_idx);
    let id = match op {
        Op::Bin(bin, a, b) => emit_bin(ctx, me, *bin, *a, *b, ret_ty)?,
        Op::Cast(cast, a) => emit_cast(ctx, me, *cast, *a, ret_ty)?,
        Op::Cmp(p, a, b) => emit_cmp(ctx, me, *p, *a, *b, ret_ty)?,
        Op::Select(c, t, f) => {
            let (c, t, f) = (ctx.val(*c)?, ctx.val(*t)?, ctx.val(*f)?);
            let rty = ctx.spv_ty(ret_ty)?;
            emit_into(ctx, me, spv::OP_SELECT, rty, &[c, t, f])
        }
        Op::Extract(agg, idx) => {
            let agg = ctx.val(*agg)?;
            let rty = ctx.spv_ty(ret_ty)?;
            emit_into(ctx, me, spv::OP_COMPOSITE_EXTRACT, rty, &[agg, *idx])
        }
        Op::Gep(_pointee, ptr, indices) => {
            if let V::Global(g_idx) = *ptr
                && ctx.split_globals.contains_key(&g_idx)
            {
                ctx.split_geps
                    .insert(V::Inst(inst_idx), (g_idx, indices[1]));
                return Ok(None);
            }
            emit_gep(ctx, me, *ptr, indices, ret_ty)?
        }
        Op::Load(ptr) => {
            if let Some(&(g_idx, idx_v)) = ctx.split_geps.get(ptr) {
                emit_split_global_load(ctx, me, g_idx, idx_v)?
            } else {
                let p = ctx.val(*ptr)?;
                let rty = ctx.spv_ty(ret_ty)?;
                emit_into(ctx, me, spv::OP_LOAD, rty, &[p])
            }
        }
        Op::Store(ptr, val) => {
            let p = ctx.val(*ptr)?;
            let v = ctx.val(*val)?;
            ctx.w.emit_void(spv::OP_STORE, &[p, v]);
            return Ok(None);
        }
        Op::AtomicRmw(rmw, ptr, val) => emit_rmw(ctx, me, *rmw, *ptr, *val, ret_ty)?,
        Op::CmpXchg(ptr, expected, new) => emit_cmpxchg(ctx, me, *ptr, *expected, *new, ret_ty)?,
        Op::Call(..) => return Err("dx.op calls are dispatched by mod.rs, not alu".into()),
        Op::Phi(..) => return Err("phis are emitted by emit_phi, not emit_op".into()),
    };
    Ok(Some(id))
}

fn emit_bin(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    bin: Bin,
    a: V,
    b: V,
    ret: Ty,
) -> Result<u32, String> {
    let opc = match def_of(ctx, ctx.val_ty(a)) {
        TypeDef::Float | TypeDef::Double => match bin {
            Bin::Add => spv::OP_F_ADD,
            Bin::Sub => spv::OP_F_SUB,
            Bin::Mul => spv::OP_F_MUL,
            Bin::SDiv | Bin::UDiv => spv::OP_F_DIV,
            Bin::URem => spv::OP_F_REM,
            _ => return Err(format!("float binary op {bin:?} is not supported")),
        },
        // SPIR-V forbids OpBitwise* on OpTypeBool.
        TypeDef::Int(1) => match bin {
            Bin::And => spv::OP_LOGICAL_AND,
            Bin::Or => spv::OP_LOGICAL_OR,
            Bin::Xor => spv::OP_LOGICAL_NOT_EQUAL,
            _ => return Err(format!("i1 binary op {bin:?} is not supported")),
        },
        TypeDef::Int(_) => match bin {
            Bin::Add => spv::OP_I_ADD,
            Bin::Sub => spv::OP_I_SUB,
            Bin::Mul => spv::OP_I_MUL,
            Bin::UDiv => spv::OP_U_DIV,
            Bin::SDiv => spv::OP_S_DIV,
            Bin::URem => spv::OP_U_MOD,
            Bin::Shl => spv::OP_SHIFT_LEFT_LOGICAL,
            Bin::LShr => spv::OP_SHIFT_RIGHT_LOGICAL,
            Bin::AShr => spv::OP_SHIFT_RIGHT_ARITHMETIC,
            Bin::And => spv::OP_BITWISE_AND,
            Bin::Or => spv::OP_BITWISE_OR,
            Bin::Xor => spv::OP_BITWISE_XOR,
        },
        other => return Err(format!("binary op on non-scalar type {other:?}")),
    };
    let (x, y) = (ctx.val(a)?, ctx.val(b)?);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_into(ctx, inst, opc, rty, &[x, y]))
}

fn emit_cast(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    cast: Cast,
    a: V,
    ret: Ty,
) -> Result<u32, String> {
    let src_ty = ctx.val_ty(a);
    let src = def_of(ctx, src_ty);
    let dst = def_of(ctx, ret);
    let x = ctx.val(a)?;
    let rty = ctx.spv_ty(ret)?;
    Ok(match cast {
        Cast::Trunc => {
            if matches!(dst, TypeDef::Int(1)) {
                // LLVM `trunc to i1` keeps the low bit: (x & 1) != 0.
                let src_spv = ctx.spv_ty(src_ty)?;
                let one = int_const(ctx, src_ty, 1)?;
                let low = ctx.w.emit_res(spv::OP_BITWISE_AND, src_spv, &[x, one]);
                let zero = int_const(ctx, src_ty, 0)?;
                emit_into(ctx, inst, spv::OP_I_NOT_EQUAL, rty, &[low, zero])
            } else {
                emit_into(ctx, inst, spv::OP_U_CONVERT, rty, &[x])
            }
        }
        Cast::ZExt => {
            if matches!(src, TypeDef::Int(1)) {
                let one = int_const(ctx, ret, 1)?;
                let zero = int_const(ctx, ret, 0)?;
                emit_into(ctx, inst, spv::OP_SELECT, rty, &[x, one, zero])
            } else {
                emit_into(ctx, inst, spv::OP_U_CONVERT, rty, &[x])
            }
        }
        Cast::SExt => {
            if matches!(src, TypeDef::Int(1)) {
                let ones = int_const(ctx, ret, u64::MAX)?;
                let zero = int_const(ctx, ret, 0)?;
                emit_into(ctx, inst, spv::OP_SELECT, rty, &[x, ones, zero])
            } else {
                emit_into(ctx, inst, spv::OP_S_CONVERT, rty, &[x])
            }
        }
        Cast::FpToUi => emit_into(ctx, inst, spv::OP_CONVERT_F_TO_U, rty, &[x]),
        Cast::FpToSi => emit_into(ctx, inst, spv::OP_CONVERT_F_TO_S, rty, &[x]),
        Cast::UiToFp => emit_into(ctx, inst, spv::OP_CONVERT_U_TO_F, rty, &[x]),
        Cast::SiToFp => emit_into(ctx, inst, spv::OP_CONVERT_S_TO_F, rty, &[x]),
        Cast::Bitcast => {
            // Float <-> float is a value conversion (f32 <-> f64), not a bit reinterpretation.
            if is_float(src) && is_float(dst) {
                emit_into(ctx, inst, spv::OP_F_CONVERT, rty, &[x])
            } else {
                emit_into(ctx, inst, spv::OP_BITCAST, rty, &[x])
            }
        }
    })
}

fn emit_cmp(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    p: u8,
    a: V,
    b: V,
    ret: Ty,
) -> Result<u32, String> {
    let rty = ctx.spv_ty(ret)?;
    let kind = def_of(ctx, ctx.val_ty(a));
    let (x, y) = (ctx.val(a)?, ctx.val(b)?);
    let bool_ty = ctx.w.ty_bool();

    match p {
        pred::FALSE | pred::TRUE => {
            let c = ctx.w.const_bool(p == pred::TRUE);
            Ok(emit_into(ctx, inst, spv::OP_COPY_OBJECT, rty, &[c]))
        }
        0..=15 => {
            if !is_float(kind) {
                return Err(format!("float predicate {p} on non-float operands"));
            }
            let opc = match p {
                pred::OEQ => spv::OP_F_ORD_EQUAL,
                pred::OGT => spv::OP_F_ORD_GREATER_THAN,
                pred::OGE => spv::OP_F_ORD_GREATER_THAN_EQUAL,
                pred::OLT => spv::OP_F_ORD_LESS_THAN,
                pred::OLE => spv::OP_F_ORD_LESS_THAN_EQUAL,
                pred::ONE => spv::OP_F_ORD_NOT_EQUAL,
                pred::UEQ => spv::OP_F_UNORD_EQUAL,
                pred::UGT => spv::OP_F_UNORD_GREATER_THAN,
                pred::UGE => spv::OP_F_UNORD_GREATER_THAN_EQUAL,
                pred::ULT => spv::OP_F_UNORD_LESS_THAN,
                pred::ULE => spv::OP_F_UNORD_LESS_THAN_EQUAL,
                pred::UNE => spv::OP_F_UNORD_NOT_EQUAL,
                pred::UNO => {
                    let na = ctx.w.emit_res(spv::OP_IS_NAN, bool_ty, &[x]);
                    let nb = ctx.w.emit_res(spv::OP_IS_NAN, bool_ty, &[y]);
                    return Ok(emit_into(ctx, inst, spv::OP_LOGICAL_OR, rty, &[na, nb]));
                }
                pred::ORD => {
                    let na = ctx.w.emit_res(spv::OP_IS_NAN, bool_ty, &[x]);
                    let nb = ctx.w.emit_res(spv::OP_IS_NAN, bool_ty, &[y]);
                    let uno = ctx.w.emit_res(spv::OP_LOGICAL_OR, bool_ty, &[na, nb]);
                    return Ok(emit_into(ctx, inst, spv::OP_LOGICAL_NOT, rty, &[uno]));
                }
                _ => return Err(format!("unsupported float predicate {p}")),
            };
            Ok(emit_into(ctx, inst, opc, rty, &[x, y]))
        }
        32..=41 => {
            let is_bool = matches!(kind, TypeDef::Int(1));
            if !is_bool && !matches!(kind, TypeDef::Int(_)) {
                return Err(format!("integer predicate {p} on non-integer operands"));
            }
            let opc = match p {
                pred::EQ if is_bool => spv::OP_LOGICAL_EQUAL,
                pred::NE if is_bool => spv::OP_LOGICAL_NOT_EQUAL,
                pred::EQ => spv::OP_I_EQUAL,
                pred::NE => spv::OP_I_NOT_EQUAL,
                pred::IUGT => spv::OP_U_GREATER_THAN,
                pred::IUGE => spv::OP_U_GREATER_THAN_EQUAL,
                pred::IULT => spv::OP_U_LESS_THAN,
                pred::IULE => spv::OP_U_LESS_THAN_EQUAL,
                pred::SGT => spv::OP_S_GREATER_THAN,
                pred::SGE => spv::OP_S_GREATER_THAN_EQUAL,
                pred::SLT => spv::OP_S_LESS_THAN,
                pred::SLE => spv::OP_S_LESS_THAN_EQUAL,
                _ => return Err(format!("unsupported integer predicate {p}")),
            };
            Ok(emit_into(ctx, inst, opc, rty, &[x, y]))
        }
        _ => Err(format!("unknown compare predicate {p}")),
    }
}

/// `getelementptr`: the leading constant `0` index steps over the pointer and
/// is dropped, so `gep [N x T], %g, 0, %i` becomes `OpAccessChain %g %i`.
fn emit_gep(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    ptr: V,
    indices: &[V],
    ret: Ty,
) -> Result<u32, String> {
    let rest = match indices.first() {
        Some(&first) if ctx.const_u32_val(first) == Some(0) => &indices[1..],
        Some(_) => {
            return Err("getelementptr with a non-zero leading index is not representable".into());
        }
        None => indices,
    };
    let p = ctx.val(ptr)?;
    let rty = ctx.spv_ty(ret)?;
    if rest.is_empty() {
        return Ok(emit_into(ctx, inst, spv::OP_COPY_OBJECT, rty, &[p]));
    }
    let mut ops = Vec::with_capacity(rest.len() + 1);
    ops.push(p);
    for &i in rest {
        ops.push(ctx.val(i)?);
    }
    Ok(emit_into(ctx, inst, spv::OP_ACCESS_CHAIN, rty, &ops))
}

/// Loads element `idx_v` from a chunked read-only `Private` constant array
/// (`SplitGlobal`), clamping every chunk index in-bounds and selecting across
/// the `<= 4096`-element chunks.
fn emit_split_global_load(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    g_idx: u32,
    idx_v: V,
) -> Result<u32, String> {
    let sg = &ctx.split_globals[&g_idx];
    let elem_ty = sg.elem_spv_ty;
    let elem_ptr_ty = sg.elem_ptr_ty;
    let chunk_elems = sg.chunk_elems;
    let total_elems = sg.total_elems;
    let vars = sg.vars.clone();

    let raw_idx = ctx.val(idx_v)?;
    let u32_ty = ctx.w.ty_u32();
    let idx_spv_ty = ctx.spv_ty(ctx.val_ty(idx_v))?;
    let idx_u32 = if idx_spv_ty == u32_ty {
        raw_idx
    } else {
        ctx.w.emit_res(spv::OP_BITCAST, u32_ty, &[raw_idx])
    };
    let bool_ty = ctx.w.ty_bool();
    let c0 = ctx.w.const_u32(0);
    let c_chunk = ctx.w.const_u32(chunk_elems);

    // Chunk 0: in-bounds when idx < chunk_elems.
    let in0 = ctx
        .w
        .emit_res(spv::OP_U_LESS_THAN, bool_ty, &[idx_u32, c_chunk]);
    let i0 = ctx.w.emit_res(spv::OP_SELECT, u32_ty, &[in0, idx_u32, c0]);
    let p0 = ctx
        .w
        .emit_res(spv::OP_ACCESS_CHAIN, elem_ptr_ty, &[vars[0], i0]);
    let mut acc = ctx.w.emit_res(spv::OP_LOAD, elem_ty, &[p0]);

    let k = vars.len();
    for (j, &var_id) in vars.iter().enumerate().skip(1) {
        let base = (j as u32) * chunk_elems;
        let len_j = (total_elems - base).min(chunk_elems);
        let c_base = ctx.w.const_u32(base);
        let c_len_j = ctx.w.const_u32(len_j);
        let sub = ctx.w.emit_res(spv::OP_I_SUB, u32_ty, &[idx_u32, c_base]);
        let ge = ctx
            .w
            .emit_res(spv::OP_U_GREATER_THAN_EQUAL, bool_ty, &[idx_u32, c_base]);
        let lt = ctx
            .w
            .emit_res(spv::OP_U_LESS_THAN, bool_ty, &[sub, c_len_j]);
        let in_j = ctx.w.emit_res(spv::OP_LOGICAL_AND, bool_ty, &[ge, lt]);
        let ij = ctx.w.emit_res(spv::OP_SELECT, u32_ty, &[in_j, sub, c0]);
        let pj = ctx
            .w
            .emit_res(spv::OP_ACCESS_CHAIN, elem_ptr_ty, &[var_id, ij]);
        let vj = ctx.w.emit_res(spv::OP_LOAD, elem_ty, &[pj]);
        acc = if j + 1 == k {
            emit_into(ctx, inst, spv::OP_SELECT, elem_ty, &[in_j, vj, acc])
        } else {
            ctx.w.emit_res(spv::OP_SELECT, elem_ty, &[in_j, vj, acc])
        };
    }
    Ok(acc)
}

/// Atomic scope: workgroup for LDS (`addrspace 3`), device for everything else
/// (storage buffers are shared across workgroups, so workgroup scope is too narrow).
fn atomic_scope(ctx: &EmitCtx<'_>, ptr: V) -> u32 {
    match def_of(ctx, ctx.val_ty(ptr)) {
        TypeDef::Ptr(_, 3) => spv::SCOPE_WORKGROUP,
        _ => spv::SCOPE_DEVICE,
    }
}

fn emit_rmw(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    rmw: Rmw,
    ptr: V,
    val: V,
    ret: Ty,
) -> Result<u32, String> {
    let opc = match rmw {
        Rmw::Xchg => spv::OP_ATOMIC_EXCHANGE,
        Rmw::Add => spv::OP_ATOMIC_I_ADD,
        Rmw::Sub => spv::OP_ATOMIC_I_SUB,
        Rmw::And => spv::OP_ATOMIC_AND,
        Rmw::Or => spv::OP_ATOMIC_OR,
        Rmw::Xor => spv::OP_ATOMIC_XOR,
        Rmw::Max => spv::OP_ATOMIC_S_MAX,
        Rmw::Min => spv::OP_ATOMIC_S_MIN,
        Rmw::UMax => spv::OP_ATOMIC_U_MAX,
        Rmw::UMin => spv::OP_ATOMIC_U_MIN,
    };
    let scope = atomic_scope(ctx, ptr);
    let scope_id = ctx.w.const_u32(scope);
    let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
    let (p, v) = (ctx.val(ptr)?, ctx.val(val)?);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_into(ctx, inst, opc, rty, &[p, scope_id, sem, v]))
}

/// `cmpxchg`: `OpAtomicCompareExchange` yields the old value; the result is
/// `{ old, old == expected }`.
fn emit_cmpxchg(
    ctx: &mut EmitCtx<'_>,
    inst: Option<u32>,
    ptr: V,
    expected: V,
    new: V,
    ret: Ty,
) -> Result<u32, String> {
    let scope = atomic_scope(ctx, ptr);
    let scope_id = ctx.w.const_u32(scope);
    let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
    let (p, exp, nv) = (ctx.val(ptr)?, ctx.val(expected)?, ctx.val(new)?);
    let exp_ty = ctx.val_ty(expected);
    let old_ty = ctx.spv_ty(exp_ty)?;
    let old = ctx.w.emit_res(
        spv::OP_ATOMIC_COMPARE_EXCHANGE,
        old_ty,
        &[p, scope_id, sem, sem, nv, exp],
    );
    let bool_ty = ctx.w.ty_bool();
    let eq = ctx.w.emit_res(spv::OP_I_EQUAL, bool_ty, &[old, exp]);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_into(
        ctx,
        inst,
        spv::OP_COMPOSITE_CONSTRUCT,
        rty,
        &[old, eq],
    ))
}

// ---------------------------------------------------------------------------
// Math `dx.op.*` intrinsics
// ---------------------------------------------------------------------------

/// `operands` must hold at least `n` values (after the opcode constant).
fn need<'a>(fname: &str, operands: &'a [V], n: usize) -> Result<&'a [V], String> {
    if operands.len() >= n {
        Ok(operands)
    } else {
        Err(format!(
            "{fname}: expected {n} operands, got {}",
            operands.len()
        ))
    }
}

/// Dispatches the math/bit `dx.op.*` opcodes. Opcode numbers are unique across
/// the DXIL families, so the dispatch keys on the opcode.
pub(crate) fn try_emit_dx_op(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<Option<u32>>, String> {
    // `args[0]` is the opcode constant.
    let operands = &args[args.len().min(1)..];
    let r = match opcode {
        8..=11 => dx_special_float(ctx, fname, opcode, ret_ty, operands)?,
        6 | 7 | 12..=30 => dx_unary(ctx, fname, opcode, ret_ty, operands)?,
        31..=34 => dx_unary_bits(ctx, fname, opcode, ret_ty, operands)?,
        35..=40 => dx_binary(ctx, fname, opcode, ret_ty, operands)?,
        46..=49 | 51..=53 => dx_tertiary(ctx, fname, opcode, ret_ty, operands)?,
        54..=56 => dx_dot(ctx, fname, opcode, ret_ty, operands)?,
        101 => dx_make_double(ctx, fname, ret_ty, operands)?,
        102 => dx_split_double(ctx, fname, ret_ty, operands)?,
        130 => dx_f32_to_f16(ctx, fname, ret_ty, operands)?,
        131 => dx_f16_to_f32(ctx, fname, ret_ty, operands)?,
        super::options::PACKED_F16 => packed_f16(ctx, fname, ret_ty, operands)?,
        _ => return Ok(None),
    };
    Ok(Some(Some(r)))
}

/// `dx.op.unary`: FAbs, Saturate, trig, exp/log, sqrt, rounding, Bfrev.
fn dx_unary(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let x_v = need(fname, operands, 1)?[0];
    let x = ctx.val(x_v)?;
    let x_ty = ctx.val_ty(x_v);
    let rty = ctx.spv_ty(ret)?;
    Ok(match opcode {
        6 => emit_glsl(ctx, None, rty, spv::GLSL_F_ABS, &[x]),
        7 => {
            let lo = float_const(ctx, x_ty, 0.0);
            let hi = float_const(ctx, x_ty, 1.0);
            emit_glsl(ctx, None, rty, spv::GLSL_N_CLAMP, &[x, lo, hi])
        }
        12 => emit_glsl(ctx, None, rty, spv::GLSL_COS, &[x]),
        13 => emit_glsl(ctx, None, rty, spv::GLSL_SIN, &[x]),
        14 => emit_glsl(ctx, None, rty, spv::GLSL_TAN, &[x]),
        15 => emit_glsl(ctx, None, rty, spv::GLSL_ACOS, &[x]),
        16 => emit_glsl(ctx, None, rty, spv::GLSL_ASIN, &[x]),
        17 => emit_glsl(ctx, None, rty, spv::GLSL_ATAN, &[x]),
        // Hcos / Hsin / Htan.
        18 => emit_glsl(ctx, None, rty, GLSL_COSH, &[x]),
        19 => emit_glsl(ctx, None, rty, GLSL_SINH, &[x]),
        20 => emit_glsl(ctx, None, rty, GLSL_TANH, &[x]),
        // DXIL Exp is exp2 and Log is log2.
        21 => emit_glsl(ctx, None, rty, spv::GLSL_EXP2, &[x]),
        22 => emit_glsl(ctx, None, rty, spv::GLSL_FRACT, &[x]),
        23 => emit_glsl(ctx, None, rty, spv::GLSL_LOG2, &[x]),
        24 => emit_glsl(ctx, None, rty, spv::GLSL_SQRT, &[x]),
        25 => emit_glsl(ctx, None, rty, spv::GLSL_INVERSE_SQRT, &[x]),
        26 => emit_glsl(ctx, None, rty, spv::GLSL_ROUND_EVEN, &[x]),
        27 => emit_glsl(ctx, None, rty, spv::GLSL_FLOOR, &[x]),
        28 => emit_glsl(ctx, None, rty, spv::GLSL_CEIL, &[x]),
        29 => emit_glsl(ctx, None, rty, spv::GLSL_TRUNC, &[x]),
        30 => emit_into(ctx, None, spv::OP_BIT_REVERSE, rty, &[x]),
        _ => return Err(format!("{fname}: unary opcode {opcode} is not handled")),
    })
}

/// `dx.op.unaryBits`: Countbits and the three FirstBit forms (-1 for no set bit).
/// DXIL `FirstbitHi` (33) and `FirstbitSHi` (34) count from the MSB (`31 - msb`,
/// `-1` when none), whereas GLSL.std.450 `FindUMsb` / `FindSMsb` count from the LSB.
fn dx_unary_bits(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let x = ctx.val(need(fname, operands, 1)?[0])?;
    let rty = ctx.spv_ty(ret)?;
    Ok(match opcode {
        31 => emit_into(ctx, None, spv::OP_BIT_COUNT, rty, &[x]),
        32 => emit_glsl(ctx, None, rty, spv::GLSL_FIND_I_LSB, &[x]),
        33 | 34 => {
            let ext = if opcode == 33 {
                spv::GLSL_FIND_U_MSB
            } else {
                spv::GLSL_FIND_S_MSB
            };
            let msb = emit_glsl(ctx, None, rty, ext, &[x]);
            let bool_ty = ctx.w.ty_bool();
            let neg1 = int_const(ctx, ret, u64::MAX)?;
            let c31 = int_const(ctx, ret, 31)?;
            let none = ctx.w.emit_res(spv::OP_I_EQUAL, bool_ty, &[msb, neg1]);
            let from_top = ctx.w.emit_res(spv::OP_I_SUB, rty, &[c31, msb]);
            ctx.w.emit_res(spv::OP_SELECT, rty, &[none, neg1, from_top])
        }
        _ => return Err(format!("{fname}: unaryBits opcode {opcode} is not handled")),
    })
}

/// `dx.op.binary`: FMax/FMin, IMax/IMin, UMax/UMin.
fn dx_binary(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let ops = need(fname, operands, 2)?;
    let (x, y) = (ctx.val(ops[0])?, ctx.val(ops[1])?);
    let rty = ctx.spv_ty(ret)?;
    let ext = match opcode {
        35 => spv::GLSL_N_MAX,
        36 => spv::GLSL_N_MIN,
        37 => spv::GLSL_S_MAX,
        38 => spv::GLSL_S_MIN,
        39 => spv::GLSL_U_MAX,
        40 => spv::GLSL_U_MIN,
        _ => return Err(format!("{fname}: binary opcode {opcode} is not handled")),
    };
    Ok(emit_glsl(ctx, None, rty, ext, &[x, y]))
}

/// `dx.op.tertiary`. Operand order follows the DXIL spec: Ibfe/Ubfe are
/// `(width, offset, value)`; Bfi is `(width, offset, value, replaced)`.
fn dx_tertiary(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let rty = ctx.spv_ty(ret)?;
    match opcode {
        46 | 47 => {
            let ops = need(fname, operands, 3)?;
            let (a, b, c) = (ctx.val(ops[0])?, ctx.val(ops[1])?, ctx.val(ops[2])?);
            Ok(emit_glsl(ctx, None, rty, spv::GLSL_FMA, &[a, b, c]))
        }
        48 | 49 => {
            let ops = need(fname, operands, 3)?;
            let (a, b, c) = (ctx.val(ops[0])?, ctx.val(ops[1])?, ctx.val(ops[2])?);
            let m = emit_into(ctx, None, spv::OP_I_MUL, rty, &[a, b]);
            Ok(emit_into(ctx, None, spv::OP_I_ADD, rty, &[m, c]))
        }
        51 | 52 => {
            let ops = need(fname, operands, 3)?;
            let (width, offset, value) = (ctx.val(ops[0])?, ctx.val(ops[1])?, ctx.val(ops[2])?);
            let op = if opcode == 51 {
                spv::OP_BIT_FIELD_S_EXTRACT
            } else {
                spv::OP_BIT_FIELD_U_EXTRACT
            };
            Ok(emit_into(ctx, None, op, rty, &[value, offset, width]))
        }
        53 => {
            let ops = need(fname, operands, 4)?;
            let (width, offset, value, replaced) = (
                ctx.val(ops[0])?,
                ctx.val(ops[1])?,
                ctx.val(ops[2])?,
                ctx.val(ops[3])?,
            );
            Ok(emit_into(
                ctx,
                None,
                spv::OP_BIT_FIELD_INSERT,
                rty,
                &[replaced, value, offset, width],
            ))
        }
        _ => Err(format!("{fname}: tertiary opcode {opcode} is not handled")),
    }
}

/// `dx.op.dot2/3/4`: operands are the components of `a` then of `b`, as scalars.
fn dx_dot(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let n = match opcode {
        54 => 2,
        55 => 3,
        56 => 4,
        _ => return Err(format!("{fname}: dot opcode {opcode} is not handled")),
    };
    let ops = need(fname, operands, 2 * n)?;
    let elem_ty = ctx.val_ty(ops[0]);
    let elem = ctx.spv_ty(elem_ty)?;
    let vec_ty = ctx.w.ty_vec(elem, n as u32);
    let mut va = Vec::with_capacity(n);
    let mut vb = Vec::with_capacity(n);
    for i in 0..n {
        va.push(ctx.val(ops[i])?);
        vb.push(ctx.val(ops[n + i])?);
    }
    let a = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, vec_ty, &va);
    let b = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, vec_ty, &vb);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_into(ctx, None, spv::OP_DOT, rty, &[a, b]))
}

/// `dx.op.makeDouble(lo, hi)`: `bitcast((u64(hi) << 32) | u64(lo))` to f64.
fn dx_make_double(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let ops = need(fname, operands, 2)?;
    let (lo, hi) = (ctx.val(ops[0])?, ctx.val(ops[1])?);
    let u64_ty = ctx.w.ty_u64();
    let lo64 = ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[lo]);
    let hi64 = ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[hi]);
    let c32 = ctx.w.const_u64(32);
    let hi_sh = ctx
        .w
        .emit_res(spv::OP_SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
    let bits = ctx.w.emit_res(spv::OP_BITWISE_OR, u64_ty, &[lo64, hi_sh]);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_into(ctx, None, spv::OP_BITCAST, rty, &[bits]))
}

/// `dx.op.splitDouble(d)` -> `{ lo, hi }` (both i32 bit words).
fn dx_split_double(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let d = ctx.val(need(fname, operands, 1)?[0])?;
    let u64_ty = ctx.w.ty_u64();
    let u32_ty = ctx.w.ty_u32();
    let bits = ctx.w.emit_res(spv::OP_BITCAST, u64_ty, &[d]);
    let lo = ctx.w.emit_res(spv::OP_U_CONVERT, u32_ty, &[bits]);
    let c32 = ctx.w.const_u64(32);
    let hi_sh = ctx
        .w
        .emit_res(spv::OP_SHIFT_RIGHT_LOGICAL, u64_ty, &[bits, c32]);
    let hi = ctx.w.emit_res(spv::OP_U_CONVERT, u32_ty, &[hi_sh]);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_into(
        ctx,
        None,
        spv::OP_COMPOSITE_CONSTRUCT,
        rty,
        &[lo, hi],
    ))
}

/// `dx.op.legacyF32ToF16(f)`: PackHalf2x16(vec2(f, 0)); half bits in the low 16.
fn dx_f32_to_f16(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let f_v = need(fname, operands, 1)?[0];
    let f = ctx.val(f_v)?;
    let f_ty = ctx.val_ty(f_v);
    let f_spv = ctx.spv_ty(f_ty)?;
    let zero = float_const(ctx, f_ty, 0.0);
    let vec2 = ctx.w.ty_vec(f_spv, 2);
    let v = ctx
        .w
        .emit_res(spv::OP_COMPOSITE_CONSTRUCT, vec2, &[f, zero]);
    let rty = ctx.spv_ty(ret)?;
    Ok(emit_glsl(ctx, None, rty, spv::GLSL_PACK_HALF_2X16, &[v]))
}

/// T3.4 P2: a packed f16 operation (`options::PACKED_F16`, from `lower/f16_native.rs`) as
/// native `f16vec2` math: each packed word bitcast to two halves (low half first, as the
/// console packs them), added, multiplied or fused, clamped to [0, 1] when asked, and the two
/// halves bitcast back into one word. The operands' negations are already in their words.
fn packed_f16(ctx: &mut EmitCtx<'_>, fname: &str, ret: Ty, operands: &[V]) -> Result<u32, String> {
    let ops = need(fname, operands, 5)?;
    let konst = |ctx: &EmitCtx<'_>, v: V, what: &str| {
        ctx.const_u32_val(v)
            .ok_or_else(|| format!("`{fname}`: packed f16 {what} is not constant"))
    };
    let (kind, clamp) = (konst(ctx, ops[0], "kind")?, konst(ctx, ops[1], "clamp")?);
    let half = ctx.w.ty_float(16);
    let v2 = ctx.w.ty_vec(half, 2);
    let mut x = [0u32; 3];
    for (k, slot) in x.iter_mut().enumerate() {
        let w = ctx.val(ops[2 + k])?;
        *slot = ctx.w.emit_res(spv::OP_BITCAST, v2, &[w]);
    }
    let mut r = match kind {
        0 => ctx.w.emit_res(spv::OP_F_ADD, v2, &[x[0], x[1]]),
        1 => ctx.w.emit_res(spv::OP_F_MUL, v2, &[x[0], x[1]]),
        2 => emit_glsl(ctx, None, v2, spv::GLSL_FMA, &[x[0], x[1], x[2]]),
        k => return Err(format!("`{fname}`: packed f16 kind {k}")),
    };
    if clamp != 0 {
        let (zero, one) = (ctx.w.const_int32(half, 0), ctx.w.const_int32(half, 0x3C00));
        let lo = ctx.w.const_composite(v2, &[zero, zero]);
        let hi = ctx.w.const_composite(v2, &[one, one]);
        r = emit_glsl(ctx, None, v2, spv::GLSL_N_CLAMP, &[r, lo, hi]);
    }
    let rty = ctx.spv_ty(ret)?;
    Ok(ctx.w.emit_res(spv::OP_BITCAST, rty, &[r]))
}

/// `dx.op.legacyF16ToF32(h)`: component 0 of UnpackHalf2x16(h) (the low 16 bits).
fn dx_f16_to_f32(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let h = ctx.val(need(fname, operands, 1)?[0])?;
    let rty = ctx.spv_ty(ret)?;
    let vec2 = ctx.w.ty_vec(rty, 2);
    let unpacked = emit_glsl(ctx, None, vec2, spv::GLSL_UNPACK_HALF_2X16, &[h]);
    Ok(ctx
        .w
        .emit_res(spv::OP_COMPOSITE_EXTRACT, rty, &[unpacked, 0]))
}

/// Ordered "not NaN and not infinite" as `!isnan(x) && !isinf(x)`. OpIsFinite /
/// OpIsNormal need the Kernel capability, so they are not used.
fn finite(ctx: &mut EmitCtx<'_>, x: u32, bool_ty: u32) -> u32 {
    let nan = ctx.w.emit_res(spv::OP_IS_NAN, bool_ty, &[x]);
    let inf = ctx.w.emit_res(spv::OP_IS_INF, bool_ty, &[x]);
    let any = ctx.w.emit_res(spv::OP_LOGICAL_OR, bool_ty, &[nan, inf]);
    ctx.w.emit_res(spv::OP_LOGICAL_NOT, bool_ty, &[any])
}

/// `dx.op.unary` 8..=11 and `dx.op.isSpecialFloat` (same opcodes): IsNaN, IsInf,
/// IsFinite, IsNormal.
fn dx_special_float(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret: Ty,
    operands: &[V],
) -> Result<u32, String> {
    let x_v = need(fname, operands, 1)?[0];
    let x = ctx.val(x_v)?;
    let x_ty = ctx.val_ty(x_v);
    let x_spv = ctx.spv_ty(x_ty)?;
    let bool_ty = ctx.w.ty_bool();
    let b = match opcode {
        8 => ctx.w.emit_res(spv::OP_IS_NAN, bool_ty, &[x]),
        9 => ctx.w.emit_res(spv::OP_IS_INF, bool_ty, &[x]),
        10 => finite(ctx, x, bool_ty),
        11 => {
            let fin = finite(ctx, x, bool_ty);
            let min_normal = match def_of(ctx, x_ty) {
                TypeDef::Double => f64::MIN_POSITIVE,
                _ => f32::MIN_POSITIVE as f64,
            };
            let mag = emit_glsl(ctx, None, x_spv, spv::GLSL_F_ABS, &[x]);
            let min = float_const(ctx, x_ty, min_normal);
            let big = ctx
                .w
                .emit_res(spv::OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[mag, min]);
            ctx.w.emit_res(spv::OP_LOGICAL_AND, bool_ty, &[fin, big])
        }
        _ => {
            return Err(format!(
                "{fname}: special-float opcode {opcode} is not handled"
            ));
        }
    };
    bool_to_ret(ctx, b, ret)
}
