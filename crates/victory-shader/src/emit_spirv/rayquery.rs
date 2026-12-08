//! DXIL ray queries (`dx.op` 178..=215, `RayQuery<>` in HLSL) to `SPV_KHR_ray_query`.
//!
//! - `allocateRayQuery` makes one `Function`-scope `OpTypeRayQueryKHR` variable per call
//!   (the handle is symbolic, like resource handles: `EmitCtx::ray_queries`);
//! - `TraceRayInline` is `OpRayQueryInitializeKHR` on the TLAS its handle names;
//! - `Proceed`, `Abort`, `CommitNonOpaqueTriangleHit` and every `Candidate*` / `Committed*`
//!   getter map to the matching `OpRayQuery*KHR` (candidate = intersection 0, committed = 1).
//!
//! The TLAS comes from either
//! - a root SRV: its 64-bit address in the push block, `OpConvertUToAccelerationStructureKHR`; or
//! - the view heap (`createHandleFromHeap` + `annotateHandle` with resource kind 16,
//!   `RTAccelerationStructure`): a `UniformConstant` runtime array of acceleration structures
//!   at set 0 binding 0, indexed `NonUniform` when the index may differ between lanes.
//!
//! `Capability::RayQueryKHR` and `SPV_KHR_ray_query` are declared only by the writer's
//! `ty_ray_query` / `ty_accel_struct`, so a shader without a ray query never has them.
//!
//! Not lowered: `CommitProceduralPrimitiveHit` (183) and
//! `CandidateProceduralPrimitiveNonOpaque` (190), because the BLAS builder makes triangles only
//! (they fail with "unsupported dx.op"), and `GeometryIndex` (213), which is not a ray query op.

use super::writer::spv;
use super::{EmitCtx, HEAP_SET, HandleKind, SpirvRootViewKind};
use crate::emit::bitcode::V;

/// `dxil::ResourceKind::RTAccelerationStructure` (low byte of `annotateHandle` props word 0).
const KIND_RT_ACCEL: u32 = 16;
/// SPIR-V `RayQueryIntersection`.
const CANDIDATE: u32 = 0;
const COMMITTED: u32 = 1;

/// A scalar getter's result type.
#[derive(Clone, Copy)]
enum Rt {
    U32,
    F32,
    Bool,
}

/// `(SPIR-V op, result type, intersection operand)` of a scalar getter, by DXIL opcode.
///
/// `CommittedStatus` / `CandidateType` need no mapping: DXIL's `COMMITTED_*` and `CANDIDATE_*`
/// values equal SPIR-V's `RayQueryCommittedIntersectionType` /
/// `RayQueryCandidateIntersectionType`.
fn scalar_getter(opcode: u32) -> Option<(u16, Rt, Option<u32>)> {
    let (cand, comm) = (Some(CANDIDATE), Some(COMMITTED));
    Some(match opcode {
        184 => (spv::OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, Rt::U32, comm),
        185 => (spv::OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, Rt::U32, cand),
        191 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
            Rt::Bool,
            cand,
        ),
        192 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
            Rt::Bool,
            comm,
        ),
        195 => (spv::OP_RAY_QUERY_GET_RAY_FLAGS_KHR, Rt::U32, None),
        198 => (spv::OP_RAY_QUERY_GET_RAY_T_MIN_KHR, Rt::F32, None),
        199 => (spv::OP_RAY_QUERY_GET_INTERSECTION_T_KHR, Rt::F32, cand),
        200 => (spv::OP_RAY_QUERY_GET_INTERSECTION_T_KHR, Rt::F32, comm),
        // DXIL `InstanceIndex` is the instance's place in the TLAS (SPIR-V `InstanceId`);
        // DXIL `InstanceID` is the record's custom index (SPIR-V `InstanceCustomIndex`).
        201 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
            Rt::U32,
            cand,
        ),
        207 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
            Rt::U32,
            comm,
        ),
        202 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
            Rt::U32,
            cand,
        ),
        208 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
            Rt::U32,
            comm,
        ),
        203 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
            Rt::U32,
            cand,
        ),
        209 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
            Rt::U32,
            comm,
        ),
        204 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
            Rt::U32,
            cand,
        ),
        210 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
            Rt::U32,
            comm,
        ),
        214 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
            Rt::U32,
            cand,
        ),
        215 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
            Rt::U32,
            comm,
        ),
        _ => return None,
    })
}

/// `(SPIR-V op, lanes, intersection operand)` of a vector getter (`f32` per component, the
/// component an `i8` operand), by DXIL opcode.
fn vector_getter(opcode: u32) -> Option<(u16, u32, Option<u32>)> {
    let (cand, comm) = (Some(CANDIDATE), Some(COMMITTED));
    Some(match opcode {
        193 => (spv::OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR, 2, cand),
        194 => (spv::OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR, 2, comm),
        196 => (spv::OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR, 3, None),
        197 => (spv::OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR, 3, None),
        205 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR,
            3,
            cand,
        ),
        206 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR,
            3,
            cand,
        ),
        211 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR,
            3,
            comm,
        ),
        212 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR,
            3,
            comm,
        ),
        _ => return None,
    })
}

/// `(SPIR-V op, intersection operand)` of a 3x4 matrix getter, by DXIL opcode.
fn matrix_getter(opcode: u32) -> Option<(u16, u32)> {
    Some(match opcode {
        186 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
            CANDIDATE,
        ),
        187 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR,
            CANDIDATE,
        ),
        188 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
            COMMITTED,
        ),
        189 => (
            spv::OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR,
            COMMITTED,
        ),
        _ => return None,
    })
}

/// Lowers a ray-query `dx.op`. `Ok(None)`: not one (the next module tries it).
pub(crate) fn try_emit_dx_op(
    ctx: &mut EmitCtx<'_>,
    inst_v: V,
    fname: &str,
    opcode: u32,
    args: &[V],
) -> Result<Option<Option<u32>>, String> {
    if !(178..=215).contains(&opcode) || opcode == 213 || !fname.starts_with("dx.op.") {
        return Ok(None);
    }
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
        178 => {
            need(2)?;
            allocate(ctx, inst_v, fname, args).map(|id| Some(Some(id)))
        }
        179 => {
            need(13)?;
            trace_ray_inline(ctx, fname, args)?;
            Ok(Some(None))
        }
        180 => {
            need(2)?;
            let (q, _) = query(ctx, args[1], fname)?;
            let bool_ty = ctx.w.ty_bool();
            let id = ctx.w.emit_res(spv::OP_RAY_QUERY_PROCEED_KHR, bool_ty, &[q]);
            Ok(Some(Some(id)))
        }
        181 => {
            need(2)?;
            let (q, _) = query(ctx, args[1], fname)?;
            ctx.w.emit_void(spv::OP_RAY_QUERY_TERMINATE_KHR, &[q]);
            Ok(Some(None))
        }
        182 => {
            need(2)?;
            let (q, _) = query(ctx, args[1], fname)?;
            ctx.w
                .emit_void(spv::OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[q]);
            Ok(Some(None))
        }
        _ => {
            if let Some((op, rt, which)) = scalar_getter(opcode) {
                need(2)?;
                let (q, _) = query(ctx, args[1], fname)?;
                let ty = match rt {
                    Rt::U32 => ctx.w.ty_u32(),
                    Rt::F32 => ctx.w.ty_f32(),
                    Rt::Bool => ctx.w.ty_bool(),
                };
                let id = getter(ctx, op, ty, q, which);
                return Ok(Some(Some(id)));
            }
            if let Some((op, lanes, which)) = vector_getter(opcode) {
                need(3)?;
                let (q, _) = query(ctx, args[1], fname)?;
                let comp = const_operand(ctx, args[2], fname, "component", lanes)?;
                let f32_ty = ctx.w.ty_f32();
                let vec_ty = ctx.w.ty_vec(f32_ty, lanes);
                let v = getter(ctx, op, vec_ty, q, which);
                let id = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, f32_ty, &[v, comp]);
                return Ok(Some(Some(id)));
            }
            if let Some((op, which)) = matrix_getter(opcode) {
                need(4)?;
                let (q, _) = query(ctx, args[1], fname)?;
                let row = const_operand(ctx, args[2], fname, "row", 3)?;
                let col = const_operand(ctx, args[3], fname, "column", 4)?;
                let f32_ty = ctx.w.ty_f32();
                let col_ty = ctx.w.ty_vec(f32_ty, 3);
                // SPIR-V returns the 3x4 transform as `mat4x3` (4 columns of 3 rows): `[c][r]`.
                let mat_ty = ctx.w.ty_matrix(col_ty, 4);
                let m = getter(ctx, op, mat_ty, q, Some(which));
                let id = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, f32_ty, &[m, col, row]);
                return Ok(Some(Some(id)));
            }
            Ok(None)
        }
    }
}

/// `OpRayQueryGet*KHR` of query `q` (and the intersection, when the op takes one).
fn getter(ctx: &mut EmitCtx<'_>, op: u16, ty: u32, q: u32, which: Option<u32>) -> u32 {
    match which {
        Some(w) => {
            let c = ctx.w.const_u32(w);
            ctx.w.emit_res(op, ty, &[q, c])
        }
        None => ctx.w.emit_res(op, ty, &[q]),
    }
}

/// The compile-time index operand `v` (a component, row or column below `limit`).
fn const_operand(
    ctx: &EmitCtx<'_>,
    v: V,
    fname: &str,
    what: &str,
    limit: u32,
) -> Result<u32, String> {
    match ctx.const_u32_val(v) {
        Some(n) if n < limit => Ok(n),
        Some(n) => Err(format!("`{fname}`: {what} {n} is not below {limit}")),
        None => Err(format!("`{fname}`: {what} is not a constant")),
    }
}

/// The query variable of handle `v` and the flags its `RayQuery<flags>` template carries.
fn query(ctx: &EmitCtx<'_>, v: V, fname: &str) -> Result<(u32, u32), String> {
    ctx.ray_queries
        .get(&v)
        .copied()
        .ok_or_else(|| format!("`{fname}`: ray query handle {v:?} has no allocateRayQuery"))
}

/// `allocateRayQuery(constRayFlags)`: a fresh query variable. The result is a placeholder
/// (every use goes through `EmitCtx::ray_queries`).
fn allocate(ctx: &mut EmitCtx<'_>, inst_v: V, fname: &str, args: &[V]) -> Result<u32, String> {
    let flags = ctx
        .const_u32_val(args[1])
        .ok_or_else(|| format!("`{fname}`: the query's ray flags are not constant"))?;
    let rq_ty = ctx.w.ty_ray_query();
    let var = ctx.w.local_var(rq_ty);
    ctx.ray_queries.insert(inst_v, (var, flags));
    Ok(ctx.w.const_u32(0))
}

/// `TraceRayInline(query, tlas, flags, mask, origin xyz, tmin, direction xyz, tmax)`.
fn trace_ray_inline(ctx: &mut EmitCtx<'_>, fname: &str, args: &[V]) -> Result<(), String> {
    let (q, template_flags) = query(ctx, args[1], fname)?;
    let accel = load_accel(ctx, args[2], fname)?;
    let u32_ty = ctx.w.ty_u32();
    let mut flags = ctx.val(args[3])?;
    if template_flags != 0 {
        // `RayQuery<flags>`: the template's flags apply to every trace.
        let t = ctx.w.const_u32(template_flags);
        flags = ctx.w.emit_res(spv::OP_BITWISE_OR, u32_ty, &[flags, t]);
    }
    let mask = ctx.val(args[4])?;
    let f32_ty = ctx.w.ty_f32();
    let vec3 = ctx.w.ty_vec(f32_ty, 3);
    let v3 = |ctx: &mut EmitCtx<'_>, at: usize| -> Result<u32, String> {
        let (x, y, z) = (
            ctx.val(args[at])?,
            ctx.val(args[at + 1])?,
            ctx.val(args[at + 2])?,
        );
        Ok(ctx
            .w
            .emit_res(spv::OP_COMPOSITE_CONSTRUCT, vec3, &[x, y, z]))
    };
    let origin = v3(ctx, 5)?;
    let tmin = ctx.val(args[8])?;
    let direction = v3(ctx, 9)?;
    let tmax = ctx.val(args[12])?;
    ctx.w.emit_void(
        spv::OP_RAY_QUERY_INITIALIZE_KHR,
        &[q, accel, flags, mask, origin, tmin, direction, tmax],
    );
    Ok(())
}

/// The acceleration structure of handle `h`, as an SSA value.
fn load_accel(ctx: &mut EmitCtx<'_>, h: V, fname: &str) -> Result<u32, String> {
    match ctx.handles.get(&h).cloned() {
        // A root SRV: the TLAS's device address in the push block.
        Some(HandleKind::RootView {
            kind: SpirvRootViewKind::Srv,
            push_slot,
            ..
        }) => {
            let addr = ctx.load_push_u64(ctx.layout.push_base + push_slot * 8);
            let accel_ty = ctx.w.ty_accel_struct();
            Ok(ctx.w.emit_res(
                spv::OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR,
                accel_ty,
                &[addr],
            ))
        }
        // A view-heap descriptor annotated as an RT acceleration structure.
        Some(HandleKind::HeapView {
            index_spv,
            non_uniform,
            props: Some((p0, _)),
        }) if p0 & 0xFF == KIND_RT_ACCEL => {
            let accel_ty = ctx.w.ty_accel_struct();
            let var = heap_accel_var(ctx, accel_ty);
            if non_uniform {
                ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
            }
            let elem_ptr = ctx.w.ty_ptr(spv::SC_UNIFORM_CONSTANT, accel_ty);
            let ptr = ctx
                .w
                .emit_res(spv::OP_ACCESS_CHAIN, elem_ptr, &[var, index_spv]);
            let id = ctx.w.emit_res(spv::OP_LOAD, accel_ty, &[ptr]);
            if non_uniform {
                ctx.w.decorate(ptr, spv::DEC_NON_UNIFORM, &[]);
                ctx.w.decorate(id, spv::DEC_NON_UNIFORM, &[]);
            }
            Ok(id)
        }
        other => Err(format!(
            "`{fname}`: handle is not an acceleration structure (root SRV or heap kind {KIND_RT_ACCEL}): {other:?}"
        )),
    }
}

/// Declares (once) the set-0 binding-0 runtime array of acceleration structures.
fn heap_accel_var(ctx: &mut EmitCtx<'_>, accel_ty: u32) -> u32 {
    if let Some(v) = ctx.heap_accel_var {
        return v;
    }
    let w = &mut ctx.w;
    w.capability(spv::CAP_RUNTIME_DESCRIPTOR_ARRAY);
    let arr = w.ty_runtime_array(accel_ty);
    let ptr_ty = w.ty_ptr(spv::SC_UNIFORM_CONSTANT, arr);
    let var = w.global_var(ptr_ty, spv::SC_UNIFORM_CONSTANT, None);
    w.decorate(var, spv::DEC_DESCRIPTOR_SET, &[HEAP_SET]);
    w.decorate(var, spv::DEC_BINDING, &[0]);
    ctx.heap_accel_var = Some(var);
    var
}
