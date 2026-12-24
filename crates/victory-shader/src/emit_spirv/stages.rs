//! Stage setup (VS/PS/CS/GS/MS), I/O (`loadInput`/`storeOutput`), thread/group
//! IDs, barriers, Wave/Subgroup ops, Geometry/Mesh, derivatives, discard, BVH.
//!
//! Signature elements (`Shader::{inputs, outputs, prims}`) become one SPIR-V
//! `Input`/`Output` variable each (one row: scalar or vector of `cols`
//! components, `Component = col`). Elements the host links by built-in share
//! one variable per built-in (`ClipDistance`/`CullDistance` pack all their
//! elements into one array, in list order). `loadInput`/`storeOutput`/...
//! `col` operands are relative to the element's first column.

use super::EmitCtx;
use super::writer::spv;
use crate::emit::bitcode::{Const, Op, Ty, TypeDef, V};
use crate::emit::container::SigElement;
use crate::emit::shader::{Shader, flags};

/// A DXIL `ShaderKind` -> SPIR-V execution model.
pub(crate) fn execution_model(shader: &Shader) -> u32 {
    // (a mesh shader has `threads` too: test it before compute)
    if shader.pixel {
        spv::EXEC_FRAGMENT
    } else if shader.mesh.is_some() {
        spv::EXEC_MESH_EXT
    } else if shader.geometry.is_some() {
        spv::EXEC_GEOMETRY
    } else if shader.threads.is_some() {
        spv::EXEC_GL_COMPUTE
    } else {
        spv::EXEC_VERTEX
    }
}

// ---------------------------------------------------------------------------
// Stage-interface variables
// ---------------------------------------------------------------------------

/// Which signature list an element belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dir {
    In,
    Out,
    /// Mesh per-primitive outputs.
    Prim,
}

impl Dir {
    fn storage(self) -> u32 {
        match self {
            Dir::In => spv::SC_INPUT,
            Dir::Out | Dir::Prim => spv::SC_OUTPUT,
        }
    }
}

/// The scalar a variable holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scalar {
    F32,
    U32,
    Bool,
}

/// How one signature element is held by its variable.
#[derive(Clone, Copy, Debug)]
struct Elem {
    builtin: Option<u32>,
    scalar: Scalar,
    /// Vector width (1: a scalar). Unused when `array` is set.
    width: u32,
    /// `Some(n)`: an array of `n` scalars (clip/cull distances, sample mask).
    array: Option<u32>,
    /// Index of this element's first scalar in `array`.
    base: u32,
}

fn scalar_spv(ctx: &mut EmitCtx<'_>, s: Scalar) -> u32 {
    match s {
        Scalar::F32 => ctx.w.ty_f32(),
        Scalar::U32 => ctx.w.ty_u32(),
        Scalar::Bool => ctx.w.ty_bool(),
    }
}

fn scalar_of_ty(ctx: &EmitCtx<'_>, ty: Ty) -> Scalar {
    match ctx.shader.m.types.get(ty.0 as usize) {
        Some(TypeDef::Float | TypeDef::Double) => Scalar::F32,
        Some(TypeDef::Int(1)) => Scalar::Bool,
        _ => Scalar::U32,
    }
}

/// Outer array length of a variable: a geometry shader's input vertices, a
/// mesh shader's vertices or primitives.
fn outer_len(ctx: &EmitCtx<'_>, e: &SigElement, dir: Dir) -> Option<u32> {
    let s = ctx.shader;
    match dir {
        // (the primitive id is one per primitive, not per vertex)
        Dir::In => s
            .geometry
            .filter(|_| e.kind != 10)
            .map(|g| g.input_vertices()),
        Dir::Out => s.mesh.map(|m| m.max_vertices),
        Dir::Prim => s.mesh.map(|m| m.max_primitives),
    }
}

fn elem_info(ctx: &EmitCtx<'_>, list: &[SigElement], idx: usize, dir: Dir) -> Result<Elem, String> {
    let e = list
        .get(idx)
        .ok_or_else(|| format!("signature element {idx} out of range"))?;
    let (input, pixel) = (dir == Dir::In, ctx.shader.pixel);
    let width = u32::from(e.cols).clamp(1, 4);
    let b = |builtin: u32, scalar: Scalar, width: u32| Elem {
        builtin: Some(builtin),
        scalar,
        width,
        array: None,
        base: 0,
    };
    // clip/cull: one array for all the elements of the kind, in list order
    let run = |builtin: u32| {
        let mut base = 0;
        let mut total = 0;
        for (i, o) in list.iter().enumerate() {
            if o.kind == e.kind {
                if i < idx {
                    base += u32::from(o.cols);
                }
                total += u32::from(o.cols);
            }
        }
        Elem {
            builtin: Some(builtin),
            scalar: Scalar::F32,
            width: 1,
            array: Some(total.max(1)),
            base,
        }
    };
    Ok(match (input, e.kind) {
        (_, 0) | (false, 16) => Elem {
            builtin: None,
            scalar: if e.comp == 9 {
                Scalar::F32
            } else {
                Scalar::U32
            },
            width,
            array: None,
            base: 0,
        },
        (true, 1) => b(spv::BI_VERTEX_INDEX, Scalar::U32, 1),
        (true, 2) => b(spv::BI_INSTANCE_INDEX, Scalar::U32, 1),
        (true, 3) if pixel => b(spv::BI_FRAG_COORD, Scalar::F32, 4),
        (_, 3) => b(spv::BI_POSITION, Scalar::F32, 4),
        (_, 4) => b(spv::BI_LAYER, Scalar::U32, 1),
        (_, 5) => b(spv::BI_VIEWPORT_INDEX, Scalar::U32, 1),
        (_, 6) => run(spv::BI_CLIP_DISTANCE),
        (_, 7) => run(spv::BI_CULL_DISTANCE),
        (_, 10) => b(spv::BI_PRIMITIVE_ID, Scalar::U32, 1),
        (true, 12) => b(spv::BI_SAMPLE_ID, Scalar::U32, 1),
        (true, 13) => b(spv::BI_FRONT_FACING, Scalar::Bool, 1),
        (_, 14) => Elem {
            builtin: Some(spv::BI_SAMPLE_MASK),
            scalar: Scalar::U32,
            width: 1,
            array: Some(1),
            base: 0,
        },
        // DepthLE / DepthGE write the same built-in (the mode differs)
        (false, 17..=19) => b(spv::BI_FRAG_DEPTH, Scalar::F32, 1),
        (false, 20) => b(spv::BI_FRAG_STENCIL_REF_EXT, Scalar::U32, 1),
        (true, 28) => b(
            if matches!(e.interp, 4 | 5 | 7) {
                spv::BI_BARY_COORD_NO_PERSP_KHR
            } else {
                spv::BI_BARY_COORD_KHR
            },
            Scalar::F32,
            3,
        ),
        (false, 30) => b(spv::BI_CULL_PRIMITIVE_EXT, Scalar::Bool, 1),
        (_, k) => {
            return Err(format!(
                "unsupported stage {} semantic kind {k} (element `{}`)",
                if input { "input" } else { "output" },
                e.name
            ));
        }
    })
}

fn var_ty(ctx: &mut EmitCtx<'_>, el: &Elem, outer: Option<u32>) -> u32 {
    let s = scalar_spv(ctx, el.scalar);
    let mut t = if let Some(n) = el.array {
        ctx.w.ty_array(s, n)
    } else if el.width > 1 {
        ctx.w.ty_vec(s, el.width)
    } else {
        s
    };
    if let Some(n) = outer {
        t = ctx.w.ty_array(t, n);
    }
    t
}

/// Capabilities / extensions a built-in variable needs.
fn builtin_requirements(ctx: &mut EmitCtx<'_>, builtin: u32) {
    let geometry = ctx.shader.geometry.is_some();
    match builtin {
        spv::BI_CLIP_DISTANCE => ctx.w.capability(spv::CAP_CLIP_DISTANCE),
        spv::BI_CULL_DISTANCE => ctx.w.capability(spv::CAP_CULL_DISTANCE),
        spv::BI_LAYER if !geometry => ctx.w.capability(spv::CAP_SHADER_LAYER),
        spv::BI_VIEWPORT_INDEX if geometry => ctx.w.capability(spv::CAP_MULTI_VIEWPORT),
        spv::BI_VIEWPORT_INDEX => ctx.w.capability(spv::CAP_SHADER_VIEWPORT_INDEX),
        // (a fragment shader reads it by the geometry capability)
        spv::BI_PRIMITIVE_ID if ctx.shader.pixel => ctx.w.capability(spv::CAP_GEOMETRY),
        spv::BI_SAMPLE_ID => ctx.w.capability(spv::CAP_SAMPLE_RATE_SHADING),
        spv::BI_BASE_VERTEX | spv::BI_BASE_INSTANCE => ctx.w.capability(spv::CAP_DRAW_PARAMETERS),
        spv::BI_BARY_COORD_KHR | spv::BI_BARY_COORD_NO_PERSP_KHR => {
            ctx.w.capability(spv::CAP_FRAGMENT_BARYCENTRIC_KHR);
            ctx.w.extension("SPV_KHR_fragment_shader_barycentric");
        }
        spv::BI_FRAG_STENCIL_REF_EXT => {
            ctx.w.capability(spv::CAP_STENCIL_EXPORT_EXT);
            ctx.w.extension("SPV_EXT_shader_stencil_export");
        }
        spv::BI_SUBGROUP_SIZE | spv::BI_SUBGROUP_LOCAL_INVOCATION_ID => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM)
        }
        _ => {}
    }
}

/// Interpolation decorations of a `kind 0` element (DXIL interpolation mode).
fn decorate_interp(ctx: &mut EmitCtx<'_>, var: u32, interp: u8, scalar: Scalar, sample_ok: bool) {
    let (mut flat, mut nop, centroid, sample) = match interp {
        1 => (true, false, false, false),
        3 => (false, false, true, false),
        4 => (false, true, false, false),
        5 => (false, true, true, false),
        6 => (false, false, false, true),
        7 => (false, true, false, true),
        _ => (false, false, false, false),
    };
    // An integer fragment input must be Flat.
    flat |= scalar != Scalar::F32;
    if flat {
        nop = false;
        ctx.w.decorate(var, spv::DEC_FLAT, &[]);
    }
    if nop {
        ctx.w.decorate(var, spv::DEC_NO_PERSPECTIVE, &[]);
    }
    if !flat && centroid {
        ctx.w.decorate(var, spv::DEC_CENTROID, &[]);
    }
    if !flat && sample && sample_ok {
        ctx.w.capability(spv::CAP_SAMPLE_RATE_SHADING);
        ctx.w.decorate(var, spv::DEC_SAMPLE, &[]);
    }
}

/// Declares a built-in variable (cached by `(storage, builtin)`).
fn new_builtin_var(
    ctx: &mut EmitCtx<'_>,
    sc: u32,
    builtin: u32,
    el: &Elem,
    outer: Option<u32>,
    per_primitive: bool,
) -> u32 {
    if let Some(&v) = ctx.builtin_vars.get(&(sc, builtin)) {
        return v;
    }
    let ty = var_ty(ctx, el, outer);
    let ptr = ctx.w.ty_ptr(sc, ty);
    let var = ctx.w.global_var(ptr, sc, None);
    ctx.w.add_interface(var);
    ctx.w.decorate(var, spv::DEC_BUILTIN, &[builtin]);
    // `dxil-spirv` option 19 (Invariant Position): the depth prepass and the
    // main pass must compute the same clip position bit for bit.
    if sc == spv::SC_OUTPUT && builtin == spv::BI_POSITION {
        ctx.w.decorate(var, spv::DEC_INVARIANT, &[]);
    }
    // Vulkan: an integer fragment input is Flat, built-ins too.
    if sc == spv::SC_INPUT && ctx.shader.pixel && el.scalar == Scalar::U32 {
        ctx.w.decorate(var, spv::DEC_FLAT, &[]);
    }
    if per_primitive {
        ctx.w.decorate(var, spv::DEC_PER_PRIMITIVE_EXT, &[]);
    }
    builtin_requirements(ctx, builtin);
    ctx.builtin_vars.insert((sc, builtin), var);
    var
}

/// A lazily made `Input` built-in of `width` u32/f32 lanes (thread ids, ...).
fn builtin_input(
    ctx: &mut EmitCtx<'_>,
    builtin: u32,
    scalar: Scalar,
    width: u32,
    array: Option<u32>,
) -> u32 {
    let el = Elem {
        builtin: Some(builtin),
        scalar,
        width,
        array,
        base: 0,
    };
    new_builtin_var(ctx, spv::SC_INPUT, builtin, &el, None, false)
}

fn declare_elem(ctx: &mut EmitCtx<'_>, idx: usize, dir: Dir) -> Result<(), String> {
    let shader = ctx.shader;
    let list: &[SigElement] = match dir {
        Dir::In => &shader.inputs,
        Dir::Out => &shader.outputs,
        Dir::Prim => &shader.prims,
    };
    let e = &list[idx];
    let sc = dir.storage();
    let info = elem_info(ctx, list, idx, dir)?;
    // (an input read by `attributeAtVertex`: one value per vertex)
    let per_vertex = dir == Dir::In && ctx.per_vertex_inputs.contains(&(idx as u32));
    let outer = if per_vertex {
        Some(3)
    } else {
        outer_len(ctx, e, dir)
    };
    let per_primitive = dir == Dir::Prim;

    let var = if let Some(builtin) = info.builtin {
        // (a second element of a shared built-in reuses its variable)
        new_builtin_var(ctx, sc, builtin, &info, outer, per_primitive)
    } else {
        let ty = var_ty(ctx, &info, outer);
        let ptr = ctx.w.ty_ptr(sc, ty);
        let var = ctx.w.global_var(ptr, sc, None);
        ctx.w.add_interface(var);
        let location = if e.kind == 16 {
            e.index
        } else {
            e.row.unwrap_or(0)
        };
        ctx.w.decorate(var, spv::DEC_LOCATION, &[location]);
        if e.col != 0 {
            ctx.w.decorate(var, spv::DEC_COMPONENT, &[u32::from(e.col)]);
        }
        if per_vertex {
            // PerVertexKHR excludes Flat / NoPerspective / Centroid / Sample.
            ctx.w.capability(spv::CAP_FRAGMENT_BARYCENTRIC_KHR);
            ctx.w.extension("SPV_KHR_fragment_shader_barycentric");
            ctx.w.decorate(var, spv::DEC_PER_VERTEX_KHR, &[]);
        } else if e.kind == 0 {
            match dir {
                Dir::In if shader.pixel => decorate_interp(ctx, var, e.interp, info.scalar, true),
                // (the producer's decorations match the consumer's)
                Dir::Out if shader.mesh.is_none() && !shader.pixel => {
                    decorate_interp(ctx, var, e.interp, info.scalar, false)
                }
                _ => {}
            }
        }
        if per_primitive {
            ctx.w.decorate(var, spv::DEC_PER_PRIMITIVE_EXT, &[]);
        }
        var
    };
    match dir {
        Dir::In => ctx.input_vars.insert(idx as u32, var),
        Dir::Out => ctx.output_vars.insert(idx as u32, var),
        Dir::Prim => ctx.prim_output_vars.insert(idx as u32, var),
    };
    Ok(())
}

pub(crate) fn setup_stage(ctx: &mut EmitCtx<'_>) -> Result<(), String> {
    let shader = ctx.shader;
    match execution_model(shader) {
        spv::EXEC_FRAGMENT => {
            ctx.w.exec_mode(spv::MODE_ORIGIN_UPPER_LEFT, &[]);
            let kinds = |k: std::ops::RangeInclusive<u8>| {
                shader.outputs.iter().any(|e| k.contains(&e.kind))
            };
            if kinds(17..=19) {
                ctx.w.exec_mode(spv::MODE_DEPTH_REPLACING, &[]);
                // DepthLE / DepthGE promise a direction.
                if shader
                    .outputs
                    .iter()
                    .all(|e| !(17..=19).contains(&e.kind) || e.kind == 18)
                {
                    ctx.w.exec_mode(spv::MODE_DEPTH_LESS, &[]);
                } else if shader
                    .outputs
                    .iter()
                    .all(|e| !(17..=19).contains(&e.kind) || e.kind == 19)
                {
                    ctx.w.exec_mode(spv::MODE_DEPTH_GREATER, &[]);
                }
            }
            // The console's early depth test (`emit::early_depth`, vk Bug 2): DXIL's
            // ForceEarlyDepthStencil. The rule never gives it to a program that writes depth
            // or stencil; the check here keeps `EarlyFragmentTests` off a module with
            // `DepthReplacing` (or a stencil export) whatever sets the flag.
            if shader.flags & flags::EARLY_DEPTH_STENCIL != 0 && !kinds(17..=20) {
                ctx.w.exec_mode(spv::MODE_EARLY_FRAGMENT_TESTS, &[]);
            }
        }
        spv::EXEC_GL_COMPUTE => {
            let [x, y, z] = shader
                .threads
                .ok_or("compute shader without a thread-group size")?;
            ctx.w.exec_mode(spv::MODE_LOCAL_SIZE, &[x, y, z]);
            // M0 (NVIDIA 621.40): subgroup size 32 is requested at Vulkan
            // pipeline creation (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`),
            // not via SPIR-V `ExecutionMode SubgroupSize` (which is Kernel-only).
            let _ = (shader.wave_size, shader.flags & flags::WAVE_OPS);
            if shader.quad_derivatives {
                ctx.w.capability(spv::CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_NV);
                // AMD (12-16): the KHR name on a non-NVIDIA host (same
                // capability and mode numbers); NVIDIA's words unchanged.
                ctx.w.extension(if crate::emit::host_khr_derivatives() {
                    "SPV_KHR_compute_shader_derivatives"
                } else {
                    "SPV_NV_compute_shader_derivatives"
                });
                ctx.w.exec_mode(spv::MODE_DERIVATIVE_GROUP_QUADS_NV, &[]);
            }
        }
        spv::EXEC_MESH_EXT => {
            // (never compute derivatives here, `quad_derivatives` or not)
            let mesh = shader.mesh.ok_or("mesh shader without its declaration")?;
            let [x, y, z] = shader
                .threads
                .ok_or("mesh shader without a thread-group size")?;
            ctx.w.capability(spv::CAP_MESH_SHADING_EXT);
            ctx.w.extension("SPV_EXT_mesh_shader");
            ctx.w.exec_mode(spv::MODE_LOCAL_SIZE, &[x, y, z]);
            ctx.w
                .exec_mode(spv::MODE_OUTPUT_VERTICES, &[mesh.max_vertices]);
            ctx.w
                .exec_mode(spv::MODE_OUTPUT_PRIMITIVES_EXT, &[mesh.max_primitives]);
            ctx.w.exec_mode(
                if mesh.topology == 1 {
                    spv::MODE_OUTPUT_LINES_EXT
                } else {
                    spv::MODE_OUTPUT_TRIANGLES_EXT
                },
                &[],
            );
        }
        spv::EXEC_GEOMETRY => {
            let g = shader
                .geometry
                .ok_or("geometry shader without its declaration")?;
            ctx.w.capability(spv::CAP_GEOMETRY);
            ctx.w
                .exec_mode(spv::MODE_INVOCATIONS, &[g.instances.max(1)]);
            ctx.w.exec_mode(
                match g.input {
                    1 => spv::MODE_INPUT_POINTS,
                    2 => spv::MODE_INPUT_LINES,
                    6 => spv::MODE_INPUT_LINES_ADJACENCY,
                    7 => spv::MODE_INPUT_TRIANGLES_ADJACENCY,
                    _ => spv::MODE_TRIANGLES,
                },
                &[],
            );
            ctx.w.exec_mode(
                match g.topology {
                    1 => spv::MODE_OUTPUT_POINTS,
                    3 => spv::MODE_OUTPUT_LINE_STRIP,
                    _ => spv::MODE_OUTPUT_TRIANGLE_STRIP,
                },
                &[],
            );
            ctx.w
                .exec_mode(spv::MODE_OUTPUT_VERTICES, &[g.max_vertices]);
        }
        _ => {}
    }

    // Pixel inputs read with `attributeAtVertex` (opcode 137).
    if shader.pixel {
        for inst in &shader.m.insts {
            let Op::Call(f, args) = &inst.op else {
                continue;
            };
            let Some(func) = shader.m.funcs.get(*f as usize) else {
                continue;
            };
            if !func.name.starts_with("dx.op.attributeAtVertex") {
                continue;
            }
            if let Some(id) = args.get(1).and_then(|&v| ctx.const_u32_val(v)) {
                let plain = shader.inputs.get(id as usize).is_some_and(|e| e.kind == 0);
                if plain {
                    ctx.per_vertex_inputs.insert(id);
                }
            }
        }
    }
    for i in 0..shader.inputs.len() {
        declare_elem(ctx, i, Dir::In)?;
    }
    for i in 0..shader.outputs.len() {
        declare_elem(ctx, i, Dir::Out)?;
    }
    for i in 0..shader.prims.len() {
        declare_elem(ctx, i, Dir::Prim)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Value helpers
// ---------------------------------------------------------------------------

/// `id` of scalar kind `from` as scalar kind `to` (bit casts between f32 and
/// u32; a bool is `true_word` or 0).
fn convert(ctx: &mut EmitCtx<'_>, id: u32, from: Scalar, to: Scalar, true_word: u32) -> u32 {
    if from == to {
        return id;
    }
    let (u, f, b) = (ctx.w.ty_u32(), ctx.w.ty_f32(), ctx.w.ty_bool());
    match (from, to) {
        (Scalar::F32, Scalar::U32) => ctx.w.emit_res(spv::OP_BITCAST, u, &[id]),
        (Scalar::U32, Scalar::F32) => ctx.w.emit_res(spv::OP_BITCAST, f, &[id]),
        (Scalar::Bool, Scalar::U32) => {
            let (t, z) = (ctx.w.const_u32(true_word), ctx.w.const_u32(0));
            ctx.w.emit_res(spv::OP_SELECT, u, &[id, t, z])
        }
        (Scalar::U32, Scalar::Bool) => {
            let z = ctx.w.const_u32(0);
            ctx.w.emit_res(spv::OP_I_NOT_EQUAL, b, &[id, z])
        }
        (Scalar::Bool, Scalar::F32) => {
            let w = convert(ctx, id, Scalar::Bool, Scalar::U32, true_word);
            ctx.w.emit_res(spv::OP_BITCAST, f, &[w])
        }
        (Scalar::F32, Scalar::Bool) => {
            let w = ctx.w.emit_res(spv::OP_BITCAST, u, &[id]);
            let z = ctx.w.const_u32(0);
            ctx.w.emit_res(spv::OP_I_NOT_EQUAL, b, &[w, z])
        }
        _ => id,
    }
}

/// A constant operand (`i8`/`i32` constants are read, not materialized).
fn const_arg(ctx: &EmitCtx<'_>, args: &[V], i: usize, what: &str) -> Result<u32, String> {
    let v = *args
        .get(i)
        .ok_or_else(|| format!("dx.op missing {what} operand"))?;
    ctx.const_u32_val(v)
        .ok_or_else(|| format!("dx.op {what} operand must be a constant"))
}

fn arg_id(ctx: &mut EmitCtx<'_>, args: &[V], i: usize, what: &str) -> Result<u32, String> {
    let v = *args
        .get(i)
        .ok_or_else(|| format!("dx.op missing {what} operand"))?;
    ctx.val(v)
}

fn is_true_const(ctx: &EmitCtx<'_>, v: V) -> Option<bool> {
    if let V::Const(i) = v {
        if let Const::Int(n) = ctx.shader.m.consts[i as usize].1 {
            return Some(n != 0);
        }
    }
    None
}

/// Pointer to scalar component `c` (relative to the element's first column)
/// of signature element `id`; `outer` is the vertex/primitive index.
fn elem_ptr(
    ctx: &mut EmitCtx<'_>,
    dir: Dir,
    id: u32,
    c: u32,
    outer: Option<u32>,
) -> Result<(u32, Elem), String> {
    let shader = ctx.shader;
    let (list, var): (&[SigElement], Option<u32>) = match dir {
        Dir::In => (&shader.inputs, ctx.input_vars.get(&id).copied()),
        Dir::Out => (&shader.outputs, ctx.output_vars.get(&id).copied()),
        Dir::Prim => (&shader.prims, ctx.prim_output_vars.get(&id).copied()),
    };
    let var = var.ok_or_else(|| format!("signature element {id} ({dir:?}) has no variable"))?;
    let info = elem_info(ctx, list, id as usize, dir)?;
    let mut chain = Vec::with_capacity(3);
    chain.push(var);
    if dir == Dir::In && ctx.per_vertex_inputs.contains(&id) {
        // (a plain `loadInput` / `eval*` reads the provoking vertex, 0)
        let v = match outer {
            Some(v) => v,
            None => ctx.w.const_u32(0),
        };
        chain.push(v);
    } else if outer_len(ctx, &list[id as usize], dir).is_some() {
        chain.push(outer.ok_or("per-vertex/primitive access without its index")?);
    }
    if info.array.is_some() {
        chain.push(ctx.w.const_u32(info.base + c));
    } else if info.width > 1 {
        if c >= info.width {
            return Err(format!(
                "component {c} of element {id} past its {} columns",
                info.width
            ));
        }
        chain.push(ctx.w.const_u32(c));
    }
    if chain.len() == 1 {
        return Ok((var, info));
    }
    let sty = scalar_spv(ctx, info.scalar);
    let pty = ctx.w.ty_ptr(dir.storage(), sty);
    let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, pty, &chain);
    Ok((ptr, info))
}

/// Whether `info` is the `SV_InstanceID` input (`InstanceIndex`).
fn dir_is_instance_id(info: &Elem) -> bool {
    info.builtin == Some(spv::BI_INSTANCE_INDEX)
}

fn load_input(ctx: &mut EmitCtx<'_>, ret_ty: Ty, args: &[V]) -> Result<Option<u32>, String> {
    let id = const_arg(ctx, args, 1, "loadInput element")?;
    let c = const_arg(ctx, args, 3, "loadInput column")?;
    let outer = match args.get(4) {
        Some(&v) if ctx.shader.geometry.is_some() => Some(ctx.val(v)?),
        _ => None,
    };
    let (ptr, info) = elem_ptr(ctx, Dir::In, id, c, outer)?;
    let sty = scalar_spv(ctx, info.scalar);
    let mut loaded = ctx.w.emit_res(spv::OP_LOAD, sty, &[ptr]);
    if info.builtin == Some(spv::BI_VERTEX_INDEX) {
        // D3D12 `SV_VertexID` excludes `StartVertexLocation`/`BaseVertexLocation`;
        // Vulkan's `VertexIndex` includes `BaseVertex`.
        let base_var = builtin_input(ctx, spv::BI_BASE_VERTEX, Scalar::U32, 1, None);
        let u32_ty = scalar_spv(ctx, Scalar::U32);
        let base = ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[base_var]);
        loaded = ctx.w.emit_res(spv::OP_I_SUB, u32_ty, &[loaded, base]);
    } else if dir_is_instance_id(&info) {
        // D3D12 `SV_InstanceID` excludes `StartInstanceLocation`; Vulkan's
        // `InstanceIndex` includes `firstInstance`.
        let base_var = builtin_input(ctx, spv::BI_BASE_INSTANCE, Scalar::U32, 1, None);
        let u32_ty = scalar_spv(ctx, Scalar::U32);
        let base = ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[base_var]);
        loaded = ctx.w.emit_res(spv::OP_I_SUB, u32_ty, &[loaded, base]);
    } else if info.builtin == Some(spv::BI_FRAG_COORD) && c == 3 {
        // Vulkan's `FragCoord.w` is `1/w`, whereas DXIL's pixel `SV_Position.w` is `w`.
        let f32_ty = scalar_spv(ctx, Scalar::F32);
        let one = ctx.w.const_f32(1.0f32.to_bits());
        loaded = ctx.w.emit_res(spv::OP_F_DIV, f32_ty, &[one, loaded]);
    }
    let to = scalar_of_ty(ctx, ret_ty);
    // (front-facing as an integer is D3D's all ones)
    Ok(Some(convert(ctx, loaded, info.scalar, to, u32::MAX)))
}

/// `dx.op.attributeAtVertex` `[137, elem, row, col, vertex]`: the input's
/// value at vertex `vertex` (`PerVertexKHR` array, indexed by the vertex).
fn attribute_at_vertex(ctx: &mut EmitCtx<'_>, ret_ty: Ty, args: &[V]) -> Result<u32, String> {
    let id = const_arg(ctx, args, 1, "attributeAtVertex element")?;
    let c = const_arg(ctx, args, 3, "attributeAtVertex column")?;
    if !ctx.per_vertex_inputs.contains(&id) {
        return Err(format!(
            "attributeAtVertex of element {id}, not a per-vertex input"
        ));
    }
    let vertex = *args.get(4).ok_or("attributeAtVertex without a vertex")?;
    let vertex = match ctx.const_u32_val(vertex) {
        Some(k) => ctx.w.const_u32(k),
        None => ctx.val(vertex)?,
    };
    let (ptr, info) = elem_ptr(ctx, Dir::In, id, c, Some(vertex))?;
    let sty = scalar_spv(ctx, info.scalar);
    let loaded = ctx.w.emit_res(spv::OP_LOAD, sty, &[ptr]);
    let to = scalar_of_ty(ctx, ret_ty);
    Ok(convert(ctx, loaded, info.scalar, to, u32::MAX))
}

fn store_output(ctx: &mut EmitCtx<'_>, dir: Dir, args: &[V]) -> Result<(), String> {
    let id = const_arg(ctx, args, 1, "store element")?;
    let c = const_arg(ctx, args, 3, "store column")?;
    let value = *args.get(4).ok_or("store without a value")?;
    let outer = if ctx.shader.mesh.is_some() {
        Some(arg_id(ctx, args, 5, "store vertex/primitive index")?)
    } else {
        None
    };
    let (ptr, info) = elem_ptr(ctx, dir, id, c, outer)?;
    let from = scalar_of_ty(ctx, ctx.val_ty(value));
    let x = ctx.val(value)?;
    let x = convert(ctx, x, from, info.scalar, 1);
    ctx.w.emit_void(spv::OP_STORE, &[ptr, x]);
    Ok(())
}

// ---------------------------------------------------------------------------
// dx.op lowering
// ---------------------------------------------------------------------------

/// `Ok(None)`: not a stage op; `Ok(Some(None))`: emitted, no result;
/// `Ok(Some(Some(id)))`: emitted with result `id`.
pub(crate) fn try_emit_dx_op(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<Option<u32>>, String> {
    let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
    let res = |id: u32| Ok(Some(Some(id)));
    let done = Ok(Some(None));
    match opcode {
        4 if fname.starts_with("loadInput") => Ok(Some(load_input(ctx, ret_ty, args)?)),
        137 if fname.starts_with("attributeAtVertex") => {
            res(attribute_at_vertex(ctx, ret_ty, args)?)
        }
        5 if fname.starts_with("storeOutput") => {
            store_output(ctx, Dir::Out, args)?;
            done
        }
        171 if fname.starts_with("storeVertexOutput") => {
            store_output(ctx, Dir::Out, args)?;
            done
        }
        172 if fname.starts_with("storePrimitiveOutput") => {
            store_output(ctx, Dir::Prim, args)?;
            done
        }
        168 if fname.starts_with("setMeshOutputCounts") => {
            let v = arg_id(ctx, args, 1, "vertex count")?;
            let p = arg_id(ctx, args, 2, "primitive count")?;
            ctx.w.emit_void(spv::OP_SET_MESH_OUTPUTS_EXT, &[v, p]);
            done
        }
        169 if fname.starts_with("emitIndices") => {
            emit_indices(ctx, args)?;
            done
        }
        80 if fname.starts_with("barrier") => {
            barrier(ctx, args)?;
            done
        }
        82 if fname.starts_with("discard") => {
            discard(ctx, args)?;
            done
        }
        83..=86 => {
            let op = match opcode {
                83 => spv::OP_DPDX_COARSE,
                84 => spv::OP_DPDY_COARSE,
                85 => spv::OP_DPDX_FINE,
                _ => spv::OP_DPDY_FINE,
            };
            ctx.w.capability(spv::CAP_DERIVATIVE_CONTROL);
            let (t, x) = (
                ctx.spv_ty(ret_ty)?,
                arg_id(ctx, args, 1, "derivative value")?,
            );
            res(ctx.w.emit_res(op, t, &[x]))
        }
        87..=89 => res(eval(ctx, opcode, args)?),
        91 if fname.starts_with("sampleIndex") => {
            let var = builtin_input(ctx, spv::BI_SAMPLE_ID, Scalar::U32, 1, None);
            let u = ctx.w.ty_u32();
            res(ctx.w.emit_res(spv::OP_LOAD, u, &[var]))
        }
        92 if fname.starts_with("coverage") => {
            let var = builtin_input(ctx, spv::BI_SAMPLE_MASK, Scalar::U32, 1, Some(1));
            let (u, z) = (ctx.w.ty_u32(), ctx.w.const_u32(0));
            let pty = ctx.w.ty_ptr(spv::SC_INPUT, u);
            let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, pty, &[var, z]);
            res(ctx.w.emit_res(spv::OP_LOAD, u, &[ptr]))
        }
        93..=95 => {
            let builtin = match opcode {
                93 => spv::BI_GLOBAL_INVOCATION_ID,
                94 => spv::BI_WORKGROUP_ID,
                _ => spv::BI_LOCAL_INVOCATION_ID,
            };
            let var = builtin_input(ctx, builtin, Scalar::U32, 3, None);
            let u = ctx.w.ty_u32();
            let idx = match ctx.const_u32_val(*args.get(1).ok_or("thread id without a component")?)
            {
                Some(c) => ctx.w.const_u32(c),
                None => arg_id(ctx, args, 1, "thread id component")?,
            };
            let pty = ctx.w.ty_ptr(spv::SC_INPUT, u);
            let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, pty, &[var, idx]);
            res(ctx.w.emit_res(spv::OP_LOAD, u, &[ptr]))
        }
        96 if fname.starts_with("flattenedThreadIdInGroup") => {
            let var = builtin_input(ctx, spv::BI_LOCAL_INVOCATION_INDEX, Scalar::U32, 1, None);
            let u = ctx.w.ty_u32();
            res(ctx.w.emit_res(spv::OP_LOAD, u, &[var]))
        }
        97..=99
            if fname.starts_with("emitStream")
                || fname.starts_with("cutStream")
                || fname.starts_with("emitThenCutStream") =>
        {
            gs_stream(ctx, opcode, args)?;
            done
        }
        // (`100` is `GSInstanceID` in DXIL and in `lower/geometry.rs`)
        100 | 109 if fname.starts_with("gsInstanceID") => {
            let var = builtin_input(ctx, spv::BI_INVOCATION_ID, Scalar::U32, 1, None);
            let u = ctx.w.ty_u32();
            res(ctx.w.emit_res(spv::OP_LOAD, u, &[var]))
        }
        108 if fname.starts_with("primitiveID") => {
            let var = builtin_input(ctx, spv::BI_PRIMITIVE_ID, Scalar::U32, 1, None);
            let u = ctx.w.ty_u32();
            res(ctx.w.emit_res(spv::OP_LOAD, u, &[var]))
        }
        // (`221` is `IsHelperLane` in DXIL; `135` is `WaveAllBitCount`)
        135 if fname.starts_with("isHelperLane") => helper_lane(ctx),
        221 => helper_lane(ctx),
        110..=123 | 135 | 136 => Ok(Some(Some(wave_op(ctx, fname, opcode, ret_ty, args)?))),
        _ => Ok(None),
    }
}

fn helper_lane(ctx: &mut EmitCtx<'_>) -> Result<Option<Option<u32>>, String> {
    ctx.w.capability(spv::CAP_DEMOTE_TO_HELPER_INVOCATION);
    let b = ctx.w.ty_bool();
    Ok(Some(Some(ctx.w.emit_res(
        spv::OP_IS_HELPER_INVOCATION_EXT,
        b,
        &[],
    ))))
}

/// `dx.op.barrier(mode)`: bit 0 sync thread group, 1 UAV fence (global),
/// 2 UAV fence (group), 3 group-shared fence.
fn barrier(ctx: &mut EmitCtx<'_>, args: &[V]) -> Result<(), String> {
    let mode = const_arg(ctx, args, 1, "barrier mode")?;
    if mode & 16 != 0 {
        // The lanes of the wave that are here (`emit/bitcode/barriers.rs`, `SYNC_WAVE`).
        let wave = ctx.w.const_u32(spv::SCOPE_SUBGROUP);
        let sem = spv::MEM_SEM_WORKGROUP_MEMORY | spv::MEM_SEM_ACQUIRE_RELEASE;
        let sem = ctx.w.const_u32(sem);
        ctx.w.emit_void(spv::OP_CONTROL_BARRIER, &[wave, wave, sem]);
        return Ok(());
    }
    let mut scope = spv::SCOPE_WORKGROUP;
    let mut sem = 0;
    if mode & 2 != 0 {
        scope = spv::SCOPE_DEVICE;
        sem |= spv::MEM_SEM_UNIFORM_MEMORY | spv::MEM_SEM_IMAGE_MEMORY;
    }
    if mode & 4 != 0 {
        sem |= spv::MEM_SEM_UNIFORM_MEMORY | spv::MEM_SEM_IMAGE_MEMORY;
    }
    if mode & 8 != 0 {
        sem |= spv::MEM_SEM_WORKGROUP_MEMORY;
    }
    if sem != 0 {
        sem |= spv::MEM_SEM_ACQUIRE_RELEASE;
    }
    let (sc, sm) = (ctx.w.const_u32(scope), ctx.w.const_u32(sem));
    if mode & 1 != 0 {
        let exec = ctx.w.const_u32(spv::SCOPE_WORKGROUP);
        ctx.w.emit_void(spv::OP_CONTROL_BARRIER, &[exec, sc, sm]);
    } else if sem != 0 {
        ctx.w.emit_void(spv::OP_MEMORY_BARRIER, &[sc, sm]);
    }
    Ok(())
}

/// `dx.op.discard(cond)` -> `OpDemoteToHelperInvocation`.
///
/// A constant condition needs no control flow. Otherwise this opens
/// `then`/`merge` blocks: the code that follows (and the block's terminator)
/// then sits in the fresh merge block.
fn discard(ctx: &mut EmitCtx<'_>, args: &[V]) -> Result<(), String> {
    let cond = *args.get(1).ok_or("discard without a condition")?;
    ctx.w.capability(spv::CAP_DEMOTE_TO_HELPER_INVOCATION);
    match is_true_const(ctx, cond) {
        Some(true) => ctx.w.emit_void(spv::OP_DEMOTE_TO_HELPER_INVOCATION, &[]),
        Some(false) => {}
        None => {
            let c = ctx.val(cond)?;
            let (then, merge) = (ctx.w.alloc_id(), ctx.w.alloc_id());
            ctx.w.emit_void(spv::OP_SELECTION_MERGE, &[merge, 0]);
            ctx.w
                .emit_void(spv::OP_BRANCH_CONDITIONAL, &[c, then, merge]);
            ctx.w.label(then);
            ctx.w.emit_void(spv::OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
            ctx.w.emit_void(spv::OP_BRANCH, &[merge]);
            ctx.w.label(merge);
            ctx.cur_label = merge;
        }
    }
    Ok(())
}

/// `87 evalSnapped`, `88 evalSampleIndex`, `89 evalCentroid`.
fn eval(ctx: &mut EmitCtx<'_>, opcode: u32, args: &[V]) -> Result<u32, String> {
    let id = const_arg(ctx, args, 1, "eval element")?;
    let c = const_arg(ctx, args, 3, "eval column")?;
    let (ptr, _) = elem_ptr(ctx, Dir::In, id, c, None)?;
    ctx.w.capability(spv::CAP_INTERPOLATION_FUNCTION);
    let f = ctx.w.ty_f32();
    Ok(match opcode {
        87 => {
            // The offsets are 4-bit signed, in 1/16 pixel.
            let (zero, four) = (ctx.w.const_u32(0), ctx.w.const_u32(4));
            let sixteenth = ctx.w.const_f32(0x3D80_0000);
            let mut xy = [0u32; 2];
            for (k, slot) in xy.iter_mut().enumerate() {
                let raw = arg_id(ctx, args, 4 + k, "eval offset")?;
                let u = ctx.w.ty_u32();
                let ext = ctx
                    .w
                    .emit_res(spv::OP_BIT_FIELD_S_EXTRACT, u, &[raw, zero, four]);
                let fl = ctx.w.emit_res(spv::OP_CONVERT_S_TO_F, f, &[ext]);
                *slot = ctx.w.emit_res(spv::OP_F_MUL, f, &[fl, sixteenth]);
            }
            let v2 = ctx.w.ty_vec(f, 2);
            let off = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, v2, &xy);
            ctx.w
                .glsl_op(f, spv::GLSL_INTERPOLATE_AT_OFFSET, &[ptr, off])
        }
        88 => {
            let s = arg_id(ctx, args, 4, "eval sample index")?;
            ctx.w.glsl_op(f, spv::GLSL_INTERPOLATE_AT_SAMPLE, &[ptr, s])
        }
        _ => ctx.w.glsl_op(f, spv::GLSL_INTERPOLATE_AT_CENTROID, &[ptr]),
    })
}

/// Mesh `emitIndices(prim, i0, i1, i2)`.
fn emit_indices(ctx: &mut EmitCtx<'_>, args: &[V]) -> Result<(), String> {
    let mesh = ctx.shader.mesh.ok_or("emitIndices outside a mesh shader")?;
    let lines = mesh.topology == 1;
    let (builtin, width) = if lines {
        (spv::BI_PRIMITIVE_LINE_INDICES_EXT, 2)
    } else {
        (spv::BI_PRIMITIVE_TRIANGLE_INDICES_EXT, 3)
    };
    let sc = spv::SC_OUTPUT;
    let var = match ctx.builtin_vars.get(&(sc, builtin)) {
        Some(&v) => v,
        None => {
            let el = Elem {
                builtin: Some(builtin),
                scalar: Scalar::U32,
                width,
                array: None,
                base: 0,
            };
            new_builtin_var(ctx, sc, builtin, &el, Some(mesh.max_primitives), false)
        }
    };
    let prim = arg_id(ctx, args, 1, "primitive index")?;
    let mut parts = Vec::with_capacity(3);
    for k in 0..width as usize {
        parts.push(arg_id(ctx, args, 2 + k, "primitive index vertex")?);
    }
    let u = ctx.w.ty_u32();
    let vty = ctx.w.ty_vec(u, width);
    let pty = ctx.w.ty_ptr(sc, vty);
    let ptr = ctx.w.emit_res(spv::OP_ACCESS_CHAIN, pty, &[var, prim]);
    let v = ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, vty, &parts);
    ctx.w.emit_void(spv::OP_STORE, &[ptr, v]);
    Ok(())
}

/// `97 emitStream`, `98 cutStream`, `99 emitThenCutStream`.
fn gs_stream(ctx: &mut EmitCtx<'_>, opcode: u32, args: &[V]) -> Result<(), String> {
    let stream = const_arg(ctx, args, 1, "stream")?;
    if stream != 0 {
        ctx.w.capability(spv::CAP_GEOMETRY_STREAMS);
    }
    let s = ctx.w.const_u32(stream);
    let (emit, cut) = (opcode != 98, opcode != 97);
    if emit {
        if stream == 0 {
            ctx.w.emit_void(spv::OP_EMIT_VERTEX, &[]);
        } else {
            ctx.w.emit_void(spv::OP_EMIT_STREAM_VERTEX, &[s]);
        }
    }
    if cut {
        if stream == 0 {
            ctx.w.emit_void(spv::OP_END_PRIMITIVE, &[]);
        } else {
            ctx.w.emit_void(spv::OP_END_STREAM_PRIMITIVE, &[s]);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wave / quad
// ---------------------------------------------------------------------------

fn wave_op(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<u32, String> {
    ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM);
    let scope = ctx.w.const_u32(spv::SCOPE_SUBGROUP);
    let bool_ty = ctx.w.ty_bool();
    let u = ctx.w.ty_u32();
    let float_ret = matches!(
        ctx.shader.m.types.get(ret_ty.0 as usize),
        Some(TypeDef::Float | TypeDef::Double)
    );
    match opcode {
        // WaveIsFirstLane
        110 => Ok(ctx
            .w
            .emit_res(spv::OP_GROUP_NON_UNIFORM_ELECT, bool_ty, &[scope])),
        // WaveGetLaneIndex / WaveGetLaneCount
        111 | 112 => {
            let b = if opcode == 111 {
                spv::BI_SUBGROUP_LOCAL_INVOCATION_ID
            } else {
                spv::BI_SUBGROUP_SIZE
            };
            let var = builtin_input(ctx, b, Scalar::U32, 1, None);
            Ok(ctx.w.emit_res(spv::OP_LOAD, u, &[var]))
        }
        // WaveAnyTrue / WaveAllTrue
        113 | 114 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_VOTE);
            let p = arg_id(ctx, args, 1, "predicate")?;
            let op = if opcode == 113 {
                spv::OP_GROUP_NON_UNIFORM_ANY
            } else {
                spv::OP_GROUP_NON_UNIFORM_ALL
            };
            Ok(ctx.w.emit_res(op, bool_ty, &[scope, p]))
        }
        // WaveActiveAllEqual
        115 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_VOTE);
            let x = arg_id(ctx, args, 1, "value")?;
            Ok(ctx
                .w
                .emit_res(spv::OP_GROUP_NON_UNIFORM_ALL_EQUAL, bool_ty, &[scope, x]))
        }
        // WaveActiveBallot: a four-dword struct in DXIL, a uvec4 here.
        116 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
            let p = arg_id(ctx, args, 1, "predicate")?;
            let v4 = ctx.w.ty_vec(u, 4);
            let ballot = ctx
                .w
                .emit_res(spv::OP_GROUP_NON_UNIFORM_BALLOT, v4, &[scope, p]);
            let mut lanes = [0u32; 4];
            for (i, l) in lanes.iter_mut().enumerate() {
                *l = ctx
                    .w
                    .emit_res(spv::OP_COMPOSITE_EXTRACT, u, &[ballot, i as u32]);
            }
            let st = ctx.spv_ty(ret_ty)?;
            Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, st, &lanes))
        }
        // WaveReadLaneAt: Broadcast requires a dynamically uniform lane; a
        // non-constant lane index may vary per invocation and must use Shuffle.
        117 => {
            let (t, x) = (ctx.spv_ty(ret_ty)?, arg_id(ctx, args, 1, "value")?);
            if let Some(k) = args.get(2).and_then(|&v| ctx.const_u32_val(v)) {
                ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
                let lane = ctx.w.const_u32(k);
                Ok(ctx
                    .w
                    .emit_res(spv::OP_GROUP_NON_UNIFORM_BROADCAST, t, &[scope, x, lane]))
            } else {
                ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let lane = arg_id(ctx, args, 2, "lane")?;
                Ok(ctx
                    .w
                    .emit_res(spv::OP_GROUP_NON_UNIFORM_SHUFFLE, t, &[scope, x, lane]))
            }
        }
        // WaveReadLaneFirst
        118 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
            let (t, x) = (ctx.spv_ty(ret_ty)?, arg_id(ctx, args, 1, "value")?);
            Ok(ctx
                .w
                .emit_res(spv::OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, t, &[scope, x]))
        }
        // WaveActiveOp / WavePrefixOp (value, op, signed?)
        119 | 121 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_ARITHMETIC);
            let t = ctx.spv_ty(ret_ty)?;
            let x = arg_id(ctx, args, 1, "value")?;
            let kind = const_arg(ctx, args, 2, "wave op")?;
            let unsigned = const_arg(ctx, args, 3, "wave op signedness").unwrap_or(0) != 0;
            let op = match (kind, float_ret, unsigned) {
                (0, false, _) => spv::OP_GROUP_NON_UNIFORM_I_ADD,
                (0, true, _) => spv::OP_GROUP_NON_UNIFORM_F_ADD,
                (1, false, _) => spv::OP_GROUP_NON_UNIFORM_I_MUL,
                (1, true, _) => spv::OP_GROUP_NON_UNIFORM_F_MUL,
                (2, true, _) => spv::OP_GROUP_NON_UNIFORM_F_MIN,
                (2, false, false) => spv::OP_GROUP_NON_UNIFORM_S_MIN,
                (2, false, true) => spv::OP_GROUP_NON_UNIFORM_U_MIN,
                (3, true, _) => spv::OP_GROUP_NON_UNIFORM_F_MAX,
                (3, false, false) => spv::OP_GROUP_NON_UNIFORM_S_MAX,
                (3, false, true) => spv::OP_GROUP_NON_UNIFORM_U_MAX,
                _ => return Err(format!("unsupported wave op kind {kind}")),
            };
            let group = if opcode == 119 {
                spv::GROUP_OP_REDUCE
            } else {
                spv::GROUP_OP_EXCLUSIVE_SCAN
            };
            Ok(ctx.w.emit_res(op, t, &[scope, group, x]))
        }
        // WaveActiveBit (and, or, xor)
        120 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_ARITHMETIC);
            let t = ctx.spv_ty(ret_ty)?;
            let x = arg_id(ctx, args, 1, "value")?;
            let op = match const_arg(ctx, args, 2, "wave bit op")? {
                0 => spv::OP_GROUP_NON_UNIFORM_BITWISE_AND,
                1 => spv::OP_GROUP_NON_UNIFORM_BITWISE_OR,
                2 => spv::OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                k => return Err(format!("unsupported wave bit op {k}")),
            };
            Ok(ctx.w.emit_res(op, t, &[scope, spv::GROUP_OP_REDUCE, x]))
        }
        // QuadReadLaneAt
        122 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_QUAD);
            let (t, x) = (ctx.spv_ty(ret_ty)?, arg_id(ctx, args, 1, "value")?);
            if let Some(lane) = args.get(2).and_then(|&v| ctx.const_u32_val(v)) {
                let l = ctx.w.const_u32(lane & 3);
                return Ok(ctx.w.emit_res(
                    spv::OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    t,
                    &[scope, x, l],
                ));
            }
            // A lane known at run time: shuffle within this lane's quad.
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_SHUFFLE);
            let lane = arg_id(ctx, args, 2, "lane")?;
            let id_var = builtin_input(
                ctx,
                spv::BI_SUBGROUP_LOCAL_INVOCATION_ID,
                Scalar::U32,
                1,
                None,
            );
            let me = ctx.w.emit_res(spv::OP_LOAD, u, &[id_var]);
            let (not3, three) = (ctx.w.const_u32(!3u32), ctx.w.const_u32(3));
            let quad = ctx.w.emit_res(spv::OP_BITWISE_AND, u, &[me, not3]);
            let low = ctx.w.emit_res(spv::OP_BITWISE_AND, u, &[lane, three]);
            let from = ctx.w.emit_res(spv::OP_BITWISE_OR, u, &[quad, low]);
            Ok(ctx
                .w
                .emit_res(spv::OP_GROUP_NON_UNIFORM_SHUFFLE, t, &[scope, x, from]))
        }
        // QuadOp: 0 across X, 1 across Y, 2 across the diagonal
        123 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_QUAD);
            let (t, x) = (ctx.spv_ty(ret_ty)?, arg_id(ctx, args, 1, "value")?);
            let dir = const_arg(ctx, args, 2, "quad op")?;
            if dir > 2 {
                return Err(format!("unsupported quad op {dir}"));
            }
            let d = ctx.w.const_u32(dir);
            // (`OpGroupNonUniformQuadSwap`, direction as its operand)
            Ok(ctx.w.emit_res(
                spv::OP_GROUP_NON_UNIFORM_QUAD_SWAP_HORIZONTAL,
                t,
                &[scope, x, d],
            ))
        }
        // WaveAllBitCount / WavePrefixBitCount
        135 | 136 => {
            ctx.w.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
            let p = arg_id(ctx, args, 1, "predicate")?;
            let v4 = ctx.w.ty_vec(u, 4);
            let ballot = ctx
                .w
                .emit_res(spv::OP_GROUP_NON_UNIFORM_BALLOT, v4, &[scope, p]);
            let group = if opcode == 135 {
                spv::GROUP_OP_REDUCE
            } else {
                spv::GROUP_OP_EXCLUSIVE_SCAN
            };
            Ok(ctx.w.emit_res(
                spv::OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                u,
                &[scope, group, ballot],
            ))
        }
        _ => Err(format!("unsupported wave op `{fname}` ({opcode})")),
    }
}
