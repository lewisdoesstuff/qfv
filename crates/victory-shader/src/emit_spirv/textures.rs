//! Texture and sampler `dx.op.*` lowering (sample*, textureLoad/Store/Gather*,
//! calculateLOD, getDimensions, set 0 mutable images, set 1 sampler heap).
//!
//! DXIL SM 6.6 argument layouts handled here (every list starts with the
//! constant opcode, which is `args[0]`):
//!
//! | opcode | name                   | args after the opcode                                              |
//! |--------|------------------------|--------------------------------------------------------------------|
//! | 60     | sample                 | h, s, c0..c3, o0..o2, clamp                                         |
//! | 61     | sampleBias             | h, s, c0..c3, o0..o2, bias, clamp                                   |
//! | 62     | sampleLevel            | h, s, c0..c3, o0..o2, lod                                           |
//! | 63     | sampleGrad             | h, s, c0..c3, o0..o2, ddx0..2, ddy0..2, clamp                       |
//! | 64     | sampleCmp              | h, s, c0..c3, o0..o2, cmp, clamp                                    |
//! | 65     | sampleCmpLevelZero     | h, s, c0..c3, o0..o2, cmp                                           |
//! | 66     | textureLoad            | h, mipOrSample, c0..c2, o0..o2                                      |
//! | 67     | textureStore           | h, c0..c2, v0..v3, mask                                             |
//! | 72     | getDimensions          | h, mip                                                              |
//! | 73     | textureGather          | h, s, c0..c3, o0, o1, channel                                       |
//! | 74     | textureGatherCmp       | h, s, c0..c3, o0, o1, channel, cmp                                  |
//! | 78     | atomicBinOp            | h, code, c0..c2, value                                              |
//! | 79     | atomicCompareExchange  | h, c0..c2, comparand, value                                         |
//! | 81     | calculateLOD           | h, s, c0..c2, clamped                                               |
//!
//! (`calculateLOD` is DXIL opcode 81; 75 is `Texture2DMSGetSamplePosition`.)
//!
//! Only dynamic-heap images are handled (`HandleKind::HeapView` with
//! annotateHandle props); anything else is left to `resources` (buffers, root
//! views) and reported as unsupported when it reaches the end of the dispatch.

use super::writer::{ImageTypeKey, spv};
use super::{EmitCtx, HEAP_SET, HandleKind, SAMPLER_HEAP_SET};
use crate::emit::bitcode::{Const, Ty, TypeDef, V};

// `writer::spv` has several capability / opcode values that do not match the
// SPIR-V headers (ImageBuffer, ImageMSArray, the *ArrayNonUniformIndexing
// family, OpImageTexelPointer, ...). The correct enumerants this module needs
// are defined locally so the output is valid regardless.
const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_MIN_LOD: u32 = 42;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_IMAGE_MS_ARRAY: u32 = 48;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5304;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 5305;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM: u32 = 5307;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM: u32 = 5309;
const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM: u32 = 5311;
const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM: u32 = 5312;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;

/// `ResourceProperties.word0` flag: the view is a UAV (`4098` = RWTexture2D).
const PROPS_UAV: u32 = 0x1000;

type Emitted = Result<Option<Option<u32>>, String>;

pub(crate) fn try_emit_dx_op(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<Option<u32>>, String> {
    let value = |id: u32| -> Emitted { Ok(Some(Some(id))) };
    match opcode {
        60..=65 => {
            let id = emit_sample(ctx, fname, opcode, ret_ty, args)?;
            value(id)
        }
        66 => {
            let id = emit_texture_load(ctx, fname, ret_ty, args)?;
            value(id)
        }
        67 => {
            emit_texture_store(ctx, fname, args)?;
            Ok(Some(None))
        }
        72 => match emit_get_dimensions(ctx, fname, ret_ty, args)? {
            Some(id) => value(id),
            None => Ok(None),
        },
        73 | 74 => {
            let id = emit_gather(ctx, fname, opcode, ret_ty, args)?;
            value(id)
        }
        78 | 79 => match emit_image_atomic(ctx, fname, opcode, ret_ty, args)? {
            Some(id) => value(id),
            None => Ok(None),
        },
        81 => {
            let id = emit_calculate_lod(ctx, fname, args)?;
            value(id)
        }
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn arg(fname: &str, args: &[V], i: usize) -> Result<V, String> {
    args.get(i)
        .copied()
        .ok_or_else(|| format!("dx.op `{fname}`: missing argument {i}"))
}

fn is_undef(ctx: &EmitCtx<'_>, v: V) -> bool {
    match v {
        V::Const(i) => matches!(ctx.shader.m.consts[i as usize].1, Const::Undef),
        _ => false,
    }
}

/// True for an f32 constant that is +/-0.0.
fn is_const_zero_float(ctx: &EmitCtx<'_>, v: V) -> bool {
    match v {
        V::Const(i) => matches!(
            ctx.shader.m.consts[i as usize].1,
            Const::Float(bits) if (bits as u32) & 0x7FFF_FFFF == 0
        ),
        _ => false,
    }
}

/// `v` as SPIR-V id of type `want` (32-bit scalar), bitcasting when the
/// bitcode type maps to a different SPIR-V type (f32 <-> u32 <-> i32).
fn scalar_as(ctx: &mut EmitCtx<'_>, v: V, want: u32) -> Result<u32, String> {
    let id = ctx.val(v)?;
    let t = ctx.val_ty(v);
    let have = ctx.spv_ty(t)?;
    if have == want {
        Ok(id)
    } else {
        Ok(ctx.w.emit_res(spv::OP_BITCAST, want, &[id]))
    }
}

fn id_as(ctx: &mut EmitCtx<'_>, id: u32, have: u32, want: u32) -> u32 {
    if have == want {
        id
    } else {
        ctx.w.emit_res(spv::OP_BITCAST, want, &[id])
    }
}

fn make_vec(ctx: &mut EmitCtx<'_>, elem: u32, ids: &[u32]) -> u32 {
    if ids.len() == 1 {
        ids[0]
    } else {
        let vt = ctx.w.ty_vec(elem, ids.len() as u32);
        ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, vt, ids)
    }
}

/// `n` consecutive args starting at `start` as one f32 scalar / vector.
fn float_vec(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    args: &[V],
    start: usize,
    n: usize,
) -> Result<u32, String> {
    let f32t = ctx.w.ty_f32();
    let mut ids = Vec::with_capacity(n);
    for k in 0..n {
        let v = arg(fname, args, start + k)?;
        ids.push(scalar_as(ctx, v, f32t)?);
    }
    Ok(make_vec(ctx, f32t, &ids))
}

/// `n` consecutive args starting at `start` as one u32 scalar / vector
/// (integer coordinates).
fn uint_vec(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    args: &[V],
    start: usize,
    n: usize,
) -> Result<u32, String> {
    let u32t = ctx.w.ty_u32();
    let mut ids = Vec::with_capacity(n);
    for k in 0..n {
        let v = arg(fname, args, start + k)?;
        ids.push(scalar_as(ctx, v, u32t)?);
    }
    Ok(make_vec(ctx, u32t, &ids))
}

fn extract(ctx: &mut EmitCtx<'_>, ty: u32, composite: u32, idx: u32) -> u32 {
    ctx.w
        .emit_res(spv::OP_COMPOSITE_EXTRACT, ty, &[composite, idx])
}

/// Builds a bitcode struct value (`ResRet`, `Dimensions`, ...) from scalar
/// components of SPIR-V type `comp_ty`. Fields past `comps.len()` (the
/// `ResRet` status word) are 0. Each is bitcast to the field's type.
fn pack_struct(
    ctx: &mut EmitCtx<'_>,
    ret_ty: Ty,
    comps: &[u32],
    comp_ty: u32,
) -> Result<u32, String> {
    let def = ctx
        .shader
        .m
        .types
        .get(ret_ty.0 as usize)
        .cloned()
        .ok_or_else(|| format!("invalid bitcode Ty({})", ret_ty.0))?;
    let TypeDef::Struct(_, fields) = def else {
        return Err("texture dx.op result is not a struct".to_string());
    };
    let u32t = ctx.w.ty_u32();
    let mut ids = Vec::with_capacity(fields.len());
    for (i, &f) in fields.iter().enumerate() {
        let want = ctx.spv_ty(f)?;
        let (id, have) = match comps.get(i) {
            Some(&id) => (id, comp_ty),
            None => (ctx.w.const_u32(0), u32t),
        };
        ids.push(id_as(ctx, id, have, want));
    }
    let sty = ctx.spv_ty(ret_ty)?;
    Ok(ctx.w.emit_res(spv::OP_COMPOSITE_CONSTRUCT, sty, &ids))
}

// ---------------------------------------------------------------------------
// Image / sampler resolution
// ---------------------------------------------------------------------------

/// A resolved heap image: the `OpAccessChain` pointer into the descriptor
/// array plus its decoded shape.
struct Img {
    ptr: u32,
    image_ty: u32,
    sampled_ty: u32,
    dim: u32,
    arrayed: bool,
    ms: bool,
    uav: bool,
    non_uniform: bool,
}

impl Img {
    fn is_buffer(&self) -> bool {
        self.dim == spv::DIM_BUFFER
    }
    fn is_cube(&self) -> bool {
        self.dim == spv::DIM_CUBE
    }
    /// Coordinate components the filter / size divides (not the array slice);
    /// a cube is addressed by a 3-component direction.
    fn spatial(&self) -> usize {
        match self.dim {
            spv::DIM_1D | spv::DIM_BUFFER => 1,
            spv::DIM_2D => 2,
            _ => 3,
        }
    }
    /// Total sampling / fetch coordinate components (spatial + array slice).
    fn coord_n(&self) -> usize {
        self.spatial() + usize::from(self.arrayed)
    }
    /// Components of an `OpImageQuerySize*` result.
    fn size_n(&self) -> usize {
        let base = match self.dim {
            spv::DIM_1D | spv::DIM_BUFFER => 1,
            spv::DIM_2D | spv::DIM_CUBE => 2,
            _ => 3,
        };
        base + usize::from(self.arrayed)
    }
    /// Texel offset components (none for cubes / buffers).
    fn off_n(&self) -> usize {
        if self.is_cube() || self.is_buffer() {
            0
        } else {
            self.spatial()
        }
    }
}

/// (dim, arrayed, ms) for a DXIL `ResourceKind`; `None` for non-image kinds.
fn decode_kind(kind: u32) -> Option<(u32, bool, bool)> {
    Some(match kind {
        1 => (spv::DIM_1D, false, false),
        2 => (spv::DIM_2D, false, false),
        3 => (spv::DIM_2D, false, true),
        4 => (spv::DIM_3D, false, false),
        5 => (spv::DIM_CUBE, false, false),
        6 => (spv::DIM_1D, true, false),
        7 => (spv::DIM_2D, true, false),
        8 => (spv::DIM_2D, true, true),
        9 => (spv::DIM_CUBE, true, false),
        10 => (spv::DIM_BUFFER, false, false),
        _ => return None,
    })
}

/// Sampled type from the annotateHandle component-type byte (DXIL
/// `ComponentType`: 2/4 = i16/i32, 3/5 = u16/u32, 6/7 = i64/u64 seen as u32
/// pairs, everything else float). Atomics are always integer.
fn sampled_type(ctx: &mut EmitCtx<'_>, comp: u32, atomic: bool) -> u32 {
    match comp {
        2 | 4 => ctx.w.ty_i32(),
        3 | 5..=7 => ctx.w.ty_u32(),
        _ if atomic => ctx.w.ty_u32(),
        _ => ctx.w.ty_f32(),
    }
}

/// Declares (once per image type) the set-0 binding-0 runtime array of images.
fn heap_image_var(ctx: &mut EmitCtx<'_>, key: ImageTypeKey, image_ty: u32) -> u32 {
    if let Some(&v) = ctx.heap_image_vars.get(&key) {
        return v;
    }
    let storage = key.sampled == 2;
    let w = &mut ctx.w;
    w.capability(spv::CAP_RUNTIME_DESCRIPTOR_ARRAY);
    if key.dim == spv::DIM_BUFFER {
        if storage {
            w.capability(CAP_IMAGE_BUFFER);
            w.capability(CAP_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
        } else {
            w.capability(CAP_SAMPLED_BUFFER);
            w.capability(CAP_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING);
        }
    } else if storage {
        w.capability(CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING);
        if key.dim == spv::DIM_1D {
            w.capability(CAP_IMAGE_1D);
        }
        if key.ms == 1 {
            w.capability(spv::CAP_STORAGE_IMAGE_MULTISAMPLE);
        }
    } else {
        w.capability(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING);
        if key.dim == spv::DIM_1D {
            w.capability(CAP_SAMPLED_1D);
        }
    }
    if key.dim == spv::DIM_CUBE && key.arrayed == 1 {
        w.capability(spv::CAP_IMAGE_CUBE_ARRAY);
    }
    if key.ms == 1 && key.arrayed == 1 {
        w.capability(CAP_IMAGE_MS_ARRAY);
    }
    let arr = w.ty_runtime_array(image_ty);
    let ptr_ty = w.ty_ptr(spv::SC_UNIFORM_CONSTANT, arr);
    let var = w.global_var(ptr_ty, spv::SC_UNIFORM_CONSTANT, None);
    w.decorate(var, spv::DEC_DESCRIPTOR_SET, &[HEAP_SET]);
    // r1v/r1w: typed buffers (Dim::Buffer) live at `texel_binding` (1 by default),
    // sampled/storage images at `image_binding` (2 by default, 0 if image_array is off).
    let binding = if key.dim == spv::DIM_BUFFER {
        ctx.layout.texel_binding
    } else {
        ctx.layout.image_binding
    };
    w.decorate(var, spv::DEC_BINDING, &[binding]);
    ctx.heap_image_vars.insert(key, var);
    var
}

/// Resolves `h` to a heap image view. `Ok(None)` when `h` is not a heap view
/// with a texture / typed-buffer resource kind. `force_uav` makes the type a
/// storage image regardless of the UAV bit (stores and atomics); `atomic`
/// forces an integer sampled type.
fn get_image(
    ctx: &mut EmitCtx<'_>,
    h: V,
    force_uav: bool,
    atomic: bool,
    wide: bool,
) -> Result<Option<Img>, String> {
    let Some(HandleKind::HeapView {
        index_spv,
        non_uniform,
        props: Some((p0, p1)),
    }) = ctx.handles.get(&h).cloned()
    else {
        return Ok(None);
    };
    let Some((dim, arrayed, ms)) = decode_kind(p0 & 0xFF) else {
        return Ok(None);
    };
    let uav = force_uav || p0 & PROPS_UAV != 0;
    // A 64-bit image atomic (`SPV_EXT_shader_image_int64`): the image type
    // has a 64-bit unsigned sampled type and the `R64ui` format (Vulkan
    // requires the format for a 64-bit sampled type).
    let sampled_ty = if wide {
        ctx.w.capability(spv::CAP_INT64);
        ctx.w.capability(spv::CAP_INT64_ATOMICS);
        ctx.w.capability(spv::CAP_INT64_IMAGE_EXT);
        ctx.w.extension("SPV_EXT_shader_image_int64");
        ctx.w.ty_u64()
    } else {
        sampled_type(ctx, p1 & 0xFF, atomic)
    };
    let key = ImageTypeKey {
        sampled_ty,
        dim,
        depth: 0,
        arrayed: u32::from(arrayed),
        ms: u32::from(ms),
        sampled: if uav { 2 } else { 1 },
        format: if wide {
            spv::FMT_R64UI
        } else if atomic {
            if sampled_ty == ctx.w.ty_i32() {
                spv::FMT_R32I
            } else {
                spv::FMT_R32UI
            }
        } else {
            spv::FMT_UNKNOWN
        },
    };
    let image_ty = ctx.w.ty_image(key);
    let var = heap_image_var(ctx, key, image_ty);
    if non_uniform {
        ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
        ctx.w.capability(match (dim == spv::DIM_BUFFER, uav) {
            (false, false) => CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM,
            (false, true) => CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM,
            (true, false) => CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM,
            (true, true) => CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM,
        });
    }
    let elem_ptr = ctx.w.ty_ptr(spv::SC_UNIFORM_CONSTANT, image_ty);
    let ptr = ctx
        .w
        .emit_res(spv::OP_ACCESS_CHAIN, elem_ptr, &[var, index_spv]);
    if non_uniform {
        ctx.w.decorate(ptr, spv::DEC_NON_UNIFORM, &[]);
    }
    Ok(Some(Img {
        ptr,
        image_ty,
        sampled_ty,
        dim,
        arrayed,
        ms,
        uav,
        non_uniform,
    }))
}

fn require_image(ctx: &mut EmitCtx<'_>, fname: &str, h: V, force_uav: bool) -> Result<Img, String> {
    get_image(ctx, h, force_uav, false, false)?
        .ok_or_else(|| format!("dx.op `{fname}`: handle is not a heap texture view"))
}

fn load_image(ctx: &mut EmitCtx<'_>, img: &Img) -> u32 {
    let id = ctx.w.emit_res(spv::OP_LOAD, img.image_ty, &[img.ptr]);
    if img.non_uniform {
        ctx.w.decorate(id, spv::DEC_NON_UNIFORM, &[]);
    }
    id
}

/// Declares the set-1 binding-0 sampler heap on first use.
fn sampler_heap_var(ctx: &mut EmitCtx<'_>) -> u32 {
    if let Some(v) = ctx.sampler_heap_var {
        return v;
    }
    let w = &mut ctx.w;
    w.capability(spv::CAP_RUNTIME_DESCRIPTOR_ARRAY);
    let s = w.ty_sampler();
    let arr = w.ty_runtime_array(s);
    let ptr_ty = w.ty_ptr(spv::SC_UNIFORM_CONSTANT, arr);
    let var = w.global_var(ptr_ty, spv::SC_UNIFORM_CONSTANT, None);
    w.decorate(var, spv::DEC_DESCRIPTOR_SET, &[SAMPLER_HEAP_SET]);
    w.decorate(var, spv::DEC_BINDING, &[0]);
    ctx.sampler_heap_var = Some(var);
    var
}

/// Loads the sampler for handle `s`; returns `(sampler id, non_uniform)`.
fn load_sampler(ctx: &mut EmitCtx<'_>, fname: &str, s: V) -> Result<(u32, bool), String> {
    let (index, non_uniform) = match ctx.handles.get(&s).cloned() {
        Some(HandleKind::StaticSampler { slot }) => (ctx.w.const_u32(slot), false),
        Some(HandleKind::HeapSampler {
            index_spv,
            non_uniform,
        }) => (index_spv, non_uniform),
        _ => return Err(format!("dx.op `{fname}`: handle is not a sampler")),
    };
    let var = sampler_heap_var(ctx);
    let sampler_ty = ctx.w.ty_sampler();
    let elem_ptr = ctx.w.ty_ptr(spv::SC_UNIFORM_CONSTANT, sampler_ty);
    let ptr = ctx
        .w
        .emit_res(spv::OP_ACCESS_CHAIN, elem_ptr, &[var, index]);
    let id = ctx.w.emit_res(spv::OP_LOAD, sampler_ty, &[ptr]);
    if non_uniform {
        ctx.w.capability(spv::CAP_SHADER_NON_UNIFORM);
        ctx.w.decorate(ptr, spv::DEC_NON_UNIFORM, &[]);
        ctx.w.decorate(id, spv::DEC_NON_UNIFORM, &[]);
    }
    Ok((id, non_uniform))
}

/// Loads image + sampler and combines them with `OpSampledImage`.
fn sampled_image(ctx: &mut EmitCtx<'_>, fname: &str, img: &Img, sampler: V) -> Result<u32, String> {
    let image = load_image(ctx, img);
    let (smp, smp_nu) = load_sampler(ctx, fname, sampler)?;
    let sit = ctx.w.ty_sampled_image(img.image_ty);
    let id = ctx.w.emit_res(spv::OP_SAMPLED_IMAGE, sit, &[image, smp]);
    if img.non_uniform || smp_nu {
        ctx.w.decorate(id, spv::DEC_NON_UNIFORM, &[]);
    }
    Ok(id)
}

// ---------------------------------------------------------------------------
// Image operands
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ImgOps {
    bias: Option<u32>,
    lod: Option<u32>,
    grad: Option<(u32, u32)>,
    /// `(IMG_OP_CONST_OFFSET | IMG_OP_OFFSET, id)`.
    offset: Option<(u32, u32)>,
    sample: Option<u32>,
    min_lod: Option<u32>,
}

impl ImgOps {
    /// Mask followed by the operands in SPIR-V's required (bit) order; empty
    /// when no operand is set.
    fn words(&self) -> Vec<u32> {
        let mut mask = 0;
        let mut ops = Vec::new();
        if let Some(b) = self.bias {
            mask |= spv::IMG_OP_BIAS;
            ops.push(b);
        }
        if let Some(l) = self.lod {
            mask |= spv::IMG_OP_LOD;
            ops.push(l);
        }
        if let Some((dx, dy)) = self.grad {
            mask |= spv::IMG_OP_GRAD;
            ops.push(dx);
            ops.push(dy);
        }
        if let Some((bit, id)) = self.offset {
            mask |= bit;
            ops.push(id);
        }
        if let Some(s) = self.sample {
            mask |= spv::IMG_OP_SAMPLE;
            ops.push(s);
        }
        if let Some(m) = self.min_lod {
            mask |= spv::IMG_OP_MIN_LOD;
            ops.push(m);
        }
        if mask == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(1 + ops.len());
        out.push(mask);
        out.extend(ops);
        out
    }
}

fn emit_img(ctx: &mut EmitCtx<'_>, op: u16, result_ty: u32, fixed: &[u32], ops: &ImgOps) -> u32 {
    let mut operands = fixed.to_vec();
    operands.extend(ops.words());
    ctx.w.emit_res(op, result_ty, &operands)
}

/// Texel offset operand from `n` offset args starting at `start`: nothing for
/// absent / all-zero offsets, `ConstOffset` for constants, `Offset` (needs
/// `ImageGatherExtended`) for computed ones.
fn offset_operand(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    args: &[V],
    start: usize,
    n: usize,
) -> Result<Option<(u32, u32)>, String> {
    if n == 0 {
        return Ok(None);
    }
    let mut vs = Vec::with_capacity(n);
    for k in 0..n {
        vs.push(arg(fname, args, start + k)?);
    }
    let consts: Option<Vec<i32>> = vs
        .iter()
        .map(|&v| {
            if is_undef(ctx, v) {
                Some(0)
            } else {
                ctx.const_u32_val(v).map(|x| x as i32)
            }
        })
        .collect();
    let i32t = ctx.w.ty_i32();
    if let Some(cs) = consts {
        if cs.iter().all(|&c| c == 0) {
            return Ok(None);
        }
        let ids: Vec<u32> = cs.iter().map(|&c| ctx.w.const_i32(c)).collect();
        let id = if ids.len() == 1 {
            ids[0]
        } else {
            let vt = ctx.w.ty_vec(i32t, ids.len() as u32);
            ctx.w.const_composite(vt, &ids)
        };
        return Ok(Some((spv::IMG_OP_CONST_OFFSET, id)));
    }
    ctx.w.capability(spv::CAP_IMAGE_GATHER_EXTENDED);
    let u32t = ctx.w.ty_u32();
    let mut ids = Vec::with_capacity(n);
    for &v in &vs {
        ids.push(if is_undef(ctx, v) {
            ctx.w.const_u32(0)
        } else {
            scalar_as(ctx, v, u32t)?
        });
    }
    Ok(Some((spv::IMG_OP_OFFSET, make_vec(ctx, u32t, &ids))))
}

/// `MinLod` operand from the `clamp` arg (absent when undef or 0.0).
fn min_lod_operand(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    args: &[V],
    idx: usize,
) -> Result<Option<u32>, String> {
    let v = arg(fname, args, idx)?;
    if is_undef(ctx, v) || is_const_zero_float(ctx, v) {
        return Ok(None);
    }
    let f32t = ctx.w.ty_f32();
    let id = scalar_as(ctx, v, f32t)?;
    ctx.w.capability(CAP_MIN_LOD);
    Ok(Some(id))
}

fn unpack_v4(ctx: &mut EmitCtx<'_>, v4: u32, elem_ty: u32) -> [u32; 4] {
    let mut out = [0; 4];
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = extract(ctx, elem_ty, v4, k as u32);
    }
    out
}

// ---------------------------------------------------------------------------
// sample / sampleBias / sampleLevel / sampleGrad / sampleCmp / sampleCmpLevelZero
// ---------------------------------------------------------------------------

fn emit_sample(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<u32, String> {
    let h = arg(fname, args, 1)?;
    let s = arg(fname, args, 2)?;
    let img = require_image(ctx, fname, h, false)?;
    if img.ms || img.is_buffer() || img.uav {
        return Err(format!(
            "dx.op `{fname}`: cannot sample a multisampled / buffer / UAV view"
        ));
    }
    let sampled = sampled_image(ctx, fname, &img, s)?;
    let coord = float_vec(ctx, fname, args, 3, img.coord_n())?;
    let offset = offset_operand(ctx, fname, args, 7, img.off_n())?;
    let sty = img.sampled_ty;
    let f32t = ctx.w.ty_f32();
    let v4 = ctx.w.ty_vec(sty, 4);

    let comps = match opcode {
        60 => {
            let ops = ImgOps {
                offset,
                min_lod: min_lod_operand(ctx, fname, args, 10)?,
                ..ImgOps::default()
            };
            let r = emit_img(
                ctx,
                spv::OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                v4,
                &[sampled, coord],
                &ops,
            );
            unpack_v4(ctx, r, sty)
        }
        61 => {
            let bias = scalar_as(ctx, arg(fname, args, 10)?, f32t)?;
            let ops = ImgOps {
                bias: Some(bias),
                offset,
                min_lod: min_lod_operand(ctx, fname, args, 11)?,
                ..ImgOps::default()
            };
            let r = emit_img(
                ctx,
                spv::OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                v4,
                &[sampled, coord],
                &ops,
            );
            unpack_v4(ctx, r, sty)
        }
        62 => {
            let lod = scalar_as(ctx, arg(fname, args, 10)?, f32t)?;
            let ops = ImgOps {
                lod: Some(lod),
                offset,
                ..ImgOps::default()
            };
            let r = emit_img(
                ctx,
                spv::OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                v4,
                &[sampled, coord],
                &ops,
            );
            unpack_v4(ctx, r, sty)
        }
        63 => {
            // Gradients: spatial components only (a cube's are 3-component).
            let n = img.spatial();
            let ddx = float_vec(ctx, fname, args, 10, n)?;
            let ddy = float_vec(ctx, fname, args, 13, n)?;
            let ops = ImgOps {
                grad: Some((ddx, ddy)),
                offset,
                min_lod: min_lod_operand(ctx, fname, args, 16)?,
                ..ImgOps::default()
            };
            let r = emit_img(
                ctx,
                spv::OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                v4,
                &[sampled, coord],
                &ops,
            );
            unpack_v4(ctx, r, sty)
        }
        64 => {
            let dref = scalar_as(ctx, arg(fname, args, 10)?, f32t)?;
            let ops = ImgOps {
                offset,
                min_lod: min_lod_operand(ctx, fname, args, 11)?,
                ..ImgOps::default()
            };
            let r = emit_img(
                ctx,
                spv::OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                sty,
                &[sampled, coord, dref],
                &ops,
            );
            [r; 4]
        }
        65 => {
            let dref = scalar_as(ctx, arg(fname, args, 10)?, f32t)?;
            let zero = ctx.w.const_f32(0);
            let ops = ImgOps {
                lod: Some(zero),
                offset,
                ..ImgOps::default()
            };
            let r = emit_img(
                ctx,
                spv::OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                sty,
                &[sampled, coord, dref],
                &ops,
            );
            [r; 4]
        }
        _ => unreachable!("emit_sample opcode {opcode}"),
    };
    pack_struct(ctx, ret_ty, &comps, sty)
}

// ---------------------------------------------------------------------------
// textureGather / textureGatherCmp
// ---------------------------------------------------------------------------

fn emit_gather(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<u32, String> {
    let h = arg(fname, args, 1)?;
    let s = arg(fname, args, 2)?;
    let img = require_image(ctx, fname, h, false)?;
    if !matches!(img.dim, spv::DIM_2D | spv::DIM_CUBE) || img.ms || img.uav {
        return Err(format!(
            "dx.op `{fname}`: gather needs a sampled 2D / cube view"
        ));
    }
    let sampled = sampled_image(ctx, fname, &img, s)?;
    let coord = float_vec(ctx, fname, args, 3, img.coord_n())?;
    let offset = offset_operand(ctx, fname, args, 7, img.off_n())?;
    let sty = img.sampled_ty;
    let v4 = ctx.w.ty_vec(sty, 4);
    let ops = ImgOps {
        offset,
        ..ImgOps::default()
    };
    let r = if opcode == 73 {
        let u32t = ctx.w.ty_u32();
        let channel = scalar_as(ctx, arg(fname, args, 9)?, u32t)?;
        emit_img(
            ctx,
            spv::OP_IMAGE_GATHER,
            v4,
            &[sampled, coord, channel],
            &ops,
        )
    } else {
        let f32t = ctx.w.ty_f32();
        let dref = scalar_as(ctx, arg(fname, args, 10)?, f32t)?;
        emit_img(
            ctx,
            spv::OP_IMAGE_DREF_GATHER,
            v4,
            &[sampled, coord, dref],
            &ops,
        )
    };
    let comps = unpack_v4(ctx, r, sty);
    pack_struct(ctx, ret_ty, &comps, sty)
}

// ---------------------------------------------------------------------------
// textureLoad / textureStore
// ---------------------------------------------------------------------------

/// Integer coordinate components of a load / store / atomic address.
fn texel_coord_n(fname: &str, img: &Img) -> Result<usize, String> {
    if img.is_cube() {
        return Err(format!(
            "dx.op `{fname}`: cube views cannot be loaded or stored"
        ));
    }
    Ok(img.coord_n())
}

fn emit_texture_load(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
) -> Result<u32, String> {
    let h = arg(fname, args, 1)?;
    let img = require_image(ctx, fname, h, false)?;
    let nc = texel_coord_n(fname, &img)?;
    let coord = uint_vec(ctx, fname, args, 3, nc)?;
    let sty = img.sampled_ty;
    let v4 = ctx.w.ty_vec(sty, 4);
    let u32t = ctx.w.ty_u32();
    let mip_or_sample = arg(fname, args, 2)?;
    let image = load_image(ctx, &img);
    let r = if img.uav {
        ctx.w.capability(spv::CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        let mut ops = ImgOps::default();
        if img.ms {
            ops.sample = Some(scalar_as(ctx, mip_or_sample, u32t)?);
        }
        emit_img(ctx, spv::OP_IMAGE_READ, v4, &[image, coord], &ops)
    } else {
        let mut ops = ImgOps::default();
        if img.is_buffer() {
            // Texel buffers take neither a level nor offsets.
        } else if img.ms {
            ops.sample = Some(scalar_as(ctx, mip_or_sample, u32t)?);
            ops.offset = offset_operand(ctx, fname, args, 6, img.off_n())?;
        } else {
            ops.lod = Some(if is_undef(ctx, mip_or_sample) {
                ctx.w.const_u32(0)
            } else {
                scalar_as(ctx, mip_or_sample, u32t)?
            });
            ops.offset = offset_operand(ctx, fname, args, 6, img.off_n())?;
        }
        emit_img(ctx, spv::OP_IMAGE_FETCH, v4, &[image, coord], &ops)
    };
    let comps = unpack_v4(ctx, r, sty);
    pack_struct(ctx, ret_ty, &comps, sty)
}

fn emit_texture_store(ctx: &mut EmitCtx<'_>, fname: &str, args: &[V]) -> Result<(), String> {
    let h = arg(fname, args, 1)?;
    let img = require_image(ctx, fname, h, true)?;
    let nc = texel_coord_n(fname, &img)?;
    let coord = uint_vec(ctx, fname, args, 2, nc)?;
    let sty = img.sampled_ty;
    let mut texel = Vec::with_capacity(4);
    for k in 0..4 {
        let v = arg(fname, args, 5 + k)?;
        texel.push(scalar_as(ctx, v, sty)?);
    }
    let texel = make_vec(ctx, sty, &texel);
    ctx.w
        .capability(spv::CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    let image = load_image(ctx, &img);
    ctx.w.emit_void(spv::OP_IMAGE_WRITE, &[image, coord, texel]);
    Ok(())
}

// ---------------------------------------------------------------------------
// getDimensions
// ---------------------------------------------------------------------------

/// `Ok(None)` when the handle is not a heap image (buffers are `resources`').
fn emit_get_dimensions(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<u32>, String> {
    let h = arg(fname, args, 1)?;
    let Some(img) = get_image(ctx, h, false, false, false)? else {
        return Ok(None);
    };
    ctx.w.capability(spv::CAP_IMAGE_QUERY);
    let u32t = ctx.w.ty_u32();
    let n = img.size_n();
    let size_ty = if n == 1 {
        u32t
    } else {
        ctx.w.ty_vec(u32t, n as u32)
    };
    let image = load_image(ctx, &img);

    // Storage, multisampled and buffer images have no level to query.
    let size = if img.uav || img.ms || img.is_buffer() {
        ctx.w.emit_res(spv::OP_IMAGE_QUERY_SIZE, size_ty, &[image])
    } else {
        let mip = arg(fname, args, 2)?;
        let mip = if is_undef(ctx, mip) {
            ctx.w.const_u32(0)
        } else {
            scalar_as(ctx, mip, u32t)?
        };
        ctx.w
            .emit_res(spv::OP_IMAGE_QUERY_SIZE_LOD, size_ty, &[image, mip])
    };
    let mut comps = Vec::with_capacity(4);
    if n == 1 {
        comps.push(size);
    } else {
        for k in 0..n {
            comps.push(extract(ctx, u32t, size, k as u32));
        }
    }
    let zero = ctx.w.const_u32(0);
    while comps.len() < 3 {
        comps.push(zero);
    }
    // Fourth component: sample count (MS), level count (sampled), else 0.
    let extra = if img.ms {
        ctx.w.emit_res(spv::OP_IMAGE_QUERY_SAMPLES, u32t, &[image])
    } else if !img.uav && !img.is_buffer() {
        ctx.w.emit_res(spv::OP_IMAGE_QUERY_LEVELS, u32t, &[image])
    } else {
        zero
    };
    comps.push(extra);
    pack_struct(ctx, ret_ty, &comps, u32t).map(Some)
}

// ---------------------------------------------------------------------------
// calculateLOD
// ---------------------------------------------------------------------------

fn emit_calculate_lod(ctx: &mut EmitCtx<'_>, fname: &str, args: &[V]) -> Result<u32, String> {
    let h = arg(fname, args, 1)?;
    let s = arg(fname, args, 2)?;
    let img = require_image(ctx, fname, h, false)?;
    if img.ms || img.is_buffer() || img.uav {
        return Err(format!(
            "dx.op `{fname}`: LOD query needs a sampled non-MS view"
        ));
    }
    ctx.w.capability(spv::CAP_IMAGE_QUERY);
    let sampled = sampled_image(ctx, fname, &img, s)?;
    // The array slice is no coordinate here.
    let coord = float_vec(ctx, fname, args, 3, img.spatial())?;
    let f32t = ctx.w.ty_f32();
    let v2 = ctx.w.ty_vec(f32t, 2);
    let lod = ctx
        .w
        .emit_res(spv::OP_IMAGE_QUERY_LOD, v2, &[sampled, coord]);
    // `.x` is the clamped (accessed) level, `.y` the unclamped one.
    let x = extract(ctx, f32t, lod, 0);
    let y = extract(ctx, f32t, lod, 1);
    let clamped = arg(fname, args, 6)?;
    match ctx.const_u32_val(clamped) {
        Some(0) => Ok(y),
        Some(_) => Ok(x),
        None => {
            let c = ctx.val(clamped)?;
            Ok(ctx.w.emit_res(spv::OP_SELECT, f32t, &[c, x, y]))
        }
    }
}

// ---------------------------------------------------------------------------
// atomicBinOp / atomicCompareExchange on image UAVs
// ---------------------------------------------------------------------------

/// `Ok(None)` when the handle is not a heap image / typed-buffer UAV.
fn emit_image_atomic(
    ctx: &mut EmitCtx<'_>,
    fname: &str,
    opcode: u32,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<u32>, String> {
    let h = arg(fname, args, 1)?;
    let wide = match ctx.shader.m.types.get(ret_ty.0 as usize) {
        Some(TypeDef::Int(32)) => false,
        Some(TypeDef::Int(64)) => true,
        _ => {
            return Err(format!(
                "dx.op `{fname}`: only 32/64-bit image atomics are supported"
            ));
        }
    };
    let Some(img) = get_image(ctx, h, true, true, wide)? else {
        return Ok(None);
    };
    let sty = img.sampled_ty;
    // (the result is the DXIL return type: u32, or u64 when `wide`)
    let u32t = if wide { ctx.w.ty_u64() } else { ctx.w.ty_u32() };

    let (op, coord_start, value, comparand) = if opcode == 78 {
        let code = ctx
            .const_u32_val(arg(fname, args, 2)?)
            .ok_or_else(|| format!("dx.op `{fname}`: non-constant atomic op code"))?;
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
            _ => return Err(format!("dx.op `{fname}`: unknown atomic op code {code}")),
        };
        (op, 3, arg(fname, args, 6)?, None)
    } else {
        (
            spv::OP_ATOMIC_COMPARE_EXCHANGE,
            2,
            arg(fname, args, 6)?,
            Some(arg(fname, args, 5)?),
        )
    };

    let nc = texel_coord_n(fname, &img)?;
    let coord = uint_vec(ctx, fname, args, coord_start, nc)?;
    let ptr_ty = ctx.w.ty_ptr(spv::SC_IMAGE, sty);
    let sample0 = ctx.w.const_u32(0);
    let texel = ctx
        .w
        .emit_res(OP_IMAGE_TEXEL_POINTER, ptr_ty, &[img.ptr, coord, sample0]);
    let scope = ctx.w.const_u32(spv::SCOPE_DEVICE);
    let sem = ctx.w.const_u32(spv::MEM_SEM_NONE);
    let value = scalar_as(ctx, value, sty)?;
    let old = match comparand {
        None => ctx.w.emit_res(op, sty, &[texel, scope, sem, value]),
        Some(c) => {
            let comparator = scalar_as(ctx, c, sty)?;
            ctx.w
                .emit_res(op, sty, &[texel, scope, sem, sem, value, comparator])
        }
    };
    Ok(Some(id_as(ctx, old, sty, u32t)))
}
