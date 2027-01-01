//! Direct `victory-shader` (`bitcode::Module`) -> SPIR-V 1.6 emitter (Stage 4A).
//!
//! The vk backend's only shader route (it bypasses DXIL container serialization
//! and `dxil-spirv`, which is gone) by translating the
//! already-lowered, already-optimized SSA `bitcode::Module` directly into
//! SPIR-V 1.6 matching `victory-vk`'s descriptor/push-constant ABI:
//! - Set 0 binding 0 (`HEAP_SET`): mutable descriptor array (SSBOs, UBOs, images, texel buffers)
//! - Set 1 binding 0 (`SAMPLER_HEAP_SET`): sampler heap (including static samplers at fixed slots)
//! - Set 2 bindings 0..31 (`ROOT_VIEW_SET`): bounded root SRV/UAV SSBOs
//! - Push constants at `push_base`: `[u64 address; root_views][u32; user_data]` (+ optional 0 word)

pub mod alu;
mod cfg;
/// T3.4 P2/P3 switches and their cache key.
pub mod options;
pub mod rayquery;
mod reconverge;
pub mod resources;
pub mod stages;
pub mod textures;
pub mod writer;

#[cfg(test)]
mod h19_tests;
#[cfg(test)]
pub(crate) mod tests;

use std::cell::RefCell;
use std::collections::HashMap;

use crate::emit::bitcode::{Const, Module, Op, Term, Ty, TypeDef, V};
use crate::emit::shader::Shader;
use writer::{ImageTypeKey, SpirvWriter, spv};

/// Descriptor set of the view heap (set 0 binding 0).
pub const HEAP_SET: u32 = 0;
/// Descriptor set of the sampler heap (set 1 binding 0), static samplers included.
pub const SAMPLER_HEAP_SET: u32 = 1;
/// Descriptor set of bounded root views (set 2 bindings 0..31).
pub const ROOT_VIEW_SET: u32 = 2;

/// Root view kind (mirrors `victory-vk`'s `RootViewKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpirvRootViewKind {
    Cbv,
    Srv,
    Uav,
}

/// Host Vulkan binding layout for a single shader stage (mirrors `victory-vk`'s `RootLayout`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpirvLayout {
    /// User-data dwords (push constants after root descriptors).
    pub user_data_words: u32,
    /// Root views by `(register in ROOT_CBV_SPACE, kind)` in push-block order.
    pub root_views: Vec<(u32, SpirvRootViewKind)>,
    /// Byte offset of this stage's part of the 256-byte push block (multiple of 8).
    pub push_base: u32,
    /// Static samplers as `(D3D register in SAMPLER_SPACE, sampler-heap slot)`.
    pub static_samplers: Vec<(u32, u32)>,
    /// Bitmask: bit `i` set => root view `i` (SRV/UAV) uses bounded SSBO at set 2 binding `i`.
    pub bounded: u32,
    /// Wave 30: bit `i` set => root view `i` (SRV/UAV, not bounded) is read
    /// through its push-block address with a room check: the stage's part
    /// ends with one room word per such view (in view order, its length in
    /// 32-bit words), then the 64-bit sink address that accesses past the
    /// room go to (`victory_vk::shader::layout::RootLayout::bda_rooms`).
    pub bda_rooms: u32,
    /// Set 0 binding for sampled/storage textures (`IMAGE_BINDING = 2` when `image_array()` is on, else 0).
    pub image_binding: u32,
    /// Set 0 binding for typed texel buffers (`TEXEL_BINDING = 1` when `texel_array()` is on, else 0).
    pub texel_binding: u32,
    /// When true heap CBVs are read as SSBOs (`VICTORY_VK_CBV_SSBO=1`).
    pub cbv_ssbo: bool,
    /// H19 (`VICTORY_VK_ROOT_CBV_A16`, `victory_vk::desc::cbv_vec4`): a root CBV row is one
    /// `uvec4` load `Aligned 16` (the host binds every root CBV on 16 bytes); else `Aligned 4`.
    pub root_cbv_a16: bool,
    /// H19 (`VICTORY_VK_HEAP_CBV_VEC4`, with `cbv_ssbo`): a heap CBV row is one `uvec4` load
    /// from a `Block { uvec4[] }` (stride 16, `NonWritable`) view of set 0 binding 0, the same
    /// storage descriptor as the `u32[]` view (the host puts heap CBVs on 16 bytes and whole
    /// rows); else four `u32` loads from the `u32[]` view.
    pub cbv_vec4: bool,
    /// Non-zero clamp ceiling for resource-heap indices (`NULL_VIEW_SLOT = 1_245_184`).
    pub view_heap_limit: u32,
}

impl SpirvLayout {
    /// Wave 30: `bda_rooms` with only the bits of SRV/UAV root views that exist
    /// and are not bounded.
    pub fn room_views(&self) -> u32 {
        if self.bda_rooms == 0 {
            return 0;
        }
        self.root_views
            .iter()
            .enumerate()
            .filter(|&(i, &(_, k))| {
                k != SpirvRootViewKind::Cbv
                    && i < 32
                    && self.bda_rooms & (1 << i) != 0
                    && self.bounded & (1 << i) == 0
            })
            .fold(0, |m, (i, _)| m | 1 << i)
    }

    /// Wave 30: push-block byte offset of root view `slot`'s room word, if it is
    /// room-checked: after the stage's addresses, user data and static base word,
    /// in view order.
    pub fn room_at(&self, slot: u32) -> Option<u32> {
        let rooms = self.room_views();
        if slot >= 32 || rooms & (1 << slot) == 0 {
            return None;
        }
        let k = (rooms & ((1u32 << slot) - 1)).count_ones();
        Some(self.rooms_at() + k * 4)
    }

    /// Wave 30: push-block byte offset of the first room word.
    fn rooms_at(&self) -> u32 {
        let extra = u32::from(!self.static_samplers.is_empty());
        self.push_base + self.root_views.len() as u32 * 8 + (self.user_data_words + extra) * 4
    }

    /// Wave 30: push-block byte offset of the sink address (after the room words);
    /// `None` without room-checked views.
    pub fn sink_at(&self) -> Option<u32> {
        let n = self.room_views().count_ones();
        (n != 0).then(|| self.rooms_at() + n * 4)
    }
}

/// Decoded provenance of a `dx.types.Handle` SSA value.
#[derive(Clone, Debug)]
pub(crate) enum HandleKind {
    /// User data (`b0, space 0`) -> push constants at `push_base + root_views.len() * 8`.
    UserData,
    /// Root CBV/SRV/UAV (`b/t/u<reg>, space 1`).
    RootView {
        #[allow(dead_code)]
        reg: u32,
        kind: SpirvRootViewKind,
        /// Index in `layout.root_views` (push slot offset = `push_base + push_slot * 8`).
        push_slot: u32,
        /// True when bound as a bounded SSBO at set 2 binding `push_slot + push_base / 8`.
        bounded: bool,
        /// Wave 30: the push-block byte offset of the view's room word (the sink
        /// address follows the last room word); `None`: no room check.
        room_at: Option<u32>,
    },
    /// Immediate static sampler (`s<reg>, space 0`) -> fixed slot in sampler heap (set 1).
    StaticSampler { slot: u32 },
    /// Dynamic resource from `ResourceDescriptorHeap[index]` (set 0 binding 0).
    HeapView {
        index_spv: u32,
        non_uniform: bool,
        /// `(kind_word, format_or_stride_word)` from `dx.op.annotateHandle`.
        props: Option<(u32, u32)>,
    },
    /// Dynamic sampler from `SamplerDescriptorHeap[index]` (set 1 binding 0).
    HeapSampler { index_spv: u32, non_uniform: bool },
}

/// A read-only `Private` constant array global (> 16 KiB / 4096 elements) split
/// into `<= 4096`-element `Private` `OpVariable` chunks so NVIDIA's Vulkan
/// SPIR-V compiler promotes every chunk to constant memory (`0 B` local memory)
/// instead of emitting a per-thread 16+ KiB `STL` copy to GDDR7 DRAM at entry.
pub(crate) struct SplitGlobal {
    pub(crate) elem_spv_ty: u32,
    pub(crate) elem_ptr_ty: u32,
    pub(crate) chunk_elems: u32,
    pub(crate) total_elems: u32,
    pub(crate) vars: Vec<u32>,
}

/// Shared emission context passed to `alu`, `resources`, `textures`, and `stages`.
pub(crate) struct EmitCtx<'a> {
    pub(crate) shader: &'a Shader,
    pub(crate) layout: &'a SpirvLayout,
    pub(crate) w: SpirvWriter,
    /// Pre-allocated `OpLabel` ID for each `bitcode::Block`.
    pub(crate) block_labels: Vec<u32>,
    /// Current active SPIR-V block label (updated by synthetic blocks like `discard`).
    pub(crate) cur_label: u32,
    /// Current `bitcode::Block` index being emitted (for dominator-scoped CSE).
    pub(crate) cur_blk: usize,
    /// Whether `cur_blk` is a structured loop header (`sc.loop_merges[cur_blk].is_some()`).
    /// Emitters must not split a loop header block with `OpSelectionMerge`, because
    /// `OpLoopMerge` is emitted at the end of the block.
    pub(crate) cur_blk_is_loop_header: bool,
    /// Maps `bitcode::V` -> SPIR-V result ID.
    pub(crate) vals: HashMap<V, u32>,
    /// Maps `dx.types.Handle` SSA value -> `HandleKind`.
    pub(crate) handles: HashMap<V, HandleKind>,
    /// Maps `bitcode::Global` index -> SPIR-V `OpVariable` ID.
    pub(crate) globals: HashMap<u32, u32>,
    /// Read-only `Private` constant array globals split into `<= 4096`-elem chunks.
    pub(crate) split_globals: HashMap<u32, SplitGlobal>,
    /// Deferred GEP into a `split_globals` entry: `V::Inst(gep) -> (global_idx, elem_idx_v)`.
    pub(crate) split_geps: HashMap<V, (u32, V)>,
    /// Cached `bitcode::Ty` -> SPIR-V type ID.
    pub(crate) ty_cache: HashMap<Ty, u32>,
    /// Push constant block variable (`struct { [u32; 64] }`, 256 bytes).
    pub(crate) push_var: Option<u32>,
    /// Cached `load_push_u32(word_idx)` IDs hoisted into `fn_prologue`.
    pub(crate) push_u32_cache: HashMap<u32, u32>,
    /// Cached `load_push_u64(byte_offset)` IDs hoisted into `fn_prologue`.
    pub(crate) push_u64_cache: HashMap<u32, u32>,
    /// Bounded root-view SSBO variables keyed by binding index (0..32) in set 2.
    pub(crate) bounded_vars: HashMap<u32, u32>,
    /// T3.4 P3 (`options::robust_narrow`): bounded root-view loads clamped, and whether
    /// some bounded-view access was not (a store or atomic): only a program with clamped
    /// loads and nothing else gets [`options::NARROW_MARKER`].
    pub(crate) narrow_clamped: u32,
    pub(crate) narrow_unclamped: bool,
    /// Mutable heap SSBO runtime array (set 0 binding 0).
    pub(crate) heap_ssbo_var: Option<u32>,
    /// Whether the program reads buffers of the heap through its `u32[]` view (constant buffer
    /// rows apart), and whether it writes any ([`resources::heap_rows_beside_writes`]).
    pub(crate) heap_read: bool,
    pub(crate) heap_written: bool,
    /// Mutable heap UBO runtime array (set 0 binding 0).
    pub(crate) heap_ubo_var: Option<u32>,
    /// Mutable heap image runtime arrays (set 0 binding 0) keyed by `ImageTypeKey`.
    pub(crate) heap_image_vars: HashMap<ImageTypeKey, u32>,
    /// Sampler heap runtime array (set 1 binding 0).
    pub(crate) sampler_heap_var: Option<u32>,
    /// Acceleration-structure runtime array of the view heap (set 0 binding 0).
    pub(crate) heap_accel_var: Option<u32>,
    /// `allocateRayQuery` result -> (query variable, the `RayQuery<flags>` template flags).
    pub(crate) ray_queries: HashMap<V, (u32, u32)>,
    /// Stage input variables keyed by `shader.inputs` index.
    pub(crate) input_vars: HashMap<u32, u32>,
    /// Pixel inputs (`shader.inputs` indices) read by `attributeAtVertex`:
    /// declared as `PerVertexKHR` arrays of 3 vertices.
    pub(crate) per_vertex_inputs: std::collections::HashSet<u32>,
    /// Stage output variables keyed by `shader.outputs` index.
    pub(crate) output_vars: HashMap<u32, u32>,
    /// Mesh per-primitive output variables keyed by `shader.prims` index.
    pub(crate) prim_output_vars: HashMap<u32, u32>,
    /// Built-in variables keyed by `(storage_class, builtin_enum)`.
    pub(crate) builtin_vars: HashMap<(u32, u32), u32>,
    /// PhysicalStorageBuffer pointer to `Block { u32 }`.
    pub(crate) bda_u32_ptr_ty: Option<u32>,
    /// PhysicalStorageBuffer pointer to `Block { u64 }`.
    pub(crate) bda_u64_ptr_ty: Option<u32>,
    /// PhysicalStorageBuffer pointer to `Block { uvec2 }`.
    pub(crate) bda_uvec2_ptr_ty: Option<u32>,
    /// PhysicalStorageBuffer pointer to `Block { uvec4 }`.
    pub(crate) bda_uvec4_ptr_ty: Option<u32>,
}

impl<'a> EmitCtx<'a> {
    pub(crate) fn m(&self) -> &'a Module {
        &self.shader.m
    }

    /// Maps a `bitcode::Ty` to its SPIR-V type ID.
    pub(crate) fn spv_ty(&mut self, ty: Ty) -> Result<u32, String> {
        if let Some(&id) = self.ty_cache.get(&ty) {
            return Ok(id);
        }
        let def = self
            .shader
            .m
            .types
            .get(ty.0 as usize)
            .ok_or_else(|| format!("invalid bitcode Ty({})", ty.0))?
            .clone();
        let id = match def {
            TypeDef::Void => self.w.ty_void(),
            TypeDef::Int(1) => self.w.ty_bool(),
            TypeDef::Int(bits) => self.w.ty_int(bits, 0),
            TypeDef::Float => self.w.ty_f32(),
            TypeDef::Double => self.w.ty_float(64),
            TypeDef::Ptr(elem, space) => {
                let elem_spv = self.spv_ty(elem)?;
                let sc = match space {
                    3 => spv::SC_WORKGROUP,
                    _ => spv::SC_PRIVATE,
                };
                self.w.ty_ptr(sc, elem_spv)
            }
            TypeDef::Array(len, elem) => {
                let elem_spv = self.spv_ty(elem)?;
                self.w.ty_array(elem_spv, len)
            }
            TypeDef::Struct(ref name, ref fields) => {
                if name.as_deref() == Some("dx.types.Handle") {
                    // Handles are tracked symbolically in `self.handles`; give them a dummy u32 type.
                    self.w.ty_u32()
                } else {
                    let mut member_ids = Vec::with_capacity(fields.len());
                    for &f in fields {
                        member_ids.push(self.spv_ty(f)?);
                    }
                    self.w.ty_struct(&member_ids)
                }
            }
            TypeDef::Func(ret, ref params) => {
                let ret_id = self.spv_ty(ret)?;
                let mut param_ids = Vec::with_capacity(params.len());
                for &p in params {
                    param_ids.push(self.spv_ty(p)?);
                }
                self.w.ty_fn(ret_id, &param_ids)
            }
        };
        self.ty_cache.insert(ty, id);
        Ok(id)
    }

    /// Returns the `bitcode::Ty` of a `V`.
    pub(crate) fn val_ty(&self, v: V) -> Ty {
        match v {
            V::Const(i) => self.shader.m.consts[i as usize].0,
            V::Inst(i) => self.shader.m.insts[i as usize].ty,
            V::Global(i) => self.shader.m.globals[i as usize].ptr,
            V::Func(i) => self.shader.m.funcs[i as usize].ty,
        }
    }

    /// Extracts a compile-time `u32` constant if `v` is an integer constant.
    pub(crate) fn const_u32_val(&self, v: V) -> Option<u32> {
        match v {
            V::Const(i) => match self.shader.m.consts[i as usize].1 {
                Const::Int(n) => Some(n as u32),
                _ => None,
            },
            _ => None,
        }
    }

    /// Resolves a `bitcode::V` to its SPIR-V ID, materializing constants lazily.
    pub(crate) fn val(&mut self, v: V) -> Result<u32, String> {
        if let Some(&id) = self.vals.get(&v) {
            return Ok(id);
        }
        match v {
            V::Const(i) => {
                let (ty, c) = self.shader.m.consts[i as usize].clone();
                let spv_t = self.spv_ty(ty)?;
                let id = match c {
                    Const::Int(n) => match self.shader.m.types[ty.0 as usize] {
                        TypeDef::Int(1) => self.w.const_bool(n != 0),
                        TypeDef::Int(64) => self.w.const_u64(n as u64),
                        TypeDef::Int(_) => self.w.const_int32(spv_t, n as u32),
                        _ => self.w.const_u32(n as u32),
                    },
                    Const::Float(bits) => self.w.const_f32(bits),
                    Const::Undef => self.w.undef(spv_t),
                    Const::Aggregate(elems) => {
                        let mut elem_ids = Vec::with_capacity(elems.len());
                        for ci in elems {
                            elem_ids.push(self.val(V::Const(ci))?);
                        }
                        self.w.const_composite(spv_t, &elem_ids)
                    }
                };
                self.vals.insert(v, id);
                Ok(id)
            }
            V::Global(i) => self
                .globals
                .get(&i)
                .copied()
                .ok_or_else(|| format!("uninitialized global V::Global({i})")),
            V::Inst(i) => Err(format!("use of unemitted instruction V::Inst({i})")),
            V::Func(i) => Err(format!("unexpected function value V::Func({i})")),
        }
    }

    /// Exact number of `u32` words in this stage's push constant range.
    pub(crate) fn push_words(&self) -> u32 {
        let base = self.layout.push_base / 4 + self.layout.root_views.len() as u32 * 2;
        let extra = u32::from(!self.layout.static_samplers.is_empty());
        let mut words = base + self.layout.user_data_words + extra;
        // Wave 30: the room words and the sink address (none: as before).
        if let Some(sink) = self.layout.sink_at() {
            words = sink / 4 + 2;
        }
        words.clamp(1, 64)
    }

    /// Ensures the PushConstant `{ [u32; N] }` block variable exists (sized to
    /// the stage's exact `VkPushConstantRange` so VVL accepts it).
    pub(crate) fn ensure_push_var(&mut self) -> u32 {
        if let Some(id) = self.push_var {
            return id;
        }
        let n = self.push_words();
        let u32_ty = self.w.ty_u32();
        let arr_ty = self.w.ty_array(u32_ty, n);
        self.w.decorate(arr_ty, spv::DEC_ARRAY_STRIDE, &[4]);
        let st_ty = self.w.ty_struct(&[arr_ty]);
        self.w.decorate(st_ty, spv::DEC_BLOCK, &[]);
        self.w.member_decorate(st_ty, 0, spv::DEC_OFFSET, &[0]);
        let ptr_ty = self.w.ty_ptr(spv::SC_PUSH_CONSTANT, st_ty);
        let var = self.w.global_var(ptr_ty, spv::SC_PUSH_CONSTANT, None);
        self.push_var = Some(var);
        var
    }

    /// Runs `f` with SPIR-V emission redirected to `main`'s entry-block prologue
    /// (re-entrant; dominates the whole shader).
    pub(crate) fn in_prologue<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let entered = self.w.enter_prologue();
        let r = f(self);
        self.w.leave_prologue(entered);
        r
    }

    /// Loads a `u32` word at `word_idx` (0..63) from the PushConstant block.
    /// Hoisted once into `main`'s entry-block prologue and cached shader-wide.
    pub(crate) fn load_push_u32(&mut self, word_idx: u32) -> u32 {
        if let Some(&id) = self.push_u32_cache.get(&word_idx) {
            return id;
        }
        let id = self.in_prologue(|ctx| {
            let var = ctx.ensure_push_var();
            let u32_ty = ctx.w.ty_u32();
            let ptr_ty = ctx.w.ty_ptr(spv::SC_PUSH_CONSTANT, u32_ty);
            let zero = ctx.w.const_u32(0);
            let idx = ctx.w.const_u32(word_idx);
            let ptr = ctx
                .w
                .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, zero, idx]);
            ctx.w.emit_res(spv::OP_LOAD, u32_ty, &[ptr])
        });
        self.push_u32_cache.insert(word_idx, id);
        id
    }

    /// Loads a `u64` device address at `byte_offset` (multiple of 8) from PushConstants.
    /// Hoisted once into `main`'s entry-block prologue and cached shader-wide.
    pub(crate) fn load_push_u64(&mut self, byte_offset: u32) -> u32 {
        if let Some(&id) = self.push_u64_cache.get(&byte_offset) {
            return id;
        }
        let id = self.in_prologue(|ctx| {
            let lo = ctx.load_push_u32(byte_offset / 4);
            let hi = ctx.load_push_u32(byte_offset / 4 + 1);
            let u64_ty = ctx.w.ty_u64();
            let lo64 = ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[lo]);
            let hi64 = ctx.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[hi]);
            let c32 = ctx.w.const_u64(32);
            let hi_sh = ctx
                .w
                .emit_res(spv::OP_SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
            ctx.w.emit_res(spv::OP_BITWISE_OR, u64_ty, &[lo64, hi_sh])
        });
        self.push_u64_cache.insert(byte_offset, id);
        id
    }

    /// Ensures `PhysicalStorageBuffer64` is enabled and returns `ptr PhysicalStorageBuffer Block{ u32 }`.
    pub(crate) fn ensure_bda_u32_ptr_ty(&mut self) -> u32 {
        if let Some(ty) = self.bda_u32_ptr_ty {
            return ty;
        }
        self.w.enable_physical_storage_buffer();
        let u32_ty = self.w.ty_u32();
        let blk_ty = self.w.ty_struct(&[u32_ty]);
        self.w.decorate(blk_ty, spv::DEC_BLOCK, &[]);
        self.w.member_decorate(blk_ty, 0, spv::DEC_OFFSET, &[0]);
        let ptr_ty = self.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, blk_ty);
        self.bda_u32_ptr_ty = Some(ptr_ty);
        ptr_ty
    }

    /// Ensures `PhysicalStorageBuffer64` is enabled and returns `ptr PhysicalStorageBuffer Block{ u64 }`.
    pub(crate) fn ensure_bda_u64_ptr_ty(&mut self) -> u32 {
        if let Some(ty) = self.bda_u64_ptr_ty {
            return ty;
        }
        self.w.enable_physical_storage_buffer();
        let u64_ty = self.w.ty_u64();
        let blk_ty = self.w.ty_struct(&[u64_ty]);
        self.w.decorate(blk_ty, spv::DEC_BLOCK, &[]);
        self.w.member_decorate(blk_ty, 0, spv::DEC_OFFSET, &[0]);
        let ptr_ty = self.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, blk_ty);
        self.bda_u64_ptr_ty = Some(ptr_ty);
        ptr_ty
    }

    /// Ensures `PhysicalStorageBuffer64` is enabled and returns `ptr PhysicalStorageBuffer Block{ uvec2 }`.
    pub(crate) fn ensure_bda_uvec2_ptr_ty(&mut self) -> u32 {
        if let Some(ty) = self.bda_uvec2_ptr_ty {
            return ty;
        }
        self.w.enable_physical_storage_buffer();
        let u32_ty = self.w.ty_u32();
        let v2_ty = self.w.ty_vec(u32_ty, 2);
        let blk_ty = self.w.ty_struct(&[v2_ty]);
        self.w.decorate(blk_ty, spv::DEC_BLOCK, &[]);
        self.w.member_decorate(blk_ty, 0, spv::DEC_OFFSET, &[0]);
        let ptr_ty = self.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, blk_ty);
        self.bda_uvec2_ptr_ty = Some(ptr_ty);
        ptr_ty
    }

    /// Ensures `PhysicalStorageBuffer64` is enabled and returns `ptr PhysicalStorageBuffer Block{ uvec4 }`.
    pub(crate) fn ensure_bda_uvec4_ptr_ty(&mut self) -> u32 {
        if let Some(ty) = self.bda_uvec4_ptr_ty {
            return ty;
        }
        self.w.enable_physical_storage_buffer();
        let u32_ty = self.w.ty_u32();
        let v4_ty = self.w.ty_vec(u32_ty, 4);
        let blk_ty = self.w.ty_struct(&[v4_ty]);
        self.w.decorate(blk_ty, spv::DEC_BLOCK, &[]);
        self.w.member_decorate(blk_ty, 0, spv::DEC_OFFSET, &[0]);
        let ptr_ty = self.w.ty_ptr(spv::SC_PHYSICAL_STORAGE_BUFFER, blk_ty);
        self.bda_uvec4_ptr_ty = Some(ptr_ty);
        ptr_ty
    }
}

/// Emits SPIR-V 1.6 words directly from a cleaned-up `Shader`.
pub(crate) fn emit_shader(shader: &mut Shader, layout: &SpirvLayout) -> Result<Vec<u32>, String> {
    let _span = crate::phase::enter(crate::phase::Phase::Spirv);
    let helpers_wait = shader.pixel && options::reconverge() && shader.m.loops_ask_other_lanes();
    // H19 (`VICTORY_SHADER_SKIP_EDGES`): empty forward edge blocks into joins left out
    // first. Should the structurizer refuse the result, the program is structurized as it
    // was (nothing is lost by trying).
    let sc = if options::skip_edges() {
        let undo = shader.m.skip_empty_edges(shader.entry);
        if undo.skipped == 0 {
            cfg::structurize_and_install(shader)?
        } else {
            match cfg::structurize_and_install(shader) {
                Ok(sc) => sc,
                Err(_) => {
                    shader.m.undo_skipped_edges(undo);
                    cfg::structurize_and_install(shader)?
                }
            }
        }
    } else {
        cfg::structurize_and_install(shader)?
    };
    let exec_model = stages::execution_model(shader);
    let mut w = SpirvWriter::new(exec_model);

    // Pre-allocate block labels AFTER structurize_and_install so synthetic blocks get labels.
    let block_labels: Vec<u32> = (0..shader.m.blocks.len()).map(|_| w.alloc_id()).collect();

    let mut ctx = EmitCtx {
        shader,
        layout,
        w,
        block_labels,
        cur_label: 0,
        cur_blk: sc.entry,
        cur_blk_is_loop_header: false,
        vals: HashMap::new(),
        handles: HashMap::new(),
        globals: HashMap::new(),
        split_globals: HashMap::new(),
        split_geps: HashMap::new(),
        ty_cache: HashMap::new(),
        push_var: None,
        push_u32_cache: HashMap::new(),
        push_u64_cache: HashMap::new(),
        bounded_vars: HashMap::new(),
        narrow_clamped: 0,
        narrow_unclamped: false,
        heap_ssbo_var: None,
        heap_read: false,
        heap_written: false,
        heap_ubo_var: None,
        heap_image_vars: HashMap::new(),
        sampler_heap_var: None,
        heap_accel_var: None,
        ray_queries: HashMap::new(),
        input_vars: HashMap::new(),
        per_vertex_inputs: Default::default(),
        output_vars: HashMap::new(),
        prim_output_vars: HashMap::new(),
        builtin_vars: HashMap::new(),
        bda_u32_ptr_ty: None,
        bda_u64_ptr_ty: None,
        bda_uvec2_ptr_ty: None,
        bda_uvec4_ptr_ty: None,
    };

    // 1. Stage execution modes, I/O interface variables, and globals (LDS / const tables).
    stages::setup_stage(&mut ctx)?;
    if helpers_wait {
        ctx.w.extension(reconverge::EXTENSION);
        ctx.w.exec_mode(spv::MODE_MAXIMALLY_RECONVERGES_KHR, &[]);
    }
    // Wave 21A: float controls where the lowering wrote bare FMax/FMin
    // (`options::module_float_controls`).
    let fctrl = options::module_float_controls();
    if fctrl & options::PRESERVE_F32 != 0 {
        ctx.w.capability(spv::CAP_SIGNED_ZERO_INF_NAN_PRESERVE);
        ctx.w
            .exec_mode(spv::MODE_SIGNED_ZERO_INF_NAN_PRESERVE, &[32]);
    }
    if fctrl & options::FTZ_F32 != 0 {
        ctx.w.capability(spv::CAP_DENORM_FLUSH_TO_ZERO);
        ctx.w.exec_mode(spv::MODE_DENORM_FLUSH_TO_ZERO, &[32]);
    }
    emit_globals(&mut ctx)?;

    // 2. Pre-allocate SPIR-V IDs for all Phi instructions in emitted blocks.
    let mut in_rpo = vec![false; shader.m.blocks.len()];
    for &b_idx in &sc.rpo {
        in_rpo[b_idx] = true;
        for &phi_idx in &shader.m.blocks[b_idx].phis {
            let id = ctx.w.alloc_id();
            ctx.vals.insert(V::Inst(phi_idx), id);
        }
    }

    // 3. Emit blocks in structured RPO order, deferring forward-ref Phi operands
    //    and predecessor end-labels (for `discard` splits) to pass 2.
    let mut phi_patches: Vec<(usize, V)> = Vec::new();
    let mut phi_label_patches: Vec<(usize, usize)> = Vec::new();
    let mut block_end_labels: Vec<u32> = ctx.block_labels.clone();
    for &b_idx in &sc.rpo {
        let block = &shader.m.blocks[b_idx];
        let label_id = ctx.block_labels[b_idx];
        ctx.w.label(label_id);
        ctx.cur_label = label_id;
        ctx.cur_blk = b_idx;
        ctx.cur_blk_is_loop_header = sc.loop_merges[b_idx].is_some();

        for &phi_idx in &block.phis {
            emit_phi_patchable(
                &mut ctx,
                phi_idx,
                &in_rpo,
                &mut phi_patches,
                &mut phi_label_patches,
            )?;
        }
        for &inst_idx in &block.body {
            ctx.w.made_for(shader.m.origin(inst_idx));
            emit_inst(&mut ctx, inst_idx)?;
        }
        ctx.w.made_for(0);

        // Structured merge headers computed by `cfg::structurize_and_install`.
        if let Some((m, cont)) = sc.loop_merges[b_idx] {
            let m_lbl = ctx.block_labels[m];
            let c_lbl = ctx.block_labels[cont];
            // (DontUnroll where the lowering wants the passes as one piece of code)
            let control = 2 * u32::from(ctx.shader.m.is_whole_loop(b_idx));
            ctx.w
                .emit_void(spv::OP_LOOP_MERGE, &[m_lbl, c_lbl, control]);
        } else if let Some(m) = sc.sel_merges[b_idx] {
            let m_lbl = ctx.block_labels[m];
            ctx.w.emit_void(spv::OP_SELECTION_MERGE, &[m_lbl, 0]);
        }

        block_end_labels[b_idx] = ctx.cur_label;

        match block.term {
            Some(Term::Br(t)) => {
                ctx.w.emit_void(spv::OP_BRANCH, &[ctx.block_labels[t]]);
            }
            Some(Term::CondBr(cond, t, f)) => {
                let c = ctx.val(cond)?;
                ctx.w.emit_void(
                    spv::OP_BRANCH_CONDITIONAL,
                    &[c, ctx.block_labels[t], ctx.block_labels[f]],
                );
            }
            Some(Term::Ret) => ctx.w.emit_void(spv::OP_RETURN, &[]),
            None => ctx.w.emit_void(spv::OP_UNREACHABLE, &[]),
        }
    }

    // 4. Patch forward-referenced OpPhi operands & end-of-block labels (after discard splits).
    for (word_idx, v) in phi_patches {
        let resolved = ctx.val(v)?;
        ctx.w.patch_fn_body_word(word_idx, resolved);
    }
    for (word_idx, pred_blk) in phi_label_patches {
        ctx.w
            .patch_fn_body_word(word_idx, block_end_labels[pred_blk]);
    }
    // T3.4 P3: every bounded root-view access is a clamped load, and the program has no other
    // storage buffer. Wave 19C: the host drops robustness for every storage buffer of the
    // stage, so a heap SSBO (raw and structured views, and constant buffers read as storage
    // buffers, `cbv_ssbo`) would read garbage past a view's end instead of zero: run 2051 lost
    // the house's geometry so. (Uniform buffers, images and texel buffers are never robust.)
    let other_ssbo = ctx.heap_ssbo_var.is_some()
        || ctx.bounded_vars.contains_key(&resources::HEAP_WIDE_VAR)
        || ctx.bounded_vars.contains_key(&resources::HEAP_V4_VAR);
    if options::robust_narrow() && ctx.narrow_clamped > 0 && !ctx.narrow_unclamped && !other_ssbo {
        ctx.w.source_extension(options::NARROW_MARKER);
    }

    let wave_size = ctx.shader.wave_size;
    let beside_writes = resources::heap_rows_beside_writes(&ctx);
    let ro_ssbo_var = (options::ro_ssbo() && !ctx.heap_written)
        .then_some(ctx.heap_ssbo_var)
        .flatten();
    let (mut words, marks) = ctx.w.finish_marked();
    if let Some(var) = ro_ssbo_var {
        words = resources::mark_heap_ssbo_read_only(words, var);
    }
    let mut words = crate::ssa::optimize(words, &marks, wave_size);
    if helpers_wait && !reconverge::allowed(&words) {
        words = reconverge::without(words);
    }
    Ok(if beside_writes {
        resources::without_read_only_heap(words)
    } else {
        words
    })
}

/// Emits `OpPhi`, deferring unresolved `V::Inst` operands (e.g. loop back-edges
/// referencing `dx.op.*` calls in later blocks) and predecessor end-labels to pass-2 patching.
fn emit_phi_patchable(
    ctx: &mut EmitCtx<'_>,
    phi_idx: u32,
    in_rpo: &[bool],
    patches: &mut Vec<(usize, V)>,
    label_patches: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let inst = ctx.shader.m.insts[phi_idx as usize].clone();
    let Op::Phi(incoming) = inst.op else {
        return Err(format!(
            "instruction {phi_idx} in block.phis is not Op::Phi"
        ));
    };
    let result_id = ctx.vals[&V::Inst(phi_idx)];
    let is_handle = matches!(
        ctx.shader.m.types.get(inst.ty.0 as usize),
        Some(TypeDef::Struct(Some(name), _)) if name == "dx.types.Handle"
    );
    let result_ty = ctx.spv_ty(inst.ty)?;
    let mut ops = Vec::with_capacity(incoming.len() * 2);
    let mut local_patches = Vec::new();
    let mut local_lbl_patches = Vec::new();
    for (val, pred_blk) in incoming {
        if pred_blk >= in_rpo.len() || !in_rpo[pred_blk] {
            continue;
        }
        let pred_lbl = ctx.block_labels[pred_blk];
        let val_id = if is_handle {
            ctx.w.const_u32(0)
        } else if let Some(&id) = ctx.vals.get(&val) {
            id
        } else if matches!(val, V::Inst(_)) {
            local_patches.push((ops.len(), val));
            0
        } else {
            ctx.val(val)?
        };
        ops.push(val_id);
        local_lbl_patches.push((ops.len(), pred_blk));
        ops.push(pred_lbl);
    }
    let base = ctx.w.fn_body_len() + 3;
    ctx.w.emit_res_id(spv::OP_PHI, result_ty, result_id, &ops);
    for (rel, v) in local_patches {
        patches.push((base + rel, v));
    }
    for (rel, pb) in local_lbl_patches {
        label_patches.push((base + rel, pb));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public container -> SPIR-V entry point (Stage 4A)
// ---------------------------------------------------------------------------

type SpirvHookSlot = Option<(SpirvLayout, Option<Result<(Vec<u32>, Option<u32>), String>>)>;

thread_local! {
    static SPIRV_HOOK: RefCell<SpirvHookSlot> = const { RefCell::new(None) };
}

/// Called by `emit::lower` right after `self.s.clean_up()` when `translate_spirv`
/// is active on the current thread. Returns `true` if SPIR-V capture ran (so DXIL
/// serialization can be skipped).
pub(crate) fn maybe_capture_spirv(shader: &mut Shader) -> bool {
    SPIRV_HOOK.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some((ref layout, ref mut out)) = *guard else {
            return false;
        };
        let wave = shader.wave_size;
        let res = emit_shader(shader, layout).map(|words| (words, wave));
        *out = Some(res);
        true
    })
}

/// Tests: runs `f` (a lowering, as `emit::lower::lower`) with this thread's capture on, as
/// [`translate_spirv`] does, and gives `f`'s result and the SPIR-V it captured.
#[cfg(test)]
pub(crate) fn capture_for_test<R>(
    layout: &SpirvLayout,
    f: impl FnOnce() -> R,
) -> (R, Result<(Vec<u32>, Option<u32>), String>) {
    SPIRV_HOOK.with(|slot| *slot.borrow_mut() = Some((layout.clone(), None)));
    let r = f();
    let out = SPIRV_HOOK.with(|slot| {
        slot.borrow_mut()
            .take()
            .and_then(|(_, out)| out)
            .unwrap_or_else(|| Err("the lowering did not capture SPIR-V".into()))
    });
    (r, out)
}

/// Whether this thread is lowering for this emitter ([`translate_spirv`], or
/// [`crate::emit::translate`] on a host of SPIR-V, which keeps the module for it; its DXIL
/// is never run): forms only this emitter reads (`options::PACKED_F16`) may be used.
pub(crate) fn capturing() -> bool {
    crate::emit::spirv_host() || SPIRV_HOOK.with(|slot| slot.borrow().is_some())
}

/// Translates a console DXBC/RDNA2 shader container directly to SPIR-V 1.6 words
/// (plus optional required `wave_size`), bypassing DXIL serialization and `dxil-spirv`.
/// Right after [`crate::emit::translate`] of the same container on this thread, on a host
/// of SPIR-V, the module that lowered is used ([`crate::emit::kept`]); else the container is
/// lowered here.
pub fn translate_spirv(
    container: &[u8],
    layout: &SpirvLayout,
) -> Result<(Vec<u32>, Option<u32>), String> {
    if let Some(mut shader) = crate::emit::kept::take(container) {
        return crate::emit::overrides::with_program(container, || {
            let wave = shader.wave_size;
            emit_shader(&mut shader, layout).map(|words| (words, wave))
        });
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SPIRV_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    SPIRV_HOOK.with(|slot| {
        *slot.borrow_mut() = Some((layout.clone(), None));
    });
    let _reset = Reset;
    crate::emit::translate(container).map_err(|e| format!("shader translate failed: {e}"))?;
    SPIRV_HOOK.with(|slot| {
        let mut guard = slot.borrow_mut();
        match guard.as_mut().and_then(|(_, out)| out.take()) {
            Some(res) => res,
            None => Err("translate succeeded without invoking SPIR-V capture".into()),
        }
    })
}

/// Approximate byte size of an element type for constant-array chunk sizing
/// (NVIDIA's SPIR-V constant-bank promotion cliff is 16 KiB / 4096 dwords).
fn elem_byte_size(types: &[TypeDef], ty: Ty) -> Option<u32> {
    match types.get(ty.0 as usize)? {
        TypeDef::Int(bits) => Some((*bits).max(8).div_ceil(8)),
        TypeDef::Float => Some(4),
        _ => None,
    }
}

/// Returns true iff `V::Global(g_idx)` is ONLY used via 2-index GEPs
/// `gep [N x T], %g, 0, %i` whose results are ONLY used by `Op::Load`.
fn global_is_readonly_direct_gep(ctx: &EmitCtx<'_>, g_idx: u32) -> bool {
    let target = V::Global(g_idx);
    let mut gep_insts = std::collections::HashSet::new();
    let visit_non_gep = |v: V| -> bool { v != target };
    for (i, inst) in ctx.shader.m.insts.iter().enumerate() {
        match &inst.op {
            Op::Gep(_, ptr, indices) if *ptr == target => {
                if indices.len() != 2 || ctx.const_u32_val(indices[0]) != Some(0) {
                    return false;
                }
                if indices[1] == target {
                    return false;
                }
                gep_insts.insert(V::Inst(i as u32));
            }
            Op::Gep(_, ptr, indices) => {
                if *ptr == target || indices.contains(&target) {
                    return false;
                }
            }
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
                if !visit_non_gep(*a) || !visit_non_gep(*b) {
                    return false;
                }
            }
            Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => {
                if !visit_non_gep(*a) {
                    return false;
                }
            }
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                if !visit_non_gep(*a) || !visit_non_gep(*b) || !visit_non_gep(*c) {
                    return false;
                }
            }
            Op::Call(_, args) => {
                if args.contains(&target) {
                    return false;
                }
            }
            Op::Phi(entries) => {
                if entries.iter().any(|&(v, _)| v == target) {
                    return false;
                }
            }
        }
    }
    if gep_insts.is_empty() {
        return false;
    }
    // Now verify every use of every GEP into `g_idx` is ONLY `Op::Load(gep_v)`.
    for inst in &ctx.shader.m.insts {
        match &inst.op {
            Op::Load(p) if gep_insts.contains(p) => {}
            Op::Gep(_, ptr, indices) => {
                if gep_insts.contains(ptr) || indices.iter().any(|v| gep_insts.contains(v)) {
                    return false;
                }
            }
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
                if gep_insts.contains(a) || gep_insts.contains(b) {
                    return false;
                }
            }
            Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => {
                if gep_insts.contains(a) {
                    return false;
                }
            }
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                if gep_insts.contains(a) || gep_insts.contains(b) || gep_insts.contains(c) {
                    return false;
                }
            }
            Op::Call(_, args) => {
                if args.iter().any(|v| gep_insts.contains(v)) {
                    return false;
                }
            }
            Op::Phi(entries) => {
                if entries.iter().any(|(v, _)| gep_insts.contains(v)) {
                    return false;
                }
            }
        }
    }
    true
}

fn emit_globals(ctx: &mut EmitCtx<'_>) -> Result<(), String> {
    const MAX_CONST_BANK_BYTES: u32 = 16 * 1024;
    for (idx, g) in ctx.shader.m.globals.iter().enumerate() {
        let sc = match g.space {
            3 => spv::SC_WORKGROUP,
            _ => spv::SC_PRIVATE,
        };
        // Split large read-only `Private` constant arrays (> 16 KiB / 4096 dwords)
        // into <= 16 KiB chunks so NVIDIA's SPIR-V compiler promotes every chunk
        // to constant memory instead of spilling 16+ KiB/thread to local DRAM.
        if sc == spv::SC_PRIVATE
            && let TypeDef::Array(total_len, elem_ty) = ctx.shader.m.types[g.ty.0 as usize]
            && let Some(eb) = elem_byte_size(&ctx.shader.m.types, elem_ty)
            && let Some(init_ci) = g.init
        {
            let chunk_elems = (MAX_CONST_BANK_BYTES / eb).min(4096).max(1);
            if total_len > chunk_elems
                && let Const::Aggregate(elems) = &ctx.shader.m.consts[init_ci as usize].1
                && elems.len() == total_len as usize
                && global_is_readonly_direct_gep(ctx, idx as u32)
            {
                let elem_spv_ty = ctx.spv_ty(elem_ty)?;
                let elem_ptr_ty = ctx.w.ty_ptr(spv::SC_PRIVATE, elem_spv_ty);
                let elems_cloned = elems.clone();
                let mut vars = Vec::new();
                for chunk in elems_cloned.chunks(chunk_elems as usize) {
                    let arr_ty = ctx.w.ty_array(elem_spv_ty, chunk.len() as u32);
                    let ptr_ty = ctx.w.ty_ptr(spv::SC_PRIVATE, arr_ty);
                    let mut ids = Vec::with_capacity(chunk.len());
                    for &ci in chunk {
                        ids.push(ctx.val(V::Const(ci))?);
                    }
                    let init_id = ctx.w.const_composite(arr_ty, &ids);
                    let var_id = ctx.w.global_var(ptr_ty, spv::SC_PRIVATE, Some(init_id));
                    vars.push(var_id);
                }
                ctx.split_globals.insert(
                    idx as u32,
                    SplitGlobal {
                        elem_spv_ty,
                        elem_ptr_ty,
                        chunk_elems,
                        total_elems: total_len,
                        vars,
                    },
                );
                continue;
            }
        }
        let pointee_ty = ctx.spv_ty(g.ty)?;
        let ptr_ty = ctx.w.ty_ptr(sc, pointee_ty);
        let init = match g.init {
            Some(ci) => Some(ctx.val(V::Const(ci))?),
            None => None,
        };
        let var = ctx.w.global_var(ptr_ty, sc, init);
        if sc == spv::SC_WORKGROUP {
            // SPIR-V 1.4+ lists Workgroup variables in OpEntryPoint interface.
            ctx.w.add_interface(var);
        }
        ctx.globals.insert(idx as u32, var);
    }
    Ok(())
}

fn emit_inst(ctx: &mut EmitCtx<'_>, inst_idx: u32) -> Result<(), String> {
    let inst = ctx.shader.m.insts[inst_idx as usize].clone();
    let v_key = V::Inst(inst_idx);
    match inst.op {
        Op::Call(func_idx, ref args) => {
            let fname = ctx.shader.m.funcs[func_idx as usize].name.as_str();
            let res = emit_dx_call(ctx, v_key, fname, inst.ty, args)?;
            if let Some(id) = res {
                ctx.vals.insert(v_key, id);
            }
            Ok(())
        }
        _ => {
            let res = alu::emit_op(ctx, inst_idx, inst.ty, &inst.op)?;
            if let Some(id) = res {
                ctx.vals.insert(v_key, id);
            }
            Ok(())
        }
    }
}

/// Dispatches `dx.op.*` calls to `resources`, `rayquery`, `textures`, `stages`, or `alu`.
fn emit_dx_call(
    ctx: &mut EmitCtx<'_>,
    inst_v: V,
    fname: &str,
    ret_ty: Ty,
    args: &[V],
) -> Result<Option<u32>, String> {
    let opcode = args
        .first()
        .and_then(|&v| ctx.const_u32_val(v))
        .ok_or_else(|| format!("dx.op call `{fname}` missing constant opcode arg"))?;

    if let Some(r) = resources::try_emit_dx_op(ctx, inst_v, fname, opcode, ret_ty, args)? {
        return Ok(r);
    }
    if let Some(r) = rayquery::try_emit_dx_op(ctx, inst_v, fname, opcode, args)? {
        return Ok(r);
    }
    if let Some(r) = textures::try_emit_dx_op(ctx, fname, opcode, ret_ty, args)? {
        return Ok(r);
    }
    if let Some(r) = stages::try_emit_dx_op(ctx, fname, opcode, ret_ty, args)? {
        return Ok(r);
    }
    if let Some(r) = alu::try_emit_dx_op(ctx, fname, opcode, ret_ty, args)? {
        return Ok(r);
    }
    Err(format!("unsupported dx.op `{fname}` (opcode {opcode})"))
}
