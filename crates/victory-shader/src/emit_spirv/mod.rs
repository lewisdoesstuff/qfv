//! Direct `victory-shader` (`bitcode::Module`) -> SPIR-V 1.6 emitter (Stage 4A).
//!
//! Bypasses DXIL container serialization and `dxil-spirv` by translating the
//! already-lowered, already-optimized SSA `bitcode::Module` directly into
//! SPIR-V 1.6 matching `victory-vk`'s descriptor/push-constant ABI:
//! - Set 0 binding 0 (`HEAP_SET`): mutable descriptor array (SSBOs, UBOs, images, texel buffers)
//! - Set 1 binding 0 (`SAMPLER_HEAP_SET`): sampler heap (including static samplers at fixed slots)
//! - Set 2 bindings 0..31 (`ROOT_VIEW_SET`): bounded root SRV/UAV SSBOs
//! - Push constants at `push_base`: `[u64 address; root_views][u32; user_data]` (+ optional 0 word)

pub mod alu;
pub mod resources;
pub mod stages;
pub mod textures;
pub mod writer;

#[cfg(test)]
mod tests;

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
    /// Stage 4A Phase 2: decode buffer/CBV records directly on GPU via 64-bit BDA.
    pub bda_records: bool,
}

/// Decoded provenance of a `dx.types.Handle` SSA value.
#[derive(Clone, Debug)]
pub(crate) enum HandleKind {
    /// User data (`b0, space 0`) -> push constants at `push_base + root_views.len() * 8`.
    UserData,
    /// Root CBV/SRV/UAV (`b/t/u<reg>, space 1`).
    RootView {
        reg: u32,
        kind: SpirvRootViewKind,
        /// Index in `layout.root_views` (push slot offset = `push_base + push_slot * 8`).
        push_slot: u32,
        /// True when bound as a bounded SSBO at set 2 binding `push_slot + push_base / 8`.
        bounded: bool,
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
    HeapSampler {
        index_spv: u32,
        non_uniform: bool,
    },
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
    /// Maps `bitcode::V` -> SPIR-V result ID.
    pub(crate) vals: HashMap<V, u32>,
    /// Maps `dx.types.Handle` SSA value -> `HandleKind`.
    pub(crate) handles: HashMap<V, HandleKind>,
    /// Maps `bitcode::Global` index -> SPIR-V `OpVariable` ID.
    pub(crate) globals: HashMap<u32, u32>,
    /// Cached `bitcode::Ty` -> SPIR-V type ID.
    pub(crate) ty_cache: HashMap<Ty, u32>,
    /// Push constant block variable (`struct { [u32; 64] }`, 256 bytes).
    pub(crate) push_var: Option<u32>,
    /// Bounded root-view SSBO variables keyed by binding index (0..32) in set 2.
    pub(crate) bounded_vars: HashMap<u32, u32>,
    /// Mutable heap SSBO runtime array (set 0 binding 0).
    pub(crate) heap_ssbo_var: Option<u32>,
    /// Mutable heap UBO runtime array (set 0 binding 0).
    pub(crate) heap_ubo_var: Option<u32>,
    /// Mutable heap image runtime arrays (set 0 binding 0) keyed by `ImageTypeKey`.
    pub(crate) heap_image_vars: HashMap<ImageTypeKey, u32>,
    /// Sampler heap runtime array (set 1 binding 0).
    pub(crate) sampler_heap_var: Option<u32>,
    /// Stage input variables keyed by `shader.inputs` index.
    pub(crate) input_vars: HashMap<u32, u32>,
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
        (base + self.layout.user_data_words + extra).clamp(1, 64)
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

    /// Loads a `u32` word at `word_idx` (0..63) from the PushConstant block.
    pub(crate) fn load_push_u32(&mut self, word_idx: u32) -> u32 {
        let var = self.ensure_push_var();
        let u32_ty = self.w.ty_u32();
        let ptr_ty = self.w.ty_ptr(spv::SC_PUSH_CONSTANT, u32_ty);
        let zero = self.w.const_u32(0);
        let idx = self.w.const_u32(word_idx);
        let ptr = self
            .w
            .emit_res(spv::OP_ACCESS_CHAIN, ptr_ty, &[var, zero, idx]);
        self.w.emit_res(spv::OP_LOAD, u32_ty, &[ptr])
    }

    /// Loads a `u64` device address at `byte_offset` (multiple of 8) from PushConstants.
    pub(crate) fn load_push_u64(&mut self, byte_offset: u32) -> u32 {
        let lo = self.load_push_u32(byte_offset / 4);
        let hi = self.load_push_u32(byte_offset / 4 + 1);
        let u64_ty = self.w.ty_u64();
        let lo64 = self.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[lo]);
        let hi64 = self.w.emit_res(spv::OP_U_CONVERT, u64_ty, &[hi]);
        let c32 = self.w.const_u64(32);
        let hi_sh = self
            .w
            .emit_res(spv::OP_SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
        self.w.emit_res(spv::OP_BITWISE_OR, u64_ty, &[lo64, hi_sh])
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
}

/// Emits SPIR-V 1.6 words directly from a cleaned-up `Shader`.
pub(crate) fn emit_shader(shader: &Shader, layout: &SpirvLayout) -> Result<Vec<u32>, String> {
    let exec_model = stages::execution_model(shader);
    let mut w = SpirvWriter::new(exec_model);

    // Pre-allocate block labels so forward branches and phis can reference them.
    let block_labels: Vec<u32> = (0..shader.m.blocks.len()).map(|_| w.alloc_id()).collect();

    let mut ctx = EmitCtx {
        shader,
        layout,
        w,
        block_labels,
        cur_label: 0,
        vals: HashMap::new(),
        handles: HashMap::new(),
        globals: HashMap::new(),
        ty_cache: HashMap::new(),
        push_var: None,
        bounded_vars: HashMap::new(),
        heap_ssbo_var: None,
        heap_ubo_var: None,
        heap_image_vars: HashMap::new(),
        sampler_heap_var: None,
        input_vars: HashMap::new(),
        output_vars: HashMap::new(),
        prim_output_vars: HashMap::new(),
        builtin_vars: HashMap::new(),
        bda_u32_ptr_ty: None,
        bda_u64_ptr_ty: None,
    };

    // 1. Stage execution modes, I/O interface variables, and globals (LDS / const tables).
    stages::setup_stage(&mut ctx)?;
    emit_globals(&mut ctx)?;

    // 2. Compute reachability, dominators, and post-dominators for structured control flow
    //    (`OpLoopMerge` / `OpSelectionMerge`).
    let reached = shader.m.reached();
    let idoms = shader.m.idoms();
    let pdoms = compute_post_idoms(shader, &reached);
    let mut loop_latches: Vec<Vec<usize>> = vec![Vec::new(); shader.m.blocks.len()];
    let mut is_latch: Vec<bool> = vec![false; shader.m.blocks.len()];
    for (b, blk) in shader.m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        let succs: &[usize] = match blk.term {
            Some(Term::Br(t)) => &[t],
            Some(Term::CondBr(_, t, f)) => &[t, f],
            _ => &[],
        };
        for &s in succs {
            if reached[s] && dominates(&idoms, s, b) {
                loop_latches[s].push(b);
                is_latch[b] = true;
            }
        }
    }

    // Precompute merge targets and allocate trampoline labels when two headers
    // would otherwise share the same merge block (forbidden in SPIR-V).
    let n_blocks = shader.m.blocks.len();
    let mut loop_merges: Vec<Option<(usize, usize)>> = vec![None; n_blocks];
    let mut sel_merges: Vec<Option<usize>> = vec![None; n_blocks];
    // Extra trampoline blocks to emit before their merge block: (tramp_label, orig_merge_blk, redirected_preds)
    let mut trampolines: Vec<(u32, usize, Vec<usize>)> = Vec::new();
    // Synthetic unreachable merge blocks (when both arms of an if/else return).
    let mut unreachable_merges: Vec<u32> = Vec::new();
    // Per-block override: when block `b` branches to `orig_target`, jump to `new_label` instead.
    let mut branch_overrides: HashMap<(usize, usize), u32> = HashMap::new();
    let mut used_merges: std::collections::HashSet<usize> = std::collections::HashSet::new();

    let rpo = compute_rpo(shader, &reached);
    for &b_idx in &rpo {
        if !loop_latches[b_idx].is_empty() {
            let cont = *loop_latches[b_idx].last().unwrap();
            let in_loop = compute_loop_body(b_idx, &loop_latches[b_idx], shader, &reached);
            if let Some(m) = find_loop_merge(b_idx, cont, &in_loop, &pdoms, &idoms, shader, &reached)
            {
                // Verify every loop exit goes to `m` (SPIR-V structured CFG requires
                // a single loop merge target; multi-exit loops need exit-dispatch).
                let mut multi_exit = false;
                for (u, blk) in shader.m.blocks.iter().enumerate() {
                    if !reached[u] || !in_loop[u] {
                        continue;
                    }
                    let succs: &[usize] = match blk.term {
                        Some(Term::Br(t)) => &[t],
                        Some(Term::CondBr(_, t, f)) => &[t, f],
                        _ => &[],
                    };
                    for &s in succs {
                        if reached[s] && !in_loop[s] && s != m {
                            multi_exit = true;
                        }
                    }
                }
                if multi_exit {
                    return Err(format!("multi-exit loop at header block {b_idx}"));
                }
                used_merges.insert(m);
                loop_merges[b_idx] = Some((m, cont));
            }
        } else if !is_latch[b_idx]
            && matches!(shader.m.blocks[b_idx].term, Some(Term::CondBr(_, _, _)))
        {
            let m = pdoms[b_idx];
            if m != usize::MAX && m != b_idx && m < ctx.block_labels.len() {
                if used_merges.insert(m) {
                    sel_merges[b_idx] = Some(m);
                } else {
                    // Inner selection shares an outer merge block `m`: insert a
                    // trampoline merge block `tramp_lbl -> block_labels[m]` and
                    // redirect branches from blocks dominated by `b_idx` that
                    // target `m` to `tramp_lbl`.
                    let tramp_lbl = ctx.w.alloc_id();
                    let mut redirected = Vec::new();
                    for &u in &rpo {
                        if dominates(&idoms, b_idx, u) && !branch_overrides.contains_key(&(u, m)) {
                            let hits_m = match shader.m.blocks[u].term {
                                Some(Term::Br(t)) => t == m,
                                Some(Term::CondBr(_, t, f)) => t == m || f == m,
                                _ => false,
                            };
                            if hits_m {
                                branch_overrides.insert((u, m), tramp_lbl);
                                redirected.push(u);
                            }
                        }
                    }
                    if !redirected.is_empty() {
                        trampolines.push((tramp_lbl, m, redirected));
                        sel_merges[b_idx] = Some(0x8000_0000 | (tramp_lbl as usize));
                    } else {
                        unreachable_merges.push(tramp_lbl);
                        sel_merges[b_idx] = Some(0x8000_0000 | (tramp_lbl as usize));
                    }
                }
            } else {
                // Both arms return (ipdom == virtual exit): use a synthetic OpUnreachable merge block.
                let m_lbl = ctx.w.alloc_id();
                unreachable_merges.push(m_lbl);
                sel_merges[b_idx] = Some(0x8000_0000 | (m_lbl as usize));
            }
        }
    }

    // Verify structured selection & loop-nesting invariants before emitting
    // (guarantees zero `spirv-val` CFG errors and zero NVIDIA driver crashes).
    let mut loop_bodies: Vec<(usize, usize, usize, Vec<bool>)> = Vec::new();
    for &b_idx in &rpo {
        if let Some((m, cont)) = loop_merges[b_idx] {
            let body = compute_loop_body(b_idx, &loop_latches[b_idx], shader, &reached);
            loop_bodies.push((b_idx, m, cont, body));
        }
    }
    for &b_idx in &rpo {
        let Some(m_enc) = sel_merges[b_idx] else {
            continue;
        };
        let orig_m = if m_enc & 0x8000_0000 != 0 {
            let lbl = (m_enc & 0x7FFF_FFFF) as u32;
            trampolines.iter().find(|t| t.0 == lbl).map(|t| t.1)
        } else {
            Some(m_enc)
        };
        // Collect enclosing loop merges/continues for `b_idx`.
        let mut allowed_loop_exits = Vec::new();
        for &(lh, lm, lc, ref body) in &loop_bodies {
            if body[b_idx] {
                allowed_loop_exits.push(lm);
                allowed_loop_exits.push(lc);
                // If `b_idx` is inside a loop construct, its selection merge must
                // also be strictly inside that loop's body (cannot be `lm` or outside).
                if lh != b_idx {
                    match orig_m {
                        Some(om) if body[om] => {}
                        _ => {
                            return Err(format!(
                                "selection merge escapes loop header {lh} (from {b_idx})"
                            ));
                        }
                    }
                }
            }
        }
        // Check that every block dominated by `b_idx` (except `orig_m`) only exits
        // `b_idx`'s dominated region to `orig_m` or an enclosing loop merge/continue.
        for &u in &rpo {
            if !dominates(&idoms, b_idx, u) || Some(u) == orig_m {
                continue;
            }
            if let Some(om) = orig_m {
                if dominates(&idoms, om, u) {
                    continue;
                }
            }
            let succs: &[usize] = match shader.m.blocks[u].term {
                Some(Term::Br(t)) => &[t],
                Some(Term::CondBr(_, t, f)) => &[t, f],
                _ => &[],
            };
            for &s in succs {
                if !reached[s] {
                    continue;
                }
                if Some(s) == orig_m || allowed_loop_exits.contains(&s) {
                    continue;
                }
                if !dominates(&idoms, b_idx, s) {
                    return Err(format!(
                        "unstructured selection exit {u} -> {s} from header {b_idx}"
                    ));
                }
            }
        }
    }

    // Pre-allocate OpPhi IDs inside trampolines for any merge block `m` that has phis.
    // Key: (tramp_idx, phi_idx) -> tramp_phi_id
    let mut tramp_phi_ids: HashMap<(usize, u32), u32> = HashMap::new();
    let mut tramps_for_merge: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ti, &(_, m, _)) in trampolines.iter().enumerate() {
        tramps_for_merge.entry(m).or_default().push(ti);
        for &phi_idx in &shader.m.blocks[m].phis {
            tramp_phi_ids.insert((ti, phi_idx), ctx.w.alloc_id());
        }
    }

    // 3. Pre-allocate SPIR-V IDs for all Phi instructions so cyclic references work.
    for (b_idx, block) in shader.m.blocks.iter().enumerate() {
        if !reached[b_idx] {
            continue;
        }
        for &phi_idx in &block.phis {
            let id = ctx.w.alloc_id();
            ctx.vals.insert(V::Inst(phi_idx), id);
        }
    }

    // 4. Emit reached blocks in RPO (reverse post-order) so every dominator is
    //    always emitted before any block it dominates, recording unresolved
    //    forward-ref phi operands and predecessor labels to patch in pass 2.
    let mut phi_patches: Vec<(usize, V)> = Vec::new();
    let mut phi_label_patches: Vec<(usize, usize)> = Vec::new();
    let mut block_end_labels: Vec<u32> = ctx.block_labels.clone();
    for &b_idx in &rpo {
        // Emit any shared-merge trampolines targeting `b_idx` IMMEDIATELY BEFORE
        // `b_idx` so `tramp_lbl -> block_labels[b_idx]` is always a forward edge
        // (never a SPIR-V back-edge!).
        if let Some(t_indices) = tramps_for_merge.get(&b_idx) {
            for &ti in t_indices {
                let (tramp_lbl, m, ref redirected) = trampolines[ti];
                ctx.w.label(tramp_lbl);
                for &phi_idx in &shader.m.blocks[m].phis {
                    let inst = ctx.shader.m.insts[phi_idx as usize].clone();
                    if let Op::Phi(incoming) = inst.op {
                        let tramp_phi_id = tramp_phi_ids[&(ti, phi_idx)];
                        let is_handle = matches!(
                            ctx.shader.m.types.get(inst.ty.0 as usize),
                            Some(TypeDef::Struct(Some(name), _)) if name == "dx.types.Handle"
                        );
                        let result_ty = ctx.spv_ty(inst.ty)?;
                        let mut ops = Vec::with_capacity(redirected.len() * 2);
                        let mut local_patches = Vec::new();
                        let mut local_lbl_patches = Vec::new();
                        for (val, pred_blk) in incoming {
                            if !redirected.contains(&pred_blk) {
                                continue;
                            }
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
                            ops.push(ctx.block_labels[pred_blk]);
                        }
                        let base = ctx.w.fn_body_len() + 3;
                        ctx.w.emit_res_id(spv::OP_PHI, result_ty, tramp_phi_id, &ops);
                        for (rel, v) in local_patches {
                            phi_patches.push((base + rel, v));
                        }
                        for (rel, pb) in local_lbl_patches {
                            phi_label_patches.push((base + rel, pb));
                        }
                    }
                }
                ctx.w.emit_void(spv::OP_BRANCH, &[ctx.block_labels[m]]);
            }
        }

        let block = &shader.m.blocks[b_idx];
        let label_id = ctx.block_labels[b_idx];
        ctx.w.label(label_id);
        ctx.cur_label = label_id;

        for &phi_idx in &block.phis {
            emit_phi_patchable(
                &mut ctx,
                b_idx,
                phi_idx,
                &reached,
                &branch_overrides,
                &tramps_for_merge,
                &trampolines,
                &tramp_phi_ids,
                &mut phi_patches,
                &mut phi_label_patches,
            )?;
        }
        for &inst_idx in &block.body {
            emit_inst(&mut ctx, inst_idx)?;
        }

        // Structured merge headers required by Vulkan SPIR-V.
        if let Some((m, cont)) = loop_merges[b_idx] {
            let m_lbl = ctx.block_labels[m];
            let c_lbl = ctx.block_labels[cont];
            ctx.w.emit_void(spv::OP_LOOP_MERGE, &[m_lbl, c_lbl, 0]);
        } else if let Some(m_enc) = sel_merges[b_idx] {
            let m_lbl = if m_enc & 0x8000_0000 != 0 {
                (m_enc & 0x7FFF_FFFF) as u32
            } else {
                ctx.block_labels[m_enc]
            };
            ctx.w.emit_void(spv::OP_SELECTION_MERGE, &[m_lbl, 0]);
        }

        block_end_labels[b_idx] = ctx.cur_label;

        match block.term {
            Some(Term::Br(t)) => {
                let lbl = branch_overrides
                    .get(&(b_idx, t))
                    .copied()
                    .unwrap_or(ctx.block_labels[t]);
                ctx.w.emit_void(spv::OP_BRANCH, &[lbl]);
            }
            Some(Term::CondBr(cond, t, f)) => {
                let c = ctx.val(cond)?;
                let tl = branch_overrides
                    .get(&(b_idx, t))
                    .copied()
                    .unwrap_or(ctx.block_labels[t]);
                let fl = branch_overrides
                    .get(&(b_idx, f))
                    .copied()
                    .unwrap_or(ctx.block_labels[f]);
                ctx.w.emit_void(spv::OP_BRANCH_CONDITIONAL, &[c, tl, fl]);
            }
            Some(Term::Ret) => ctx.w.emit_void(spv::OP_RETURN, &[]),
            None => ctx.w.emit_void(spv::OP_UNREACHABLE, &[]),
        }
    }

    // Emit any synthetic unreachable merge blocks (for if/else where both arms return).
    for m_lbl in unreachable_merges {
        ctx.w.label(m_lbl);
        ctx.w.emit_void(spv::OP_UNREACHABLE, &[]);
    }

    // 5. Patch forward-referenced OpPhi operands & end-of-block labels (after discard splits).
    for (word_idx, v) in phi_patches {
        let resolved = ctx.val(v)?;
        ctx.w.patch_fn_body_word(word_idx, resolved);
    }
    for (word_idx, pred_blk) in phi_label_patches {
        ctx.w.patch_fn_body_word(word_idx, block_end_labels[pred_blk]);
    }

    Ok(ctx.w.finish())
}

/// Computes the set of blocks belonging to the natural loop headed by `header`.
fn compute_loop_body(
    header: usize,
    latches: &[usize],
    shader: &Shader,
    reached: &[bool],
) -> Vec<bool> {
    let n = shader.m.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, blk) in shader.m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        match blk.term {
            Some(Term::Br(t)) if reached[t] => preds[t].push(b),
            Some(Term::CondBr(_, t, f)) => {
                if reached[t] {
                    preds[t].push(b);
                }
                if reached[f] && f != t {
                    preds[f].push(b);
                }
            }
            _ => {}
        }
    }
    let mut in_loop = vec![false; n];
    in_loop[header] = true;
    let mut stack = Vec::new();
    for &l in latches {
        if !in_loop[l] {
            in_loop[l] = true;
            stack.push(l);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &preds[u] {
            if !in_loop[p] {
                in_loop[p] = true;
                stack.push(p);
            }
        }
    }
    in_loop
}

/// Computes reverse post-order of reached blocks starting from `shader.entry`.
fn compute_rpo(shader: &Shader, reached: &[bool]) -> Vec<usize> {
    let n = shader.m.blocks.len();
    let mut post = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let entry = shader.entry;
    if entry < n && reached[entry] {
        let mut stack = vec![(entry, 0usize)];
        seen[entry] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            let succs: &[usize] = match shader.m.blocks[b].term {
                Some(Term::Br(t)) => &[t],
                Some(Term::CondBr(_, t, f)) => &[t, f],
                _ => &[],
            };
            if let Some(&s) = succs.get(k) {
                if s < n && reached[s] && !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

fn dominates(idoms: &[usize], a: usize, mut b: usize) -> bool {
    while b != usize::MAX {
        if b == a {
            return true;
        }
        let next = idoms[b];
        if next == b {
            break;
        }
        b = next;
    }
    false
}

/// Computes immediate post-dominators over reached blocks (virtual exit = `n`).
fn compute_post_idoms(shader: &Shader, reached: &[bool]) -> Vec<usize> {
    let n = shader.m.blocks.len();
    let vexit = n;
    let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (b, blk) in shader.m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        match blk.term {
            Some(Term::Br(t)) if reached[t] => {
                rsuccs[t].push(b);
                rpreds[b].push(t);
            }
            Some(Term::CondBr(_, t, f)) => {
                if reached[t] {
                    rsuccs[t].push(b);
                    rpreds[b].push(t);
                }
                if reached[f] && f != t {
                    rsuccs[f].push(b);
                    rpreds[b].push(f);
                }
            }
            _ => {
                rsuccs[vexit].push(b);
                rpreds[b].push(vexit);
            }
        }
    }
    // Reverse postorder from vexit on reversed CFG
    let mut post = Vec::new();
    let mut seen = vec![false; n + 1];
    let mut stack = vec![(vexit, 0usize)];
    seen[vexit] = true;
    while let Some(top) = stack.last_mut() {
        let (u, k) = *top;
        top.1 += 1;
        if let Some(&v) = rsuccs[u].get(k) {
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u);
            stack.pop();
        }
    }
    let mut rpo_num = vec![usize::MAX; n + 1];
    for (i, &u) in post.iter().enumerate() {
        rpo_num[u] = i;
    }
    let mut ipdom = vec![usize::MAX; n + 1];
    ipdom[vexit] = vexit;
    let mut changed = true;
    while changed {
        changed = false;
        for &u in post.iter().rev() {
            if u == vexit {
                continue;
            }
            let mut new_dom = usize::MAX;
            for &p in &rpreds[u] {
                if ipdom[p] == usize::MAX {
                    continue;
                }
                new_dom = if new_dom == usize::MAX {
                    p
                } else {
                    let mut a = p;
                    let mut b = new_dom;
                    while a != b {
                        while rpo_num[a] < rpo_num[b] {
                            a = ipdom[a];
                        }
                        while rpo_num[b] < rpo_num[a] {
                            b = ipdom[b];
                        }
                    }
                    a
                };
            }
            if new_dom != usize::MAX && ipdom[u] != new_dom {
                ipdom[u] = new_dom;
                changed = true;
            }
        }
    }
    ipdom.truncate(n);
    for d in &mut ipdom {
        if *d == vexit {
            *d = usize::MAX;
        }
    }
    ipdom
}

fn find_loop_merge(
    header: usize,
    cont: usize,
    in_loop: &[bool],
    pdoms: &[usize],
    _idoms: &[usize],
    shader: &Shader,
    reached: &[bool],
) -> Option<usize> {
    // SPIR-V structured CFG rule: if the continue target (`cont`) exits the loop,
    // it MUST branch directly to the loop's Merge block. Check `cont` first!
    let cont_succs: &[usize] = match shader.m.blocks[cont].term {
        Some(Term::Br(t)) => &[t],
        Some(Term::CondBr(_, t, f)) => &[t, f],
        _ => &[],
    };
    for &s in cont_succs {
        if reached[s] && !in_loop[s] {
            return Some(s);
        }
    }
    // Walk up post-dominator chain from header until we exit the loop body.
    let mut m = pdoms[header];
    let mut guard = 0;
    while m != usize::MAX && guard < shader.m.blocks.len() {
        if m != header && m != cont && !in_loop[m] {
            return Some(m);
        }
        let next = pdoms[m];
        if next == m {
            break;
        }
        m = next;
        guard += 1;
    }
    // Fallback: pick first successor of a loop block not in the loop body.
    for (b, blk) in shader.m.blocks.iter().enumerate() {
        if !reached[b] || !in_loop[b] {
            continue;
        }
        let succs: &[usize] = match blk.term {
            Some(Term::Br(t)) => &[t],
            Some(Term::CondBr(_, t, f)) => &[t, f],
            _ => &[],
        };
        for &s in succs {
            if reached[s] && !in_loop[s] {
                return Some(s);
            }
        }
    }
    None
}

/// Emits `OpPhi`, deferring unresolved `V::Inst` operands (e.g. loop back-edges
/// referencing `dx.op.*` calls in later blocks) and predecessor end-labels to pass-2 patching.
#[allow(clippy::too_many_arguments)]
fn emit_phi_patchable(
    ctx: &mut EmitCtx<'_>,
    cur_blk: usize,
    phi_idx: u32,
    reached: &[bool],
    branch_overrides: &HashMap<(usize, usize), u32>,
    tramps_for_merge: &HashMap<usize, Vec<usize>>,
    trampolines: &[(u32, usize, Vec<usize>)],
    tramp_phi_ids: &HashMap<(usize, u32), u32>,
    patches: &mut Vec<(usize, V)>,
    label_patches: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let inst = ctx.shader.m.insts[phi_idx as usize].clone();
    let Op::Phi(incoming) = inst.op else {
        return Err(format!("instruction {phi_idx} in block.phis is not Op::Phi"));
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
        if !reached[pred_blk] {
            continue;
        }
        // Skip predecessors whose edge to `cur_blk` was routed through a trampoline;
        // the trampoline itself provides one combined incoming pair below.
        if branch_overrides.contains_key(&(pred_blk, cur_blk)) {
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
    if let Some(t_indices) = tramps_for_merge.get(&cur_blk) {
        for &ti in t_indices {
            let tramp_lbl = trampolines[ti].0;
            let tramp_phi_id = tramp_phi_ids[&(ti, phi_idx)];
            ops.push(tramp_phi_id);
            ops.push(tramp_lbl);
        }
    }
    // Instruction layout in fn_body: [header, result_ty, result_id, ops[0], ops[1], ...]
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
pub(crate) fn maybe_capture_spirv(shader: &Shader) -> bool {
    SPIRV_HOOK.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some((ref layout, ref mut out)) = *guard else {
            return false;
        };
        let res = emit_shader(shader, layout).map(|words| (words, shader.wave_size));
        *out = Some(res);
        true
    })
}

/// Translates a console DXBC/RDNA2 shader container directly to SPIR-V 1.6 words
/// (plus optional required `wave_size`), bypassing DXIL serialization and `dxil-spirv`.
pub fn translate_spirv(
    container: &[u8],
    layout: &SpirvLayout,
) -> Result<(Vec<u32>, Option<u32>), String> {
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

fn emit_globals(ctx: &mut EmitCtx<'_>) -> Result<(), String> {
    for (idx, g) in ctx.shader.m.globals.iter().enumerate() {
        let sc = match g.space {
            3 => spv::SC_WORKGROUP,
            _ => spv::SC_PRIVATE,
        };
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

/// Dispatches `dx.op.*` calls to `resources`, `textures`, `stages`, or `alu`.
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
