//! Step 5b: the TLAS instance remap pass.
//!
//! The title writes its TLAS instance arrays on the card (the console's
//! 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` records, laid out like
//! [`vk::AccelerationStructureInstanceKHR`]), so the host never sees them. This
//! pass reads `count` such records at `src_va`, writes them to a scratch buffer
//! at `dst_va` with the BLAS reference (dwords 14..16) translated from the
//! console's address to the host BLAS's [`vk::DeviceAddress`], and the result
//! goes straight to [`super::build_tlas_from_buffer`].
//!
//! # The records
//! Dwords 0..12 (the 3x4 row-major transform), 12 (`instanceCustomIndex` low 24
//! bits, `mask` high 8) and 13 (`instanceShaderBindingTableRecordOffset` low 24
//! bits, `flags` high 8) are copied. Dwords 14 and 15 are the BLAS reference,
//! looked up in a [`RemapTable`]. An instance whose console address is not in
//! the table (a BLAS the host never built, or null) gets reference `0` *and its
//! `mask` cleared*, so the builder treats it as inactive and no ray can hit it.
//!
//! # The table
//! A power-of-two open-addressed hash table of 16-byte entries
//! `{ console_va: u64, host_va: u64 }` (`console_va == 0` is an empty slot),
//! built on the CPU by [`RemapTable::build`] and uploaded by the caller to a
//! buffer whose address it passes to [`RemapPass::record`]. A probe starts at
//! `hash(console_va) & mask` and goes up one slot at a time for at most
//! [`MAX_PROBES`] slots; the builder grows the table until every entry sits
//! within that bound, so a lookup that meets an empty slot (or runs out of
//! probes) is a miss.
//!
//! # The program
//! SPIR-V assembled here ([`program`]): one invocation per instance, push
//! constants only (`src_va`, `dst_va`, `table_va`, `table_mask`, `count`) and
//! every access through `PhysicalStorageBuffer` pointers, so the pipeline has no
//! descriptor sets. All accesses are 4-byte aligned dword loads and stores, so
//! the source records need only 4-byte alignment; `dst_va` needs the 16 bytes
//! `build_tlas_from_buffer` asks for.
//!
//! # Barriers (caller's)
//! The pass reads the source records and the table and writes the destination
//! records in the compute stage. Whatever wrote those inputs earlier needs the
//! caller's barrier to `COMPUTE_SHADER` / `SHADER_READ`; [`RemapPass::barrier`]
//! makes the output visible to the TLAS build.

use ash::vk;

use crate::shader::pipeline::WithRobustness;

use super::Accel;
use crate::device::Device;

/// [`RemapPass::barrier`]'s dependency: the remap dispatches' writes before
/// the TLAS builds read them.
pub const REMAP_BARRIER: super::Dep = (
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::SHADER_WRITE,
    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::SHADER_READ.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw(),
    ),
);
use crate::error::{Error, Result};

/// Slots a lookup (the builder's and the shader's) looks at before it calls
/// the address unmapped.
pub const MAX_PROBES: u32 = 64;

/// Invocations per workgroup (`LocalSize` of the program).
const GROUP: u32 = 64;
/// The most workgroups one dispatch is asked for (the Vulkan minimum of
/// `maxComputeWorkGroupCount[0]`): 4,194,240 instances.
const MAX_GROUPS: u32 = 65_535;
/// Bytes of one instance record.
const RECORD: u64 = 64;
/// Bytes of one table entry.
const ENTRY: u64 = 16;

// ---------------------------------------------------------------------------
// The CPU side of the table

/// The table's hash of a console address: both halves mixed, then
/// `lowbias32`. The program computes exactly this, so keep them together.
pub fn hash(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9E37_79B1);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

/// A built remap table: `2 * slots` little-endian `u64`s, `[console_va,
/// host_va]` per slot, and the slot mask (`slots - 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemapTable {
    words: Vec<u64>,
    mask: u32,
    used: usize,
}

impl RemapTable {
    /// The table for `entries` (`(console_va, host_va)`). An entry with a zero
    /// address on either side cannot be told from "unmapped" and is dropped; a
    /// console address given twice keeps its last host address. At most half
    /// the slots are full, and every entry is within [`MAX_PROBES`] slots of its
    /// home slot.
    ///
    /// # Panics
    /// If the entries cannot be placed even in a table 32 times their number
    /// (more than [`MAX_PROBES`] distinct addresses with one 32-bit [`hash`]).
    pub fn build(entries: &[(u64, u64)]) -> RemapTable {
        let live: Vec<(u64, u64)> = entries
            .iter()
            .copied()
            .filter(|&(c, h)| c != 0 && h != 0)
            .collect();
        Self::build_live(live)
    }

    /// As [`Self::build`], but an entry with host address 0 is kept as a
    /// *masked* key (a tombstone, as [`Self::clone_with_updates`] leaves):
    /// a lookup of it is a miss (the program clears the instance's mask) and
    /// the program still stamps bit 63 of its slot's host word when an
    /// instance names it, so the CPU learns that an evicted BLAS is wanted
    /// (`victory-gpu` `vkrt::recipes`). A live entry and a masked one for
    /// the same console address: the later wins, as for duplicates.
    ///
    /// # Panics
    /// As [`Self::build`].
    pub fn build_with_masked(entries: &[(u64, u64)]) -> RemapTable {
        let live: Vec<(u64, u64)> = entries.iter().copied().filter(|&(c, _)| c != 0).collect();
        Self::build_live(live)
    }

    fn build_live(live: Vec<(u64, u64)>) -> RemapTable {
        let mut slots = (live.len().max(1) * 2).next_power_of_two().max(2);
        let limit = (live.len() * 32).next_power_of_two().max(1024);
        loop {
            if let Some((words, used)) = fill(&live, slots) {
                return RemapTable {
                    words,
                    mask: (slots - 1) as u32,
                    used,
                };
            }
            assert!(
                slots < limit,
                "remap table: {} entries do not fit {MAX_PROBES} probes in {slots} slots",
                live.len()
            );
            slots *= 2;
        }
    }

    /// Clones `self` and applies additive, overwrite, and tombstone-removal
    /// (`h == 0`) `(console_va, host_va)` entries in place without rehashing
    /// existing slots. Returns `None` if load factor would exceed 0.5 or a
    /// probe would exceed [`MAX_PROBES`] (caller falls back to [`Self::build`]).
    pub fn clone_with_updates(&self, updates: &[(u64, u64)]) -> Option<RemapTable> {
        let max_used = self.slots() / 2;
        let mut next = self.clone();
        for &(c, h) in updates {
            if c == 0 {
                continue;
            }
            let home = hash(c);
            if h == 0 {
                // Wave H3a: tombstone removal — keep `key == c` intact so
                // linear probing stays valid, and zero `host_va` so both CPU
                // `lookup` and the GPU remap shader treat it as a miss.
                for step in 0..MAX_PROBES {
                    let s = (home.wrapping_add(step) & next.mask) as usize;
                    let key = next.words[2 * s];
                    if key == 0 {
                        break;
                    }
                    if key == c {
                        next.words[2 * s + 1] = 0;
                        break;
                    }
                }
                continue;
            }
            let mut placed = false;
            for step in 0..MAX_PROBES {
                let s = (home.wrapping_add(step) & next.mask) as usize;
                let key = next.words[2 * s];
                if key == c {
                    next.words[2 * s + 1] = h;
                    placed = true;
                    break;
                }
                if key == 0 {
                    if next.used >= max_used {
                        return None;
                    }
                    next.words[2 * s] = c;
                    next.words[2 * s + 1] = h;
                    next.used += 1;
                    placed = true;
                    break;
                }
            }
            if !placed {
                return None;
            }
        }
        Some(next)
    }

    /// `[console_va, host_va]` per slot, `slots() * 2` words.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// `slots - 1`: the `table_mask` of [`RemapPass::record`].
    pub fn mask(&self) -> u32 {
        self.mask
    }

    /// Slots (a power of two).
    pub fn slots(&self) -> usize {
        self.words.len() / 2
    }

    /// Bytes to upload (`slots * 16`).
    pub fn bytes(&self) -> u64 {
        self.words.len() as u64 * 8
    }

    /// The host address of `console_va`, looked up the way the program does;
    /// `None` is a miss.
    pub fn lookup(&self, console_va: u64) -> Option<u64> {
        let home = hash(console_va);
        for step in 0..MAX_PROBES {
            let s = (home.wrapping_add(step) & self.mask) as usize;
            let key = self.words[2 * s];
            if key == 0 {
                return None;
            }
            if key == console_va {
                let v = self.words[2 * s + 1];
                return (v != 0).then_some(v);
            }
        }
        None
    }

    /// The table as the 32-bit words the card reads (little-endian halves),
    /// for writing into a mapped buffer.
    pub fn write_to(&self, dst: &mut [u32]) {
        assert!(
            dst.len() >= self.words.len() * 2,
            "remap table: buffer too small"
        );
        #[cfg(target_endian = "little")]
        {
            // SAFETY: little-endian `[u64]` has identical byte layout to
            // `[lo_u32, hi_u32]` pairs and `dst` has at least `words.len()*2`
            // elements.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.words.as_ptr().cast::<u32>(),
                    dst.as_mut_ptr(),
                    self.words.len() * 2,
                );
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (w, out) in self.words.iter().zip(dst.chunks_exact_mut(2)) {
                out[0] = *w as u32;
                out[1] = (*w >> 32) as u32;
            }
        }
    }
}

/// Linear-probing insert of every entry into `slots` slots; `None` when one
/// does not fit within [`MAX_PROBES`].
fn fill(live: &[(u64, u64)], slots: usize) -> Option<(Vec<u64>, usize)> {
    let mask = (slots - 1) as u32;
    let mut words = vec![0u64; slots * 2];
    let mut used = 0usize;
    for &(c, h) in live {
        let home = hash(c);
        let mut placed = false;
        for step in 0..MAX_PROBES {
            let s = (home.wrapping_add(step) & mask) as usize;
            let key = words[2 * s];
            if key == 0 || key == c {
                if key == 0 {
                    used += 1;
                }
                words[2 * s] = c;
                words[2 * s + 1] = h;
                placed = true;
                break;
            }
        }
        if !placed {
            return None;
        }
    }
    Some((words, used))
}

/// [`RemapTable::build`] as the plain pair: the flat `[console_va, host_va]`
/// words and the slot mask.
pub fn build_table(entries: &[(u64, u64)]) -> (Vec<u64>, u32) {
    let t = RemapTable::build(entries);
    (t.words, t.mask)
}

// ---------------------------------------------------------------------------
// The program

/// A small SPIR-V assembler: just enough for [`program`]. Ids are handed out
/// in order; the sections are joined in the order the spec wants them.
struct Asm {
    next: u32,
    annot: Vec<u32>,
    types: Vec<u32>,
    code: Vec<u32>,
    k32: std::collections::HashMap<u32, u32>,
    k64: std::collections::HashMap<u64, u32>,
    u32t: u32,
    u64t: u32,
    psb_u32: u32,
}

/// One instruction: `(words << 16) | opcode`, then the operands.
fn emit(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

// Opcodes and enumerants used (SPIR-V 1.6 spec).
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_I_ADD: u32 = 128;
const OP_I_MUL: u32 = 132;
const OP_LOGICAL_AND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_U_LESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_ATOMIC_I_ADD: u32 = 234;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_PSB_ADDRESSES: u32 = 5347;
const ADDRESSING_PSB64: u32 = 5348;
const MEMORY_GLSL450: u32 = 1;
const MODEL_GLCOMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;
const SC_INPUT: u32 = 1;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_FUNCTION: u32 = 7;
const SC_PSB: u32 = 5349;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
/// `MemoryAccess::Aligned`: required on every PhysicalStorageBuffer access.
const MEM_ALIGNED: u32 = 2;

impl Asm {
    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

    /// A type (or other result-first declaration) in the types section.
    fn ty(&mut self, op: u32, operands: &[u32]) -> u32 {
        let r = self.id();
        let mut w = vec![r];
        w.extend_from_slice(operands);
        emit(&mut self.types, op, &w);
        r
    }

    fn c32(&mut self, v: u32) -> u32 {
        if let Some(&i) = self.k32.get(&v) {
            return i;
        }
        let t = self.u32t;
        let r = self.id();
        emit(&mut self.types, OP_CONSTANT, &[t, r, v]);
        self.k32.insert(v, r);
        r
    }

    fn c64(&mut self, v: u64) -> u32 {
        if let Some(&i) = self.k64.get(&v) {
            return i;
        }
        let t = self.u64t;
        let r = self.id();
        emit(
            &mut self.types,
            OP_CONSTANT,
            &[t, r, v as u32, (v >> 32) as u32],
        );
        self.k64.insert(v, r);
        r
    }

    /// An instruction with a result type and id, in the function body.
    fn op(&mut self, op: u32, ty: u32, operands: &[u32]) -> u32 {
        let r = self.id();
        let mut w = vec![ty, r];
        w.extend_from_slice(operands);
        emit(&mut self.code, op, &w);
        r
    }

    /// An instruction without a result, in the function body.
    fn stmt(&mut self, op: u32, operands: &[u32]) {
        emit(&mut self.code, op, operands);
    }

    fn label(&mut self, id: u32) {
        self.stmt(OP_LABEL, &[id]);
    }

    /// Pointer to dword `idx` (an id) of the `Words` block behind `base`.
    fn word_ptr(&mut self, base: u32, idx: u32) -> u32 {
        let c0 = self.c32(0);
        let t = self.psb_u32;
        self.op(OP_ACCESS_CHAIN, t, &[base, c0, idx])
    }

    fn load_word(&mut self, base: u32, k: u32) -> u32 {
        let idx = self.c32(k);
        let p = self.word_ptr(base, idx);
        let t = self.u32t;
        self.op(OP_LOAD, t, &[p, MEM_ALIGNED, 4])
    }

    fn store_word(&mut self, base: u32, k: u32, v: u32) {
        let idx = self.c32(k);
        let p = self.word_ptr(base, idx);
        self.stmt(OP_STORE, &[p, v, MEM_ALIGNED, 4]);
    }

    fn atomic_add_word(&mut self, base: u32, k: u32, v: u32) {
        let idx = self.c32(k);
        let p = self.word_ptr(base, idx);
        let scope_dev = self.c32(1); // Scope::Device
        let sem_none = self.c32(0); // MemorySemantics::None (Relaxed)
        let t = self.u32t;
        let _ = self.op(OP_ATOMIC_I_ADD, t, &[p, scope_dev, sem_none, v]);
    }

    fn iop(&mut self, op: u32, a: u32, b: u32) -> u32 {
        let t = self.u32t;
        self.op(op, t, &[a, b])
    }

    fn lop(&mut self, op: u32, ty: u32, a: u32, b: u32) -> u32 {
        self.op(op, ty, &[a, b])
    }
}

/// `VICTORY_VK_RT_REMAP_OPT` (default on; `=0` legacy scalar remap shader):
/// vectorizes the 64-byte TLAS instance copy (4× `uvec4`) and 16-byte remap
/// table probe (`uvec4`), and skips the bit-31 liveness write into PCIe BAR
/// unless [`FLAG_SAMPLE_LIVENESS`] is set in push constants.
pub fn remap_opt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RT_REMAP_OPT").map_or(true, |v| v != "0"))
}

/// Push flag: stamp bit 31 of the remap table entry's `host_hi` word on hit
/// for periodic CPU-side BLAS liveness harvesting (`sample_liveness` frames).
pub const FLAG_SAMPLE_LIVENESS: u32 = 1;

/// What an instance record keeps of its dword 13: the shader table offset (24
/// bits) and, of the eight flag bits above it, the four that Vulkan's
/// `VkGeometryInstanceFlagsKHR` defines without an extension (culling off,
/// facing flipped, opaque, not opaque: D3D12's, bit for bit). The title sets
/// two more (0xC0) that mean something to the console's builder only; a set
/// bit without a meaning is invalid in Vulkan.
pub const FLAGS_KEPT: u32 = 0x00FF_FFFF
    | (vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw()
        | vk::GeometryInstanceFlagsKHR::TRIANGLE_FLIP_FACING.as_raw()
        | vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE.as_raw()
        | vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE.as_raw())
        << 24;

/// The remap program, as SPIR-V 1.6 words (`vulkan1.3`, compute, local size
/// 64). The GLSL it stands for (`GL_EXT_buffer_reference`, int64):
///
/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint w[]; };
/// layout(push_constant) uniform P {
///     uint64_t src_va; uint64_t dst_va; uint64_t table_va; uint table_mask; uint count;
/// } p;
/// uint hash(uint lo, uint hi) {            // = remap::hash
///     uint h = lo ^ (hi * 0x9E3779B1u);
///     h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu;
///     return h ^ (h >> 16);
/// }
/// void main() {
///     uint i = gl_GlobalInvocationID.x;
///     if (i >= p.count) return;
///     Words src = Words(p.src_va + uint64_t(i) * 64ul);
///     Words dst = Words(p.dst_va + uint64_t(i) * 64ul);
///     for (uint k = 0; k < 12; k++) dst.w[k] = src.w[k];   // unrolled
///     dst.w[13] = src.w[13] & FLAGS_KEPT;
///     uint w12 = src.w[12];
///     uint lo = src.w[14], hi = src.w[15];
///     uint h = hash(lo, hi);
///     uint hlo = 0, hhi = 0;
///     for (uint step = 0; step < 64; step++) {
///         Words e = Words(p.table_va + uint64_t((h + step) & p.table_mask) * 16ul);
///         uint elo = e.w[0], ehi = e.w[1];
///         if ((elo | ehi) == 0u) break;                 // empty slot: miss
///         if (elo == lo && ehi == hi) { hlo = e.w[2]; hhi = e.w[3]; break; }
///     }
///     bool miss = (hlo | hhi) == 0u;
///     dst.w[12] = miss ? (w12 & 0x00FFFFFFu) : w12;     // clear `mask`
///     dst.w[14] = hlo; dst.w[15] = hhi;
/// }
/// ```
/// The optimized remap program (`VICTORY_VK_RT_REMAP_OPT`, default on):
/// copies the 64-byte instance record as 4× `uvec4` (16-byte aligned),
/// loads each 16-byte remap table entry as a single `uvec4`, and gates the
/// bit-31 liveness write into `table_va` on `(p.flags & FLAG_SAMPLE_LIVENESS)`.
///
/// Requires `src_va`, `dst_va`, and `table_va` to be 16-byte aligned;
/// [`RemapPass`] falls back to [`program_scalar`] otherwise.
pub fn program() -> Vec<u32> {
    let mut a = Asm {
        next: 1,
        annot: Vec::new(),
        types: Vec::new(),
        code: Vec::new(),
        k32: Default::default(),
        k64: Default::default(),
        u32t: 0,
        u64t: 0,
        psb_u32: 0,
    };
    // Types.
    let void = a.ty(OP_TYPE_VOID, &[]);
    let void_fn = a.ty(OP_TYPE_FUNCTION, &[void]);
    let u32t = a.ty(OP_TYPE_INT, &[32, 0]);
    let u64t = a.ty(OP_TYPE_INT, &[64, 0]);
    a.u32t = u32t;
    a.u64t = u64t;
    let boolt = a.ty(OP_TYPE_BOOL, &[]);
    let v3 = a.ty(OP_TYPE_VECTOR, &[u32t, 3]);
    let v4 = a.ty(OP_TYPE_VECTOR, &[u32t, 4]);
    let in_v3 = a.ty(OP_TYPE_POINTER, &[SC_INPUT, v3]);
    let in_u32 = a.ty(OP_TYPE_POINTER, &[SC_INPUT, u32t]);
    let pc_struct = a.ty(OP_TYPE_STRUCT, &[u64t, u64t, u64t, u64t, u32t, u32t, u32t]);
    let pc_ptr = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, pc_struct]);
    let pc_u64 = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, u64t]);
    let pc_u32 = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, u32t]);
    let rarr = a.ty(OP_TYPE_RUNTIME_ARRAY, &[u32t]);
    let words = a.ty(OP_TYPE_STRUCT, &[rarr]);
    let psb_words = a.ty(OP_TYPE_POINTER, &[SC_PSB, words]);
    let psb_u32 = a.ty(OP_TYPE_POINTER, &[SC_PSB, u32t]);
    a.psb_u32 = psb_u32;
    let rarr_v4 = a.ty(OP_TYPE_RUNTIME_ARRAY, &[v4]);
    let vecs = a.ty(OP_TYPE_STRUCT, &[rarr_v4]);
    let psb_vecs = a.ty(OP_TYPE_POINTER, &[SC_PSB, vecs]);
    let psb_v4 = a.ty(OP_TYPE_POINTER, &[SC_PSB, v4]);
    let fn_u32 = a.ty(OP_TYPE_POINTER, &[SC_FUNCTION, u32t]);
    // Global variables: the invocation id and the push block.
    let gid = a.id();
    emit(&mut a.types, OP_VARIABLE, &[in_v3, gid, SC_INPUT]);
    let pc = a.id();
    emit(&mut a.types, OP_VARIABLE, &[pc_ptr, pc, SC_PUSH_CONSTANT]);
    // Decorations.
    emit(
        &mut a.annot,
        OP_DECORATE,
        &[gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    emit(&mut a.annot, OP_DECORATE, &[pc_struct, DEC_BLOCK]);
    for (m, off) in [0u32, 8, 16, 24, 32, 36, 40].into_iter().enumerate() {
        emit(
            &mut a.annot,
            OP_MEMBER_DECORATE,
            &[pc_struct, m as u32, DEC_OFFSET, off],
        );
    }
    emit(&mut a.annot, OP_DECORATE, &[rarr, DEC_ARRAY_STRIDE, 4]);
    emit(&mut a.annot, OP_DECORATE, &[words, DEC_BLOCK]);
    emit(&mut a.annot, OP_MEMBER_DECORATE, &[words, 0, DEC_OFFSET, 0]);
    emit(&mut a.annot, OP_DECORATE, &[rarr_v4, DEC_ARRAY_STRIDE, 16]);
    emit(&mut a.annot, OP_DECORATE, &[vecs, DEC_BLOCK]);
    emit(&mut a.annot, OP_MEMBER_DECORATE, &[vecs, 0, DEC_OFFSET, 0]);

    // The function: blocks in structured order.
    let f = a.id();
    let l_entry = a.id();
    let l_ret = a.id();
    let l_main = a.id();
    let l_head = a.id();
    let l_cond = a.id();
    let l_body = a.id();
    let l_brk = a.id();
    let l_b1 = a.id();
    let l_hit = a.id();
    let l_mark = a.id();
    let l_mark_done = a.id();
    let l_b2 = a.id();
    let l_cont = a.id();
    let l_end = a.id();
    let l_miss = a.id();
    let l_done = a.id();
    emit(&mut a.code, OP_FUNCTION, &[void, f, 0, void_fn]);
    a.label(l_entry);
    let v_step = a.op(OP_VARIABLE, fn_u32, &[SC_FUNCTION]);
    let v_hlo = a.op(OP_VARIABLE, fn_u32, &[SC_FUNCTION]);
    let v_hhi = a.op(OP_VARIABLE, fn_u32, &[SC_FUNCTION]);
    let c0 = a.c32(0);
    let c1 = a.c32(1);
    let gx = a.op(OP_ACCESS_CHAIN, in_u32, &[gid, c0]);
    let i = a.op(OP_LOAD, u32t, &[gx]);
    let ld32 = |a: &mut Asm, member: u32| -> u32 {
        let m = a.c32(member);
        let p = a.op(OP_ACCESS_CHAIN, pc_u32, &[pc, m]);
        a.op(OP_LOAD, u32t, &[p])
    };
    let ld64 = |a: &mut Asm, member: u32| -> u32 {
        let m = a.c32(member);
        let p = a.op(OP_ACCESS_CHAIN, pc_u64, &[pc, m]);
        a.op(OP_LOAD, u64t, &[p])
    };
    let count = ld32(&mut a, 5);
    let oob = a.op(OP_U_GREATER_THAN_EQUAL, boolt, &[i, count]);
    a.stmt(OP_SELECTION_MERGE, &[l_main, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[oob, l_ret, l_main]);
    a.label(l_ret);
    a.stmt(OP_RETURN, &[]);

    a.label(l_main);
    let src_va = ld64(&mut a, 0);
    let dst_va = ld64(&mut a, 1);
    let table_va = ld64(&mut a, 2);
    let stats_va = ld64(&mut a, 3);
    let tmask = ld32(&mut a, 4);
    let flags = ld32(&mut a, 6);
    let c_live = a.c32(FLAG_SAMPLE_LIVENESS);
    let live_bit = a.iop(OP_BITWISE_AND, flags, c_live);
    let do_liveness = a.lop(OP_I_NOT_EQUAL, boolt, live_bit, c0);
    let i64v = a.op(OP_U_CONVERT, u64t, &[i]);
    let c_rec = a.c64(RECORD);
    let off = a.lop(OP_I_MUL, u64t, i64v, c_rec);
    let sp = a.lop(OP_I_ADD, u64t, src_va, off);
    let dp = a.lop(OP_I_ADD, u64t, dst_va, off);
    let svbase = a.op(OP_CONVERT_U_TO_PTR, psb_vecs, &[sp]);
    let dvbase = a.op(OP_CONVERT_U_TO_PTR, psb_vecs, &[dp]);
    // Copy the 64-byte instance record as 4x uvec4 (16-byte aligned).
    for q in 0..3u32 {
        let qidx = a.c32(q);
        let sp_q = a.op(OP_ACCESS_CHAIN, psb_v4, &[svbase, c0, qidx]);
        let vq = a.op(OP_LOAD, v4, &[sp_q, MEM_ALIGNED, 16]);
        let dp_q = a.op(OP_ACCESS_CHAIN, psb_v4, &[dvbase, c0, qidx]);
        a.stmt(OP_STORE, &[dp_q, vq, MEM_ALIGNED, 16]);
    }
    let c3 = a.c32(3);
    let sp_q3 = a.op(OP_ACCESS_CHAIN, psb_v4, &[svbase, c0, c3]);
    let q3 = a.op(OP_LOAD, v4, &[sp_q3, MEM_ALIGNED, 16]);
    let w12 = a.op(OP_COMPOSITE_EXTRACT, u32t, &[q3, 0]);
    let w13 = a.op(OP_COMPOSITE_EXTRACT, u32t, &[q3, 1]);
    let lo = a.op(OP_COMPOSITE_EXTRACT, u32t, &[q3, 2]);
    let hi = a.op(OP_COMPOSITE_EXTRACT, u32t, &[q3, 3]);
    let c_flags = a.c32(FLAGS_KEPT);
    let w13_out = a.iop(OP_BITWISE_AND, w13, c_flags);
    // hash(lo, hi), as `super::hash`.
    let k_phi = a.c32(0x9E37_79B1);
    let k_m1 = a.c32(0x7FEB_352D);
    let k_m2 = a.c32(0x846C_A68B);
    let c15 = a.c32(15);
    let c16 = a.c32(16);
    let t = a.iop(OP_I_MUL, hi, k_phi);
    let h0 = a.iop(OP_BITWISE_XOR, lo, t);
    let s = a.iop(OP_SHIFT_RIGHT_LOGICAL, h0, c16);
    let h1 = a.iop(OP_BITWISE_XOR, h0, s);
    let h2 = a.iop(OP_I_MUL, h1, k_m1);
    let s = a.iop(OP_SHIFT_RIGHT_LOGICAL, h2, c15);
    let h3 = a.iop(OP_BITWISE_XOR, h2, s);
    let h4 = a.iop(OP_I_MUL, h3, k_m2);
    let s = a.iop(OP_SHIFT_RIGHT_LOGICAL, h4, c16);
    let h = a.iop(OP_BITWISE_XOR, h4, s);
    a.stmt(OP_STORE, &[v_step, c0]);
    a.stmt(OP_STORE, &[v_hlo, c0]);
    a.stmt(OP_STORE, &[v_hhi, c0]);
    a.stmt(OP_BRANCH, &[l_head]);

    // for (step = 0; step < MAX_PROBES; step++) { ... }
    a.label(l_head);
    a.stmt(OP_LOOP_MERGE, &[l_end, l_cont, 0]);
    a.stmt(OP_BRANCH, &[l_cond]);
    a.label(l_cond);
    let st = a.op(OP_LOAD, u32t, &[v_step]);
    let c_probes = a.c32(MAX_PROBES);
    let more = a.op(OP_U_LESS_THAN, boolt, &[st, c_probes]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[more, l_body, l_end]);

    a.label(l_body);
    let st = a.op(OP_LOAD, u32t, &[v_step]);
    let sum = a.iop(OP_I_ADD, h, st);
    let slot = a.iop(OP_BITWISE_AND, sum, tmask);
    let slot64 = a.op(OP_U_CONVERT, u64t, &[slot]);
    let c_entry = a.c64(ENTRY);
    let eoff = a.lop(OP_I_MUL, u64t, slot64, c_entry);
    let ep = a.lop(OP_I_ADD, u64t, table_va, eoff);
    let tvb = a.op(OP_CONVERT_U_TO_PTR, psb_vecs, &[ep]);
    let ep_v4 = a.op(OP_ACCESS_CHAIN, psb_v4, &[tvb, c0, c0]);
    let ev = a.op(OP_LOAD, v4, &[ep_v4, MEM_ALIGNED, 16]);
    let elo = a.op(OP_COMPOSITE_EXTRACT, u32t, &[ev, 0]);
    let ehi = a.op(OP_COMPOSITE_EXTRACT, u32t, &[ev, 1]);
    let either = a.iop(OP_BITWISE_OR, elo, ehi);
    let empty = a.lop(OP_I_EQUAL, boolt, either, c0);
    a.stmt(OP_SELECTION_MERGE, &[l_b1, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[empty, l_brk, l_b1]);
    a.label(l_brk);
    a.stmt(OP_BRANCH, &[l_end]);
    a.label(l_b1);
    let e_lo = a.lop(OP_I_EQUAL, boolt, elo, lo);
    let e_hi = a.lop(OP_I_EQUAL, boolt, ehi, hi);
    let same = a.lop(OP_LOGICAL_AND, boolt, e_lo, e_hi);
    a.stmt(OP_SELECTION_MERGE, &[l_b2, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[same, l_hit, l_b2]);
    a.label(l_hit);
    let host_lo = a.op(OP_COMPOSITE_EXTRACT, u32t, &[ev, 2]);
    let raw_hi = a.op(OP_COMPOSITE_EXTRACT, u32t, &[ev, 3]);
    // Bit 31 of `host_hi` (bit 63 of the 64-bit host device address) is always
    // 0 on 48-bit GPU virtual addresses. Stamp it on hit ONLY when the push
    // constant requests liveness sampling (1/64 frames), avoiding PCIe BAR
    // writes on the other 63/64 frames.
    let c_hi_mask = a.c32(0x7FFF_FFFF);
    let c_used_bit = a.c32(0x8000_0000);
    let host_hi = a.iop(OP_BITWISE_AND, raw_hi, c_hi_mask);
    let used_flag = a.iop(OP_BITWISE_AND, raw_hi, c_used_bit);
    let not_marked = a.lop(OP_I_EQUAL, boolt, used_flag, c0);
    let should_mark = a.lop(OP_LOGICAL_AND, boolt, do_liveness, not_marked);
    a.stmt(OP_SELECTION_MERGE, &[l_mark_done, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[should_mark, l_mark, l_mark_done]);
    a.label(l_mark);
    let tb = a.op(OP_CONVERT_U_TO_PTR, psb_words, &[ep]);
    let marked_hi = a.iop(OP_BITWISE_OR, raw_hi, c_used_bit);
    a.store_word(tb, 3, marked_hi);
    a.stmt(OP_BRANCH, &[l_mark_done]);
    a.label(l_mark_done);
    a.stmt(OP_STORE, &[v_hlo, host_lo]);
    a.stmt(OP_STORE, &[v_hhi, host_hi]);
    a.stmt(OP_BRANCH, &[l_end]);
    a.label(l_b2);
    a.stmt(OP_BRANCH, &[l_cont]);
    a.label(l_cont);
    let st = a.op(OP_LOAD, u32t, &[v_step]);
    let next = a.iop(OP_I_ADD, st, c1);
    a.stmt(OP_STORE, &[v_step, next]);
    a.stmt(OP_BRANCH, &[l_head]);

    // Unmapped (no hit, or a zero host address): clear the instance mask.
    a.label(l_end);
    let hl = a.op(OP_LOAD, u32t, &[v_hlo]);
    let hh = a.op(OP_LOAD, u32t, &[v_hhi]);
    let any = a.iop(OP_BITWISE_OR, hl, hh);
    let miss = a.lop(OP_I_EQUAL, boolt, any, c0);
    let c_low24 = a.c32(0x00FF_FFFF);
    let w12_cleared = a.iop(OP_BITWISE_AND, w12, c_low24);
    let w12_out = a.op(OP_SELECT, u32t, &[miss, w12_cleared, w12]);
    let q3_out = a.op(OP_COMPOSITE_CONSTRUCT, v4, &[w12_out, w13_out, hl, hh]);
    let dp_q3 = a.op(OP_ACCESS_CHAIN, psb_v4, &[dvbase, c0, c3]);
    a.stmt(OP_STORE, &[dp_q3, q3_out, MEM_ALIGNED, 16]);
    // Optional GPU miss telemetry (only runs on misses when `stats_va != 0`).
    let c64_0 = a.c64(0);
    let has_stats = a.lop(OP_I_NOT_EQUAL, boolt, stats_va, c64_0);
    let log_miss = a.lop(OP_LOGICAL_AND, boolt, miss, has_stats);
    a.stmt(OP_SELECTION_MERGE, &[l_done, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[log_miss, l_miss, l_done]);
    a.label(l_miss);
    let sbase = a.op(OP_CONVERT_U_TO_PTR, psb_words, &[stats_va]);
    let va_or = a.iop(OP_BITWISE_OR, lo, hi);
    let has_va = a.lop(OP_I_NOT_EQUAL, boolt, va_or, c0);
    let c_mask_bits = a.c32(0xFF00_0000);
    let mask_bits = a.iop(OP_BITWISE_AND, w12, c_mask_bits);
    let has_mask = a.lop(OP_I_NOT_EQUAL, boolt, mask_bits, c0);
    let active_miss = a.lop(OP_LOGICAL_AND, boolt, has_va, has_mask);
    let inc0 = a.op(OP_SELECT, u32t, &[has_va, c1, c0]);
    let inc1 = a.op(OP_SELECT, u32t, &[has_mask, c1, c0]);
    let inc2 = a.op(OP_SELECT, u32t, &[has_va, c0, c1]);
    let inc3 = a.op(OP_SELECT, u32t, &[active_miss, c1, c0]);
    a.atomic_add_word(sbase, STAT_REMAP_MISS as u32, inc0);
    a.atomic_add_word(sbase, STAT_MASK_CLEARED as u32, inc1);
    a.atomic_add_word(sbase, STAT_REMAP_NULL as u32, inc2);
    a.atomic_add_word(sbase, STAT_ACTIVE_MISS as u32, inc3);
    a.stmt(OP_BRANCH, &[l_done]);
    a.label(l_done);
    a.stmt(OP_RETURN, &[]);
    emit(&mut a.code, OP_FUNCTION_END, &[]);

    let mut out = vec![0x0723_0203, 0x0001_0600, 0, a.next, 0];
    for cap in [CAP_SHADER, CAP_INT64, CAP_PSB_ADDRESSES] {
        emit(&mut out, OP_CAPABILITY, &[cap]);
    }
    emit(
        &mut out,
        OP_MEMORY_MODEL,
        &[ADDRESSING_PSB64, MEMORY_GLSL450],
    );
    emit(
        &mut out,
        OP_ENTRY_POINT,
        &[MODEL_GLCOMPUTE, f, 0x6E69_616D, 0, gid, pc],
    );
    emit(
        &mut out,
        OP_EXECUTION_MODE,
        &[f, MODE_LOCAL_SIZE, GROUP, 1, 1],
    );
    out.extend_from_slice(&a.annot);
    out.extend_from_slice(&a.types);
    out.extend_from_slice(&a.code);
    out
}

/// The legacy scalar remap program (`VICTORY_VK_RT_REMAP_OPT=0`, or when
/// `src_va` / `table_va` is only 4-byte aligned).
pub fn program_scalar() -> Vec<u32> {
    let mut a = Asm {
        next: 1,
        annot: Vec::new(),
        types: Vec::new(),
        code: Vec::new(),
        k32: Default::default(),
        k64: Default::default(),
        u32t: 0,
        u64t: 0,
        psb_u32: 0,
    };
    // Types.
    let void = a.ty(OP_TYPE_VOID, &[]);
    let void_fn = a.ty(OP_TYPE_FUNCTION, &[void]);
    let u32t = a.ty(OP_TYPE_INT, &[32, 0]);
    let u64t = a.ty(OP_TYPE_INT, &[64, 0]);
    a.u32t = u32t;
    a.u64t = u64t;
    let boolt = a.ty(OP_TYPE_BOOL, &[]);
    let v3 = a.ty(OP_TYPE_VECTOR, &[u32t, 3]);
    let in_v3 = a.ty(OP_TYPE_POINTER, &[SC_INPUT, v3]);
    let in_u32 = a.ty(OP_TYPE_POINTER, &[SC_INPUT, u32t]);
    let pc_struct = a.ty(OP_TYPE_STRUCT, &[u64t, u64t, u64t, u64t, u32t, u32t]);
    let pc_ptr = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, pc_struct]);
    let pc_u64 = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, u64t]);
    let pc_u32 = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, u32t]);
    let rarr = a.ty(OP_TYPE_RUNTIME_ARRAY, &[u32t]);
    let words = a.ty(OP_TYPE_STRUCT, &[rarr]);
    let psb_words = a.ty(OP_TYPE_POINTER, &[SC_PSB, words]);
    let psb_u32 = a.ty(OP_TYPE_POINTER, &[SC_PSB, u32t]);
    a.psb_u32 = psb_u32;
    let fn_u32 = a.ty(OP_TYPE_POINTER, &[SC_FUNCTION, u32t]);
    // Global variables: the invocation id and the push block.
    let gid = a.id();
    emit(&mut a.types, OP_VARIABLE, &[in_v3, gid, SC_INPUT]);
    let pc = a.id();
    emit(&mut a.types, OP_VARIABLE, &[pc_ptr, pc, SC_PUSH_CONSTANT]);
    // Decorations.
    emit(
        &mut a.annot,
        OP_DECORATE,
        &[gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    emit(&mut a.annot, OP_DECORATE, &[pc_struct, DEC_BLOCK]);
    for (m, off) in [0u32, 8, 16, 24, 32, 36].into_iter().enumerate() {
        emit(
            &mut a.annot,
            OP_MEMBER_DECORATE,
            &[pc_struct, m as u32, DEC_OFFSET, off],
        );
    }
    emit(&mut a.annot, OP_DECORATE, &[rarr, DEC_ARRAY_STRIDE, 4]);
    emit(&mut a.annot, OP_DECORATE, &[words, DEC_BLOCK]);
    emit(&mut a.annot, OP_MEMBER_DECORATE, &[words, 0, DEC_OFFSET, 0]);

    // The function: blocks in structured order.
    let f = a.id();
    let l_entry = a.id();
    let l_ret = a.id();
    let l_main = a.id();
    let l_head = a.id();
    let l_cond = a.id();
    let l_body = a.id();
    let l_brk = a.id();
    let l_b1 = a.id();
    let l_hit = a.id();
    let l_mark = a.id();
    let l_mark_done = a.id();
    let l_b2 = a.id();
    let l_cont = a.id();
    let l_end = a.id();
    let l_miss = a.id();
    let l_done = a.id();
    emit(&mut a.code, OP_FUNCTION, &[void, f, 0, void_fn]);
    a.label(l_entry);
    let v_step = a.op(OP_VARIABLE, fn_u32, &[SC_FUNCTION]);
    let v_hlo = a.op(OP_VARIABLE, fn_u32, &[SC_FUNCTION]);
    let v_hhi = a.op(OP_VARIABLE, fn_u32, &[SC_FUNCTION]);
    let c0 = a.c32(0);
    let c1 = a.c32(1);
    let gx = a.op(OP_ACCESS_CHAIN, in_u32, &[gid, c0]);
    let i = a.op(OP_LOAD, u32t, &[gx]);
    let ld32 = |a: &mut Asm, member: u32| -> u32 {
        let m = a.c32(member);
        let p = a.op(OP_ACCESS_CHAIN, pc_u32, &[pc, m]);
        a.op(OP_LOAD, u32t, &[p])
    };
    let ld64 = |a: &mut Asm, member: u32| -> u32 {
        let m = a.c32(member);
        let p = a.op(OP_ACCESS_CHAIN, pc_u64, &[pc, m]);
        a.op(OP_LOAD, u64t, &[p])
    };
    let count = ld32(&mut a, 5);
    let oob = a.op(OP_U_GREATER_THAN_EQUAL, boolt, &[i, count]);
    a.stmt(OP_SELECTION_MERGE, &[l_main, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[oob, l_ret, l_main]);
    a.label(l_ret);
    a.stmt(OP_RETURN, &[]);

    a.label(l_main);
    let src_va = ld64(&mut a, 0);
    let dst_va = ld64(&mut a, 1);
    let table_va = ld64(&mut a, 2);
    let stats_va = ld64(&mut a, 3);
    let tmask = ld32(&mut a, 4);
    let i64v = a.op(OP_U_CONVERT, u64t, &[i]);
    let c_rec = a.c64(RECORD);
    let off = a.lop(OP_I_MUL, u64t, i64v, c_rec);
    let sp = a.lop(OP_I_ADD, u64t, src_va, off);
    let dp = a.lop(OP_I_ADD, u64t, dst_va, off);
    let sbase = a.op(OP_CONVERT_U_TO_PTR, psb_words, &[sp]);
    let dbase = a.op(OP_CONVERT_U_TO_PTR, psb_words, &[dp]);
    // Dwords 0..14 verbatim, except the flags in 13 (Vulkan's only) and 12
    // (stored last: its mask may be cleared).
    for k in 0..12 {
        let v = a.load_word(sbase, k);
        a.store_word(dbase, k, v);
    }
    let w13 = a.load_word(sbase, 13);
    let c_flags = a.c32(FLAGS_KEPT);
    let w13_out = a.iop(OP_BITWISE_AND, w13, c_flags);
    a.store_word(dbase, 13, w13_out);
    let w12 = a.load_word(sbase, 12);
    let lo = a.load_word(sbase, 14);
    let hi = a.load_word(sbase, 15);
    // hash(lo, hi), as `super::hash`.
    let k_phi = a.c32(0x9E37_79B1);
    let k_m1 = a.c32(0x7FEB_352D);
    let k_m2 = a.c32(0x846C_A68B);
    let c15 = a.c32(15);
    let c16 = a.c32(16);
    let t = a.iop(OP_I_MUL, hi, k_phi);
    let h0 = a.iop(OP_BITWISE_XOR, lo, t);
    let s = a.iop(OP_SHIFT_RIGHT_LOGICAL, h0, c16);
    let h1 = a.iop(OP_BITWISE_XOR, h0, s);
    let h2 = a.iop(OP_I_MUL, h1, k_m1);
    let s = a.iop(OP_SHIFT_RIGHT_LOGICAL, h2, c15);
    let h3 = a.iop(OP_BITWISE_XOR, h2, s);
    let h4 = a.iop(OP_I_MUL, h3, k_m2);
    let s = a.iop(OP_SHIFT_RIGHT_LOGICAL, h4, c16);
    let h = a.iop(OP_BITWISE_XOR, h4, s);
    a.stmt(OP_STORE, &[v_step, c0]);
    a.stmt(OP_STORE, &[v_hlo, c0]);
    a.stmt(OP_STORE, &[v_hhi, c0]);
    a.stmt(OP_BRANCH, &[l_head]);

    // for (step = 0; step < MAX_PROBES; step++) { ... }
    a.label(l_head);
    a.stmt(OP_LOOP_MERGE, &[l_end, l_cont, 0]);
    a.stmt(OP_BRANCH, &[l_cond]);
    a.label(l_cond);
    let st = a.op(OP_LOAD, u32t, &[v_step]);
    let c_probes = a.c32(MAX_PROBES);
    let more = a.op(OP_U_LESS_THAN, boolt, &[st, c_probes]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[more, l_body, l_end]);

    a.label(l_body);
    let st = a.op(OP_LOAD, u32t, &[v_step]);
    let sum = a.iop(OP_I_ADD, h, st);
    let slot = a.iop(OP_BITWISE_AND, sum, tmask);
    let slot64 = a.op(OP_U_CONVERT, u64t, &[slot]);
    let c_entry = a.c64(ENTRY);
    let eoff = a.lop(OP_I_MUL, u64t, slot64, c_entry);
    let ep = a.lop(OP_I_ADD, u64t, table_va, eoff);
    let tb = a.op(OP_CONVERT_U_TO_PTR, psb_words, &[ep]);
    let elo = a.load_word(tb, 0);
    let ehi = a.load_word(tb, 1);
    let either = a.iop(OP_BITWISE_OR, elo, ehi);
    let empty = a.lop(OP_I_EQUAL, boolt, either, c0);
    a.stmt(OP_SELECTION_MERGE, &[l_b1, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[empty, l_brk, l_b1]);
    a.label(l_brk);
    a.stmt(OP_BRANCH, &[l_end]);
    a.label(l_b1);
    let e_lo = a.lop(OP_I_EQUAL, boolt, elo, lo);
    let e_hi = a.lop(OP_I_EQUAL, boolt, ehi, hi);
    let same = a.lop(OP_LOGICAL_AND, boolt, e_lo, e_hi);
    a.stmt(OP_SELECTION_MERGE, &[l_b2, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[same, l_hit, l_b2]);
    a.label(l_hit);
    let host_lo = a.load_word(tb, 2);
    let raw_hi = a.load_word(tb, 3);
    // Bit 31 of `host_hi` (bit 63 of the 64-bit host device address) is always
    // 0 on 48-bit GPU virtual addresses. Stamp it on hit so the CPU can
    // harvest exact TLAS BLAS liveness after command-buffer completion without
    // extra buffers or stalls.
    let c_hi_mask = a.c32(0x7FFF_FFFF);
    let c_used_bit = a.c32(0x8000_0000);
    let host_hi = a.iop(OP_BITWISE_AND, raw_hi, c_hi_mask);
    let used_flag = a.iop(OP_BITWISE_AND, raw_hi, c_used_bit);
    let not_marked = a.lop(OP_I_EQUAL, boolt, used_flag, c0);
    a.stmt(OP_SELECTION_MERGE, &[l_mark_done, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[not_marked, l_mark, l_mark_done]);
    a.label(l_mark);
    let marked_hi = a.iop(OP_BITWISE_OR, raw_hi, c_used_bit);
    a.store_word(tb, 3, marked_hi);
    a.stmt(OP_BRANCH, &[l_mark_done]);
    a.label(l_mark_done);
    a.stmt(OP_STORE, &[v_hlo, host_lo]);
    a.stmt(OP_STORE, &[v_hhi, host_hi]);
    a.stmt(OP_BRANCH, &[l_end]);
    a.label(l_b2);
    a.stmt(OP_BRANCH, &[l_cont]);
    a.label(l_cont);
    let st = a.op(OP_LOAD, u32t, &[v_step]);
    let next = a.iop(OP_I_ADD, st, c1);
    a.stmt(OP_STORE, &[v_step, next]);
    a.stmt(OP_BRANCH, &[l_head]);

    // Unmapped (no hit, or a zero host address): clear the instance mask.
    a.label(l_end);
    let hl = a.op(OP_LOAD, u32t, &[v_hlo]);
    let hh = a.op(OP_LOAD, u32t, &[v_hhi]);
    let any = a.iop(OP_BITWISE_OR, hl, hh);
    let miss = a.lop(OP_I_EQUAL, boolt, any, c0);
    let c_low24 = a.c32(0x00FF_FFFF);
    let w12_cleared = a.iop(OP_BITWISE_AND, w12, c_low24);
    let w12_out = a.op(OP_SELECT, u32t, &[miss, w12_cleared, w12]);
    a.store_word(dbase, 12, w12_out);
    a.store_word(dbase, 14, hl);
    a.store_word(dbase, 15, hh);
    // Optional GPU miss telemetry (only runs on misses when `stats_va != 0`;
    // hits never touch `stats_va`):
    //   [0] = nonzero console BLAS VA missed the remap table
    //   [1] = instance had a nonzero mask that got cleared
    //   [2] = console BLAS VA was 0 (null/inactive slot)
    //   [3] = active miss (nonzero console VA AND nonzero mask)
    let c64_0 = a.c64(0);
    let has_stats = a.lop(OP_I_NOT_EQUAL, boolt, stats_va, c64_0);
    let log_miss = a.lop(OP_LOGICAL_AND, boolt, miss, has_stats);
    a.stmt(OP_SELECTION_MERGE, &[l_done, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[log_miss, l_miss, l_done]);
    a.label(l_miss);
    let sbase = a.op(OP_CONVERT_U_TO_PTR, psb_words, &[stats_va]);
    let va_or = a.iop(OP_BITWISE_OR, lo, hi);
    let has_va = a.lop(OP_I_NOT_EQUAL, boolt, va_or, c0);
    let c_mask_bits = a.c32(0xFF00_0000);
    let mask_bits = a.iop(OP_BITWISE_AND, w12, c_mask_bits);
    let has_mask = a.lop(OP_I_NOT_EQUAL, boolt, mask_bits, c0);
    let active_miss = a.lop(OP_LOGICAL_AND, boolt, has_va, has_mask);
    let inc0 = a.op(OP_SELECT, u32t, &[has_va, c1, c0]);
    let inc1 = a.op(OP_SELECT, u32t, &[has_mask, c1, c0]);
    let inc2 = a.op(OP_SELECT, u32t, &[has_va, c0, c1]);
    let inc3 = a.op(OP_SELECT, u32t, &[active_miss, c1, c0]);
    a.atomic_add_word(sbase, STAT_REMAP_MISS as u32, inc0);
    a.atomic_add_word(sbase, STAT_MASK_CLEARED as u32, inc1);
    a.atomic_add_word(sbase, STAT_REMAP_NULL as u32, inc2);
    a.atomic_add_word(sbase, STAT_ACTIVE_MISS as u32, inc3);
    a.stmt(OP_BRANCH, &[l_done]);
    a.label(l_done);
    a.stmt(OP_RETURN, &[]);
    emit(&mut a.code, OP_FUNCTION_END, &[]);

    // The module: header, capabilities, memory model, entry point, mode,
    // annotations, types and constants, code.
    let mut out = vec![0x0723_0203, 0x0001_0600, 0, a.next, 0];
    for cap in [CAP_SHADER, CAP_INT64, CAP_PSB_ADDRESSES] {
        emit(&mut out, OP_CAPABILITY, &[cap]);
    }
    emit(
        &mut out,
        OP_MEMORY_MODEL,
        &[ADDRESSING_PSB64, MEMORY_GLSL450],
    );
    // "main\0" as little-endian words, then the interface (every global used).
    emit(
        &mut out,
        OP_ENTRY_POINT,
        &[MODEL_GLCOMPUTE, f, 0x6E69_616D, 0, gid, pc],
    );
    emit(
        &mut out,
        OP_EXECUTION_MODE,
        &[f, MODE_LOCAL_SIZE, GROUP, 1, 1],
    );
    out.extend_from_slice(&a.annot);
    out.extend_from_slice(&a.types);
    out.extend_from_slice(&a.code);
    out
}

// ---------------------------------------------------------------------------
// The pass

/// Number of `u32` counters in the optional remap stats buffer.
pub const STATS_WORDS: usize = 4;
/// Byte size of the optional remap stats buffer (4 × `u32`, 4-byte aligned).
pub const STATS_BYTES: u64 = (STATS_WORDS * 4) as u64;
/// Non-zero console BLAS address that missed the remap table.
pub const STAT_REMAP_MISS: usize = 0;
/// Unmapped instance whose non-zero instance mask (`w12 >> 24`) was cleared.
pub const STAT_MASK_CLEARED: usize = 1;
/// Null console BLAS address (`0`, inactive slot).
pub const STAT_REMAP_NULL: usize = 2;
/// Active miss: non-zero console BLAS address AND non-zero instance mask.
pub const STAT_ACTIVE_MISS: usize = 3;

/// The push block of the program (`P` above), 48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    src_va: u64,
    dst_va: u64,
    table_va: u64,
    stats_va: u64,
    table_mask: u32,
    count: u32,
    flags: u32,
    _pad: u32,
}

/// The compute pipelines of the remap program and their shared layout: no sets,
/// one compute push range of 44 bytes.
pub struct RemapPass {
    pipeline: vk::Pipeline,
    pipeline_scalar: vk::Pipeline,
    layout: vk::PipelineLayout,
}

impl RemapPass {
    /// Makes the pipelines (vectorized `4× uvec4` and legacy scalar). Made
    /// with `DESCRIPTOR_BUFFER_EXT` when the device has the extension, so they
    /// bind while the descriptor heaps are bound.
    pub fn new(dev: &Device) -> Result<RemapPass> {
        let d = &dev.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        // SAFETY: valid create info; destroyed by `destroy`.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreatePipelineLayout (tlas remap)", r))?;
        let make_pipe =
            |code: &[u32], what: &'static str, pipe_what: &'static str| -> Result<vk::Pipeline> {
                // SAFETY: SPIR-V of `program` / `program_scalar` (checked by tests).
                let module = unsafe {
                    d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
                }
                .map_err(|r| Error::vk(what, r))?;
                // Not robust (D3): the program reads raw addresses, by design.
                let mut rob = crate::shader::pipeline::robustness(false);
                let flags = if dev.dbuf.is_some() {
                    vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
                } else {
                    vk::PipelineCreateFlags::empty()
                };
                let ci = [vk::ComputePipelineCreateInfo::default()
                    .flags(flags)
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(module)
                            .name(c"main")
                            .with_robustness(&mut rob),
                    )
                    .layout(layout)];
                // SAFETY: valid create info; the module and `rob` outlive the call,
                // and the module is destroyed after.
                let made =
                    unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
                // SAFETY: the pipeline (if made) holds what it needs.
                unsafe { d.destroy_shader_module(module, None) };
                match made {
                    Ok(p) => Ok(p[0]),
                    Err((_, r)) => Err(Error::vk(pipe_what, r)),
                }
            };
        let pipeline = match make_pipe(
            &program(),
            "vkCreateShaderModule (tlas remap)",
            "vkCreateComputePipelines (tlas remap)",
        ) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(e);
            }
        };
        let pipeline_scalar = match make_pipe(
            &program_scalar(),
            "vkCreateShaderModule (tlas remap scalar)",
            "vkCreateComputePipelines (tlas remap scalar)",
        ) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: ours, unused.
                unsafe {
                    d.destroy_pipeline(pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(e);
            }
        };
        Ok(RemapPass {
            pipeline,
            pipeline_scalar,
            layout,
        })
    }

    /// Records the remap of `count` instance records on `cb` (outside a render
    /// pass; the caller restores the compute state it had bound).
    ///
    /// - `src_va`: the console records, 4-byte aligned, `count * 64` bytes.
    /// - `dst_va`: room for `count * 64` bytes, 16-byte aligned (what
    ///   [`super::build_tlas_from_buffer`] needs), usage
    ///   `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | STORAGE_BUFFER`.
    /// - `table_va` / `table_mask`: an uploaded [`RemapTable`] (4-byte aligned).
    ///
    /// Follow it with [`RemapPass::barrier`] before the TLAS build.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        src_va: vk::DeviceAddress,
        dst_va: vk::DeviceAddress,
        table_va: vk::DeviceAddress,
        table_mask: u32,
        count: u32,
    ) -> Result<()> {
        self.record_with_stats(dev, cb, src_va, dst_va, table_va, 0, table_mask, count)
    }

    /// Like [`Self::record`], plus optional 16-byte GPU miss counters at
    /// `stats_va` (4-byte aligned, zeroed by the caller; `0` disables).
    /// Stamps bit 31 liveness on hits (use [`Self::record_with_stats_and_flags`]
    /// to skip BAR writes on non-sampling frames).
    #[allow(clippy::too_many_arguments)]
    pub fn record_with_stats(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        src_va: vk::DeviceAddress,
        dst_va: vk::DeviceAddress,
        table_va: vk::DeviceAddress,
        stats_va: vk::DeviceAddress,
        table_mask: u32,
        count: u32,
    ) -> Result<()> {
        self.record_with_stats_and_flags(
            dev,
            cb,
            src_va,
            dst_va,
            table_va,
            stats_va,
            table_mask,
            count,
            FLAG_SAMPLE_LIVENESS,
        )
    }

    /// Like [`Self::record_with_stats`], with explicit push `flags`
    /// (e.g. [`FLAG_SAMPLE_LIVENESS`] only on periodic liveness frames).
    #[allow(clippy::too_many_arguments)]
    pub fn record_with_stats_and_flags(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        src_va: vk::DeviceAddress,
        dst_va: vk::DeviceAddress,
        table_va: vk::DeviceAddress,
        stats_va: vk::DeviceAddress,
        table_mask: u32,
        count: u32,
        flags: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let groups = count.div_ceil(GROUP);
        if groups > MAX_GROUPS {
            return Err(Error::Exhausted("TLAS remap dispatch (too many instances)"));
        }
        if src_va & 3 != 0
            || table_va & 3 != 0
            || dst_va & 15 != 0
            || (stats_va != 0 && stats_va & 3 != 0)
        {
            return Err(Error::Other(format!(
                "tlas remap: misaligned address (src {src_va:#x}, dst {dst_va:#x}, table {table_va:#x}, stats {stats_va:#x})"
            )));
        }
        if table_mask & table_mask.wrapping_add(1) != 0 {
            return Err(Error::Other(format!(
                "tlas remap: table mask {table_mask:#x} is not slots - 1"
            )));
        }
        let pc = Push {
            src_va,
            dst_va,
            table_va,
            stats_va,
            table_mask,
            count,
            flags,
            _pad: 0,
        };
        let pipe = if remap_opt() && (src_va & 15 == 0) && (table_va & 15 == 0) {
            self.pipeline
        } else {
            self.pipeline_scalar
        };
        // SAFETY: recording outside a render pass (the caller's contract);
        // the pipeline and layout are ours and alive; `Push` is plain data.
        unsafe {
            dev.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                crate::device::bytes_of(&pc),
            );
            dev.device.cmd_dispatch(cb, groups, 1, 1);
        }
        Ok(())
    }

    /// Makes the records [`RemapPass::record`] wrote visible to the TLAS build
    /// (`COMPUTE_SHADER` write -> `ACCELERATION_STRUCTURE_BUILD_KHR` read).
    pub fn barrier(dev: &Device, cb: vk::CommandBuffer) {
        super::record_dep(dev, cb, REMAP_BARRIER);
    }

    /// Frees the pipelines and layout. The card must be past its last use (queue
    /// it on `submit::Retire`).
    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours, no longer in use (the caller's contract).
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline(self.pipeline_scalar, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Records the remap of `count` records into `dst_va`, the barrier, and the
/// TLAS build over them into `tlas` (which needs room for `count` instances):
/// the whole of step 5b in one call. The caller still puts [`super::barrier`]
/// between the build and the first ray query.
#[allow(clippy::too_many_arguments)]
pub fn remap_and_build_tlas(
    dev: &Device,
    cb: vk::CommandBuffer,
    pass: &RemapPass,
    scratch: &mut super::BuildScratch,
    tlas: &Accel,
    src_va: vk::DeviceAddress,
    dst_va: vk::DeviceAddress,
    table_va: vk::DeviceAddress,
    table_mask: u32,
    count: u32,
) -> Result<()> {
    remap_and_build_tlas_with_stats(
        dev, cb, pass, scratch, tlas, src_va, dst_va, table_va, 0, table_mask, count,
    )
}

/// Like [`remap_and_build_tlas`], with optional GPU remap miss stats at `stats_va`.
#[allow(clippy::too_many_arguments)]
pub fn remap_and_build_tlas_with_stats(
    dev: &Device,
    cb: vk::CommandBuffer,
    pass: &RemapPass,
    scratch: &mut super::BuildScratch,
    tlas: &Accel,
    src_va: vk::DeviceAddress,
    dst_va: vk::DeviceAddress,
    table_va: vk::DeviceAddress,
    stats_va: vk::DeviceAddress,
    table_mask: u32,
    count: u32,
) -> Result<()> {
    pass.record_with_stats(
        dev, cb, src_va, dst_va, table_va, stats_va, table_mask, count,
    )?;
    RemapPass::barrier(dev, cb);
    super::build_tlas_from_buffer(dev, cb, scratch, tlas, dst_va, count)
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::device::{Buf, bytes_of};
    use crate::testkit::Kit;

    /// Distinct non-zero console-looking addresses.
    fn va(i: u64) -> u64 {
        0x0000_7000_0000_0000 + i * 0x1000 + 0x40
    }

    /// `n` keys (from `from` on) whose home slot in `slots` slots is `home`.
    fn colliding(slots: u32, home: u32, n: usize, from: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut i = from;
        while out.len() < n {
            let k = va(i);
            if hash(k) & (slots - 1) == home {
                out.push(k);
            }
            i += 1;
        }
        out
    }

    #[test]
    fn vk_cpu_remap_table_lookup_hits_and_misses() {
        let entries: Vec<(u64, u64)> = (0..100).map(|i| (va(i), 0xabc0_0000 + i * 0x100)).collect();
        let (words, mask) = build_table(&entries);
        let t = RemapTable::build(&entries);
        assert_eq!(t.words(), &words[..]);
        assert_eq!(t.mask(), mask);
        assert!(t.slots().is_power_of_two() && t.slots() >= 200);
        assert_eq!(mask as usize, t.slots() - 1);
        assert_eq!(t.bytes(), t.slots() as u64 * 16);
        for &(c, h) in &entries {
            assert_eq!(t.lookup(c), Some(h), "{c:#x}");
        }
        // Not in the table: a miss, never another entry.
        for i in 100..400 {
            assert_eq!(t.lookup(va(i)), None);
        }
        assert_eq!(t.lookup(0), None);
        assert_eq!(t.lookup(u64::MAX), None);
        // Half full at most.
        let used = t.words().chunks_exact(2).filter(|e| e[0] != 0).count();
        assert_eq!(used, 100);
        assert!(used * 2 <= t.slots());
    }

    #[test]
    fn vk_cpu_remap_table_resolves_collisions() {
        // 40 addresses with one home slot of a 128-slot table (80 entries
        // -> 128 slots, so it stays that size): a probe chain of 40.
        let keys = colliding(128, 5, 40, 0);
        let entries: Vec<(u64, u64)> = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, 0x1_0000 + i as u64))
            .collect();
        let t = RemapTable::build(&entries);
        assert_eq!(t.slots(), 128);
        for &(c, h) in &entries {
            assert_eq!(t.lookup(c), Some(h));
        }
        // The chain starts at the home slot and runs on without a gap.
        for (i, &k) in keys.iter().enumerate() {
            let s = ((hash(k).wrapping_add(i as u32)) & t.mask()) as usize;
            assert_eq!(t.words()[2 * s], k, "key {i} sits {i} slots from home");
        }
        // Another address with the same home walks the whole chain and misses.
        let other = colliding(128, 5, 1, 100_000)[0];
        assert_eq!(t.lookup(other), None);
    }

    #[test]
    fn vk_cpu_remap_table_grows_past_the_probe_bound() {
        // 70 addresses of one home slot at 256 slots: more than MAX_PROBES in
        // one chain, so the builder has to spread them with a bigger table.
        let keys = colliding(256, 9, 70, 0);
        let entries: Vec<(u64, u64)> = keys.iter().map(|&k| (k, k ^ 0x5555)).collect();
        let t = RemapTable::build(&entries);
        assert!(t.slots() > 256, "{} slots", t.slots());
        for &(c, h) in &entries {
            assert_eq!(t.lookup(c), Some(h));
            // Within the bound the program uses.
            let home = hash(c);
            let at = (0..MAX_PROBES)
                .find(|&s| t.words()[2 * (home.wrapping_add(s) & t.mask()) as usize] == c);
            assert!(at.is_some());
        }
    }

    #[test]
    fn vk_cpu_remap_table_empty_zero_and_duplicates() {
        // Nothing mapped: one empty probe, always a miss.
        let t = RemapTable::build(&[]);
        assert_eq!(t.slots(), 2);
        assert_eq!(t.lookup(va(1)), None);
        assert_eq!(t.lookup(0), None);
        // A zero address on either side is dropped; the last duplicate wins.
        let t = RemapTable::build(&[(0, 5), (va(1), 0), (va(2), 7), (va(2), 8)]);
        assert_eq!(t.lookup(va(1)), None);
        assert_eq!(t.lookup(va(2)), Some(8));
        assert_eq!(t.lookup(0), None);
        // The upload words are little-endian halves.
        let mut w = vec![0u32; t.slots() * 4];
        t.write_to(&mut w);
        let s = (0..t.slots())
            .find(|&s| w[4 * s] == va(2) as u32 && w[4 * s + 1] == (va(2) >> 32) as u32)
            .expect("va(2) is in the upload");
        assert_eq!((w[4 * s + 2], w[4 * s + 3]), (8, 0));
    }

    #[test]
    fn vk_cpu_remap_hash_spreads_aligned_addresses() {
        // Console addresses are page-ish aligned: the low bits of the hash must
        // not all be one value (the table indexes with them).
        let mut seen = std::collections::HashSet::new();
        for i in 0..1024u64 {
            seen.insert(hash(va(i)) & 1023);
        }
        assert!(seen.len() > 500, "{} of 1024 slots", seen.len());
        // The upper half takes part.
        assert_ne!(hash(0x1_0000_1000), hash(0x2_0000_1000));
    }

    /// Instruction walk of the program: lengths add up, every result id is
    /// unique and under the bound, every operand id that must be defined
    /// before use (types, constants, variables) is.
    #[test]
    fn vk_cpu_remap_program_is_well_formed() {
        let w = program();
        assert_eq!(w[0], 0x0723_0203);
        assert_eq!(w[1], 0x0001_0600);
        let bound = w[3];
        assert_eq!(w[4], 0);
        let mut at = 5;
        let mut results = std::collections::HashSet::new();
        let mut ops = Vec::new();
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            let op = w[at] & 0xffff;
            assert!(n >= 1 && at + n <= w.len(), "instruction at {at} overruns");
            ops.push((op, &w[at + 1..at + n]));
            at += n;
        }
        assert_eq!(at, w.len());
        // Result-id position per opcode (0: none; 1: first operand; 2: second).
        let result_pos = |op: u32| -> usize {
            match op {
                OP_TYPE_VOID
                | OP_TYPE_BOOL
                | OP_TYPE_INT
                | OP_TYPE_VECTOR
                | OP_TYPE_RUNTIME_ARRAY
                | OP_TYPE_STRUCT
                | OP_TYPE_POINTER
                | OP_TYPE_FUNCTION
                | OP_LABEL => 1,
                OP_CONSTANT
                | OP_FUNCTION
                | OP_VARIABLE
                | OP_LOAD
                | OP_ACCESS_CHAIN
                | OP_U_CONVERT
                | OP_CONVERT_U_TO_PTR
                | OP_I_ADD
                | OP_I_MUL
                | OP_LOGICAL_AND
                | OP_SELECT
                | OP_I_EQUAL
                | OP_U_GREATER_THAN_EQUAL
                | OP_U_LESS_THAN
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_BITWISE_AND => 2,
                _ => 0,
            }
        };
        for (op, o) in &ops {
            let p = result_pos(*op);
            if p > 0 {
                let id = o[p - 1];
                assert!(id > 0 && id < bound, "result id {id} of op {op}");
                assert!(results.insert(id), "id {id} defined twice (op {op})");
            }
        }
        // Layout order: capabilities first, the function last.
        assert_eq!(ops[0].0, OP_CAPABILITY);
        assert_eq!(ops[3].0, OP_MEMORY_MODEL);
        assert_eq!(ops.last().unwrap().0, OP_FUNCTION_END);
        // One of each structural instruction pair.
        let count = |op| ops.iter().filter(|(o, _)| *o == op).count();
        assert_eq!(count(OP_FUNCTION), 1);
        assert_eq!(count(OP_LOOP_MERGE), 1);
        assert_eq!(count(OP_SELECTION_MERGE), 5);
        assert_eq!(count(OP_ATOMIC_I_ADD), 4);
        // Every block ends in exactly one terminator: labels == terminators.
        let terminators = count(OP_BRANCH) + count(OP_BRANCH_CONDITIONAL) + count(OP_RETURN);
        assert_eq!(count(OP_LABEL), terminators);
        // Every PhysicalStorageBuffer store carries `Aligned 4` or `Aligned 16`.
        for (op, o) in &ops {
            if *op == OP_STORE && o.len() == 4 {
                assert!(
                    &o[2..] == &[MEM_ALIGNED, 4] || &o[2..] == &[MEM_ALIGNED, 16],
                    "unexpected store memory access: {:?}",
                    &o[2..]
                );
            }
        }
        // Branch targets and merge blocks are labels.
        let labels: std::collections::HashSet<u32> = ops
            .iter()
            .filter(|(op, _)| *op == OP_LABEL)
            .map(|(_, o)| o[0])
            .collect();
        for (op, o) in &ops {
            match *op {
                OP_BRANCH => assert!(labels.contains(&o[0])),
                OP_BRANCH_CONDITIONAL => {
                    assert!(labels.contains(&o[1]) && labels.contains(&o[2]));
                }
                OP_SELECTION_MERGE => assert!(labels.contains(&o[0])),
                OP_LOOP_MERGE => assert!(labels.contains(&o[0]) && labels.contains(&o[1])),
                _ => {}
            }
        }
        // The push block is 48 bytes (8-byte aligned), as `Push`.
        assert_eq!(size_of::<Push>(), 48);
    }

    /// Both the vectorized (`program`) and legacy scalar (`program_scalar`)
    /// remap shaders must be structurally valid SPIR-V, and `program` must
    /// use 16-byte aligned `uvec4` loads/stores and gate liveness marking on
    /// `FLAG_SAMPLE_LIVENESS`.
    #[test]
    fn vk_cpu_remap_opt_uses_uvec4_and_gates_liveness() {
        for (name, w) in [("opt", program()), ("scalar", program_scalar())] {
            assert_eq!(w[0], 0x0723_0203, "{name}: magic");
            assert_eq!(w[1], 0x0001_0600, "{name}: version");
            let bound = w[3];
            let mut at = 5;
            let mut ops = Vec::new();
            while at < w.len() {
                let n = (w[at] >> 16) as usize;
                assert!(n >= 1 && at + n <= w.len(), "{name}: bad length at {at}");
                ops.push((w[at] & 0xffff, &w[at + 1..at + n]));
                at += n;
            }
            assert_eq!(at, w.len(), "{name}: trailing words");
            let labels: std::collections::HashSet<u32> = ops
                .iter()
                .filter(|(op, _)| *op == OP_LABEL)
                .map(|(_, o)| {
                    assert!(o[0] < bound);
                    o[0]
                })
                .collect();
            for (op, o) in &ops {
                match *op {
                    OP_BRANCH => assert!(labels.contains(&o[0]), "{name}: branch target"),
                    OP_BRANCH_CONDITIONAL => {
                        assert!(
                            labels.contains(&o[1]) && labels.contains(&o[2]),
                            "{name}: cond branch target"
                        );
                    }
                    OP_SELECTION_MERGE => {
                        assert!(labels.contains(&o[0]), "{name}: selection merge")
                    }
                    OP_LOOP_MERGE => {
                        assert!(
                            labels.contains(&o[0]) && labels.contains(&o[1]),
                            "{name}: loop merge"
                        );
                    }
                    _ => {}
                }
            }
            if name == "opt" {
                let loads_16 = ops
                    .iter()
                    .filter(|(op, o)| {
                        *op == OP_LOAD && o.len() >= 5 && o[3] == MEM_ALIGNED && o[4] == 16
                    })
                    .count();
                let stores_16 = ops
                    .iter()
                    .filter(|(op, o)| {
                        *op == OP_STORE && o.len() >= 4 && o[2] == MEM_ALIGNED && o[3] == 16
                    })
                    .count();
                assert_eq!(
                    loads_16, 5,
                    "4 instance uvec4 loads + 1 table entry uvec4 load"
                );
                assert_eq!(stores_16, 4, "4 instance uvec4 stores");
                let has_live_const = ops
                    .iter()
                    .any(|(op, o)| *op == OP_CONSTANT && o[2..] == [FLAG_SAMPLE_LIVENESS]);
                assert!(has_live_const, "must check FLAG_SAMPLE_LIVENESS constant");
                let has_vec4 = ops
                    .iter()
                    .any(|(op, o)| *op == OP_TYPE_VECTOR && o.len() == 3 && o[2] == 4);
                assert!(has_vec4, "must define uvec4 type");
            }
        }
    }

    /// The console's flags lose the bits Vulkan does not define, and only
    /// those; the shader table offset stays.
    #[test]
    fn vk_cpu_remap_keeps_only_vulkans_instance_flags() {
        assert_eq!(0xC1AB_CDEF & FLAGS_KEPT, 0x01AB_CDEF);
        assert_eq!(FLAGS_KEPT, 0x0FFF_FFFF);
        // The program's mask is this one, and dword 13 is not among the
        // dwords it copies as they are.
        let w = program();
        let mut at = 5;
        let mut kept = None;
        let mut masked = false;
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            let o = &w[at + 1..at + n];
            match w[at] & 0xffff {
                OP_CONSTANT if o[2..] == [FLAGS_KEPT] => kept = Some(o[1]),
                OP_BITWISE_AND => masked |= kept.is_some_and(|k| o[2..].contains(&k)),
                _ => {}
            }
            at += n;
        }
        assert!(masked);
    }

    // -- the card ---------------------------------------------------------

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TracePush {
        tlas: u64,
        out: u64,
        count: u32,
        side: u32,
        spacing: f32,
        pad: u32,
    }

    const MISS: (u32, u32) = (!0, 0);
    const T10: u32 = 10.0f32.to_bits();

    /// The console record: `i` is its instance number.
    fn console_record(i: u32, blas_console: u64) -> [u32; 16] {
        let (x, y) = if i < 4 {
            ((i % 2) as f32 * 2.0, (i / 2) as f32 * 2.0)
        } else {
            (1000.0 + 2.0 * i as f32, 0.0)
        };
        let m = [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0f32];
        let mut r = [0u32; 16];
        for (w, f) in r.iter_mut().zip(m) {
            *w = f.to_bits();
        }
        r[12] = (100 + i) | (0xff << 24);
        // contribution i; TRIANGLE_FACING_CULL_DISABLE, with the console's two
        // bits, on most; every other combination once in the filler.
        let flags = if i.is_multiple_of(2) || i < 4 {
            0xC1
        } else {
            i
        };
        r[13] = i | (flags << 24);
        r[14] = blas_console as u32;
        r[15] = (blas_console >> 32) as u32;
        r
    }

    /// Whether the test's console address of instance `i` is in the table: the
    /// grid instances 0, 1, 3 are, 2 is not; of the filler every fifth is not.
    fn mapped(i: u32) -> bool {
        if i < 4 { i != 2 } else { !i.is_multiple_of(5) }
    }

    /// The ray-query test program over `tlas` (rays 0..4 of the 2-wide grid).
    fn trace(
        dev: &Device,
        cb: vk::CommandBuffer,
        pipe: vk::Pipeline,
        layout: vk::PipelineLayout,
        tlas: &Accel,
        out: &Buf,
    ) {
        let pc = TracePush {
            tlas: tlas.address,
            out: out.address,
            count: 4,
            side: 2,
            spacing: 2.0,
            pad: 0,
        };
        // SAFETY: recording; everything is ours.
        unsafe {
            dev.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.device.cmd_push_constants(
                cb,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            dev.device.cmd_dispatch(cb, 1, 1, 1);
        }
        dev.host_read_barrier(cb);
    }

    /// Step 5b end to end: 128 console-style instance records (two workgroups)
    /// of one triangle's BLAS, written at a "console" address the table maps to
    /// the real BLAS address; remap -> barrier -> TLAS build from the buffer ->
    /// ray queries. Mapped instances hit (by instance index), an unmapped
    /// console address (instance 2) misses, the copied dwords are verbatim, the
    /// unmapped records have reference 0 and a cleared mask, and nothing past
    /// `count` is written.
    #[test]
    fn vk_gpu_remap_and_build_tlas() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        const N: u32 = 128;
        const GUARD: u32 = 8;
        let vb = dev
            .buffer(
                36,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        for (w, f) in vb
            .words()
            .iter_mut()
            .zip([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0f32])
        {
            *w = f.to_bits();
        }
        let geometry = [Geometry {
            vertices: vb.address,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 2,
            indices: None,
            triangles: 1,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        }];
        let src = dev
            .buffer(
                u64::from(N) * RECORD,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        let dst = dev
            .buffer(
                u64::from(N + GUARD) * RECORD,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                host,
            )
            .unwrap();
        dst.words().fill(0xdead_beef);
        let out = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();

        // The ray-query program of rt's own test, by address.
        let bytes: Vec<u8> = rayq_spv::RAYQ_COMP
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let module = dev.shader_module(&bytes).unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<TracePush>() as u32)];
        let mut rob = crate::shader::pipeline::robustness(false);
        // SAFETY: valid create infos; `rob` and the module outlive the call.
        let (layout, pipe) = unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .with_robustness(&mut rob),
                )
                .layout(layout)];
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            (layout, pipe)
        };

        let pass = RemapPass::new(dev).unwrap();
        let tlas = new_tlas(dev, N).unwrap();
        let mut scratch = BuildScratch::new(dev);
        let console_blas = |i: u32| 0x0000_6000_0000_0000u64 + u64::from(i) * 0x200;
        // The records: each instance names its own console BLAS address.
        let records: Vec<[u32; 16]> = (0..N).map(|i| console_record(i, console_blas(i))).collect();
        for (i, r) in records.iter().enumerate() {
            src.words()[i * 16..(i + 1) * 16].copy_from_slice(r);
        }
        let stats = dev
            .buffer(STATS_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        stats.words().fill(0);
        let mut table_buf = None;
        let mut table = None;
        let mut built = None;
        dev.once(|cb| {
            built = Some((|| -> Result<Accel> {
                let blas = build_blas(dev, cb, &mut scratch, &geometry)?;
                barrier(dev, cb);
                // The table: the mapped instances' console addresses -> the
                // real BLAS, plus decoys that collide with nothing we look up.
                let mut entries: Vec<(u64, u64)> = (0..N)
                    .filter(|&i| mapped(i))
                    .map(|i| (console_blas(i), blas.address))
                    .collect();
                entries.extend((0..50u64).map(|j| (0x0000_5000_0000_0000 + j * 0x40, 0x1234 + j)));
                let t = RemapTable::build(&entries);
                let tb = dev
                    .buffer(t.bytes(), vk::BufferUsageFlags::STORAGE_BUFFER, host)
                    .map_err(Error::Other)?;
                t.write_to(tb.words());
                remap_and_build_tlas_with_stats(
                    dev,
                    cb,
                    &pass,
                    &mut scratch,
                    &tlas,
                    src.address,
                    dst.address,
                    tb.address,
                    stats.address,
                    t.mask(),
                    N,
                )?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas, &out);
                table_buf = Some(tb);
                table = Some(t);
                Ok(blas)
            })());
        })
        .unwrap();
        let unmapped = (0..N).filter(|&i| !mapped(i)).count() as u32;
        assert_eq!(stats.words()[STAT_REMAP_MISS], unmapped);
        assert_eq!(stats.words()[STAT_MASK_CLEARED], unmapped);
        assert_eq!(stats.words()[STAT_REMAP_NULL], 0);
        assert_eq!(stats.words()[STAT_ACTIVE_MISS], unmapped);
        let blas = built.unwrap().unwrap();
        let table = table.unwrap();
        // The ray queries: instances 0, 1, 3 hit their triangle at t = 10,
        // instance 2's console address was not in the table.
        let res: Vec<(u32, u32)> = out.words().chunks_exact(2).map(|w| (w[0], w[1])).collect();
        assert_eq!(res, [(0, T10), (1, T10), MISS, (3, T10)]);
        // The remapped records.
        let dw = dst.words();
        for i in 0..N {
            let got = &dw[i as usize * 16..(i as usize + 1) * 16];
            let want = &records[i as usize];
            assert_eq!(&got[..12], &want[..12], "instance {i}: transform");
            assert_eq!(
                got[13],
                want[13] & 0x0FFF_FFFF,
                "instance {i}: sbt offset, and only Vulkan's flags"
            );
            let host_va = u64::from(got[14]) | u64::from(got[15]) << 32;
            if mapped(i) {
                assert_eq!(got[12], want[12], "instance {i}: custom index and mask");
                assert_eq!(
                    host_va, blas.address,
                    "instance {i}: mapped to the host BLAS"
                );
                assert_eq!(table.lookup(console_blas(i)), Some(blas.address));
            } else {
                assert_eq!(
                    got[12],
                    want[12] & 0x00ff_ffff,
                    "instance {i}: mask cleared"
                );
                assert_eq!(host_va, 0, "instance {i}: unmapped has no BLAS");
                assert_eq!(table.lookup(console_blas(i)), None);
            }
        }
        // Nothing past `count` was touched.
        assert!(
            dw[N as usize * 16..].iter().all(|&w| w == 0xdead_beef),
            "the guard records were written"
        );

        scratch.destroy(dev);
        pass.destroy(dev);
        destroy(dev, tlas);
        destroy(dev, blas);
        // SAFETY: the card is idle (`once` waits).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(module, None);
        }
        dev.free(&stats);
        dev.free(&table_buf.unwrap());
        dev.free(&out);
        dev.free(&dst);
        dev.free(&src);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    /// The batched step 5b (`VICTORY_VK_RT_TLAS_BATCH`): two TLASes over
    /// different instance records, both remapped, then one barrier and one
    /// build call over both (`build_tlases_from_buffers`). Each answers its
    /// own ray queries (B swaps instances 0 and 2's console BLAS addresses,
    /// so its instance 0 misses and its instance 2 hits). One destination
    /// twice and a TLAS too small are refused before anything is recorded.
    #[test]
    fn vk_gpu_two_tlas_builds_in_one_call() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        const NA: u32 = 128;
        const NB: u32 = 4;
        let vb = dev
            .buffer(
                36,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        for (w, f) in vb
            .words()
            .iter_mut()
            .zip([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0f32])
        {
            *w = f.to_bits();
        }
        let geometry = [Geometry {
            vertices: vb.address,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 2,
            indices: None,
            triangles: 1,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        }];
        let src_buf = |n: u32| {
            dev.buffer(
                u64::from(n) * RECORD,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap()
        };
        let (src_a, src_b) = (src_buf(NA), src_buf(NB));
        let dst_buf = |n: u32| {
            dev.buffer(
                u64::from(n) * RECORD,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                host,
            )
            .unwrap()
        };
        let (dst_a, dst_b) = (dst_buf(NA), dst_buf(NB));
        let out_a = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        let out_b = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();

        let bytes: Vec<u8> = rayq_spv::RAYQ_COMP
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let module = dev.shader_module(&bytes).unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<TracePush>() as u32)];
        let mut rob = crate::shader::pipeline::robustness(false);
        // SAFETY: valid create infos; `rob` and the module outlive the call.
        let (layout, pipe) = unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .with_robustness(&mut rob),
                )
                .layout(layout)];
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            (layout, pipe)
        };

        let pass = RemapPass::new(dev).unwrap();
        let tlas_a = new_tlas(dev, NA).unwrap();
        let tlas_b = new_tlas(dev, NB).unwrap();
        let small = new_tlas(dev, 1).unwrap();
        let mut scratch = BuildScratch::new(dev);
        let console_blas = |i: u32| 0x0000_6000_0000_0000u64 + u64::from(i) * 0x200;
        for i in 0..NA {
            let r = console_record(i, console_blas(i));
            src_a.words()[i as usize * 16..(i as usize + 1) * 16].copy_from_slice(&r);
        }
        let swap = |i: u32| match i {
            0 => 2,
            2 => 0,
            i => i,
        };
        for i in 0..NB {
            let r = console_record(i, console_blas(swap(i)));
            src_b.words()[i as usize * 16..(i as usize + 1) * 16].copy_from_slice(&r);
        }
        // Refused before anything is recorded: one destination twice, and
        // more instances than the storage holds.
        fn one(t: &Accel, va: u64, n: u32) -> TlasFromBuffer<'_> {
            TlasFromBuffer {
                storage: t,
                instances_va: va,
                count: n,
            }
        }
        let mut refused = None;
        dev.once(|cb| {
            refused = Some((
                build_tlases_from_buffers(
                    dev,
                    cb,
                    &mut scratch,
                    &[
                        one(&tlas_a, dst_a.address, NA),
                        one(&tlas_a, dst_b.address, NB),
                    ],
                ),
                build_tlases_from_buffers(dev, cb, &mut scratch, &[one(&small, dst_b.address, NB)]),
            ));
        })
        .unwrap();
        let (twice, over) = refused.unwrap();
        assert!(twice.is_err(), "one destination twice in one call");
        assert!(matches!(over, Err(Error::Exhausted(_))));
        assert_eq!(scratch.bytes().0, 0, "a refused batch takes no scratch");

        let mut table_buf = None;
        let mut built = None;
        dev.once(|cb| {
            built = Some((|| -> Result<Accel> {
                let blas = build_blas(dev, cb, &mut scratch, &geometry)?;
                barrier(dev, cb);
                let entries: Vec<(u64, u64)> = (0..NA)
                    .filter(|&i| mapped(i))
                    .map(|i| (console_blas(i), blas.address))
                    .collect();
                let t = RemapTable::build(&entries);
                let tb = dev
                    .buffer(t.bytes(), vk::BufferUsageFlags::STORAGE_BUFFER, host)
                    .map_err(Error::Other)?;
                t.write_to(tb.words());
                pass.record(
                    dev,
                    cb,
                    src_a.address,
                    dst_a.address,
                    tb.address,
                    t.mask(),
                    NA,
                )?;
                pass.record(
                    dev,
                    cb,
                    src_b.address,
                    dst_b.address,
                    tb.address,
                    t.mask(),
                    NB,
                )?;
                RemapPass::barrier(dev, cb);
                build_tlases_from_buffers(
                    dev,
                    cb,
                    &mut scratch,
                    &[
                        one(&tlas_a, dst_a.address, NA),
                        one(&tlas_b, dst_b.address, NB),
                    ],
                )?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas_a, &out_a);
                trace(dev, cb, pipe, layout, &tlas_b, &out_b);
                table_buf = Some(tb);
                Ok(blas)
            })());
        })
        .unwrap();
        let blas = built.unwrap().unwrap();
        let res = |out: &Buf| -> Vec<(u32, u32)> {
            out.words().chunks_exact(2).map(|w| (w[0], w[1])).collect()
        };
        assert_eq!(res(&out_a), [(0, T10), (1, T10), MISS, (3, T10)]);
        assert_eq!(res(&out_b), [MISS, (1, T10), (2, T10), (3, T10)]);

        scratch.destroy(dev);
        pass.destroy(dev);
        destroy(dev, small);
        destroy(dev, tlas_b);
        destroy(dev, tlas_a);
        destroy(dev, blas);
        // SAFETY: the card is idle (`once` waits).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(module, None);
        }
        dev.free(&table_buf.unwrap());
        dev.free(&out_b);
        dev.free(&out_a);
        dev.free(&dst_b);
        dev.free(&dst_a);
        dev.free(&src_b);
        dev.free(&src_a);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    #[test]
    fn remap_table_clone_with_updates_patches_and_respects_load() {
        let base: Vec<(u64, u64)> = (1u64..=10)
            .map(|i| (0x1000_0000 + i * 0x100, 0x2000_0000 + i * 0x100))
            .collect();
        let t0 = RemapTable::build(&base);
        // Overwrite an existing entry and add new entries within load <= 0.5.
        let updates = [
            (0x1000_0300, 0x9999_0300),
            (0x1000_9000, 0x2000_9000),
            (0x1000_9100, 0x2000_9100),
        ];
        let t1 = t0
            .clone_with_updates(&updates)
            .expect("should fit in 32-slot table");
        assert_eq!(t1.lookup(0x1000_0300), Some(0x9999_0300));
        assert_eq!(t1.lookup(0x1000_9000), Some(0x2000_9000));
        assert_eq!(t1.lookup(0x1000_9100), Some(0x2000_9100));
        assert_eq!(t1.lookup(0x1000_0100), Some(0x2000_0100));
        // Original table untouched.
        assert_eq!(t0.lookup(0x1000_0300), Some(0x2000_0300));
        assert_eq!(t0.lookup(0x1000_9000), None);
        // Exceeding 0.5 load returns None so caller falls back to full build.
        let overflow: Vec<(u64, u64)> = (1u64..=40)
            .map(|i| (0x3000_0000 + i * 0x100, 0x4000_0000 + i * 0x100))
            .collect();
        assert!(t1.clone_with_updates(&overflow).is_none());

        // Tombstone removal (`h == 0`) makes `lookup` return None while
        // preserving probe chains for colliding keys, and re-insertion works.
        let t2 = t1
            .clone_with_updates(&[(0x1000_0300, 0), (0x1000_9000, 0)])
            .expect("tombstone removal succeeds");
        assert_eq!(t2.lookup(0x1000_0300), None);
        assert_eq!(t2.lookup(0x1000_9000), None);
        assert_eq!(t2.lookup(0x1000_9100), Some(0x2000_9100));
        assert_eq!(t2.lookup(0x1000_0100), Some(0x2000_0100));
        // Original t1 still intact.
        assert_eq!(t1.lookup(0x1000_0300), Some(0x9999_0300));
        // Re-inserting a tombstoned key reuses its slot without growing `used`.
        let t3 = t2
            .clone_with_updates(&[(0x1000_0300, 0x7777_0300)])
            .expect("re-insert into tombstone succeeds");
        assert_eq!(t3.lookup(0x1000_0300), Some(0x7777_0300));
        assert_eq!(t3.used, t2.used);
    }

    /// An evicted BLAS's key kept with host address 0 (`build_with_masked`):
    /// a miss on lookup, kept in its slot so it can be stamped, and a
    /// later live entry (the rebuild) patches it in place.
    #[test]
    fn vk_cpu_remap_table_keeps_masked_keys() {
        let mut entries: Vec<(u64, u64)> =
            (0..20).map(|i| (va(i), 0xabc0_0000 + i * 0x100)).collect();
        entries.push((va(100), 0));
        entries.push((va(101), 0));
        let t = RemapTable::build_with_masked(&entries);
        // `build` drops them; `build_with_masked` keeps them as keys.
        assert_eq!(
            RemapTable::build(&entries)
                .words()
                .chunks_exact(2)
                .filter(|e| e[0] != 0)
                .count(),
            20
        );
        assert_eq!(t.words().chunks_exact(2).filter(|e| e[0] != 0).count(), 22);
        assert_eq!(t.lookup(va(100)), None);
        assert_eq!(t.lookup(va(101)), None);
        assert!(
            t.words()
                .chunks_exact(2)
                .any(|e| e[0] == va(100) && e[1] == 0)
        );
        for i in 0..20 {
            assert_eq!(t.lookup(va(i)), Some(0xabc0_0000 + i * 0x100));
        }
        let used = t.used;
        let t2 = t.clone_with_updates(&[(va(100), 0x5550_0000)]).unwrap();
        assert_eq!(t2.lookup(va(100)), Some(0x5550_0000));
        assert_eq!(t2.used, used);
    }

    /// The card side of an evicted BLAS (victory-gpu `vkrt::recipes`): an
    /// instance naming a masked key (host address 0) is written with
    /// reference 0 and its mask cleared, the key's slot gets bit 63 of its
    /// host word stamped (the CPU reads it to build the BLAS again), a live
    /// key is stamped and remapped, and an unknown key is not stamped.
    #[test]
    fn vk_gpu_remap_over_evicted_key_stamps_and_masks() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let pass = RemapPass::new(dev).unwrap();
        let live = 0x0000_6000_0000_0100u64;
        let evicted = 0x0000_6000_0000_0200u64;
        let unknown = 0x0000_6000_0000_0300u64;
        let live_host = 0x0000_0012_3456_7800u64;
        let names = [live, evicted, unknown];
        let src = dev
            .buffer(
                names.len() as u64 * RECORD,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        for (i, &n) in names.iter().enumerate() {
            src.words()[i * 16..(i + 1) * 16].copy_from_slice(&console_record(i as u32, n));
        }
        let dst = dev
            .buffer(
                names.len() as u64 * RECORD,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        dst.words().fill(0xdead_beef);
        let stats = dev
            .buffer(STATS_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        stats.words().fill(0);
        let t = RemapTable::build_with_masked(&[(live, live_host), (evicted, 0)]);
        let tb = dev
            .buffer(t.bytes(), vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        t.write_to(tb.words());
        dev.once(|cb| {
            pass.record_with_stats(
                dev,
                cb,
                src.address,
                dst.address,
                tb.address,
                stats.address,
                t.mask(),
                names.len() as u32,
            )
            .unwrap();
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let dw = dst.words();
        let rec = |i: usize| &dw[i * 16..(i + 1) * 16];
        // Live: remapped, mask kept.
        assert_eq!(rec(0)[14], live_host as u32);
        assert_eq!(rec(0)[15], (live_host >> 32) as u32);
        assert_eq!(rec(0)[12] >> 24, 0xff);
        // Evicted and unknown: reference 0, mask cleared, index kept.
        for i in [1, 2] {
            assert_eq!((rec(i)[14], rec(i)[15]), (0, 0), "instance {i}");
            assert_eq!(rec(i)[12] >> 24, 0, "instance {i}");
            assert_eq!(rec(i)[12] & 0x00FF_FFFF, 100 + i as u32);
        }
        // The stamps the CPU harvests (`[console_va, host_va]` per slot).
        let tw: Vec<u64> = tb
            .words()
            .chunks_exact(2)
            .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
            .collect();
        let slot = |key: u64| tw.chunks_exact(2).find(|e| e[0] == key).map(|e| e[1]);
        assert_eq!(slot(live), Some(live_host | (1 << 63)));
        assert_eq!(slot(evicted), Some(1 << 63), "evicted key stamped");
        assert_eq!(slot(unknown), None);
        // Misses: the evicted and the unknown instance, both active.
        assert_eq!(stats.words()[STAT_REMAP_MISS], 2);
        assert_eq!(stats.words()[STAT_ACTIVE_MISS], 2);
        pass.destroy(dev);
    }
}
