//! Batched TLAS slot refresh compute shader (`VICTORY_VK_RT_SLOT_BATCH`,
//! default on; `=0` uses the legacy 20-slot push-constant shader in
//! `accel_refresh_spv`).
//!
//! Reads `(lo: u64, hi: u64, slot: u32, id: u32, _pad: u64)` items (32 bytes
//! each, 16-byte aligned) from a `PhysicalStorageBuffer` array so an entire
//! batch of TLAS slot refreshes across multiple TLAS builds executes in a
//! single `cmd_dispatch(ceil(count / 64), 1, 1)` instead of many 20-slot
//! `1×1×1` push-constant dispatches.
//!
//! Preserves the exact tag-guarded compare-and-swap semantics of
//! `accel_refresh_spv::GLSL` (run 1719).

/// Invocations per workgroup (`LocalSize` of [`program`]).
pub const GROUP: u32 = 64;

/// Maximum workgroups in one dispatch (`maxComputeWorkGroupCount[0]` minimum).
pub const MAX_GROUPS: u32 = 65_535;

/// One slot refresh entry in the device-addressable batch buffer (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefreshItem {
    /// New descriptor bytes 0..8.
    pub lo: u64,
    /// New descriptor bytes 8..16 (written only if non-zero).
    pub hi: u64,
    /// Heap slot index in binding 0 (stride 16 bytes).
    pub slot: u32,
    /// Structure tag (`accel_tag(console_va)`).
    pub id: u32,
    /// Padding to 32 bytes for clean stride alignment.
    pub _pad: [u32; 2],
}

/// Push constants for [`program`] (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BatchRefreshPush {
    /// Device address of binding 0 of the view heap (16 bytes/slot).
    pub heap: u64,
    /// Device address of the slot tag array (4 bytes/slot).
    pub tags: u64,
    /// Device address of the [`RefreshItem`] array (16-byte aligned).
    pub items: u64,
    /// Number of valid entries in `items`.
    pub count: u32,
    /// Padding to 32 bytes.
    pub _pad: u32,
}

/// `VICTORY_VK_RT_SLOT_BATCH` (default on; `=0` legacy 20-slot loop).
pub fn batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RT_SLOT_BATCH").map_or(true, |v| v != "0"))
}

// ---------------------------------------------------------------------------
// Minimal SPIR-V 1.6 assembler for the batched refresh compute shader.

const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_I_ADD: u32 = 128;
const OP_I_MUL: u32 = 132;
const OP_LOGICAL_AND: u32 = 167;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_STORE: u32 = 228;
const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_PSB_ADDRESSES: u32 = 5347;
const ADDRESSING_PSB64: u32 = 5348;
const MEMORY_GLSL450: u32 = 1;
const MODEL_GLCOMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;
const SC_INPUT: u32 = 1;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PSB: u32 = 5349;
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const MEM_ALIGNED: u32 = 2;

const SCOPE_DEVICE: u32 = 1;
/// `Acquire | UniformMemory`
const SEM_ACQ_BUF: u32 = 0x42;
/// `Release | UniformMemory`
const SEM_REL_BUF: u32 = 0x44;
/// `AcquireRelease | UniformMemory`
const SEM_ACQ_REL_BUF: u32 = 0x48;

fn emit(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

struct Asm {
    next: u32,
    annot: Vec<u32>,
    types: Vec<u32>,
    code: Vec<u32>,
    k32: std::collections::HashMap<u32, u32>,
    k64: std::collections::HashMap<u64, u32>,
    u32t: u32,
    u64t: u32,
}

impl Asm {
    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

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

    fn op(&mut self, op: u32, ty: u32, operands: &[u32]) -> u32 {
        let r = self.id();
        let mut w = vec![ty, r];
        w.extend_from_slice(operands);
        emit(&mut self.code, op, &w);
        r
    }

    fn stmt(&mut self, op: u32, operands: &[u32]) {
        emit(&mut self.code, op, operands);
    }

    fn label(&mut self, id: u32) {
        self.stmt(OP_LABEL, &[id]);
    }
}

/// Assembles the SPIR-V 1.6 compute shader for batched TLAS slot refreshes.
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
    };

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

    // Push constant struct: { heap: u64, tags: u64, items: u64, count: u32, _pad: u32 }
    let pc_struct = a.ty(OP_TYPE_STRUCT, &[u64t, u64t, u64t, u32t, u32t]);
    let pc_ptr = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, pc_struct]);
    let pc_u64 = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, u64t]);
    let pc_u32 = a.ty(OP_TYPE_POINTER, &[SC_PUSH_CONSTANT, u32t]);

    // PSB Slot { uint64_t lo; uint64_t hi; } (16 bytes)
    let slot_struct = a.ty(OP_TYPE_STRUCT, &[u64t, u64t]);
    let psb_slot = a.ty(OP_TYPE_POINTER, &[SC_PSB, slot_struct]);
    let psb_u64 = a.ty(OP_TYPE_POINTER, &[SC_PSB, u64t]);

    // PSB Tag { uint32_t t; } (4 bytes)
    let tag_struct = a.ty(OP_TYPE_STRUCT, &[u32t]);
    let psb_tag = a.ty(OP_TYPE_POINTER, &[SC_PSB, tag_struct]);
    let psb_u32 = a.ty(OP_TYPE_POINTER, &[SC_PSB, u32t]);

    // PSB Item { uint64_t lo; uint64_t hi; uint32_t slot; uint32_t id; }
    let item_struct = a.ty(OP_TYPE_STRUCT, &[u64t, u64t, u32t, u32t]);
    let psb_item = a.ty(OP_TYPE_POINTER, &[SC_PSB, item_struct]);

    // Global variables
    let gid = a.id();
    emit(&mut a.types, OP_VARIABLE, &[in_v3, gid, SC_INPUT]);
    let pc = a.id();
    emit(&mut a.types, OP_VARIABLE, &[pc_ptr, pc, SC_PUSH_CONSTANT]);

    // Decorations
    emit(
        &mut a.annot,
        OP_DECORATE,
        &[gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    emit(&mut a.annot, OP_DECORATE, &[pc_struct, DEC_BLOCK]);
    for (m, off) in [0u32, 8, 16, 24, 28].into_iter().enumerate() {
        emit(
            &mut a.annot,
            OP_MEMBER_DECORATE,
            &[pc_struct, m as u32, DEC_OFFSET, off],
        );
    }

    emit(&mut a.annot, OP_DECORATE, &[slot_struct, DEC_BLOCK]);
    emit(
        &mut a.annot,
        OP_MEMBER_DECORATE,
        &[slot_struct, 0, DEC_OFFSET, 0],
    );
    emit(
        &mut a.annot,
        OP_MEMBER_DECORATE,
        &[slot_struct, 1, DEC_OFFSET, 8],
    );

    emit(&mut a.annot, OP_DECORATE, &[tag_struct, DEC_BLOCK]);
    emit(
        &mut a.annot,
        OP_MEMBER_DECORATE,
        &[tag_struct, 0, DEC_OFFSET, 0],
    );

    emit(&mut a.annot, OP_DECORATE, &[item_struct, DEC_BLOCK]);
    for (m, off) in [0u32, 8, 16, 20].into_iter().enumerate() {
        emit(
            &mut a.annot,
            OP_MEMBER_DECORATE,
            &[item_struct, m as u32, DEC_OFFSET, off],
        );
    }

    // Function body
    let f = a.id();
    let l_entry = a.id();
    let l_ret = a.id();
    let l_main = a.id();
    let l_match = a.id();
    let l_hi = a.id();
    let l_hi_done = a.id();
    let l_done = a.id();

    emit(&mut a.code, OP_FUNCTION, &[void, f, 0, void_fn]);
    a.label(l_entry);
    let c0 = a.c32(0);
    let c1 = a.c32(1);
    let c2 = a.c32(2);
    let c3 = a.c32(3);
    let c64_0 = a.c64(0);
    let c64_4 = a.c64(4);
    let c64_16 = a.c64(16);
    let c64_32 = a.c64(32);
    let c_dev = a.c32(SCOPE_DEVICE);
    let c_acq = a.c32(SEM_ACQ_BUF);
    let c_rel = a.c32(SEM_REL_BUF);
    let c_acq_rel = a.c32(SEM_ACQ_REL_BUF);

    let gx = a.op(OP_ACCESS_CHAIN, in_u32, &[gid, c0]);
    let i = a.op(OP_LOAD, u32t, &[gx]);

    let p_count = a.op(OP_ACCESS_CHAIN, pc_u32, &[pc, c3]);
    let count = a.op(OP_LOAD, u32t, &[p_count]);
    let oob = a.op(OP_U_GREATER_THAN_EQUAL, boolt, &[i, count]);
    a.stmt(OP_SELECTION_MERGE, &[l_main, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[oob, l_ret, l_main]);
    a.label(l_ret);
    a.stmt(OP_RETURN, &[]);

    a.label(l_main);
    let p_heap = a.op(OP_ACCESS_CHAIN, pc_u64, &[pc, c0]);
    let heap_va = a.op(OP_LOAD, u64t, &[p_heap]);
    let p_tags = a.op(OP_ACCESS_CHAIN, pc_u64, &[pc, c1]);
    let tags_va = a.op(OP_LOAD, u64t, &[p_tags]);
    let p_items = a.op(OP_ACCESS_CHAIN, pc_u64, &[pc, c2]);
    let items_va = a.op(OP_LOAD, u64t, &[p_items]);

    // Load RefreshItem[i]
    let i64v = a.op(OP_U_CONVERT, u64t, &[i]);
    let item_off = a.op(OP_I_MUL, u64t, &[i64v, c64_32]);
    let item_va = a.op(OP_I_ADD, u64t, &[items_va, item_off]);
    let item_ptr = a.op(OP_CONVERT_U_TO_PTR, psb_item, &[item_va]);
    let p_lo = a.op(OP_ACCESS_CHAIN, psb_u64, &[item_ptr, c0]);
    let it_lo = a.op(OP_LOAD, u64t, &[p_lo, MEM_ALIGNED, 8]);
    let p_hi = a.op(OP_ACCESS_CHAIN, psb_u64, &[item_ptr, c1]);
    let it_hi = a.op(OP_LOAD, u64t, &[p_hi, MEM_ALIGNED, 8]);
    let p_slot = a.op(OP_ACCESS_CHAIN, psb_u32, &[item_ptr, c2]);
    let s = a.op(OP_LOAD, u32t, &[p_slot, MEM_ALIGNED, 4]);
    let p_id = a.op(OP_ACCESS_CHAIN, psb_u32, &[item_ptr, c3]);
    let id = a.op(OP_LOAD, u32t, &[p_id, MEM_ALIGNED, 4]);

    // Compute slot and tag pointers
    let s64 = a.op(OP_U_CONVERT, u64t, &[s]);
    let slot_off = a.op(OP_I_MUL, u64t, &[s64, c64_16]);
    let slot_va = a.op(OP_I_ADD, u64t, &[heap_va, slot_off]);
    let d_ptr = a.op(OP_CONVERT_U_TO_PTR, psb_slot, &[slot_va]);
    let d_lo = a.op(OP_ACCESS_CHAIN, psb_u64, &[d_ptr, c0]);
    let d_hi = a.op(OP_ACCESS_CHAIN, psb_u64, &[d_ptr, c1]);

    let tag_off = a.op(OP_I_MUL, u64t, &[s64, c64_4]);
    let tag_va = a.op(OP_I_ADD, u64t, &[tags_va, tag_off]);
    let t_ptr = a.op(OP_CONVERT_U_TO_PTR, psb_tag, &[tag_va]);
    let t_word = a.op(OP_ACCESS_CHAIN, psb_u32, &[t_ptr, c0]);

    // Acquire-load slot.lo first, then acquire-load tag.
    let seen = a.op(OP_ATOMIC_LOAD, u64t, &[d_lo, c_dev, c_acq]);
    let tag = a.op(OP_ATOMIC_LOAD, u32t, &[t_word, c_dev, c_acq]);
    let same_tag = a.op(OP_I_EQUAL, boolt, &[tag, id]);
    a.stmt(OP_SELECTION_MERGE, &[l_done, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[same_tag, l_match, l_done]);

    a.label(l_match);
    let was = a.op(
        OP_ATOMIC_COMPARE_EXCHANGE,
        u64t,
        &[d_lo, c_dev, c_acq_rel, c_acq, it_lo, seen],
    );
    let swapped = a.op(OP_I_EQUAL, boolt, &[was, seen]);
    let hi_nz = a.op(OP_I_NOT_EQUAL, boolt, &[it_hi, c64_0]);
    let write_hi = a.op(OP_LOGICAL_AND, boolt, &[swapped, hi_nz]);
    a.stmt(OP_SELECTION_MERGE, &[l_hi_done, 0]);
    a.stmt(OP_BRANCH_CONDITIONAL, &[write_hi, l_hi, l_hi_done]);

    a.label(l_hi);
    a.stmt(OP_ATOMIC_STORE, &[d_hi, c_dev, c_rel, it_hi]);
    a.stmt(OP_BRANCH, &[l_hi_done]);

    a.label(l_hi_done);
    a.stmt(OP_BRANCH, &[l_done]);

    a.label(l_done);
    a.stmt(OP_RETURN, &[]);
    emit(&mut a.code, OP_FUNCTION_END, &[]);

    let mut out = vec![0x0723_0203, 0x0001_0600, 0, a.next, 0];
    for cap in [CAP_SHADER, CAP_INT64, CAP_INT64_ATOMICS, CAP_PSB_ADDRESSES] {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_accel_refresh_batch_spirv_is_well_formed() {
        assert_eq!(size_of::<RefreshItem>(), 32);
        assert_eq!(size_of::<BatchRefreshPush>(), 32);
        let w = program();
        assert_eq!(w[0], 0x0723_0203, "magic");
        assert_eq!(w[1], 0x0001_0600, "version 1.6");
        let bound = w[3];
        let mut at = 5;
        let mut ops = Vec::new();
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            assert!(n >= 1 && at + n <= w.len(), "bad length at {at}");
            ops.push((w[at] & 0xffff, &w[at + 1..at + n]));
            at += n;
        }
        assert_eq!(at, w.len(), "trailing words");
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
                OP_BRANCH => assert!(labels.contains(&o[0])),
                OP_BRANCH_CONDITIONAL => {
                    assert!(labels.contains(&o[1]) && labels.contains(&o[2]));
                }
                OP_SELECTION_MERGE => assert!(labels.contains(&o[0])),
                _ => {}
            }
        }
        assert!(ops.iter().any(|(op, _)| *op == OP_ATOMIC_LOAD));
        assert!(ops.iter().any(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE));
        assert!(ops.iter().any(|(op, _)| *op == OP_ATOMIC_STORE));
        assert!(
            ops.iter()
                .any(|(op, o)| *op == OP_CAPABILITY && *o == [CAP_INT64_ATOMICS])
        );
    }
}
