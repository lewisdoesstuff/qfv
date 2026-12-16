//! H17b microbench (test builds only): how fast a compute program reads a
//! constant buffer through each access pattern the translator could emit
//! for a CBV, on the same card and the same bytes.
//!
//! 1. `ssbo_alias`: heap SSBO `Block { u32[] }[]`, `Aliased` (four scalar
//!    loads per row; today's `cbv_ssbo` path).
//! 2. `ssbo_ro`: the same, `NonWritable`, not `Aliased` (`W15_CBV_RO`).
//! 3. `bda_a4` / `bda_a16`: `PhysicalStorageBuffer` `Block { uvec4[] }`,
//!    `NonWritable`, one `uvec4` load `Aligned 4` / `Aligned 16` (root CBVs).
//! 4. `ubo` / `ubo_nu`: heap UBO `Block { uvec4[4096] }[]` (`Uniform`), the
//!    descriptor index dynamically uniform, without and with `NonUniform`.
//! 5. `ssbo_v4` (H18a): heap SSBO `Block { uvec4[] }[]` (stride 16),
//!    `NonWritable`: one `uvec4` load a row from the same binding 0 as 1-2
//!    (what Wave H19 would emit for a CBV without `cbv_meta` or a branch).
//!
//! Each thread starts from its id and folds `ITERS` rows into one word
//! (`acc = (acc ^ x) + (y ^ z) + w`), stored at `out[gid]` through a device
//! address, so no load can be dropped; every mode must give the same words.
//! Rows are `((k * 7 + salt) ^ mix) & mask`: dynamically uniform (`mix = 0`),
//! or four rows a warp (`mix = gid & 3`, `mixed4`). The descriptor index and
//! everything else come from push constants.
//!
//! Run: `vk_gpu_bench_cbv_ubo_vs_ssbo_vs_bda` (ignored; by name through
//! gpu-test.sh with `--ignored --exact --nocapture`).

use ash::vk;

// --- a small SPIR-V assembler --------------------------------------------

mod op {
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const COPY_OBJECT: u32 = 83;
    pub const CONVERT_U_TO_PTR: u32 = 120;
    pub const IADD: u32 = 128;
    pub const IMUL: u32 = 132;
    pub const ULESS_THAN: u32 = 176;
    pub const BITWISE_XOR: u32 = 198;
    pub const BITWISE_AND: u32 = 199;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
}

mod dec {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const ALIASED: u32 = 20;
    pub const NON_WRITABLE: u32 = 24;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NON_UNIFORM: u32 = 5300;
}

mod sc {
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_UBO_ARRAY_NON_UNIFORM: u32 = 5306;
const CAP_PSB_ADDRESSES: u32 = 5347;
const MEM_ALIGNED: u32 = 0x2;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

/// Instructions by module section, and the next id.
#[derive(Default)]
struct Asm {
    caps: Vec<u32>,
    head: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
    bound: u32,
}

fn inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

/// A literal string's words (NUL-terminated, padded to a word).
fn lit(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl Asm {
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound
    }

    /// A type, constant or global variable: `[id, rest...]`.
    fn global(&mut self, opcode: u32, rest: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(rest);
        inst(&mut self.globals, opcode, &ops);
        id
    }

    /// A typed global (`OpConstant`, `OpVariable`): `[ty, id, rest...]`.
    fn typed_global(&mut self, opcode: u32, ty: u32, rest: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(rest);
        inst(&mut self.globals, opcode, &ops);
        id
    }

    /// A function-body instruction with a result: `[ty, id, rest...]`.
    fn val(&mut self, opcode: u32, ty: u32, rest: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(rest);
        inst(&mut self.code, opcode, &ops);
        id
    }

    fn code(&mut self, opcode: u32, operands: &[u32]) {
        inst(&mut self.code, opcode, operands);
    }

    fn label(&mut self, id: u32) {
        inst(&mut self.code, op::LABEL, &[id]);
    }

    fn decorate(&mut self, target: u32, d: u32, lits: &[u32]) {
        let mut ops = vec![target, d];
        ops.extend_from_slice(lits);
        inst(&mut self.annotations, op::DECORATE, &ops);
    }

    fn member_decorate(&mut self, st: u32, member: u32, d: u32, lits: &[u32]) {
        let mut ops = vec![st, member, d];
        ops.extend_from_slice(lits);
        inst(&mut self.annotations, op::MEMBER_DECORATE, &ops);
    }

    fn finish(self) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, self.bound + 1, 0];
        w.extend(self.caps);
        w.extend(self.head);
        w.extend(self.annotations);
        w.extend(self.globals);
        w.extend(self.code);
        w
    }
}

/// The access pattern of the constant-buffer reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    SsboAlias,
    SsboRo,
    BdaA4,
    BdaA16,
    Ubo,
    UboNonUniform,
    /// H18a: heap SSBO `Block { uvec4[] }[]` (stride 16), `NonWritable`:
    /// one `uvec4` load a row from binding 0 (no `cbv_meta`, no branch, no
    /// extra binding), against mode 2's four `u32` loads.
    SsboV4,
}

impl Mode {
    pub(crate) const ALL: [Mode; 7] = [
        Mode::SsboAlias,
        Mode::SsboRo,
        Mode::BdaA4,
        Mode::BdaA16,
        Mode::Ubo,
        Mode::UboNonUniform,
        Mode::SsboV4,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Mode::SsboAlias => "1 ssbo u32[] Aliased",
            Mode::SsboRo => "2 ssbo u32[] NonWritable",
            Mode::BdaA4 => "3 bda uvec4 Aligned 4",
            Mode::BdaA16 => "3 bda uvec4 Aligned 16",
            Mode::Ubo => "4 ubo uvec4[] uniform idx",
            Mode::UboNonUniform => "4 ubo uvec4[] NonUniform",
            Mode::SsboV4 => "5 ssbo uvec4[] NonWritable",
        }
    }

    /// Four scalar loads a row from the heap SSBO (`u32[]`).
    fn ssbo(self) -> bool {
        matches!(self, Mode::SsboAlias | Mode::SsboRo)
    }

    /// A heap descriptor array (binding 0 of set 0).
    fn heap(self) -> bool {
        self.ssbo() || self.ubo() || self == Mode::SsboV4
    }

    fn ubo(self) -> bool {
        matches!(self, Mode::Ubo | Mode::UboNonUniform)
    }
}

/// Push block: `[out address u64, cb address u64, iters, mask, idx, salt]`.
pub(crate) const PUSH_BYTES: u32 = 32;
/// Rows of the UBO view (D3D12's largest CBV, 64 KiB).
pub(crate) const UBO_ROWS: u32 = 4096;
pub(crate) const LOCAL: u32 = 256;

/// The program of `mode`; `mixed`: four rows a warp (`mix = gid & 3`).
pub(crate) fn module(mode: Mode, mixed: bool) -> Vec<u32> {
    let mut a = Asm::default();
    for c in [CAP_SHADER, CAP_INT64, CAP_PSB_ADDRESSES] {
        inst(&mut a.caps, op::CAPABILITY, &[c]);
    }
    if mode.heap() {
        inst(&mut a.caps, op::CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    }
    if mode == Mode::UboNonUniform {
        inst(&mut a.caps, op::CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
        inst(&mut a.caps, op::CAPABILITY, &[CAP_UBO_ARRAY_NON_UNIFORM]);
    }
    // Types.
    let void = a.global(op::TYPE_VOID, &[]);
    let fn_ty = a.global(op::TYPE_FUNCTION, &[void]);
    let bool_ty = a.global(op::TYPE_BOOL, &[]);
    let u32_ty = a.global(op::TYPE_INT, &[32, 0]);
    let u64_ty = a.global(op::TYPE_INT, &[64, 0]);
    let v3 = a.global(op::TYPE_VECTOR, &[u32_ty, 3]);
    let v4 = a.global(op::TYPE_VECTOR, &[u32_ty, 4]);
    let k = |a: &mut Asm, v: u32| a.typed_global(op::CONSTANT, u32_ty, &[v]);
    let c0 = k(&mut a, 0);
    let c1 = k(&mut a, 1);
    let c2 = k(&mut a, 2);
    let c3 = k(&mut a, 3);
    let c4 = k(&mut a, 4);
    let c5 = k(&mut a, 5);
    let c7 = k(&mut a, 7);
    let c_rows = k(&mut a, UBO_ROWS);
    // gl_GlobalInvocationID.
    let p_in_v3 = a.global(op::TYPE_POINTER, &[sc::INPUT, v3]);
    let gid_var = a.typed_global(op::VARIABLE, p_in_v3, &[sc::INPUT]);
    a.decorate(gid_var, dec::BUILT_IN, &[BUILTIN_GLOBAL_INVOCATION_ID]);
    // The push block.
    let pc_st = a.global(
        op::TYPE_STRUCT,
        &[u64_ty, u64_ty, u32_ty, u32_ty, u32_ty, u32_ty],
    );
    a.decorate(pc_st, dec::BLOCK, &[]);
    for (m, off) in [0u32, 8, 16, 20, 24, 28].into_iter().enumerate() {
        a.member_decorate(pc_st, m as u32, dec::OFFSET, &[off]);
    }
    let p_pc = a.global(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pc_var = a.typed_global(op::VARIABLE, p_pc, &[sc::PUSH_CONSTANT]);
    let p_pc_u64 = a.global(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u64_ty]);
    let p_pc_u32 = a.global(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32_ty]);
    // `out`: `Block { u32[] }` through a device address.
    let rta_u32 = a.global(op::TYPE_RUNTIME_ARRAY, &[u32_ty]);
    a.decorate(rta_u32, dec::ARRAY_STRIDE, &[4]);
    let out_st = a.global(op::TYPE_STRUCT, &[rta_u32]);
    a.decorate(out_st, dec::BLOCK, &[]);
    a.member_decorate(out_st, 0, dec::OFFSET, &[0]);
    let p_psb_out = a.global(op::TYPE_POINTER, &[sc::PHYSICAL_STORAGE_BUFFER, out_st]);
    let p_psb_u32 = a.global(op::TYPE_POINTER, &[sc::PHYSICAL_STORAGE_BUFFER, u32_ty]);
    // The constant buffer's view.
    let mut interface = vec![gid_var, pc_var];
    // `view`: the heap variable, or (BDA) the block pointer's type.
    let (view, p_elem) = match mode {
        Mode::SsboAlias | Mode::SsboRo => {
            let blk = a.global(op::TYPE_STRUCT, &[rta_u32]);
            a.decorate(blk, dec::BLOCK, &[]);
            a.member_decorate(blk, 0, dec::OFFSET, &[0]);
            let arr = a.global(op::TYPE_RUNTIME_ARRAY, &[blk]);
            let p_arr = a.global(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, arr]);
            let var = a.typed_global(op::VARIABLE, p_arr, &[sc::STORAGE_BUFFER]);
            a.decorate(var, dec::DESCRIPTOR_SET, &[0]);
            a.decorate(var, dec::BINDING, &[0]);
            a.decorate(
                var,
                if mode == Mode::SsboAlias {
                    dec::ALIASED
                } else {
                    dec::NON_WRITABLE
                },
                &[],
            );
            interface.push(var);
            let p = a.global(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, u32_ty]);
            (var, p)
        }
        Mode::Ubo | Mode::UboNonUniform => {
            let rows = a.global(op::TYPE_ARRAY, &[v4, c_rows]);
            a.decorate(rows, dec::ARRAY_STRIDE, &[16]);
            let blk = a.global(op::TYPE_STRUCT, &[rows]);
            a.decorate(blk, dec::BLOCK, &[]);
            a.member_decorate(blk, 0, dec::OFFSET, &[0]);
            let arr = a.global(op::TYPE_RUNTIME_ARRAY, &[blk]);
            let p_arr = a.global(op::TYPE_POINTER, &[sc::UNIFORM, arr]);
            let var = a.typed_global(op::VARIABLE, p_arr, &[sc::UNIFORM]);
            a.decorate(var, dec::DESCRIPTOR_SET, &[0]);
            a.decorate(var, dec::BINDING, &[0]);
            interface.push(var);
            let p = a.global(op::TYPE_POINTER, &[sc::UNIFORM, v4]);
            (var, p)
        }
        Mode::SsboV4 => {
            let rta_v4 = a.global(op::TYPE_RUNTIME_ARRAY, &[v4]);
            a.decorate(rta_v4, dec::ARRAY_STRIDE, &[16]);
            let blk = a.global(op::TYPE_STRUCT, &[rta_v4]);
            a.decorate(blk, dec::BLOCK, &[]);
            a.member_decorate(blk, 0, dec::OFFSET, &[0]);
            let arr = a.global(op::TYPE_RUNTIME_ARRAY, &[blk]);
            let p_arr = a.global(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, arr]);
            let var = a.typed_global(op::VARIABLE, p_arr, &[sc::STORAGE_BUFFER]);
            a.decorate(var, dec::DESCRIPTOR_SET, &[0]);
            a.decorate(var, dec::BINDING, &[0]);
            a.decorate(var, dec::NON_WRITABLE, &[]);
            interface.push(var);
            let p = a.global(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, v4]);
            (var, p)
        }
        Mode::BdaA4 | Mode::BdaA16 => {
            let rta_v4 = a.global(op::TYPE_RUNTIME_ARRAY, &[v4]);
            a.decorate(rta_v4, dec::ARRAY_STRIDE, &[16]);
            let blk = a.global(op::TYPE_STRUCT, &[rta_v4]);
            a.decorate(blk, dec::BLOCK, &[]);
            a.member_decorate(blk, 0, dec::OFFSET, &[0]);
            a.member_decorate(blk, 0, dec::NON_WRITABLE, &[]);
            let p_blk = a.global(op::TYPE_POINTER, &[sc::PHYSICAL_STORAGE_BUFFER, blk]);
            let p = a.global(op::TYPE_POINTER, &[sc::PHYSICAL_STORAGE_BUFFER, v4]);
            (p_blk, p)
        }
    };
    // Header: capabilities are in; the memory model, entry point, mode.
    inst(&mut a.head, op::MEMORY_MODEL, &[5348, 1]);
    let main = a.id();
    let mut ep = vec![5, main];
    ep.extend(lit("main"));
    ep.extend(&interface);
    inst(&mut a.head, op::ENTRY_POINT, &ep);
    inst(&mut a.head, op::EXECUTION_MODE, &[main, 17, LOCAL, 1, 1]);
    // The function.
    let (entry, header, body, cont, merge) = (a.id(), a.id(), a.id(), a.id(), a.id());
    a.code(op::FUNCTION, &[void, main, 0, fn_ty]);
    a.label(entry);
    let g3 = a.val(op::LOAD, v3, &[gid_var]);
    let gid = a.val(op::COMPOSITE_EXTRACT, u32_ty, &[g3, 0]);
    let pcw = |a: &mut Asm, ty: u32, pty: u32, m: u32| {
        let p = a.val(op::ACCESS_CHAIN, pty, &[pc_var, m]);
        a.val(op::LOAD, ty, &[p])
    };
    let out_addr = pcw(&mut a, u64_ty, p_pc_u64, c0);
    let cb_addr = pcw(&mut a, u64_ty, p_pc_u64, c1);
    let iters = pcw(&mut a, u32_ty, p_pc_u32, c2);
    let mask = pcw(&mut a, u32_ty, p_pc_u32, c3);
    let idx = pcw(&mut a, u32_ty, p_pc_u32, c4);
    let salt = pcw(&mut a, u32_ty, p_pc_u32, c5);
    let mix = mixed.then(|| a.val(op::BITWISE_AND, u32_ty, &[gid, c3]));
    let rows_ptr = matches!(mode, Mode::BdaA4 | Mode::BdaA16)
        .then(|| a.val(op::CONVERT_U_TO_PTR, view, &[cb_addr]));
    let idx = if mode == Mode::UboNonUniform {
        let i = a.val(op::COPY_OBJECT, u32_ty, &[idx]);
        a.decorate(i, dec::NON_UNIFORM, &[]);
        i
    } else {
        idx
    };
    a.code(op::BRANCH, &[header]);
    // Loop header.
    a.label(header);
    let (kv, accv, kn, accn) = (a.id(), a.id(), a.id(), a.id());
    a.code(op::PHI, &[u32_ty, kv, c0, entry, kn, cont]);
    a.code(op::PHI, &[u32_ty, accv, gid, entry, accn, cont]);
    let lt = a.val(op::ULESS_THAN, bool_ty, &[kv, iters]);
    a.code(op::LOOP_MERGE, &[merge, cont, 0]);
    a.code(op::BRANCH_CONDITIONAL, &[lt, body, merge]);
    // Body: one row.
    a.label(body);
    let k7 = a.val(op::IMUL, u32_ty, &[kv, c7]);
    let mut t = a.val(op::IADD, u32_ty, &[k7, salt]);
    if let Some(m) = mix {
        t = a.val(op::BITWISE_XOR, u32_ty, &[t, m]);
    }
    let row = a.val(op::BITWISE_AND, u32_ty, &[t, mask]);
    let [x, y, z, w] = if mode.ssbo() {
        let base = a.val(op::IMUL, u32_ty, &[row, c4]);
        let mut e = [0u32; 4];
        for (i, c) in [None, Some(c1), Some(c2), Some(c3)].into_iter().enumerate() {
            let at = match c {
                None => base,
                Some(c) => a.val(op::IADD, u32_ty, &[base, c]),
            };
            let p = a.val(op::ACCESS_CHAIN, p_elem, &[view, idx, c0, at]);
            e[i] = a.val(op::LOAD, u32_ty, &[p]);
        }
        e
    } else {
        let v = if mode.ubo() || mode == Mode::SsboV4 {
            let p = a.val(op::ACCESS_CHAIN, p_elem, &[view, idx, c0, row]);
            let v = a.val(op::LOAD, v4, &[p]);
            if mode == Mode::UboNonUniform {
                a.decorate(p, dec::NON_UNIFORM, &[]);
                a.decorate(v, dec::NON_UNIFORM, &[]);
            }
            v
        } else {
            let rp = rows_ptr.expect("a block pointer");
            let p = a.val(op::ACCESS_CHAIN, p_elem, &[rp, c0, row]);
            let align = if mode == Mode::BdaA16 { 16 } else { 4 };
            a.val(op::LOAD, v4, &[p, MEM_ALIGNED, align])
        };
        std::array::from_fn(|i| a.val(op::COMPOSITE_EXTRACT, u32_ty, &[v, i as u32]))
    };
    let a1 = a.val(op::BITWISE_XOR, u32_ty, &[accv, x]);
    let a2 = a.val(op::BITWISE_XOR, u32_ty, &[y, z]);
    let a3 = a.val(op::IADD, u32_ty, &[a1, a2]);
    a.code(op::IADD, &[u32_ty, accn, a3, w]);
    a.code(op::BRANCH, &[cont]);
    // Continue.
    a.label(cont);
    a.code(op::IADD, &[u32_ty, kn, kv, c1]);
    a.code(op::BRANCH, &[header]);
    // Merge: out[gid] = acc.
    a.label(merge);
    let op_ = a.val(op::CONVERT_U_TO_PTR, p_psb_out, &[out_addr]);
    let po = a.val(op::ACCESS_CHAIN, p_psb_u32, &[op_, c0, gid]);
    a.code(op::STORE, &[po, accv, MEM_ALIGNED, 4]);
    a.code(op::RETURN, &[]);
    a.code(op::FUNCTION_END, &[]);
    a.finish()
}

/// The constant buffer's words (`UBO_ROWS` rows of four).
pub(crate) fn data() -> Vec<u32> {
    (0..UBO_ROWS * 4)
        .map(|i| i.wrapping_mul(0x9E37_79B1) ^ (i >> 3) ^ 0x5bd1_e995)
        .collect()
}

/// What thread `gid` stores (the program, on the CPU).
pub(crate) fn expect(data: &[u32], gid: u32, iters: u32, mask: u32, salt: u32, mixed: bool) -> u32 {
    let mix = if mixed { gid & 3 } else { 0 };
    let mut acc = gid;
    for k in 0..iters {
        let row = ((k.wrapping_mul(7).wrapping_add(salt)) ^ mix) & mask;
        let r = &data[row as usize * 4..row as usize * 4 + 4];
        acc = (acc ^ r[0]).wrapping_add(r[1] ^ r[2]).wrapping_add(r[3]);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Buf;
    use crate::shader::pipeline::WithRobustness;

    #[test]
    fn vk_cpu_bench_cbv_modules_assemble() {
        // Every mode's words: a SPIR-V 1.6 header, an id bound past every id
        // used, and whole instructions. `VICTORY_BENCH_SPV_DIR`: also written
        // there (for spirv-val).
        let dir = std::env::var("VICTORY_BENCH_SPV_DIR").ok();
        for mode in Mode::ALL {
            for mixed in [false, true] {
                let w = module(mode, mixed);
                assert_eq!(&w[..2], &[0x0723_0203, 0x0001_0600]);
                let mut at = 5;
                while at < w.len() {
                    let n = (w[at] >> 16) as usize;
                    assert!(n > 0 && at + n <= w.len(), "{mode:?}: a whole instruction");
                    at += n;
                }
                assert_eq!(at, w.len());
                if let Some(d) = &dir {
                    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let name = format!(
                        "{d}/cbv-{mode:?}-{}.spv",
                        if mixed { "mixed" } else { "uni" }
                    );
                    std::fs::write(name, bytes).unwrap();
                }
            }
        }
        // The CPU model: different salts give different words.
        let d = data();
        assert_ne!(
            expect(&d, 5, 16, 4095, 0, false),
            expect(&d, 5, 16, 4095, 1, false)
        );
    }

    /// One row of the table.
    struct Row {
        pattern: &'static str,
        mode: Mode,
        median_ms: f64,
        min_ms: f64,
        sum: u64,
    }

    /// The H17b numbers: see the module notes. Ignored (a bench): run it by
    /// name through gpu-test.sh.
    #[test]
    #[ignore = "bench: run by name through gpu-test.sh (--ignored --exact --nocapture)"]
    fn vk_gpu_bench_cbv_ubo_vs_ssbo_vs_bda() {
        const GROUPS: u32 = 1024;
        const THREADS: u32 = GROUPS * LOCAL;
        const ITERS: u32 = 512;
        const WARM: usize = 5;
        const RUNS: usize = 20;
        const IDX: u32 = 5;
        const SLOTS: u32 = 16;
        const SALT: u32 = 3;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let t_all = std::time::Instant::now();
        let dev = &k.dev;
        let d = &dev.device;
        let Some(dbuf) = dev.dbuf.as_ref() else {
            eprintln!("skipped: no VK_EXT_descriptor_buffer");
            return;
        };
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        // SAFETY: plain query.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        let stride = [
            props.sampled_image_descriptor_size,
            props.storage_image_descriptor_size,
            props.uniform_texel_buffer_descriptor_size,
            props.storage_texel_buffer_descriptor_size,
            props.uniform_buffer_descriptor_size,
            props.storage_buffer_descriptor_size,
        ]
        .into_iter()
        .max()
        .unwrap_or(16) as u64;
        // The heap layout as the backend's (one mutable array at set 0).
        const HEAP_TYPES: [vk::DescriptorType; 6] = [
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
        ];
        let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&HEAP_TYPES)];
        let mut m =
            vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
            .descriptor_count(SLOTS)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        // SAFETY: valid create info.
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(&binding)
                    .push_next(&mut m),
                None,
            )
        }
        .unwrap();
        let sets = [set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        // SAFETY: valid create info.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .unwrap();
        let pipe = |words: &[u32]| -> vk::Pipeline {
            // SAFETY: valid SPIR-V words (`vk_cpu_bench_cbv_modules_assemble`).
            let module = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            }
            .unwrap();
            let mut rob = crate::shader::pipeline::robustness(false);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .with_robustness(&mut rob);
            let ci = [vk::ComputePipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .stage(stage)
                .layout(layout)];
            // SAFETY: valid create info.
            let p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
            // SAFETY: done with it.
            unsafe { d.destroy_shader_module(module, None) };
            p.map_err(|(_, e)| e).unwrap()[0]
        };
        // Buffers: the constant buffer (device local, from a staging copy),
        // `out` (device local) and its read-back, the two heaps.
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let words = data();
        let cb_bytes = u64::from(UBO_ROWS) * 16;
        let staging = dev
            .buffer(cb_bytes, vk::BufferUsageFlags::TRANSFER_SRC, host)
            .unwrap();
        staging.words()[..words.len()].copy_from_slice(&words);
        let cbuf = dev
            .buffer(
                cb_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
                local,
            )
            .unwrap();
        let out_bytes = u64::from(THREADS) * 4;
        let out = dev
            .buffer(
                out_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                local,
            )
            .unwrap();
        let back = dev
            .buffer(out_bytes, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        // SAFETY: our layout.
        let (heap_size, heap_offset) = unsafe {
            (
                dbuf.get_descriptor_set_layout_size(set_layout),
                dbuf.get_descriptor_set_layout_binding_offset(set_layout, 0),
            )
        };
        let heap = |ty: vk::DescriptorType| -> Buf {
            let b = dev
                .buffer(
                    heap_size.max(64),
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
                    host,
                )
                .unwrap();
            let info = vk::DescriptorAddressInfoEXT::default()
                .address(cbuf.address)
                .range(cb_bytes);
            let (data, size) = if ty == vk::DescriptorType::UNIFORM_BUFFER {
                (
                    vk::DescriptorDataEXT {
                        p_uniform_buffer: &info,
                    },
                    props.uniform_buffer_descriptor_size,
                )
            } else {
                (
                    vk::DescriptorDataEXT {
                        p_storage_buffer: &info,
                    },
                    props.storage_buffer_descriptor_size,
                )
            };
            let at = (heap_offset + u64::from(IDX) * stride) as usize;
            let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
            // SAFETY: mapped descriptor memory inside the layout's size.
            let dst = unsafe { std::slice::from_raw_parts_mut(b.mapped.add(at), size) };
            // SAFETY: valid get info.
            unsafe { dbuf.get_descriptor(&get, dst) };
            b
        };
        let heap_ssbo = heap(vk::DescriptorType::STORAGE_BUFFER);
        let heap_ubo = heap(vk::DescriptorType::UNIFORM_BUFFER);
        dev.once(|cb| {
            let region = [vk::BufferCopy::default().size(cb_bytes)];
            // SAFETY: recording; ours.
            unsafe { d.cmd_copy_buffer(cb, staging.buffer, cbuf.buffer, &region) };
            dev.barrier(cb);
        })
        .unwrap();
        let n_q = (2 * (WARM + RUNS)) as u32;
        // SAFETY: valid create info.
        let pool = unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(n_q),
                None,
            )
        }
        .unwrap();
        // SAFETY: plain query.
        let families = unsafe {
            dev.instance
                .get_physical_device_queue_family_properties(dev.pdev)
        };
        let bits = families[dev.queues.family as usize].timestamp_valid_bits;
        let tick_mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let period = f64::from(dev.props.limits.timestamp_period);
        let patterns: [(&str, u32, bool); 3] = [
            ("uniform 64K", UBO_ROWS - 1, false),
            ("uniform 4K", 255, false),
            ("mixed4 64K", UBO_ROWS - 1, true),
        ];
        let mut rows: Vec<Row> = Vec::new();
        for (pattern, mask, mixed) in patterns {
            let mut first: Option<Vec<u32>> = None;
            for mode in Mode::ALL {
                let p = pipe(&module(mode, mixed));
                let heap_addr = if mode.ubo() {
                    heap_ubo.address
                } else {
                    heap_ssbo.address
                };
                let mut pushed = Vec::with_capacity(PUSH_BYTES as usize);
                pushed.extend_from_slice(&out.address.to_le_bytes());
                pushed.extend_from_slice(&cbuf.address.to_le_bytes());
                for w in [ITERS, mask, IDX, SALT] {
                    pushed.extend_from_slice(&w.to_le_bytes());
                }
                dev.once(|cb| {
                    let bind = [vk::DescriptorBufferBindingInfoEXT::default()
                        .address(heap_addr)
                        .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
                    // SAFETY: recording; every object bound is ours and alive.
                    unsafe {
                        d.cmd_reset_query_pool(cb, pool, 0, n_q);
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                        dbuf.cmd_bind_descriptor_buffers(cb, &bind);
                        dbuf.cmd_set_descriptor_buffer_offsets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            layout,
                            0,
                            &[0],
                            &[0],
                        );
                        d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pushed);
                    }
                    for i in 0..(WARM + RUNS) as u32 {
                        dev.barrier(cb);
                        // SAFETY: recording; queries reset above.
                        unsafe {
                            d.cmd_write_timestamp2(
                                cb,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                pool,
                                2 * i,
                            );
                            d.cmd_dispatch(cb, GROUPS, 1, 1);
                            d.cmd_write_timestamp2(
                                cb,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                pool,
                                2 * i + 1,
                            );
                        }
                    }
                    dev.barrier(cb);
                    let region = [vk::BufferCopy::default().size(out_bytes)];
                    // SAFETY: recording; ours.
                    unsafe { d.cmd_copy_buffer(cb, out.buffer, back.buffer, &region) };
                    dev.host_read_barrier(cb);
                })
                .unwrap();
                let mut ts = vec![0u64; n_q as usize];
                // SAFETY: our pool; every query was written (the submit waited).
                unsafe {
                    d.get_query_pool_results(
                        pool,
                        0,
                        &mut ts,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                }
                .unwrap();
                // SAFETY: idle (the submit waited).
                unsafe { d.destroy_pipeline(p, None) };
                let mut ms: Vec<f64> = (WARM..WARM + RUNS)
                    .map(|i| {
                        (ts[2 * i + 1].wrapping_sub(ts[2 * i]) & tick_mask) as f64 * period / 1e6
                    })
                    .collect();
                ms.sort_by(|a, b| a.total_cmp(b));
                let got = back.words()[..THREADS as usize].to_vec();
                let sum = got.iter().fold(0u64, |s, &w| s.wrapping_add(u64::from(w)));
                // Every load ran: sampled threads as the CPU model says, and
                // every mode the same words as the first.
                for gid in (0..THREADS).step_by(997) {
                    assert_eq!(
                        got[gid as usize],
                        expect(&words, gid, ITERS, mask, SALT, mixed),
                        "{pattern} {}: thread {gid}",
                        mode.name()
                    );
                }
                match &first {
                    None => first = Some(got),
                    Some(f) => assert!(
                        *f == got,
                        "{pattern} {}: the same words as mode 1",
                        mode.name()
                    ),
                }
                rows.push(Row {
                    pattern,
                    mode,
                    median_ms: (ms[RUNS / 2 - 1] + ms[RUNS / 2]) / 2.0,
                    min_ms: ms[0],
                    sum,
                });
            }
        }
        let loads = f64::from(THREADS) * f64::from(ITERS);
        eprintln!(
            "\nH17b CBV access microbench: {} threads x {ITERS} uvec4 rows, median of {RUNS} after {WARM} warm-up ({})",
            THREADS,
            // SAFETY: a NUL-terminated name from the driver.
            unsafe { std::ffi::CStr::from_ptr(dev.props.device_name.as_ptr()) }.to_string_lossy()
        );
        eprintln!(
            "{:<12} {:<27} {:>9} {:>9} {:>10} {:>9} {:>8}  checksum",
            "pattern", "mode", "med ms", "min ms", "Gload/s", "GB/s", "vs #1"
        );
        for r in &rows {
            let base = rows
                .iter()
                .find(|b| b.pattern == r.pattern && b.mode == Mode::SsboAlias)
                .map_or(r.median_ms, |b| b.median_ms);
            let s = r.median_ms / 1e3;
            eprintln!(
                "{:<12} {:<27} {:>9.4} {:>9.4} {:>10.1} {:>9.1} {:>7.2}x  {:#018x}",
                r.pattern,
                r.mode.name(),
                r.median_ms,
                r.min_ms,
                loads / s / 1e9,
                loads * 16.0 / s / 1e9,
                base / r.median_ms,
                r.sum
            );
        }
        eprintln!("(total {:.2} s)", t_all.elapsed().as_secs_f64());
        // SAFETY: idle (every submit waited).
        unsafe {
            d.destroy_query_pool(pool, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        }
        for b in [&staging, &cbuf, &out, &back, &heap_ssbo, &heap_ubo] {
            dev.free(b);
        }
        k.vvl_check().unwrap();
    }
}
