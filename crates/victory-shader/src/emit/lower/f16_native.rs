//! T3.4 P2 (`VICTORY_SHADER_F16_NATIVE=1`, off by default; per program through the overrides
//! file): `v_pk_add_f16`, `v_pk_mul_f16` and `v_pk_fma_f16` lowered for the direct SPIR-V
//! emitter as one packed operation (`emit_spirv::options::PACKED_F16`), which it writes as
//! native `f16vec2` math, instead of per half through f32 (`Lower::packed16`).
//!
//! Only while lowering for `translate_spirv` (the DXIL path never sees the private op), and
//! never with an output modifier. Each operand's packed word is built as `packed16` reads its
//! halves (`op_sel`, `op_sel_hi`, inline constants), with `neg` / `neg_hi` as sign flips.
//! The halves are rounded by the host's f16 arithmetic (nearest even on NVIDIA) rather than
//! through `legacyF32ToF16`; f16 denormals are kept on both.

use super::*;

impl Lower<'_> {
    /// `v_pk_<op>` as one packed f16 operation, if P2 takes it: `Ok(true)` when written.
    pub(super) fn packed16_native(
        &mut self,
        inst: &Inst,
        op: &str,
        guard: Option<V>,
    ) -> Result<bool, Why> {
        let kind = match op {
            "add_f16" => 0,
            "mul_f16" => 1,
            "fma_f16" => 2,
            _ => return Ok(false),
        };
        if !crate::emit_spirv::capturing() || !crate::emit_spirv::options::f16_native() {
            return Ok(false);
        }
        let Fields::Valu(v) = &inst.fields else {
            return Ok(false);
        };
        if v.omod != 0 {
            return Ok(false);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Ok(false);
        };
        let n = if kind == 2 { 3 } else { 2 };
        let c = self.cur;
        let i32t = self.s.t.i32;
        let mut words = Vec::with_capacity(3);
        for k in 0..n {
            let lo = self.packed_src(inst, k, false, true)?;
            let hi = self.packed_src(inst, k, true, true)?;
            let k16 = self.s.m.i32(16);
            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
            let mut w = self.s.m.bin(c, Bin::Or, lo, hi);
            let flip =
                (u32::from(v.neg >> k & 1) * 0x8000) | (u32::from(v.neg_hi >> k & 1) * 0x8000_0000);
            if flip != 0 {
                let f = self.s.m.i32(flip);
                w = self.s.m.bin(c, Bin::Xor, w, f);
            }
            words.push(w);
        }
        let zero = self.s.m.i32(0);
        words.resize(3, zero);
        let (kind, clamp) = (self.s.m.i32(kind), self.s.m.i32(u32::from(v.clamp)));
        let r = self.s.op(
            c,
            "victoryPackedF16",
            Attr::ReadNone,
            i32t,
            crate::emit_spirv::options::PACKED_F16,
            &[kind, clamp, words[0], words[1], words[2]],
        );
        self.write(inst, Reg::V(reg), r, guard);
        Ok(true)
    }
}
