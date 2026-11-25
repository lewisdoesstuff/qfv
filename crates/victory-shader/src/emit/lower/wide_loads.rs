//! `s_buffer_load_dword{,x2,x4,x8,x16}` from a raw view (`VICTORY_WIDE_SCALAR_LOADS`,
//! `review.rs`; review item #2a).
//!
//! The console reads up to 16 dwords in one scalar load; the lowering read them one
//! `rawBufferLoad` at a time (mask 1), so 90 % of the top programs' loads were single dwords
//! (a 3x4 matrix: 12 loads). With the switch the dwords come four to a load (mask 15, or 1-3
//! for what is left), at the same addresses. A raw view's load leaves out what lies past the
//! view's end one dword at a time (zeros), as the single loads do (`wide_load_tests`), so the
//! values are the same.
//
// For later (#2b): the loads from a view the program never writes, at addresses that are the
// same in every lane, could be constant-buffer reads (`cbufferLoadLegacy`, the card's constant
// cache) where the host can bind the same bytes as a CBV: a root or heap SRV of at most 64 KiB
// whose start is 256-byte aligned (else the shader adds the bias), rows of 16 bytes. The host
// side needs a CBV (or a second, CBV-typed root parameter) for each such view, and the shader
// cache key the choice.

use super::*;
use crate::emit::review;

impl Lower<'_> {
    /// `count` dwords of the raw view `h` from byte `addr` on, read in
    /// block `block`.
    pub(super) fn raw_dwords(&mut self, block: usize, h: V, addr: V, count: u32) -> Vec<V> {
        let wide = review::on(review::Item::WideScalarLoads);
        let step = if wide { 4 } else { 1 };
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::with_capacity(count as usize);
        for first in (0..count).step_by(step) {
            let n = (count - first).min(step as u32);
            let a = if first == 0 {
                addr
            } else {
                let off = self.s.m.i32(4 * first);
                self.s.m.bin(block, Bin::Add, addr, off)
            };
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, a, u, mask, al],
            );
            for k in 0..n {
                let x = self.s.m.extract(block, r, k);
                out.push(self.as_int(x));
            }
        }
        out
    }
}
