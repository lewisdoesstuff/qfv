//! `VICTORY_MUL_NARROW` (on unless `=0`; in the translation settings while on): a legacy multiply
//! (`0 × anything = 0`) is more than the plain product only where that can tell.
//!
//! The two differ where one factor is 0 and the other an infinity or NaN (and in a zero's sign,
//! which `Lower::legacy_mul` lets go outside class tests). The host's float unit has no such
//! product, so the exact one is a multiply, two compares and a select: up to 17% of the code of
//! the frame's largest programs, which the card runs no faster than it can fetch them (long
//! steps, 12-22: the light cache's two shade passes 0.25 ms a frame less with plain products).
//!
//! With the switch on:
//! - where one factor may be an infinity or NaN and the other not, only the other's zero counts:
//!   one compare, and none for a constant ([`Module::legacy_near`]);
//! - a program that moves 16-bit halves as bits has no rule of its own any more. It kept every
//!   product exact because the player's face was black at the house with halves moved as bits and
//!   plain products together (run 1018). That was before products of a possible infinity were
//!   kept exact in every program; with them the face is right (run 2476). (By now it is right
//!   with every product plain too, run 2477, so the face no longer tells the two apart.)

use super::{Module, V, pred};

pub(crate) fn narrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MUL_NARROW").map_or(true, |v| v.trim() != "0"))
}

/// What the switch adds to [`crate::emit::translation_settings`]: on by default, so unset keys
/// apart from before; `=0` adds nothing (the translation as before, byte for byte).
pub(crate) fn settings_key() -> &'static str {
    if narrow() { " mul-narrow=1" } else { "" }
}

impl Module {
    /// The legacy product of `a` and `b`, whose plain product is `m`, for block `at`: `m` where
    /// neither may be an infinity or NaN ([`Module::may_be_non_finite`]), 0 at the other's zero
    /// where one may; `None` where both may.
    pub(crate) fn legacy_near(&mut self, at: usize, a: V, b: V, m: V) -> Option<V> {
        let other = match (self.may_be_non_finite(a, 3), self.may_be_non_finite(b, 3)) {
            (false, false) => return Some(m),
            (true, true) => return None,
            (true, false) => b,
            (false, true) => a,
        };
        let zero = self.f32(0);
        if let Some(k) = self.float_k(other) {
            return Some(if k == 0.0 { zero } else { m });
        }
        let is_zero = self.cmp(at, pred::OEQ, other, zero);
        Some(self.select(at, is_zero, zero, m))
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;

    /// Two inputs, the reciprocal of a third, and a block to multiply in.
    fn base() -> (Module, usize, [V; 3]) {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let fty = m.func_ty(f32t, vec![i32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let b = m.new_block();
        let [x, y, z] = [0, 1, 2].map(|k| {
            let k = m.i32(k);
            m.call(b, input, vec![k])
        });
        let one = m.f32(1f32.to_bits());
        let rcp = m.bin(b, Bin::SDiv, one, z);
        (m, b, [x, y, rcp])
    }

    /// The legacy product of `a` and `b`, and the plain one.
    fn mul(m: &mut Module, at: usize, a: V, b: V) -> (Option<V>, V) {
        let plain = m.bin(at, Bin::Mul, a, b);
        (m.legacy_near(at, a, b, plain), plain)
    }

    #[test]
    fn a_product_of_finite_values_is_plain() {
        let (mut m, b, [x, y, _]) = base();
        let (r, plain) = mul(&mut m, b, x, y);
        assert!(r == Some(plain));
    }

    /// `rcp × x` is 0 where x is, whichever side it stands on; the reciprocal's own zero is left
    /// to the product.
    #[test]
    fn a_possible_infinity_tests_the_other_factor() {
        let (mut m, b, [x, _, rcp]) = base();
        for (l, r) in [(rcp, x), (x, rcp)] {
            let (made, plain) = mul(&mut m, b, l, r);
            let Some(V::Inst(i)) = made else {
                panic!("not a select")
            };
            let Op::Select(V::Inst(c), zero, other) = m.insts[i as usize].op else {
                panic!("not a select")
            };
            assert!(m.float_k(zero) == Some(0.0) && other == plain);
            assert!(matches!(m.insts[c as usize].op, Op::Cmp(pred::OEQ, t, z)
                if t == x && m.float_k(z) == Some(0.0)));
        }
    }

    /// A constant factor is a zero or it is not.
    #[test]
    fn a_constant_beside_a_possible_infinity_needs_no_test() {
        let (mut m, b, [_, _, rcp]) = base();
        let two = m.f32(2f32.to_bits());
        let (r, plain) = mul(&mut m, b, rcp, two);
        assert!(r == Some(plain));
        let zero = m.f32(0);
        let (r, _) = mul(&mut m, b, rcp, zero);
        assert!(r.and_then(|r| m.float_k(r)) == Some(0.0));
    }

    /// Where both may be, both zeros count: the caller's exact form.
    #[test]
    fn two_possible_infinities_are_left_to_the_exact_form() {
        let (mut m, b, [_, _, rcp]) = base();
        let inf = m.f32(f32::INFINITY.to_bits());
        assert!(mul(&mut m, b, rcp, inf).0.is_none());
        assert!(mul(&mut m, b, rcp, rcp).0.is_none());
    }
}
