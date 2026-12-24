//! Rules for 32-bit floats: only those that keep every bit, zeros' signs included (which NaN a
//! NaN is does not count). So `x + 0` stays unless `x` is known not to be `-0`, and
//! `fma(a, b, 0)` stays unless the product is.

use super::number::{Number, Step};
use crate::ssa::eval::{self, Kind};
use crate::ssa::known::Range;
use crate::ssa::module::*;
use crate::ssa::op::{Op, glsl};

const ONE: u32 = 0x3f80_0000;
const MINUS_ONE: u32 = 0xbf80_0000;
const MINUS_ZERO: u32 = 0x8000_0000;

/// `x`, if `v` is `-x`.
fn negated(m: &Module, v: Value) -> Option<Value> {
    m.as_op(v, Op::FNegate).map(|a| a[0])
}

/// The bits of a float constant.
fn bits(m: &Module, v: Value) -> Option<u32> {
    m.f32_value(v).map(f32::to_bits)
}

/// A product of two constants, where every card gives the same.
fn exact(op: Op, a: u32, b: u32) -> Option<u32> {
    let f = Kind::Float(32);
    eval::fold(op, &[], f, f, &[u64::from(a), u64::from(b)]).map(|x| x as u32)
}

pub fn step(p: &mut Number, v: Value) -> Step {
    if let Some(step) = super::simplify::of_choice(p, v) {
        return step;
    }
    let m = &*p.m;
    let i = m.inst(v);
    let (op, a) = (i.op, i.args.first().copied().unwrap_or_default());
    let b = i.args.get(1).copied().unwrap_or(a);
    match op {
        Op::FNegate => {
            if let Some(x) = negated(m, a) {
                return Step::Is(x);
            }
            // -(x * k)
            if p.once(a)
                && let Some(s) = m.as_op(a, Op::FMul)
                && let (x, Some(k)) = (s[0], bits(m, s[1]))
            {
                let k = p.m.f32_const(k ^ MINUS_ZERO);
                p.m.inst_mut(v).exact |= p.m.inst(a).exact;
                return p.turn(v, Op::FMul, &[x, k], &[]);
            }
            Step::Keep
        }
        Op::FAdd => {
            match bits(m, b) {
                Some(MINUS_ZERO) => return Step::Is(a),
                Some(0) if !p.know.float(p.m, a).minus_zero => return Step::Is(a),
                _ => {}
            }
            let m = &*p.m;
            if let Some(y) = negated(m, b) {
                return p.turn(v, Op::FSub, &[a, y], &[]);
            }
            if let Some(x) = negated(m, a) {
                return p.turn(v, Op::FSub, &[b, x], &[]);
            }
            Step::Keep
        }
        Op::FSub => {
            if bits(m, a) == Some(MINUS_ZERO) {
                return p.turn(v, Op::FNegate, &[b], &[]);
            }
            if let Some(k) = bits(m, b) {
                let k = p.m.f32_const(k ^ MINUS_ZERO);
                return p.turn(v, Op::FAdd, &[a, k], &[]);
            }
            if let Some(y) = negated(m, b) {
                return p.turn(v, Op::FAdd, &[a, y], &[]);
            }
            Step::Keep
        }
        Op::FMul => {
            match bits(m, b) {
                Some(ONE) => return Step::Is(a),
                Some(MINUS_ONE) => return p.turn(v, Op::FNegate, &[a], &[]),
                Some(k) => {
                    if let Some(x) = negated(m, a) {
                        let k = p.m.f32_const(k ^ MINUS_ZERO);
                        return p.turn(v, op, &[x, k], &[]);
                    }
                }
                None => {
                    if let (Some(x), Some(y)) = (negated(m, a), negated(m, b)) {
                        return p.turn(v, op, &[x, y], &[]);
                    }
                }
            }
            Step::Keep
        }
        Op::FDiv => match bits(m, b) {
            Some(ONE) => Step::Is(a),
            // (by a power of two, whose reciprocal is one too)
            Some(k) if k & 0x7f_ffff == 0 && (2..=252).contains(&(k >> 23 & 0xff)) => {
                let k = p.m.f32_const((1.0 / f32::from_bits(k)).to_bits());
                p.turn(v, Op::FMul, &[a, k], &[])
            }
            _ => Step::Keep,
        },
        Op::Ext => extended(p, v),
        _ => Step::Keep,
    }
}

fn extended(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let n = i.lits[0];
    let args = i.args.clone();
    let a = args[0];
    match n {
        glsl::FMA => {
            let (b, c) = (args[1], args[2]);
            if m.is_const(a) && !m.is_const(b) {
                return p.turn(v, Op::Ext, &[b, a, c], &[n]);
            }
            if let Some(k) = bits(m, b) {
                if k == ONE {
                    return p.turn(v, Op::FAdd, &[a, c], &[]);
                }
                if k == MINUS_ONE {
                    return p.turn(v, Op::FSub, &[c, a], &[]);
                }
                if let Some(x) = negated(m, a) {
                    let k = p.m.f32_const(k ^ MINUS_ZERO);
                    return p.turn(v, Op::Ext, &[x, k, c], &[n]);
                }
                if let Some(j) = bits(m, a)
                    && let Some(k) = exact(Op::FMul, j, k)
                {
                    let k = p.m.f32_const(k);
                    return p.turn(v, Op::FAdd, &[c, k], &[]);
                }
                if k << 1 == 0 {
                    // Nothing is added: a zero of either sign.
                    let (x, z) = (p.know.float(p.m, a), p.know.float(p.m, c));
                    if x.finite() && !z.minus_zero {
                        return Step::Is(c);
                    }
                }
            } else if let (Some(x), Some(y)) = (negated(m, a), negated(m, b)) {
                return p.turn(v, Op::Ext, &[x, y, c], &[n]);
            }
            if bits(p.m, c) == Some(MINUS_ZERO) {
                return p.turn(v, Op::FMul, &[a, b], &[]);
            }
            Step::Keep
        }
        glsl::F_ABS => {
            if let Some(x) = negated(m, a) {
                return p.turn(v, Op::Ext, &[x], &[n]);
            }
            let r = p.know.float(p.m, a);
            if r.lo >= 0.0 && !r.minus_zero && !r.nan {
                return Step::Is(a);
            }
            Step::Keep
        }
        glsl::N_MIN | glsl::N_MAX => {
            let b = args[1];
            if a == b {
                return Step::Is(a);
            }
            if m.is_const(a) && !m.is_const(b) {
                return p.turn(v, Op::Ext, &[b, a], &[n]);
            }
            let (x, y) = (p.know.float(p.m, a), p.know.float(p.m, b));
            if !x.nan && !y.nan {
                let smaller = if below(x, y) {
                    Some((a, b))
                } else if below(y, x) {
                    Some((b, a))
                } else {
                    None
                };
                if let Some((small, large)) = smaller {
                    return Step::Is(if n == glsl::N_MIN { small } else { large });
                }
            }
            let m = &*p.m;
            let Some(k) = m.f32_value(b) else {
                return Step::Keep;
            };
            if k.is_nan() {
                return Step::Is(a);
            }
            if let Some(s) = m.as_ext(a, n)
                && let (x, Some(j)) = (s[0], m.f32_value(s[1]))
                && !j.is_nan()
            {
                let k = if n == glsl::N_MIN {
                    eval::n_min(k, j)
                } else {
                    eval::n_max(k, j)
                };
                let k = p.m.f32_const(k.to_bits());
                return p.turn(v, Op::Ext, &[x, k], &[n]);
            }
            // min(max(x, lo), hi)
            if n == glsl::N_MIN
                && p.once(a)
                && let Some(s) = m.as_ext(a, glsl::N_MAX)
                && let (x, lo, Some(j)) = (s[0], s[1], m.f32_value(s[1]))
                && j <= k
            {
                return p.turn(v, Op::Ext, &[x, lo, b], &[glsl::N_CLAMP]);
            }
            // max(min(x, hi), lo), of a number
            if n == glsl::N_MAX
                && p.once(a)
                && let Some(s) = m.as_ext(a, glsl::N_MIN)
                && let (x, hi, Some(j)) = (s[0], s[1], m.f32_value(s[1]))
                && j >= k
                && !p.know.float(p.m, x).nan
            {
                return p.turn(v, Op::Ext, &[x, b, hi], &[glsl::N_CLAMP]);
            }
            Step::Keep
        }
        glsl::N_CLAMP => {
            let (lo, hi) = (args[1], args[2]);
            if lo == hi {
                return Step::Is(lo);
            }
            let (x, l, h) = (
                p.know.float(p.m, a),
                p.know.float(p.m, lo),
                p.know.float(p.m, hi),
            );
            if !x.nan && !l.nan && !h.nan && below(l, h) {
                if below(l, x) && below(x, h) {
                    return Step::Is(a);
                }
                if below(x, l) {
                    return Step::Is(lo);
                }
                if below(h, x) {
                    return Step::Is(hi);
                }
            }
            Step::Keep
        }
        glsl::FLOOR | glsl::CEIL | glsl::TRUNC | glsl::ROUND_EVEN => {
            // Of a whole number.
            let x = m.inst(a);
            let whole = matches!(x.op, Op::ConvertUToF | Op::ConvertSToF)
                || x.op == Op::Ext
                    && matches!(
                        x.lits[0],
                        glsl::FLOOR | glsl::CEIL | glsl::TRUNC | glsl::ROUND_EVEN
                    );
            if whole { Step::Is(a) } else { Step::Keep }
        }
        _ => Step::Keep,
    }
}

/// Whether a number of `x` is always the smaller of it and one of `y`: a minus zero counts as
/// smaller than a zero, as the console and the cards have it. (SPIR-V lets either be the
/// smaller; the sign shows in what is divided by the clamped value.)
fn below(x: Range, y: Range) -> bool {
    x.hi <= y.lo && !(x.has_zero() && y.has_zero() && y.minus_zero)
}

pub fn compare(p: &mut Number, v: Value) -> Step {
    let i = p.m.inst(v);
    let (op, a, b) = (i.op, i.args[0], i.args[1]);
    if let Some(x) = p.know.compare(p.m, op, a, b) {
        return Step::Is(p.m.bool_const(x));
    }
    if let Some(step) = super::simplify::of_choice(p, v) {
        return step;
    }
    let m = &*p.m;
    let k = m.f32_value(b);
    if k.is_some_and(f32::is_nan) {
        let unordered = op.code() % 2 == 1;
        return Step::Is(p.m.bool_const(unordered));
    }
    if let (Some(x), Some(back)) = (negated(m, a), op.swapped()) {
        // -x < k as -k < x; -x < -y as y < x
        if let Some(k) = k {
            let k = p.m.f32_const((-k).to_bits());
            return p.turn(v, back, &[x, k], &[]);
        }
        if let Some(y) = negated(m, b) {
            return p.turn(v, back, &[x, y], &[]);
        }
    }
    if k == Some(0.0) {
        if let Some(x) = m.as_ext(a, glsl::F_ABS) {
            let x = x[0];
            let other = match op {
                Op::FOrdEqual | Op::FUnordEqual | Op::FOrdNotEqual | Op::FUnordNotEqual => Some(op),
                Op::FOrdGreaterThan => Some(Op::FOrdNotEqual),
                Op::FUnordGreaterThan => Some(Op::FUnordNotEqual),
                Op::FOrdLessThanEqual => Some(Op::FOrdEqual),
                Op::FUnordLessThanEqual => Some(Op::FUnordEqual),
                _ => None,
            };
            if let Some(op) = other {
                return p.turn(v, op, &[x, b], &[]);
            }
        }
        if let Some(x) = m.as_op(a, Op::ConvertUToF) {
            let x = x[0];
            let from = m.type_of(x);
            let other = match op {
                Op::FOrdEqual
                | Op::FUnordEqual
                | Op::FOrdLessThanEqual
                | Op::FUnordLessThanEqual => Some(Op::IEqual),
                Op::FOrdNotEqual
                | Op::FUnordNotEqual
                | Op::FOrdGreaterThan
                | Op::FUnordGreaterThan => Some(Op::INotEqual),
                _ => None,
            };
            if let Some(op) = other {
                let zero = p.m.scalar(from, 0);
                return p.turn(v, op, &[x, zero], &[]);
            }
        }
    }
    Step::Keep
}

/// `IsNan` and `IsInf`.
pub fn class(p: &mut Number, v: Value) -> Step {
    let i = p.m.inst(v);
    let (op, a) = (i.op, i.args[0]);
    if p.m.float_bits(p.m.type_of(a)) != Some(32) {
        return Step::Keep;
    }
    let r = p.know.float(p.m, a);
    let never = if op == Op::IsNan {
        !r.nan
    } else {
        r.lo > f32::NEG_INFINITY && r.hi < f32::INFINITY
    };
    if never {
        return Step::Is(p.m.bool_const(false));
    }
    Step::Keep
}
