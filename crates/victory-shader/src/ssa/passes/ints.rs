//! Rules for integers. What is known of the bits ([`crate::ssa::known`]) settles most of them.

use super::number::{Number, Step};
use super::parts::component;
use crate::ssa::eval::{self, ones};
use crate::ssa::module::*;
use crate::ssa::op::{Op, glsl};

/// `v` is `x`, by a cast if the two only differ in signedness.
fn give(p: &mut Number, v: Value, x: Value) -> Step {
    if p.m.type_of(x) == p.m.type_of(v) {
        Step::Is(x)
    } else {
        p.turn(v, Op::Bitcast, &[x], &[])
    }
}

/// The constant shift of `v`, an `op` by a constant smaller than its width: what is shifted, and
/// by how much.
fn shifted(m: &Module, v: Value, op: Op) -> Option<(Value, u32)> {
    let a = m.as_op(v, op)?;
    let k = m.int_value(a[1])?;
    (k < u64::from(m.int_bits(m.type_of(v))?)).then_some((a[0], k as u32))
}

/// `x` and `k`, where `v` is `x op k`.
fn with_constant(m: &Module, v: Value, op: Op) -> Option<(Value, u64)> {
    let a = m.as_op(v, op)?;
    Some((a[0], m.int_value(a[1])?))
}

/// A value at hand that has the same bits as `v` where `need` has ones, and is nearer to where
/// they come from.
pub fn demand(p: &mut Number, v: Value, need: u64, depth: u32) -> Option<Value> {
    let bits = p.m.int_bits(p.m.type_of(v))?;
    let need = need & ones(bits);
    if depth == 0 {
        return None;
    }
    let i = p.m.inst(v);
    let (op, args) = (i.op, i.args.clone());
    let clear = |p: &mut Number, x: Value| p.know.int(p.m, x).zeros;
    let found = match op {
        Op::BitwiseAnd => {
            let k = p.m.int_value(args[1])?;
            (need & !k & !clear(p, args[0]) == 0).then_some(args[0])
        }
        Op::BitwiseOr | Op::BitwiseXor | Op::IAdd => {
            // (a sum only from the lowest bit up: a carry comes from below)
            let below = if op == Op::IAdd {
                ones(64 - need.leading_zeros())
            } else {
                need
            };
            if below & !clear(p, args[1]) == 0 {
                Some(args[0])
            } else if below & !clear(p, args[0]) == 0 {
                Some(args[1])
            } else {
                None
            }
        }
        Op::BitFieldInsert => {
            let (at, n) = (p.m.int_value(args[2])?, p.m.int_value(args[3])?);
            if at + n > u64::from(bits) {
                return None;
            }
            let field = ones(n as u32) << at;
            if need & field == 0 {
                Some(args[0])
            } else if at == 0 && need & !field == 0 {
                Some(args[1])
            } else {
                None
            }
        }
        Op::ShiftLeftLogical => {
            // (x >> k) << k
            let (a, k) = shifted(p.m, v, op)?;
            let (x, j) = shifted(p.m, a, Op::ShiftRightLogical)
                .or_else(|| shifted(p.m, a, Op::ShiftRightArithmetic))?;
            (j == k && need & ones(k) == 0).then_some(x)
        }
        Op::ShiftRightLogical => {
            // (x << k) >> k
            let (a, k) = shifted(p.m, v, op)?;
            let (x, j) = shifted(p.m, a, Op::ShiftLeftLogical)?;
            (j == k && need & !(ones(bits) >> k) == 0).then_some(x)
        }
        _ => None,
    }?;
    if p.m.type_of(found) != p.m.type_of(v) {
        return None;
    }
    demand(p, found, need, depth - 1).or(Some(found))
}

pub fn step(p: &mut Number, v: Value) -> Step {
    let ty = p.m.type_of(v);
    let bits = p.m.int_bits(ty).expect("an integer");
    let mask = ones(bits);
    if let Some(x) = p.know.constant(p.m, v) {
        return Step::Is(p.m.scalar(ty, x));
    }
    if let Some(step) = super::simplify::of_choice(p, v) {
        return step;
    }
    let m = &*p.m;
    let i = m.inst(v);
    let op = i.op;
    let args = i.args.clone();
    let k = args.get(1).and_then(|&b| m.int_value(b));
    let a = args.first().copied().unwrap_or_default();
    match op {
        Op::IAdd => {
            let b = args[1];
            if k == Some(0) {
                return give(p, v, a);
            }
            if let Some(k) = k {
                if let Some((x, j)) = with_constant(m, a, Op::IAdd) {
                    let k = p.m.scalar(ty, k.wrapping_add(j) & mask);
                    return p.turn(v, op, &[x, k], &[]);
                }
                return Step::Keep;
            }
            for (a, b) in [(a, b), (b, a)] {
                if let Some(s) = m.as_op(b, Op::ISub) {
                    // a + (x - a); a + (0 - x)
                    if s[1] == a {
                        let x = s[0];
                        return give(p, v, x);
                    }
                    if m.int_value(s[0]) == Some(0) {
                        let x = s[1];
                        return p.turn(v, Op::ISub, &[a, x], &[]);
                    }
                }
                if let Some(s) = m.as_op(b, Op::SNegate) {
                    let x = s[0];
                    return p.turn(v, Op::ISub, &[a, x], &[]);
                }
            }
            Step::Keep
        }
        Op::ISub => {
            let b = args[1];
            if a == b {
                return Step::Is(p.m.scalar(ty, 0));
            }
            if let Some(k) = k {
                let k = p.m.scalar(ty, k.wrapping_neg() & mask);
                return p.turn(v, Op::IAdd, &[a, k], &[]);
            }
            if let Some(s) = m.as_op(a, Op::IAdd) {
                let (x, y) = (s[0], s[1]);
                if y == b {
                    return give(p, v, x);
                }
                if x == b {
                    return give(p, v, y);
                }
            }
            // (x + k) - x
            if let (Some((x, j)), Some((y, k))) =
                (with_constant(m, a, Op::IAdd), with_constant(m, b, Op::IAdd))
                && x == y
            {
                return Step::Is(p.m.scalar(ty, j.wrapping_sub(k) & mask));
            }
            Step::Keep
        }
        Op::IMul => match k {
            Some(1) => give(p, v, a),
            Some(k) if k.is_power_of_two() => {
                let k = shift_by(p, ty, k.trailing_zeros());
                p.turn(v, Op::ShiftLeftLogical, &[a, k], &[])
            }
            Some(k) => {
                let by = with_constant(m, a, Op::IMul)
                    .or_else(|| shifted(m, a, Op::ShiftLeftLogical).map(|(x, j)| (x, 1u64 << j)));
                match by {
                    Some((x, j)) => {
                        let k = p.m.scalar(ty, k.wrapping_mul(j) & mask);
                        p.turn(v, op, &[x, k], &[])
                    }
                    None => Step::Keep,
                }
            }
            None => Step::Keep,
        },
        Op::UDiv => match k {
            Some(1) => give(p, v, a),
            Some(k) if k.is_power_of_two() => {
                let k = shift_by(p, ty, k.trailing_zeros());
                p.turn(v, Op::ShiftRightLogical, &[a, k], &[])
            }
            _ => Step::Keep,
        },
        Op::UMod => match k {
            Some(k) if k.is_power_of_two() => {
                let k = p.m.scalar(ty, k - 1);
                p.turn(v, Op::BitwiseAnd, &[a, k], &[])
            }
            _ => Step::Keep,
        },
        Op::BitwiseAnd => and(p, v, a, args[1], k, ty, mask),
        Op::BitwiseOr | Op::BitwiseXor => {
            let b = args[1];
            let or = op == Op::BitwiseOr;
            if a == b {
                return if or {
                    give(p, v, a)
                } else {
                    Step::Is(p.m.scalar(ty, 0))
                };
            }
            match k {
                Some(0) => return give(p, v, a),
                Some(k) if !or && k == mask => return p.turn(v, Op::Not, &[a], &[]),
                Some(k) => {
                    if let Some((x, j)) = with_constant(m, a, op) {
                        let k = p.m.scalar(ty, if or { k | j } else { k ^ j });
                        return p.turn(v, op, &[x, k], &[]);
                    }
                    if or && p.know.int(p.m, a).ones & k == k {
                        return give(p, v, a);
                    }
                }
                None => {
                    // (x & j) | (x & k)
                    if or
                        && let (Some((x, j)), Some((y, k))) = (
                            with_constant(m, a, Op::BitwiseAnd),
                            with_constant(m, b, Op::BitwiseAnd),
                        )
                        && x == y
                    {
                        let k = p.m.scalar(ty, j | k);
                        return p.turn(v, Op::BitwiseAnd, &[x, k], &[]);
                    }
                }
            }
            Step::Keep
        }
        Op::Not => match m.as_op(a, Op::Not) {
            Some(x) => {
                let x = x[0];
                give(p, v, x)
            }
            None => Step::Keep,
        },
        Op::ShiftLeftLogical | Op::ShiftRightLogical | Op::ShiftRightArithmetic => {
            shift(p, v, a, args[1], k, ty, bits)
        }
        Op::UConvert => convert(p, v, a, ty, bits),
        Op::BitFieldUExtract => {
            let (Some(at), Some(n)) = (k, m.int_value(args[2])) else {
                return Step::Keep;
            };
            if n == 0 {
                return Step::Is(p.m.scalar(ty, 0));
            }
            if at + n > u64::from(bits) {
                return Step::Keep;
            }
            let field = ones(n as u32) << at;
            if !field & !p.know.int(p.m, a).zeros & !ones(at as u32) & mask == 0 {
                // Nothing above the field.
                let k = shift_by(p, ty, at as u32);
                return p.turn(v, Op::ShiftRightLogical, &[a, k], &[]);
            }
            match demand(p, a, field, 6) {
                Some(x) => {
                    let (at, n) = (args[1], args[2]);
                    p.turn(v, op, &[x, at, n], &[])
                }
                None => Step::Keep,
            }
        }
        Op::Ext => extended(p, v),
        _ => Step::Keep,
    }
}

/// A shift amount, of type `ty`.
fn shift_by(p: &mut Number, ty: TypeId, k: u32) -> Value {
    p.m.scalar(ty, u64::from(k))
}

fn and(
    p: &mut Number,
    v: Value,
    a: Value,
    b: Value,
    k: Option<u64>,
    ty: TypeId,
    mask: u64,
) -> Step {
    if a == b {
        return give(p, v, a);
    }
    let Some(k) = k else {
        // `x & (x | y)`, and a mask that only takes what is clear.
        let (x, y) = (p.know.int(p.m, a), p.know.int(p.m, b));
        if !x.zeros & !y.ones & mask == 0 {
            return give(p, v, a);
        }
        if !y.zeros & !x.ones & mask == 0 {
            return give(p, v, b);
        }
        return Step::Keep;
    };
    let clear = p.know.int(p.m, a).zeros;
    if !k & !clear & mask == 0 {
        return give(p, v, a);
    }
    if let Some((x, j)) = with_constant(p.m, a, Op::BitwiseAnd) {
        let k = p.m.scalar(ty, j & k);
        return p.turn(v, Op::BitwiseAnd, &[x, k], &[]);
    }
    if let Some(x) = demand(p, a, k, 6) {
        return p.turn(v, Op::BitwiseAnd, &[x, b], &[]);
    }
    // The bits that are clear anyway, out of the mask: one mask for one meaning. Only where
    // that makes it all ones of some width.
    Step::Keep
}

fn shift(
    p: &mut Number,
    v: Value,
    a: Value,
    by: Value,
    k: Option<u64>,
    ty: TypeId,
    bits: u32,
) -> Step {
    let m = &*p.m;
    let op = m.op(v);
    let mask = ones(bits);
    let Some(k) = k else { return Step::Keep };
    if k == 0 {
        return give(p, v, a);
    }
    if k >= u64::from(bits) {
        return Step::Keep;
    }
    let k = k as u32;
    // Twice the same way.
    if let Some((x, j)) = shifted(m, a, op) {
        let sum = j + k;
        if sum < bits || op == Op::ShiftRightArithmetic {
            let k = shift_by(p, ty, sum.min(bits - 1));
            return p.turn(v, op, &[x, k], &[]);
        }
        return Step::Is(p.m.scalar(ty, 0));
    }
    match op {
        Op::ShiftLeftLogical => {
            // (x >> k) << k: the low bits cleared.
            if let Some((x, j)) = shifted(m, a, Op::ShiftRightLogical)
                && j == k
                && m.type_of(x) == ty
            {
                let k = p.m.scalar(ty, mask & !ones(k));
                return p.turn(v, Op::BitwiseAnd, &[x, k], &[]);
            }
            match demand(p, a, mask >> k, 6) {
                Some(x) => p.turn(v, op, &[x, by], &[]),
                None => Step::Keep,
            }
        }
        Op::ShiftRightLogical => {
            if let Some((x, j)) = shifted(m, a, Op::ShiftLeftLogical)
                && j == k
                && m.type_of(x) == ty
            {
                let k = p.m.scalar(ty, mask >> k);
                return p.turn(v, Op::BitwiseAnd, &[x, k], &[]);
            }
            // The upper bits of a field.
            if let Some(s) = m.as_op(a, Op::BitFieldUExtract)
                && let (x, Some(from), Some(n)) = (s[0], m.int_value(s[1]), m.int_value(s[2]))
                && u64::from(k) < n
                && from + n <= u64::from(bits)
                && m.type_of(x) == ty
            {
                let from = p.m.u32_const(from as u32 + k);
                let n = p.m.u32_const(n as u32 - k);
                return p.turn(v, Op::BitFieldUExtract, &[x, from, n], &[]);
            }
            // (x + j) >> k, where nothing is carried out of the number.
            if let Some((x, j)) = with_constant(m, a, Op::IAdd)
                && j & ones(k) == 0
                && m.type_of(x) == ty
                && p.know
                    .int(p.m, x)
                    .max
                    .checked_add(j)
                    .is_some_and(|s| s <= mask)
            {
                let x = p.make(op, ty, &[x, by], &[]);
                let j = p.m.scalar(ty, j >> k);
                return p.turn(v, Op::IAdd, &[x, j], &[]);
            }
            match demand(p, a, mask & !ones(k), 6) {
                Some(x) => p.turn(v, op, &[x, by], &[]),
                None => Step::Keep,
            }
        }
        _ => {
            if p.know.int(p.m, a).max <= mask >> 1 {
                return p.turn(v, Op::ShiftRightLogical, &[a, by], &[]);
            }
            Step::Keep
        }
    }
}

/// `UConvert`, to `bits` bits.
fn convert(p: &mut Number, v: Value, a: Value, ty: TypeId, bits: u32) -> Step {
    let m = &*p.m;
    let Some(from) = m.int_bits(m.type_of(a)) else {
        return Step::Keep;
    };
    if let Some(x) = m.as_op(a, Op::UConvert) {
        let x = x[0];
        let Some(first) = m.int_bits(m.type_of(x)) else {
            return Step::Keep;
        };
        // Nothing was cut off on the way, or is again.
        if from >= first || from >= bits {
            return if first == bits {
                give(p, v, x)
            } else {
                p.turn(v, Op::UConvert, &[x], &[])
            };
        }
        if first == bits && m.type_of(x) == ty {
            let k = p.m.scalar(ty, ones(from));
            return p.turn(v, Op::BitwiseAnd, &[x, k], &[]);
        }
    }
    if bits < from
        && let Some(x) = demand(p, a, ones(bits), 6)
    {
        return p.turn(v, Op::UConvert, &[x], &[]);
    }
    let m = &*p.m;
    // The upper half of a pair put together: `(u64(h) << 32 | u64(l)) >> 32`.
    if bits < from
        && let Some((x, k)) = shifted(m, a, Op::ShiftRightLogical)
        && let Some((y, j)) = shifted(m, x, Op::ShiftLeftLogical)
        && j == k
        && bits <= from - k
    {
        return p.turn(v, Op::UConvert, &[y], &[]);
    }
    Step::Keep
}

/// `GLSL.std.450` on integers.
fn extended(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let (n, ty) = (i.lits[0], i.ty);
    let args = i.args.clone();
    match n {
        glsl::U_MIN | glsl::U_MAX => {
            let (a, b) = (args[0], args[1]);
            if a == b {
                return give(p, v, a);
            }
            let (x, y) = (p.know.int(p.m, a), p.know.int(p.m, b));
            let (small, large) = if x.max <= y.min {
                (a, b)
            } else if y.max <= x.min {
                (b, a)
            } else {
                // The constant on the right, two of them together.
                let m = &*p.m;
                if m.is_const(a) && !m.is_const(b) {
                    return p.turn(v, Op::Ext, &[b, a], &[n]);
                }
                if let (Some(k), Some(inner)) = (m.int_value(b), m.as_ext(a, n))
                    && let Some(j) = m.int_value(inner[1])
                {
                    let x = inner[0];
                    let k =
                        p.m.scalar(ty, if n == glsl::U_MIN { k.min(j) } else { k.max(j) });
                    return p.turn(v, Op::Ext, &[x, k], &[n]);
                }
                return Step::Keep;
            };
            give(p, v, if n == glsl::U_MIN { small } else { large })
        }
        glsl::S_MIN | glsl::S_MAX if args[0] == args[1] => give(p, v, args[0]),
        glsl::PACK_HALF => {
            // Halves that come out of a word whole.
            let from = |p: &Number, k: u32| -> Option<(Value, u32)> {
                let x = component(p.m, args[0], k)?;
                let e = p.m.inst(x);
                if e.op != Op::CompositeExtract {
                    return None;
                }
                let h = p.m.as_ext(e.args[0], glsl::UNPACK_HALF)?[0];
                Some((h, e.lits[0]))
            };
            let zero = |p: &Number, k: u32| {
                component(p.m, args[0], k)
                    .and_then(|x| p.m.f32_value(x))
                    .is_some_and(|x| x.to_bits() == 0)
            };
            match (from(p, 0), from(p, 1)) {
                (Some((h, 0)), Some((g, 1))) if h == g => give(p, v, h),
                (Some((h, 0)), None) if zero(p, 1) => {
                    let k = p.m.scalar(ty, 0xffff);
                    p.turn(v, Op::BitwiseAnd, &[h, k], &[])
                }
                (Some((h, 1)), None) if zero(p, 1) => {
                    let k = shift_by(p, ty, 16);
                    p.turn(v, Op::ShiftRightLogical, &[h, k], &[])
                }
                (None, Some((h, 1))) if zero(p, 0) => {
                    let k = p.m.scalar(ty, 0xffff_0000);
                    p.turn(v, Op::BitwiseAnd, &[h, k], &[])
                }
                (None, Some((h, 0))) if zero(p, 0) => {
                    let k = shift_by(p, ty, 16);
                    p.turn(v, Op::ShiftLeftLogical, &[h, k], &[])
                }
                _ => Step::Keep,
            }
        }
        _ => Step::Keep,
    }
}

/// Part `k` of `from`, an `unpackHalf2x16`: only one half of its operand counts.
pub fn half_of(p: &mut Number, v: Value, from: Value, k: u32) -> Step {
    let pair = p.m.type_of(from);
    let h = p.m.arg(from, 0);
    let need = 0xffffu64 << (16 * k);
    let known = p.know.int(p.m, h);
    if (known.zeros | known.ones) & need == need {
        let bits = (known.ones >> (16 * k)) as u32 & 0xffff;
        let x = eval::half_to_f32(bits);
        // (what a denormal half gives is the card's choice)
        if !x.is_nan() && (bits & 0x7c00 != 0 || bits & 0x3ff == 0) {
            return Step::Is(p.m.f32_const(x.to_bits()));
        }
        return Step::Keep;
    }
    let other = |p: &mut Number, h: Value, k: u32| {
        let u = p.make(Op::Ext, pair, &[h], &[glsl::UNPACK_HALF]);
        p.turn(v, Op::CompositeExtract, &[u], &[k])
    };
    if let Some(h) = demand(p, h, need, 6) {
        return other(p, h, k);
    }
    if k == 0
        && let Some((x, 16)) = shifted(p.m, h, Op::ShiftRightLogical)
        && p.m.type_of(x) == p.m.type_of(h)
    {
        return other(p, x, 1);
    }
    if k == 1
        && let Some((x, 16)) = shifted(p.m, h, Op::ShiftLeftLogical)
        && p.m.type_of(x) == p.m.type_of(h)
    {
        return other(p, x, 0);
    }
    // A half that was one before it was packed.
    if let Some(a) = p.m.as_ext(h, glsl::PACK_HALF)
        && let Some(x) = component(p.m, a[0], k)
        && p.m.op(x) == Op::CompositeExtract
        && p.m.as_ext(p.m.arg(x, 0), glsl::UNPACK_HALF).is_some()
    {
        return Step::Is(x);
    }
    Step::Keep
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
    let ty = m.type_of(a);
    let Some(bits) = m.int_bits(ty) else {
        return Step::Keep;
    };
    let k = m.int_value(b);
    let equality = matches!(op, Op::IEqual | Op::INotEqual);
    if equality {
        if let Some(k) = k {
            if let Some((x, j)) = with_constant(m, a, Op::IAdd)
                && m.type_of(x) == ty
            {
                let k = p.m.scalar(ty, k.wrapping_sub(j) & ones(bits));
                return p.turn(v, op, &[x, k], &[]);
            }
            if let Some((x, j)) = with_constant(m, a, Op::BitwiseXor)
                && m.type_of(x) == ty
            {
                let k = p.m.scalar(ty, k ^ j);
                return p.turn(v, op, &[x, k], &[]);
            }
            // (the number fits: checked by the bounds above)
            if let Some(x) = m.as_op(a, Op::UConvert)
                && let x = x[0]
                && let from = m.type_of(x)
                && m.int_bits(from).is_some_and(|w| w < bits)
            {
                let k = p.m.scalar(from, k);
                return p.turn(v, op, &[x, k], &[]);
            }
            if k == 0
                && let Some(s) = m.as_op(a, Op::ISub).or_else(|| m.as_op(a, Op::BitwiseXor))
            {
                let (x, y) = (s[0], s[1]);
                return p.turn(v, op, &[x, y], &[]);
            }
        }
        return Step::Keep;
    }
    // Next to nothing is nothing.
    match (op, k) {
        (Op::ULessThan, Some(1)) => {
            let zero = p.m.scalar(ty, 0);
            p.turn(v, Op::IEqual, &[a, zero], &[])
        }
        (Op::ULessThanEqual, Some(0)) => p.turn(v, Op::IEqual, &[a, b], &[]),
        (Op::UGreaterThan, Some(0)) => p.turn(v, Op::INotEqual, &[a, b], &[]),
        (Op::UGreaterThanEqual, Some(1)) => {
            let zero = p.m.scalar(ty, 0);
            p.turn(v, Op::INotEqual, &[a, zero], &[])
        }
        _ => Step::Keep,
    }
}
