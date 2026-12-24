//! Rules for conditions and what they choose.

use super::number::{Number, Step};
use crate::ssa::module::*;
use crate::ssa::op::Op;

/// `x`, if `v` is `not x`.
fn negated(m: &Module, v: Value) -> Option<Value> {
    m.as_op(v, Op::LogicalNot).map(|a| a[0])
}

/// Whether one of the two holds exactly where the other does not.
fn opposites(m: &Module, a: Value, b: Value) -> bool {
    if negated(m, a) == Some(b) || negated(m, b) == Some(a) {
        return true;
    }
    let (x, y) = (m.inst(a), m.inst(b));
    x.op.opposite() == Some(y.op) && x.args == y.args
        || x.op.opposite().and_then(Op::swapped) == Some(y.op)
            && x.args.len() == 2
            && x.args[0] == y.args[1]
            && x.args[1] == y.args[0]
}

/// What `v` is where the bool `c` is `x`, if some value there already is it.
pub fn under(m: &Module, v: Value, c: Value, x: bool, depth: u32) -> Option<Under> {
    if v == c {
        return Some(Under::Bool(x));
    }
    if depth == 0 {
        return None;
    }
    let i = m.inst(v);
    match i.op {
        Op::LogicalNot => match under(m, i.args[0], c, x, depth - 1)? {
            Under::Bool(b) => Some(Under::Bool(!b)),
            Under::Value(_) => None,
        },
        Op::Select => {
            let (s, a, b) = (i.args[0], i.args[1], i.args[2]);
            match under(m, s, c, x, depth - 1) {
                Some(Under::Bool(s)) => {
                    let arm = if s { a } else { b };
                    Some(under(m, arm, c, x, depth - 1).unwrap_or(Under::Value(arm)))
                }
                _ => None,
            }
        }
        Op::LogicalAnd | Op::LogicalOr => {
            // The operand that decides, and the other when one does not count.
            let all = i.op == Op::LogicalOr;
            for (a, b) in [(i.args[0], i.args[1]), (i.args[1], i.args[0])] {
                match under(m, a, c, x, depth - 1) {
                    Some(Under::Bool(a)) if a == all => return Some(Under::Bool(all)),
                    Some(Under::Bool(_)) => {
                        return Some(under(m, b, c, x, depth - 1).unwrap_or(Under::Value(b)));
                    }
                    _ => {}
                }
            }
            None
        }
        _ if opposites(m, v, c) => Some(Under::Bool(!x)),
        // What `c` being so makes of its own parts.
        _ => {
            let d = m.inst(c);
            match (d.op, x) {
                (Op::LogicalAnd, true) | (Op::LogicalOr, false) => {
                    under(m, v, d.args[0], x, depth - 1)
                        .or_else(|| under(m, v, d.args[1], x, depth - 1))
                }
                (Op::LogicalNot, _) => under(m, v, d.args[0], !x, depth - 1),
                _ => None,
            }
        }
    }
}

/// An answer of [`under`].
pub enum Under {
    Bool(bool),
    Value(Value),
}

impl Under {
    fn get(self, m: &mut Module) -> Value {
        match self {
            Under::Bool(b) => m.bool_const(b),
            Under::Value(v) => v,
        }
    }
}

pub fn select(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let (c, a, b, ty) = (i.args[0], i.args[1], i.args[2], i.ty);
    if a == b {
        return Step::Is(a);
    }
    if let Some(x) = m.bool_value(c) {
        return Step::Is(if x { a } else { b });
    }
    // (an undefined arm may be the other one)
    if m.is_undef(a) || m.is_undef(b) {
        return Step::Is(if m.is_undef(a) { b } else { a });
    }
    if !m.is_bool(m.type_of(c)) {
        return Step::Keep;
    }
    if let Some(c) = negated(m, c) {
        return p.turn(v, Op::Select, &[c, b, a], &[]);
    }
    // Arms that ask again.
    if let Some(x) = under(m, a, c, true, 4) {
        let x = x.get(p.m);
        if x != a {
            return p.turn(v, Op::Select, &[c, x, b], &[]);
        }
    }
    let m = &*p.m;
    if let Some(x) = under(m, b, c, false, 4) {
        let x = x.get(p.m);
        if x != b {
            return p.turn(v, Op::Select, &[c, a, x], &[]);
        }
    }
    let m = &*p.m;
    if m.is_bool(ty) {
        return match (m.bool_value(a), m.bool_value(b)) {
            (Some(true), Some(false)) => Step::Is(c),
            (Some(false), Some(true)) => p.turn(v, Op::LogicalNot, &[c], &[]),
            (Some(true), _) => p.turn(v, Op::LogicalOr, &[c, b], &[]),
            (_, Some(false)) => p.turn(v, Op::LogicalAnd, &[c, a], &[]),
            _ => Step::Keep,
        };
    }
    // Two choices with one arm in common: one choice.
    for (inner, outer, on_true) in [(a, b, true), (b, a, false)] {
        let Some(s) = m.as_op(inner, Op::Select) else {
            continue;
        };
        if !p.once(inner) || !m.is_bool(m.type_of(s[0])) {
            continue;
        }
        let (d, x, y) = (s[0], s[1], s[2]);
        let bool = m.type_of(c);
        if on_true && y == outer {
            // c ? (d ? x : b) : b
            let both = p.make(Op::LogicalAnd, bool, &[c, d], &[]);
            return p.turn(v, Op::Select, &[both, x, outer], &[]);
        }
        if !on_true && x == outer {
            // c ? a : (d ? a : y)
            let either = p.make(Op::LogicalOr, bool, &[c, d], &[]);
            return p.turn(v, Op::Select, &[either, outer, y], &[]);
        }
    }
    // Both arms the same operation on something else: choose first.
    let (x, y) = (m.inst(a), m.inst(b));
    if x.op == y.op
        && matches!(x.op, Op::Bitcast | Op::FNegate | Op::Not | Op::UConvert)
        && p.once(a)
        && p.once(b)
        && m.type_of(x.args[0]) == m.type_of(y.args[0])
    {
        let (op, from) = (x.op, m.type_of(x.args[0]));
        let (x, y) = (x.args[0], y.args[0]);
        let s = p.make(Op::Select, from, &[c, x, y], &[]);
        return p.turn(v, op, &[s], &[]);
    }
    Step::Keep
}

pub fn logic(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let (op, a) = (i.op, i.args[0]);
    if !m.is_bool(i.ty) {
        return Step::Keep;
    }
    let bool = i.ty;
    if op == Op::LogicalNot {
        if let Some(x) = negated(m, a) {
            return Step::Is(x);
        }
        let x = m.inst(a);
        if let Some(back) = x.op.opposite()
            && p.once(a)
        {
            let args = x.args.to_vec();
            return p.turn(v, back, &args, &[]);
        }
        return Step::Keep;
    }
    let b = i.args[1];
    let k = m.bool_value(b);
    match op {
        Op::LogicalEqual | Op::LogicalNotEqual => {
            let differ = op == Op::LogicalNotEqual;
            if a == b {
                return Step::Is(p.m.bool_const(!differ));
            }
            if opposites(m, a, b) {
                return Step::Is(p.m.bool_const(differ));
            }
            match k {
                Some(k) if k == differ => p.turn(v, Op::LogicalNot, &[a], &[]),
                Some(_) => Step::Is(a),
                None => Step::Keep,
            }
        }
        _ => {
            let or = op == Op::LogicalOr;
            if a == b {
                return Step::Is(a);
            }
            if let Some(k) = k {
                return Step::Is(if k == or { b } else { a });
            }
            if opposites(m, a, b) {
                return Step::Is(p.m.bool_const(or));
            }
            // `a and b` is `b where a`: what one side makes of the other.
            for (a, b) in [(a, b), (b, a)] {
                if let Some(x) = under(m, b, a, !or, 4) {
                    let x = x.get(p.m);
                    if x != b {
                        return p.turn(v, op, &[a, x], &[]);
                    }
                    break;
                }
            }
            let m = &*p.m;
            // not a and not b = not (a or b)
            if let (Some(x), Some(y)) = (negated(m, a), negated(m, b))
                && p.once(a)
                && p.once(b)
            {
                let other = if or { Op::LogicalAnd } else { Op::LogicalOr };
                let x = p.make(other, bool, &[x, y], &[]);
                return p.turn(v, Op::LogicalNot, &[x], &[]);
            }
            // Comparisons of one pair of values, put together.
            if let Some(both) = together(m, a, b, or) {
                let args = m.inst(a).args.to_vec();
                return p.turn(v, both, &args, &[]);
            }
            Step::Keep
        }
    }
}

/// The one comparison that is `a and b` (or `a or b`) of two comparisons of the same values.
fn together(m: &Module, a: Value, b: Value, or: bool) -> Option<Op> {
    use Op::*;
    let (x, y) = (m.inst(a), m.inst(b));
    if x.args != y.args || x.args.len() != 2 {
        return None;
    }
    // Which of less, equal, greater and unordered each holds for.
    let holds = |op: Op| -> Option<(u32, u32)> {
        Some(match op {
            ULessThan => (0, 0b001),
            IEqual => (3, 0b010),
            UGreaterThan => (0, 0b100),
            ULessThanEqual => (0, 0b011),
            UGreaterThanEqual => (0, 0b110),
            INotEqual => (3, 0b101),
            SLessThan => (1, 0b001),
            SGreaterThan => (1, 0b100),
            SLessThanEqual => (1, 0b011),
            SGreaterThanEqual => (1, 0b110),
            FOrdLessThan => (2, 0b0001),
            FOrdEqual => (2, 0b0010),
            FOrdGreaterThan => (2, 0b0100),
            FOrdLessThanEqual => (2, 0b0011),
            FOrdGreaterThanEqual => (2, 0b0110),
            FOrdNotEqual => (2, 0b0101),
            FUnordLessThan => (2, 0b1001),
            FUnordEqual => (2, 0b1010),
            FUnordGreaterThan => (2, 0b1100),
            FUnordLessThanEqual => (2, 0b1011),
            FUnordGreaterThanEqual => (2, 0b1110),
            FUnordNotEqual => (2, 0b1101),
            _ => return None,
        })
    };
    let ((s, x), (t, y)) = (holds(x.op)?, holds(y.op)?);
    let kind = match (s, t) {
        (a, b) if a == b => a,
        (3, b) if b != 2 => b,
        (a, 3) if a != 2 => a,
        _ => return None,
    };
    let both = if or { x | y } else { x & y };
    Op::ALL
        .iter()
        .copied()
        .find(|&op| holds(op).is_some_and(|(k, h)| h == both && (k == kind || k == 3 && kind != 2)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::eval::{Kind, run};

    /// [`together`] holds for every pair of comparisons, on numbers, zeros and NaN.
    #[test]
    fn comparisons_put_together_hold_for_all_numbers() {
        let mut found = 0;
        for float in [false, true] {
            let mut m = Module::default();
            let t = if float { m.f32() } else { m.u32() };
            let bool = m.bool();
            let (x, y) = (m.make(Op::Load, t, &[], &[]), m.make(Op::Load, t, &[], &[]));
            let ops: Vec<Op> = Op::ALL
                .iter()
                .copied()
                .filter(|o| {
                    if float {
                        o.is_float_compare()
                    } else {
                        o.is_int_compare()
                    }
                })
                .collect();
            let some: Vec<u64> = if float {
                [1.0f32, 2.0, -0.0, 0.0, f32::NAN]
                    .iter()
                    .map(|x| u64::from(x.to_bits()))
                    .collect()
            } else {
                vec![0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff]
            };
            let kind = if float {
                Kind::Float(32)
            } else {
                Kind::Int {
                    bits: 32,
                    signed: false,
                }
            };
            for &p in &ops {
                for &q in &ops {
                    let a = m.make(p, bool, &[x, y], &[]);
                    let b = m.make(q, bool, &[x, y], &[]);
                    for or in [false, true] {
                        let Some(r) = together(&m, a, b, or) else {
                            continue;
                        };
                        found += 1;
                        for &x in &some {
                            for &y in &some {
                                let is = |op| run(op, &[], Kind::Bool, kind, &[x, y]) == Some(1);
                                let want = if or { is(p) || is(q) } else { is(p) && is(q) };
                                assert_eq!(is(r), want, "{p:?} {q:?} or={or}: {r:?} {x:x} {y:x}");
                            }
                        }
                    }
                }
            }
        }
        assert!(found > 100, "{found}");
    }
}
