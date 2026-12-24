//! The rules an instruction is simplified by, one at a time ([`step`]).
//!
//! Every rule keeps the value exactly: an integer's bits, a float's bits (which NaN it is aside,
//! and with a denormal the card may take for a zero either way). Rules that would only be right
//! for the numbers a program is likely to see have no place here.

use super::number::{Number, Step};
use super::{bools, floats, ints, parts, waves};
use crate::ssa::eval::{self, Kind};
use crate::ssa::module::*;
use crate::ssa::op::Op;

/// Applies the first rule that fits `v`.
pub fn step(p: &mut Number, v: Value) -> Step {
    if let Some(x) = folded(p.m, v) {
        return Step::Is(x);
    }
    let m = &*p.m;
    let i = m.inst(v);
    let (op, ty) = (i.op, i.ty);
    // Constants stand on the right.
    if op.commutes() && m.is_const(i.args[0]) && !m.is_const(i.args[1]) {
        let (a, b) = (i.args[0], i.args[1]);
        return p.turn(v, op, &[b, a], &[]);
    }
    if let Some(back) = op.swapped()
        && (op.is_int_compare() || op.is_float_compare())
        && m.is_const(i.args[0])
        && !m.is_const(i.args[1])
    {
        let (a, b) = (i.args[0], i.args[1]);
        return p.turn(v, back, &[b, a], &[]);
    }
    let step = parts::step(p, v);
    if !matches!(step, Step::Keep) {
        return step;
    }
    let m = &*p.m;
    match op {
        Op::Select => bools::select(p, v),
        Op::LogicalAnd
        | Op::LogicalOr
        | Op::LogicalNot
        | Op::LogicalEqual
        | Op::LogicalNotEqual => bools::logic(p, v),
        op if op.is_wave() => waves::step(p, v),
        op if op.is_int_compare() => ints::compare(p, v),
        op if op.is_float_compare() => floats::compare(p, v),
        _ if m.int_bits(ty).is_some() => ints::step(p, v),
        _ if m.float_bits(ty) == Some(32) => floats::step(p, v),
        Op::IsNan | Op::IsInf => floats::class(p, v),
        _ => Step::Keep,
    }
}

/// `v`, computed, if its operands are constants.
fn folded(m: &mut Module, v: Value) -> Option<Value> {
    let i = m.inst(v);
    if i.args.is_empty() || i.op.class() != crate::ssa::op::Class::Pure {
        return None;
    }
    let first = usize::from(i.op == Op::Select);
    let from = Kind::of(m, m.type_of(*i.args.get(first)?))?;
    let to = Kind::of(m, i.ty)?;
    let mut a = [0u64; 4];
    if i.args.len() > 4 {
        return None;
    }
    for (x, &v) in a.iter_mut().zip(i.args.iter()) {
        *x = m.const_bits(v)?;
    }
    let x = eval::fold(i.op, &i.lits, to, from, &a[..i.args.len()])?;
    let ty = i.ty;
    Some(m.scalar(ty, x))
}

/// An operation on a choice between constants, all else constant too, is a choice between what it
/// gives for each.
pub fn of_choice(p: &mut Number, v: Value) -> Option<Step> {
    let m = &*p.m;
    let i = m.inst(v);
    if i.op.class() != crate::ssa::op::Class::Pure || i.args.len() > 4 {
        return None;
    }
    let at = i.args.iter().position(|&a| !m.is_const(a))?;
    if i.args[at + 1..].iter().any(|&a| !m.is_const(a)) {
        return None;
    }
    let s = m.as_op(i.args[at], Op::Select)?;
    let (c, arms) = (s[0], [s[1], s[2]]);
    if !m.is_const(arms[0]) || !m.is_const(arms[1]) || !m.is_bool(m.type_of(c)) {
        return None;
    }
    // (the type operated on: a shift's count, say, may be of another)
    let first = usize::from(i.op == Op::Select);
    let from = Kind::of(m, m.type_of(*i.args.get(first)?))?;
    let to = Kind::of(m, i.ty)?;
    let mut made = [0u64; 2];
    for (x, arm) in made.iter_mut().zip(arms) {
        let mut a = [0u64; 4];
        for (k, &b) in i.args.iter().enumerate() {
            a[k] = m.const_bits(if k == at { arm } else { b })?;
        }
        *x = eval::fold(i.op, &i.lits, to, from, &a[..i.args.len()])?;
    }
    let ty = i.ty;
    let [x, y] = made.map(|x| p.m.scalar(ty, x));
    Some(p.turn(v, Op::Select, &[c, x, y], &[]))
}
