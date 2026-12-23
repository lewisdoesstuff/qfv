//! Rules for what only moves values: joins, vectors and structs, copies and bit casts.

use super::number::{Number, Step};
use crate::ssa::module::*;
use crate::ssa::op::{Op, glsl};

/// Part `k` of the composite `v`, if some value at hand is it.
pub fn component(m: &Module, mut v: Value, k: u32) -> Option<Value> {
    // (long chains of single-part writes)
    for _ in 0..32 {
        let i = m.inst(v);
        match i.op {
            Op::CompositeConstruct | Op::ConstantComposite => {
                // (a vector may be made of vectors)
                if i.args.len() as u32 == m.parts(i.ty)? {
                    return i.args.get(k as usize).copied();
                }
                let mut at = 0;
                for &a in i.args.iter() {
                    match m.parts(m.type_of(a)) {
                        Some(n) if k < at + n => return component(m, a, k - at),
                        Some(n) => at += n,
                        None if at == k => return Some(a),
                        None => at += 1,
                    }
                }
                return None;
            }
            Op::CompositeInsert if i.lits.len() == 1 => {
                if i.lits[0] == k {
                    return Some(i.args[0]);
                }
                v = i.args[1];
            }
            Op::VectorShuffle => {
                let from = *i.lits.get(k as usize)?;
                let first = m.parts(m.type_of(i.args[0]))?;
                let (a, k) = if from < first {
                    (i.args[0], from)
                } else {
                    (i.args[1], from.checked_sub(first)?)
                };
                return component(m, a, k);
            }
            Op::CopyObject if !i.non_uniform => v = i.args[0],
            _ => return None,
        }
    }
    None
}

/// The value a join always has.
pub fn join(p: &mut Number, v: Value) -> Option<Value> {
    let m = &*p.m;
    let i = m.inst(v);
    // One value from everywhere. (`undef` from some: the program does not care there.)
    let mut one = None;
    let mut undefined = None;
    for &a in i.args.iter() {
        if a == v {
            continue;
        }
        if m.is_undef(a) {
            undefined = Some(a);
        } else if one.is_some_and(|o| o != a) {
            one = None;
            undefined = None;
            break;
        } else {
            one = Some(a);
        }
    }
    match (one, undefined) {
        // (what this very block makes is, to its joins, the turn before's)
        (Some(a), _) if p.at_hand(a) && m.inst(a).place != Place::Block(p.here()) => {
            return Some(a);
        }
        (None, Some(u)) => return Some(u),
        _ => {}
    }
    // True from one side of a branch and false from the other: what it decided on.
    let m = &*p.m;
    let i = m.inst(v);
    if m.is_bool(i.ty)
        && let [a, b] = i.args[..]
        && let (Some(x), Some(y)) = (m.bool_value(a), m.bool_value(b))
        && x != y
    {
        let preds = &m.block(p.here()).preds;
        let (when_true, when_false) = if x {
            (preds[0], preds[1])
        } else {
            (preds[1], preds[0])
        };
        // The nearest branch above both.
        let mut at = p.above_all(p.here());
        while let Some(h) = at {
            if let Term::CondBranch { cond, yes, no } = p.m.block(h).term
                && yes != no
            {
                let side = |to: BlockId, from: BlockId| {
                    p.above(to, from) && crate::ssa::cfg::only_way(p.m, to) == Some(h)
                        || from == h && to == p.here()
                };
                if side(yes, when_true) && side(no, when_false) {
                    return Some(p.resolve(cond));
                }
                return None;
            }
            at = p.above_all(h);
        }
    }
    None
}

/// The rules.
pub fn step(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    match i.op {
        // (one marked non-uniform is there for the mark)
        Op::CopyObject if !i.non_uniform => Step::Is(i.args[0]),
        Op::CompositeExtract => extract(p, v),
        Op::CompositeConstruct => construct(p, v),
        Op::CompositeInsert if i.lits.len() == 1 => {
            // Writing what is there already.
            match component(m, i.args[1], i.lits[0]) {
                Some(x) if x == i.args[0] => Step::Is(i.args[1]),
                _ => Step::Keep,
            }
        }
        Op::VectorExtractDynamic => match m.int_value(i.args[1]) {
            Some(k)
                if m.parts(m.type_of(i.args[0]))
                    .is_some_and(|n| k < u64::from(n)) =>
            {
                let a = i.args[0];
                p.turn(v, Op::CompositeExtract, &[a], &[k as u32])
            }
            _ => Step::Keep,
        },
        Op::Bitcast => bitcast(p, v),
        _ => Step::Keep,
    }
}

fn extract(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let (from, k) = (i.args[0], i.lits[0]);
    if let Some(x) = component(m, from, k) {
        if i.lits.len() == 1 {
            return if m.type_of(x) == i.ty {
                Step::Is(x)
            } else {
                Step::Keep
            };
        }
        let rest = i.lits[1..].to_vec();
        return p.turn(v, Op::CompositeExtract, &[x], &rest);
    }
    let null = m.op(from) == Op::ConstantNull;
    let undefined = m.is_undef(from);
    let ty = i.ty;
    if undefined {
        return Step::Is(p.m.undef(ty));
    }
    if super::waves::no_lanes(p.m, from, k) {
        return Step::Is(p.m.scalar(ty, 0));
    }
    let m = &*p.m;
    let i = m.inst(v);
    if null && (m.scalar_bits(ty).is_some() || m.is_bool(ty)) {
        return Step::Is(p.m.scalar(ty, 0));
    }
    // Through a vector put together at once: the part of the part.
    match m.op(from) {
        Op::CompositeInsert if m.inst(from).lits.len() == 1 && m.inst(from).lits[0] != k => {
            let under = m.arg(from, 1);
            let lits = i.lits.to_vec();
            p.turn(v, Op::CompositeExtract, &[under], &lits)
        }
        Op::VectorShuffle if i.lits.len() == 1 => {
            let s = m.inst(from);
            let first = m.parts(m.type_of(s.args[0])).unwrap_or(0);
            let l = s.lits[k as usize];
            if l == u32::MAX {
                return Step::Is(p.m.undef(ty));
            }
            let (a, l) = if l < first {
                (s.args[0], l)
            } else {
                (s.args[1], l - first)
            };
            p.turn(v, Op::CompositeExtract, &[a], &[l])
        }
        // `unpackHalf(x)` of what is known of `x`'s halves.
        Op::Ext if m.inst(from).lits[0] == glsl::UNPACK_HALF => super::ints::half_of(p, v, from, k),
        _ => Step::Keep,
    }
}

fn construct(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let Some(parts) = m.parts(i.ty) else {
        return Step::Keep;
    };
    // Taken apart and put together again.
    let whole = |k: usize, a: Value| {
        let e = m.inst(a);
        (e.op == Op::CompositeExtract && e.lits[..] == [k as u32]).then(|| e.args[0])
    };
    if i.args.len() as u32 == parts
        && let Some(from) = whole(0, i.args[0])
        && m.type_of(from) == i.ty
        && i.args
            .iter()
            .enumerate()
            .all(|(k, &a)| whole(k, a) == Some(from))
    {
        return Step::Is(from);
    }
    // All constants: a constant.
    if i.args.iter().all(|&a| m.is_const(a) && !m.is_undef(a)) && i.args.len() as u32 == parts {
        let (ty, args) = (i.ty, i.args.to_vec());
        return Step::Is(p.m.composite(ty, &args));
    }
    // A run of parts of one vector, among others.
    if let Type::Vector(..) = m.ty(i.ty)
        && i.args.len() as u32 == parts
        && parts >= 3
    {
        let mut args: Vec<Value> = Vec::new();
        let mut k = 0;
        while k < i.args.len() {
            if let Some(from) = whole(0, i.args[k])
                && let Type::Vector(_, n) = *m.ty(m.type_of(from))
                && k + n as usize <= i.args.len()
                && (1..n as usize).all(|j| whole(j, i.args[k + j]) == Some(from))
            {
                args.push(from);
                k += n as usize;
            } else {
                args.push(i.args[k]);
                k += 1;
            }
        }
        if args.len() < i.args.len() && args.len() > 1 {
            return p.turn(v, Op::CompositeConstruct, &args, &[]);
        }
    }
    Step::Keep
}

fn bitcast(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let (ty, a) = (i.ty, i.args[0]);
    if m.type_of(a) == ty {
        return Step::Is(a);
    }
    if m.is_undef(a) {
        return Step::Is(p.m.undef(ty));
    }
    if let Some(bits) = m.const_bits(a)
        && m.scalar_bits(ty).is_some()
    {
        return Step::Is(p.m.scalar(ty, bits));
    }
    if m.op(a) == Op::Bitcast {
        let from = m.arg(a, 0);
        return p.turn(v, Op::Bitcast, &[from], &[]);
    }
    // A choice between a cast and a constant is made on the other side of the cast, when only
    // this cast reads it.
    if m.op(a) == Op::Select && p.once(a) && m.scalar_bits(ty).is_some() {
        let s = m.inst(a).args.clone();
        let other =
            |x: Value| m.is_const(x) || m.op(x) == Op::Bitcast && m.type_of(m.arg(x, 0)) == ty;
        if other(s[1]) && other(s[2]) {
            let x = p.make(Op::Bitcast, ty, &[s[1]], &[]);
            let y = p.make(Op::Bitcast, ty, &[s[2]], &[]);
            return p.turn(v, Op::Select, &[s[0], x, y], &[]);
        }
    }
    Step::Keep
}
