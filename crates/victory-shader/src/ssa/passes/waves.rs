//! Rules for subgroup operations: what every invocation has alike needs no asking around.

use super::number::{Number, Step};
use crate::ssa::module::*;
use crate::ssa::op::{Class, Op, class, deco};

/// Whether `v` is the same in every invocation that runs this block with this one: made of
/// constants, push constants, uniforms and what the workgroup shares, or of a subgroup
/// operation in this very block.
pub fn alike(p: &Number, v: Value, depth: u32) -> bool {
    let m = &*p.m;
    if m.is_const(v) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let i = m.inst(v);
    let all = |args: &[Value]| args.iter().all(|&a| alike(p, a, depth - 1));
    match i.op {
        Op::Variable => true,
        Op::Load => {
            let ptr = i.args[0];
            match m.pointer(ptr).map(|p| p.0) {
                Some(class::PUSH_CONSTANT | class::UNIFORM) => alike(p, ptr, depth - 1),
                // WorkgroupId, NumWorkgroups, SubgroupSize.
                Some(class::INPUT) => {
                    let base = m.base(ptr);
                    alike(p, ptr, depth - 1)
                        && m.decorations.iter().any(|d| {
                            d.target == Decl::Value(base)
                                && d.kind == deco::BUILTIN
                                && matches!(d.lits[0], 24 | 26 | 36)
                        })
                }
                _ => false,
            }
        }
        Op::WaveAll
        | Op::WaveAny
        | Op::WaveAllEqual
        | Op::WaveBroadcast
        | Op::WaveBroadcastFirst
        | Op::WaveBallot => i.place == Place::Block(p.here()),
        op if op.is_wave() => {
            // (a whole reduction)
            op >= Op::WaveIAdd
                && op <= Op::WaveBitwiseXor
                && i.lits[0] == 0
                && i.place == Place::Block(p.here())
        }
        _ if i.op.class() == Class::Pure && m.movable(v) => all(&i.args),
        _ => false,
    }
}

pub fn step(p: &mut Number, v: Value) -> Step {
    let m = &*p.m;
    let i = m.inst(v);
    let Some(&x) = i.args.get(1) else {
        return Step::Keep;
    };
    match i.op {
        Op::WaveBroadcastFirst | Op::WaveAll | Op::WaveAny if alike(p, x, 8) => Step::Is(x),
        Op::WaveBroadcast | Op::WaveQuadBroadcast if m.is_const(x) => Step::Is(x),
        Op::WaveAllEqual if alike(p, x, 8) => Step::Is(p.m.bool_const(true)),
        Op::WaveUMin
        | Op::WaveSMin
        | Op::WaveUMax
        | Op::WaveSMax
        | Op::WaveBitwiseAnd
        | Op::WaveBitwiseOr
            if i.lits[0] == 0 && alike(p, x, 8) =>
        {
            Step::Is(x)
        }
        _ => Step::Keep,
    }
}

/// Part `k` of the mask of lanes `from`: none are there above the subgroup's size.
pub fn no_lanes(m: &Module, from: Value, k: u32) -> bool {
    let Some(size) = m.wave_size else {
        return false;
    };
    if k * 32 < size {
        return false;
    }
    let i = m.inst(from);
    match i.op {
        Op::WaveBallot => true,
        // SubgroupEqMask and the others.
        Op::Load => m.decorations.iter().any(|d| {
            d.target == Decl::Value(i.args[0])
                && d.kind == deco::BUILTIN
                && (4416..=4420).contains(&d.lits[0])
        }),
        _ => false,
    }
}
