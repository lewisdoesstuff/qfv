//! Tidies the control flow, and keeps it structured: branches that are decided, blocks nothing
//! leads to, blocks that only pass on, choices that choose nothing, and small choices of values,
//! which become `OpSelect`.

use crate::ssa::cfg::{Cfg, NO};
use crate::ssa::module::*;
use crate::ssa::op::{Op, glsl};

/// Runs the pass; whether it changed anything.
pub fn run(m: &mut Module, choose: bool) -> bool {
    let mut changed = false;
    // (each turn opens little for the next; what is left waits for the next run)
    for _ in 0..8 {
        let mut again = decided(m);
        again |= unreached(m);
        again |= pass_on(m);
        again |= choices(m, choose);
        again |= join_up(m);
        changed |= again;
        if !again {
            break;
        }
    }
    changed
}

/// Which blocks a header names as its merge block or continue target.
fn named(m: &Module) -> Vec<bool> {
    let mut named = vec![false; m.blocks.len()];
    for &b in &m.order {
        match m.block(b).merge {
            Merge::None => {}
            Merge::Selection { merge, .. } => named[merge.at()] = true,
            Merge::Loop { merge, next, .. } => {
                named[merge.at()] = true;
                named[next.at()] = true;
            }
        }
    }
    named
}

/// Whether the selection of header `h` may end being one: nothing inside it leaves for its merge
/// block by a way only the construct allows.
fn may_open(m: &Module, cfg: &Cfg, h: BlockId, merge: BlockId) -> bool {
    m.block(merge).preds.iter().all(|&p| {
        if p == h || !cfg.reached(p) {
            return true;
        }
        let block = m.block(p);
        // (a branch on a condition without a merge of its own)
        if matches!(block.term, Term::CondBranch { .. }) {
            return false;
        }
        // Inside a construct that is itself inside: it would leave two at once.
        let mut at = cfg.frame.idom[p.at()];
        while let Some(d) = at {
            if d == h {
                return true;
            }
            match m.block(d).merge {
                Merge::Selection { merge: end, .. } | Merge::Loop { merge: end, .. }
                    if !cfg.frame.dominates(end, p) =>
                {
                    return false;
                }
                _ => {}
            }
            at = cfg.frame.idom[d.at()];
        }
        false
    })
}

/// Branches on constants, and to one block both ways.
fn decided(m: &mut Module) -> bool {
    let mut changed = false;
    let mut cfg = None;
    for k in 0..m.order.len() {
        let b = m.order[k];
        let Term::CondBranch { cond, yes, no } = m.block(b).term else {
            continue;
        };
        let to = match m.bool_value(cond) {
            Some(true) => yes,
            Some(false) => no,
            None if m.is_undef(cond) => no,
            None if yes == no => yes,
            None => continue,
        };
        let other = if to == yes { no } else { yes };
        if other != to && matches!(m.block(other).merge, Merge::Loop { .. }) {
            // (a loop keeps its way back, taken or not)
            let cfg = cfg.get_or_insert_with(|| Cfg::new(m));
            if cfg.frame.dominates(other, b) {
                continue;
            }
        }
        if let Merge::Selection { merge, .. } = m.block(b).merge {
            let cfg = cfg.get_or_insert_with(|| Cfg::new(m));
            if !may_open(m, cfg, b, merge) {
                continue;
            }
            m.block_mut(b).merge = Merge::None;
        }
        m.block_mut(b).term = Term::Branch(to);
        if other != to {
            m.remove_edge(b, other);
        }
        cfg = None;
        changed = true;
    }
    changed
}

/// Blocks the entry does not lead to. Those a header needs by name stay, empty.
fn unreached(m: &mut Module) -> bool {
    let cfg = Cfg::new(m);
    let mut merges = vec![false; m.blocks.len()];
    let mut nexts: Vec<Option<BlockId>> = vec![None; m.blocks.len()];
    for &h in &m.order {
        if !cfg.reached(h) {
            continue;
        }
        match m.block(h).merge {
            Merge::None => {}
            Merge::Selection { merge, .. } => merges[merge.at()] = true,
            Merge::Loop { merge, next, .. } => {
                merges[merge.at()] = true;
                nexts[next.at()] = Some(h);
            }
        }
    }
    let mut changed = false;
    for b in m.order.clone() {
        if cfg.reached(b) {
            continue;
        }
        let term = match nexts[b.at()] {
            Some(h) => Term::Branch(h),
            None => Term::Unreachable,
        };
        let block = m.block(b);
        let stub = block.insts.is_empty()
            && block.phis.is_empty()
            && block.merge == Merge::None
            && block.term == term;
        if stub && (merges[b.at()] || nexts[b.at()].is_some()) {
            // (what it brings to its loop's joins may stand in a block that goes now)
            if let Term::Branch(h) = term {
                changed |= bring_nothing(m, b, h);
            }
            continue;
        }
        changed = true;
        for &s in block.term.successors().iter() {
            if term != Term::Branch(s) {
                m.remove_edge(b, s);
            }
        }
        let old = std::mem::take(m.block_mut(b));
        for v in old.phis.iter().chain(&old.insts) {
            m.inst_mut(*v).place = Place::Nowhere;
        }
        let was = old.term.successors();
        m.block_mut(b).term = term;
        // (its own predecessors are unreached too; those that stay are stubs that lead elsewhere)
        if let Term::Branch(h) = term {
            if !was.contains(&h) {
                m.block_mut(h).preds.push(b);
                for k in 0..m.block(h).phis.len() {
                    let phi = m.block(h).phis[k];
                    let ty = m.type_of(phi);
                    let u = m.undef(ty);
                    m.inst_mut(phi).args.push(u);
                }
            } else {
                bring_nothing(m, b, h);
            }
        }
    }
    if changed {
        m.order
            .retain(|&b| cfg.reached(b) || merges[b.at()] || nexts[b.at()].is_some());
        // A loop whose continue target became a stub may have had its way back elsewhere in the
        // continue construct: that one is gone, the stub's is there.
        m.order
            .iter()
            .for_each(|&b| debug_assert!(cfg.at[b.at()] != NO));
    }
    changed
}

/// Leaves what the joins of `to` have from `from`, which nothing leads to, undefined; whether any
/// had something.
fn bring_nothing(m: &mut Module, from: BlockId, to: BlockId) -> bool {
    let at = m.block(to).preds.iter().position(|&p| p == from);
    let at = at.expect("a predecessor");
    let mut changed = false;
    for k in 0..m.block(to).phis.len() {
        let phi = m.block(to).phis[k];
        let u = m.undef(m.type_of(phi));
        changed |= std::mem::replace(&mut m.inst_mut(phi).args[at], u) != u;
    }
    changed
}

/// Empty blocks between a branch and where they lead.
fn pass_on(m: &mut Module) -> bool {
    let named = named(m);
    let mut changed = false;
    let mut gone = vec![false; m.blocks.len()];
    for k in 1..m.order.len() {
        let e = m.order[k];
        let block = m.block(e);
        let ([a], Term::Branch(to)) = (&block.preds[..], block.term) else {
            continue;
        };
        let a = *a;
        if named[e.at()]
            || !block.insts.is_empty()
            || !block.phis.is_empty()
            || block.merge != Merge::None
            || to == e
            || m.block(to).preds.contains(&a)
        {
            continue;
        }
        let Term::CondBranch { yes, no, .. } = &mut m.block_mut(a).term else {
            continue;
        };
        for t in [yes, no] {
            if *t == e {
                *t = to;
            }
        }
        for p in &mut m.block_mut(to).preds {
            if *p == e {
                *p = a;
            }
        }
        m.block_mut(e).preds.clear();
        gone[e.at()] = true;
        changed = true;
    }
    m.order.retain(|b| !gone[b.at()]);
    changed
}

/// How much it costs to do `v` for nothing; `None` for what must not be.
pub fn price(m: &Module, v: Value) -> Option<u32> {
    let i = m.inst(v);
    if !m.movable(v) || m.may_divide_by_zero(v) {
        return None;
    }
    Some(match i.op {
        // (asks a descriptor, which may only be there where the branch says so)
        Op::ArrayLength
        | Op::ImageQuerySize
        | Op::ImageQuerySizeLod
        | Op::ImageQueryLevels
        | Op::ImageQuerySamples
        | Op::ConvertUToAccel => return None,
        Op::Bitcast
        | Op::CopyObject
        | Op::CompositeConstruct
        | Op::CompositeExtract
        | Op::CompositeInsert
        | Op::VectorShuffle
        | Op::FNegate
        | Op::AccessChain
        | Op::ConvertUToPtr => 0,
        Op::FDiv | Op::UDiv | Op::SDiv | Op::UMod | Op::SRem | Op::FRem => 8,
        Op::Ext => match i.lits[0] {
            glsl::SIN..=glsl::TANH | glsl::EXP2..=glsl::INVERSE_SQRT => 8,
            glsl::F_ABS => 0,
            _ => 1,
        },
        _ => 1,
    })
}

/// The most a side of a choice may cost to be done always.
const CHEAP: u32 = 2;

/// Selections that choose nothing go; those that choose between a few cheap values become
/// `OpSelect`.
fn choices(m: &mut Module, choose: bool) -> bool {
    let mut changed = false;
    for k in 0..m.order.len() {
        let h = m.order[k];
        let (Merge::Selection { merge, .. }, Term::CondBranch { cond, yes, no }) =
            (m.block(h).merge, m.block(h).term)
        else {
            continue;
        };
        // Each side: straight to the merge block, or by one block of its own.
        let side = |to: BlockId| -> Option<BlockId> {
            if to == merge {
                return Some(h);
            }
            let s = m.block(to);
            (s.preds[..] == [h]
                && s.merge == Merge::None
                && s.phis.is_empty()
                && s.term == Term::Branch(merge))
            .then_some(to)
        };
        let (Some(from_yes), Some(from_no)) = (side(yes), side(no)) else {
            continue;
        };
        if from_yes == from_no || m.block(merge).preds.len() != 2 {
            continue;
        }
        let mut cost = 0;
        let mut whole = true;
        for s in [from_yes, from_no] {
            if s == h {
                continue;
            }
            for &v in &m.block(s).insts {
                match price(m, v) {
                    Some(c) => cost += c,
                    None => whole = false,
                }
            }
        }
        let phis = m.block(merge).phis.len() as u32;
        let empty = |s: BlockId| s == h || m.block(s).insts.is_empty();
        let nothing = empty(from_yes) && empty(from_no) && phis == 0;
        let selectable = m.block(merge).phis.iter().all(|&v| {
            let t = m.type_of(v);
            m.is_bool(t) || m.scalar_bits(t).is_some() || matches!(m.ty(t), Type::Vector(..))
        });
        if !nothing && !(choose && whole && selectable && cost <= CHEAP && phis <= 4) {
            continue;
        }
        // Everything into the header.
        for s in [from_yes, from_no] {
            if s != h {
                for v in std::mem::take(&mut m.block_mut(s).insts) {
                    m.append(h, v);
                }
            }
        }
        let preds = m.block(merge).preds.clone();
        for v in std::mem::take(&mut m.block_mut(merge).phis) {
            let at = |from: BlockId| {
                preds
                    .iter()
                    .position(|&p| p == from)
                    .expect("a predecessor")
            };
            let (a, b) = (m.arg(v, at(from_yes)), m.arg(v, at(from_no)));
            let i = m.inst_mut(v);
            i.op = Op::Select;
            i.args = Args::from(&[cond, a, b][..]);
            m.append(h, v);
        }
        for s in [from_yes, from_no] {
            if s != h {
                m.block_mut(s).preds.clear();
                m.block_mut(s).term = Term::Unreachable;
            }
        }
        m.block_mut(h).merge = Merge::None;
        m.block_mut(h).term = Term::Branch(merge);
        m.block_mut(merge).preds = vec![h];
        changed = true;
    }
    if changed {
        unreached(m);
    }
    changed
}

/// A block and the one block it leads to, which nothing else leads to, become one.
fn join_up(m: &mut Module) -> bool {
    let named = named(m);
    let mut changed = false;
    let mut gone = vec![false; m.blocks.len()];
    for k in 0..m.order.len() {
        let a = m.order[k];
        if gone[a.at()] {
            continue;
        }
        while let Term::Branch(b) = m.block(a).term {
            let next = m.block(b);
            if m.block(a).merge != Merge::None
                || b == a
                || next.preds[..] != [a]
                || !next.phis.is_empty()
                || named[b.at()]
                || gone[b.at()]
            {
                break;
            }
            let next = std::mem::take(m.block_mut(b));
            for v in next.insts {
                m.append(a, v);
            }
            for &s in next.term.successors().iter() {
                for p in &mut m.block_mut(s).preds {
                    if *p == b {
                        *p = a;
                    }
                }
            }
            let block = m.block_mut(a);
            (block.merge, block.term) = (next.merge, next.term);
            gone[b.at()] = true;
            changed = true;
        }
    }
    m.order.retain(|b| !gone[b.at()]);
    changed
}
