//! Takes what is the same every turn of a loop out of it, to the block before the loop.
//!
//! Pure operations of values from outside the loop may go whether or not the loop would have come
//! to them: they do nothing, and a value nobody asked for costs one operation once. Nothing else
//! may: not what writes or waits, nor what depends on which invocations are there (subgroup
//! operations, derivatives), nor what asks a descriptor.
//!
//! But what goes is kept in a register for as long as the loop runs, and registers are what these
//! programs are short of. Of the 58 programs measured, four went from 168 NVIDIA registers to 255
//! with every operation taken out; three still did with only those that take an operand's place,
//! and two with the reads of read-only buffers alone. So only what is dear goes (a division, a
//! root, a logarithm), with what it is made of; that cost no registers anywhere.

use super::flow::price;
use crate::ssa::cfg::Cfg;
use crate::ssa::module::*;

/// From what price an operation is worth a register.
const DEAR: u32 = 8;

/// Runs the pass; whether it changed anything.
pub fn run(m: &mut Module, cfg: &Cfg) -> bool {
    let mut changed = false;
    // (an outer loop is found before those in it: from the last, what leaves an inner one may
    // leave the outer one too)
    for l in (0..cfg.loops.len() as u32).rev() {
        changed |= one(m, cfg, l);
    }
    changed
}

fn one(m: &mut Module, cfg: &Cfg, l: u32) -> bool {
    let here = &cfg.loops[l as usize];
    let header = here.header;
    // The one block the loop is come to from.
    let mut outside = m
        .block(header)
        .preds
        .iter()
        .copied()
        .filter(|&p| !cfg.dominates(header, p) && cfg.reached(p));
    let (Some(before), None) = (outside.next(), outside.next()) else {
        return false;
    };
    let inside: Vec<bool> = {
        let mut v = vec![false; m.blocks.len()];
        for b in &here.blocks {
            v[b.at()] = true;
        }
        v
    };
    // What could go, each after what it is made of; and which of it does.
    let mut could: Vec<Value> = Vec::new();
    let mut out = vec![false; m.insts.len()];
    let mut goes = vec![false; m.insts.len()];
    for &b in &here.blocks {
        for &v in &m.block(b).insts {
            let Some(cost) = price(m, v) else {
                continue;
            };
            let still = m.inst(v).args.iter().all(|&a| match m.inst(a).place {
                Place::Block(d) => !inside[d.at()] || out[a.at()],
                Place::Nowhere => false,
                _ => true,
            });
            if still {
                out[v.at()] = true;
                goes[v.at()] = cost >= DEAR;
                could.push(v);
            }
        }
    }
    for &v in could.iter().rev() {
        if goes[v.at()] {
            for &a in m.inst(v).args.iter() {
                goes[a.at()] |= out[a.at()];
            }
        }
    }
    let go: Vec<Value> = could.into_iter().filter(|v| goes[v.at()]).collect();
    if go.is_empty() {
        return false;
    }
    for &b in &here.blocks {
        m.block_mut(b).insts.retain(|v| !goes[v.at()]);
    }
    for v in go {
        m.append(before, v);
    }
    true
}
