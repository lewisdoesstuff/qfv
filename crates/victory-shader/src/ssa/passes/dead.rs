//! Takes out what nothing needs: values nobody reads, stores to the invocation's own variables
//! nobody loads, and those variables.

use std::collections::HashMap;

use crate::ssa::cfg::Cfg;
use crate::ssa::module::*;
use crate::ssa::op::{Op, class};

/// The variable of the invocation's own that `ptr` leads into, whose stores only it can see.
fn own(m: &Module, ptr: Value) -> Option<Value> {
    let (c, _) = m.pointer(ptr)?;
    let v = m.base(ptr);
    (matches!(c, class::FUNCTION | class::PRIVATE) && m.op(v) == Op::Variable).then_some(v)
}

/// Runs the pass; whether it took anything out.
pub fn run(m: &mut Module, cfg: &Cfg) -> bool {
    let mut live = vec![false; m.insts.len()];
    let mut work: Vec<Value> = Vec::new();
    // Stores that count only if their variable is read.
    let mut stores: HashMap<Value, Vec<Value>> = HashMap::new();
    for &b in &m.order {
        if !cfg.reached(b) {
            continue;
        }
        let block = m.block(b);
        for &v in &block.insts {
            if m.droppable(v) {
                continue;
            }
            match (m.op(v) == Op::Store)
                .then(|| own(m, m.arg(v, 0)))
                .flatten()
            {
                Some(var) => stores.entry(var).or_default().push(v),
                None => work.push(v),
            }
        }
        work.extend(block.term.cond());
    }
    while let Some(v) = work.pop() {
        if std::mem::replace(&mut live[v.at()], true) {
            continue;
        }
        let i = m.inst(v);
        work.extend(i.args.iter().copied());
        // Anything but a store or a step on the way reads the variable.
        if i.op == Op::AccessChain {
            continue;
        }
        let reads = if i.op == Op::Store {
            &i.args[1..]
        } else {
            &i.args[..]
        };
        for &a in reads {
            if let Some(var) = own(m, a) {
                work.extend(stores.remove(&var).into_iter().flatten());
            }
        }
    }
    let mut changed = false;
    for k in 0..m.order.len() {
        let b = m.order[k];
        if !cfg.reached(b) {
            continue;
        }
        let block = &mut m.blocks[b.at()];
        for list in [&mut block.phis, &mut block.insts] {
            list.retain(|v| {
                let keep = live[v.at()];
                if !keep {
                    m.insts[v.at()].place = Place::Nowhere;
                    changed = true;
                }
                keep
            });
        }
    }
    m.locals.retain(|v| {
        if !live[v.at()] {
            m.insts[v.at()].place = Place::Nowhere;
        }
        live[v.at()]
    });
    changed
}
