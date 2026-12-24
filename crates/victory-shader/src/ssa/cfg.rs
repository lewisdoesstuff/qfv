//! What the passes ask about a program's control flow: order, dominance, loops.
//!
//! Made anew after a pass that changes blocks; passes that only change instructions keep it.

use super::module::*;

/// Not a block of the program.
pub const NO: u32 = u32::MAX;

/// A dominator tree over some set of edges.
pub struct Tree {
    /// The immediate dominator, by block; the entry and unreached blocks have none.
    pub idom: Vec<Option<BlockId>>,
    /// Whether the entry leads there.
    pub reached: Vec<bool>,
    /// Reached blocks in reverse postorder.
    pub rpo: Vec<BlockId>,
    /// Entry and exit times of a walk down the tree.
    enter: Vec<u32>,
    leave: Vec<u32>,
}

impl Tree {
    /// The tree of the graph where `next(b)` lists where `b` leads, first block first.
    fn new(n: usize, entry: Option<BlockId>, next: impl Fn(BlockId) -> Vec<BlockId>) -> Tree {
        let mut reached = vec![false; n];
        let mut rpo: Vec<BlockId> = Vec::with_capacity(n);
        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        let (mut enter, mut leave) = (vec![NO; n], vec![0; n]);
        let Some(entry) = entry else {
            return Tree {
                idom,
                reached,
                rpo,
                enter,
                leave,
            };
        };
        let mut stack = vec![(entry, next(entry), 0)];
        reached[entry.at()] = true;
        while let Some((b, succ, k)) = stack.last_mut() {
            if let Some(&s) = succ.get(*k) {
                *k += 1;
                preds[s.at()].push(*b);
                if !std::mem::replace(&mut reached[s.at()], true) {
                    stack.push((s, next(s), 0));
                }
            } else {
                rpo.push(*b);
                stack.pop();
            }
        }
        rpo.reverse();
        let mut at = vec![NO; n];
        for (i, b) in rpo.iter().enumerate() {
            at[b.at()] = i as u32;
        }
        // Cooper, Harvey and Kennedy's iteration.
        idom[entry.at()] = Some(entry);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo[1..] {
                let mut new: Option<BlockId> = None;
                for &p in &preds[b.at()] {
                    if idom[p.at()].is_none() {
                        continue;
                    }
                    new = Some(match new {
                        None => p,
                        Some(mut a) => {
                            let mut c = p;
                            while a != c {
                                while at[a.at()] > at[c.at()] {
                                    a = idom[a.at()].expect("above a reached block");
                                }
                                while at[c.at()] > at[a.at()] {
                                    c = idom[c.at()].expect("above a reached block");
                                }
                            }
                            a
                        }
                    });
                }
                if idom[b.at()] != new {
                    idom[b.at()] = new;
                    changed = true;
                }
            }
        }
        idom[entry.at()] = None;
        let mut children = vec![Vec::new(); n];
        for &b in &rpo {
            if let Some(d) = idom[b.at()] {
                children[d.at()].push(b);
            }
        }
        let mut clock = 0;
        let mut stack = vec![(entry, 0usize)];
        enter[entry.at()] = 0;
        while let Some((b, k)) = stack.last_mut() {
            if let Some(&c) = children[b.at()].get(*k) {
                *k += 1;
                clock += 1;
                enter[c.at()] = clock;
                stack.push((c, 0));
            } else {
                leave[b.at()] = clock;
                stack.pop();
            }
        }
        Tree {
            idom,
            reached,
            rpo,
            enter,
            leave,
        }
    }

    /// Whether every way to `b` goes through `a` (also when they are the same block).
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (ea, eb) = (self.enter[a.at()], self.enter[b.at()]);
        ea != NO && eb != NO && ea <= eb && self.leave[b.at()] <= self.leave[a.at()]
    }
}

pub struct Cfg {
    /// Place of each block in [`Module::order`] ([`NO`] for a block not in it).
    pub at: Vec<u32>,
    /// Dominance over the branches.
    pub tree: Tree,
    /// Dominance over the branches and, from each header, an edge to its merge block and
    /// continue target: SPIR-V's "structural" dominance, which its rules for constructs are
    /// written in. (Its order also has every block of a construct before the merge block.)
    pub frame: Tree,
    pub loops: Vec<Loop>,
    /// The innermost loop of each block, as a place in `loops`.
    pub loop_of: Vec<Option<u32>>,
}

/// A structured loop.
pub struct Loop {
    pub header: BlockId,
    pub merge: BlockId,
    pub next: BlockId,
    /// The loop around it.
    pub outer: Option<u32>,
    /// Its blocks: those the header dominates and the merge does not, in program order.
    pub blocks: Vec<BlockId>,
}

impl Cfg {
    pub fn new(m: &Module) -> Cfg {
        let n = m.blocks.len();
        let mut at = vec![NO; n];
        for (i, b) in m.order.iter().enumerate() {
            at[b.at()] = i as u32;
        }
        let entry = m.order.first().copied();
        let tree = Tree::new(n, entry, |b| m.block(b).term.successors().to_vec());
        let frame = Tree::new(n, entry, |b| {
            // (what is met first comes last in the order)
            let mut to = Vec::with_capacity(4);
            match m.block(b).merge {
                Merge::None => {}
                Merge::Selection { merge, .. } => to.push(merge),
                Merge::Loop { merge, next, .. } => to.extend([merge, next]),
            }
            for &s in m.block(b).term.successors().iter() {
                if !to.contains(&s) {
                    to.push(s);
                }
            }
            to
        });
        let mut cfg = Cfg {
            at,
            tree,
            frame,
            loops: Vec::new(),
            loop_of: vec![None; n],
        };
        cfg.find_loops(m);
        cfg
    }

    fn find_loops(&mut self, m: &Module) {
        for &h in &self.frame.rpo {
            let Merge::Loop { merge, next, .. } = m.block(h).merge else {
                continue;
            };
            // (an outer loop's header is met before an inner one's)
            let id = self.loops.len() as u32;
            let outer = self.loop_of[h.at()];
            let blocks: Vec<BlockId> = m
                .order
                .iter()
                .copied()
                .filter(|&b| self.frame.dominates(h, b) && !self.frame.dominates(merge, b))
                .collect();
            for b in &blocks {
                self.loop_of[b.at()] = Some(id);
            }
            self.loops.push(Loop {
                header: h,
                merge,
                next,
                outer,
                blocks,
            });
        }
    }

    /// Whether the entry leads to `b`.
    pub fn reached(&self, b: BlockId) -> bool {
        self.tree.reached[b.at()]
    }

    /// Whether every way to `b` goes through `a` (also when they are the same block).
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        self.tree.dominates(a, b)
    }

    /// Whether `b` is in loop `l` (or in a loop inside it).
    pub fn in_loop(&self, b: BlockId, l: u32) -> bool {
        let mut at = self.loop_of[b.at()];
        while let Some(k) = at {
            if k == l {
                return true;
            }
            at = self.loops[k as usize].outer;
        }
        false
    }

    /// How many loops `b` is in.
    pub fn depth(&self, b: BlockId) -> u32 {
        let (mut n, mut at) = (0, self.loop_of[b.at()]);
        while let Some(k) = at {
            n += 1;
            at = self.loops[k as usize].outer;
        }
        n
    }
}

/// The block `to` has as its only way in: what its branch decided holds in every block `to`
/// dominates.
pub fn only_way(m: &Module, to: BlockId) -> Option<BlockId> {
    match m.block(to).preds[..] {
        [p] => Some(p),
        _ => None,
    }
}

/// How often each value is read (by instructions, joins and branches of the program).
pub fn uses(m: &Module) -> Vec<u32> {
    let mut n = vec![0u32; m.insts.len()];
    for v in m.placed() {
        for a in m.inst(v).args.iter() {
            n[a.at()] += 1;
        }
    }
    for b in &m.order {
        if let Some(c) = m.block(*b).term.cond() {
            n[c.at()] += 1;
        }
    }
    n
}
