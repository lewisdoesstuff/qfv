//! What the lowering of one console lane's turns (`emit::lower::turns`) asks of the module it
//! made: loops the driver should leave whole, blocks that ask other lanes, and whether every
//! value is made before it is read.

use super::{Module, Op, Term, V, for_each_operand, successors};

impl Module {
    /// Marks the loop whose header joins `phi`: its passes are to stay one piece of code (the
    /// driver would write a short loop out).
    pub(crate) fn whole_loop(&mut self, phi: V) {
        if let V::Inst(i) = phi {
            self.whole.insert(i);
        }
    }

    /// Whether `block` heads such a loop.
    pub(crate) fn is_whole_loop(&self, block: usize) -> bool {
        self.blocks[block]
            .phis
            .iter()
            .any(|p| self.whole.contains(p))
    }

    /// Whether an instruction of `block` reads other lanes or waits for them.
    pub(crate) fn asks_other_lanes(&self, block: usize) -> bool {
        self.blocks[block].body.iter().any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = &self.funcs[*f as usize].name;
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("wave") && !name.starts_with("waveGetLaneIndex")
                || name.starts_with("quad")
                || name.starts_with("barrier")
        })
    }

    pub(crate) fn next_blocks(&self, block: usize) -> Vec<usize> {
        successors(self.blocks[block].term).to_vec()
    }

    /// Whether every value the reached blocks read is made on every way to where it is read.
    pub(crate) fn values_precede_uses(&self) -> bool {
        if self.blocks.is_empty() {
            return true;
        }
        let tree = self.dominator_tree();
        // each block's number on a walk of the dominator tree, and the last below it
        let mut span = vec![None::<(u32, u32)>; self.blocks.len()];
        let mut clock = 0;
        let mut steps = vec![(0usize, false)];
        while let Some((b, done)) = steps.pop() {
            if done {
                if let Some(s) = &mut span[b] {
                    s.1 = clock;
                }
                continue;
            }
            clock += 1;
            span[b] = Some((clock, clock));
            steps.push((b, true));
            steps.extend(tree.children[b].iter().map(|&c| (c, false)));
        }
        let above = |a: usize, b: usize| match (span[a], span[b]) {
            (Some(a), Some(b)) => a.0 <= b.0 && b.0 <= a.1,
            _ => false,
        };
        // the block each value is made in, and its place there (a join's: before all)
        let mut made = vec![None::<(usize, usize)>; self.insts.len()];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                made[p as usize] = Some((b, 0));
            }
            for (k, &i) in self.blocks[b].body.iter().enumerate() {
                made[i as usize] = Some((b, k + 1));
            }
        }
        let known = |v: V, b: usize, place: usize| match v {
            V::Inst(i) => {
                made[i as usize].is_some_and(|(d, k)| if d == b { k < place } else { above(d, b) })
            }
            _ => true,
        };
        tree.order.iter().all(|&b| {
            let block = &self.blocks[b];
            block
                .phis
                .iter()
                .all(|&p| match &self.insts[p as usize].op {
                    Op::Phi(incoming) => incoming
                        .iter()
                        .all(|&(v, from)| span[from].is_none() || known(v, from, usize::MAX)),
                    _ => false,
                })
                && block.body.iter().enumerate().all(|(k, &i)| {
                    let mut ok = true;
                    for_each_operand(&self.insts[i as usize].op, |v| ok &= known(v, b, k + 1));
                    ok
                })
                && match block.term {
                    Some(Term::CondBr(c, ..)) => known(c, b, usize::MAX),
                    _ => true,
                }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;

    /// entry -> (left | right) -> join: a value of `left` read in `join` is not made on the way
    /// by `right`; joined there it is.
    #[test]
    fn a_value_of_one_side_does_not_precede_the_join() {
        for joined in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t]);
            let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let [e, left, right, join] = [(); 4].map(|()| m.new_block());
            let zero = m.i32(0);
            let x = m.call(e, input, vec![zero]);
            let c = m.cmp(e, pred::NE, x, zero);
            m.terminate(e, Term::CondBr(c, left, right));
            let one = m.i32(1);
            let l = m.bin(left, Bin::Add, x, one);
            m.terminate(left, Term::Br(join));
            m.terminate(right, Term::Br(join));
            let read = if joined {
                let p = m.phi(join, i32t);
                m.set_phi(p, vec![(l, left), (x, right)]);
                p
            } else {
                l
            };
            m.bin(join, Bin::Add, read, x);
            m.terminate(join, Term::Ret);
            assert_eq!(m.values_precede_uses(), joined);
        }
    }
}
