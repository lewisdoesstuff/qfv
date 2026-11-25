//! Questions about a module's blocks, and the few edits of them that the
//! lowering makes after the fact (`lower/mesh_counts.rs`, `shader.rs`'s
//! pruning of root views): where each instruction sits, dominators, blocks
//! every thread runs exactly once, splitting a block, moving and cloning
//! instructions.

use super::{Module, Op, Term, V, for_each_operand, successors};

impl Module {
    /// Per instruction: the reached block that holds it and its place
    /// there, 0 for a phi and `n + 1` for the `n`th of the body (`None`:
    /// in no reached block).
    pub(crate) fn places(&self) -> Vec<Option<(usize, usize)>> {
        let mut at = vec![None; self.insts.len()];
        let reached = self.reached();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.phis {
                at[i as usize] = Some((b, 0));
            }
            for (n, &i) in blk.body.iter().enumerate() {
                at[i as usize] = Some((b, n + 1));
            }
        }
        at
    }

    /// Whether `v` is an instruction left in the body of a reached block.
    pub(crate) fn placed(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        let reached = self.reached();
        self.blocks
            .iter()
            .enumerate()
            .any(|(b, blk)| reached[b] && blk.body.contains(&i))
    }

    /// The number of instructions in block `b`'s body.
    pub(crate) fn body_len(&self, b: usize) -> usize {
        self.blocks[b].body.len()
    }

    /// The calls of `dx.op.<name>*` in reached blocks.
    pub(crate) fn calls_of(&self, name: &str) -> Vec<V> {
        let full = format!("dx.op.{name}");
        let reached = self.reached();
        let mut out = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, _) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name.starts_with(&full)
                {
                    out.push(V::Inst(i));
                }
            }
        }
        out
    }

    /// The reached blocks' immediate dominators (the entry its own;
    /// `usize::MAX` for blocks not reached).
    pub(crate) fn idoms(&self) -> Vec<usize> {
        let n = self.blocks.len();
        let mut post = Vec::new();
        let mut seen = vec![false; n];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(self.blocks[b].term).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        let mut number = vec![usize::MAX; n];
        for (k, &b) in post.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &post {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in post.iter().rev().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while number[x] < number[y] {
                                x = idom[x];
                            }
                            while number[y] < number[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        idom
    }

    /// Whether every thread that runs the function runs block `b` exactly
    /// once: every path from the entry to a return passes it, and no path
    /// from it comes back to it.
    pub(crate) fn runs_once(&self, b: usize) -> bool {
        let n = self.blocks.len();
        // Without `b`, no return is reached from the entry.
        if b != 0 {
            let mut seen = vec![false; n];
            let mut stack = vec![0usize];
            seen[0] = true;
            seen[b] = true;
            while let Some(x) = stack.pop() {
                let term = self.blocks[x].term;
                if matches!(term, Some(Term::Ret)) {
                    return false;
                }
                for &s in successors(term).iter() {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
        }
        // Nothing after `b` leads back to it.
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = successors(self.blocks[b].term).to_vec();
        while let Some(x) = stack.pop() {
            if x == b {
                return false;
            }
            if seen[x] {
                continue;
            }
            seen[x] = true;
            stack.extend(successors(self.blocks[x].term).iter());
        }
        true
    }

    /// Splits block `b` before the instruction at `at` in its body: a new
    /// block takes the instructions from there and `b`'s terminator (the
    /// joins after it name the new block), and `b` is left unterminated.
    /// Returns the new block.
    pub(crate) fn split_block(&mut self, b: usize, at: usize) -> usize {
        let j = self.new_block();
        let tail = self.blocks[b].body.split_off(at);
        let term = self.blocks[b].term.take();
        self.blocks[j].body = tail;
        self.blocks[j].term = term;
        for s in successors(term).iter().copied() {
            for &p in &self.blocks[s].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut() {
                        if x.1 == b {
                            x.1 = j;
                        }
                    }
                }
            }
        }
        j
    }

    /// Takes the instructions `vs` out of whatever bodies hold them.
    pub(crate) fn remove_insts(&mut self, vs: &[V]) {
        let ids: Vec<u32> = vs
            .iter()
            .filter_map(|v| match v {
                V::Inst(i) => Some(*i),
                _ => None,
            })
            .collect();
        for blk in &mut self.blocks {
            blk.body.retain(|i| !ids.contains(i));
        }
    }

    /// Whether [`Module::clone_into`] can compute `v` with what `ready`
    /// accepts.
    pub(crate) fn can_clone(&self, v: V, ready: &dyn Fn(u32) -> bool) -> bool {
        let V::Inst(i) = v else { return true };
        if ready(i) {
            return true;
        }
        let op = &self.insts[i as usize].op;
        if !matches!(
            op,
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)
        ) {
            return false;
        }
        let mut ops = Vec::new();
        for_each_operand(op, |x| ops.push(x));
        ops.into_iter().all(|x| self.can_clone(x, ready))
    }

    /// `v` computed again at the end of block `b`, cloning the
    /// instructions without an effect (arithmetic, casts, comparisons,
    /// selects) that `ready` does not accept, down to constants and
    /// instructions it does. `None` when some instruction on the way is
    /// neither (a phi, a call, a load).
    pub(crate) fn clone_into(&mut self, v: V, b: usize, ready: &dyn Fn(u32) -> bool) -> Option<V> {
        let V::Inst(i) = v else { return Some(v) };
        if ready(i) {
            return Some(v);
        }
        let inst = self.insts[i as usize].clone();
        if !matches!(
            inst.op,
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)
        ) {
            return None;
        }
        let mut ops = Vec::new();
        for_each_operand(&inst.op, |x| ops.push(x));
        let mut new = Vec::with_capacity(ops.len());
        for x in ops {
            new.push(self.clone_into(x, b, ready)?);
        }
        let op = match inst.op {
            Op::Bin(o, ..) => Op::Bin(o, new[0], new[1]),
            Op::Cast(o, _) => Op::Cast(o, new[0]),
            Op::Cmp(p, ..) => Op::Cmp(p, new[0], new[1]),
            Op::Select(..) => Op::Select(new[0], new[1], new[2]),
            _ => unreachable!(),
        };
        Some(self.push(b, inst.ty, op))
    }
}
