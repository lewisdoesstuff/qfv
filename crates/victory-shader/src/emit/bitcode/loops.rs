//! Which loops of a finished module ask other lanes something.

use super::{Module, Op, Term};

impl Module {
    /// Whether some loop has an operation over the lanes of the wave in it (their quad aside).
    pub(crate) fn loops_ask_other_lanes(&self) -> bool {
        let asks = |b: usize| {
            self.blocks[b].body.iter().any(|&i| {
                let name = |f: u32| self.funcs[f as usize].name.strip_prefix("dx.op.wave");
                matches!(self.insts[i as usize].op, Op::Call(f, _)
                    if name(f).is_some_and(|n| !n.starts_with("GetLane")))
            })
        };
        (0..self.blocks.len()).any(|b| asks(b) && self.comes_back(b))
    }

    /// Whether some way from block `b` leads to it again.
    fn comes_back(&self, b: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut work = vec![b];
        while let Some(at) = work.pop() {
            let next = match self.blocks[at].term {
                Some(Term::Br(t)) => [Some(t), None],
                Some(Term::CondBr(_, t, f)) => [Some(t), Some(f)],
                Some(Term::Ret) | None => [None, None],
            };
            for t in next.into_iter().flatten() {
                if t == b {
                    return true;
                }
                if !std::mem::replace(&mut seen[t], true) {
                    work.push(t);
                }
            }
        }
        false
    }
}
