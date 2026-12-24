//! What the structurizer checks before it hands a graph on: SSA dominance, and SPIR-V's structure rules.

use super::*;

impl Work {
    // ---- SSA bookkeeping ----

    pub(super) fn places(&self) -> Vec<Option<(usize, usize)>> {
        let mut at = vec![None; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                at[p as usize] = Some((b, 0));
            }
            for (k, &i) in blk.body.iter().enumerate() {
                at[i as usize] = Some((b, k + 1));
            }
        }
        at
    }

    /// `(user, def)` pairs whose use is not dominated by the definition. The
    /// user is the instruction index, or `0x8000_0000 | block` for a branch.
    pub(super) fn ssa_violations(&self, an: &An) -> HashSet<(u32, u32)> {
        let place = self.places();
        let mut out: HashSet<(u32, u32)> = HashSet::new();
        let mut chk = |user: u32, v: V, ub: usize, upos: Option<usize>| {
            if let V::Inst(d) = v {
                let bad = match place.get(d as usize).copied().flatten() {
                    None => true,
                    Some((db, dp)) => {
                        if db == ub {
                            upos.is_some_and(|up| dp >= up)
                        } else {
                            !an.dom(db, ub)
                        }
                    }
                };
                if bad {
                    out.insert((user, d));
                }
            }
        };
        for &b in &an.rpo {
            let blk = &self.blocks[b];
            for &p in &blk.phis {
                if let Op::Phi(ents) = &self.insts[p as usize].op {
                    for &(v, pb) in ents {
                        if an.reached[pb] {
                            chk(p, v, pb, None);
                        }
                    }
                }
            }
            for (k, &i) in blk.body.iter().enumerate() {
                for_each_use(&self.insts[i as usize].op, &mut |v| {
                    chk(i, v, b, Some(k + 1))
                });
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                chk(0x8000_0000 | b as u32, c, b, Some(usize::MAX));
            }
        }
        out
    }

    // ---- validation ----

    pub(super) fn validate(&self, order: &[usize]) -> Result<(), String> {
        let an = self.analyze();
        let n = an.n;
        self.check_reducible(&an)?;
        if order.first() != Some(&self.entry) {
            return Err("block order does not start at the entry".into());
        }
        let mut pos = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            pos[b] = i;
        }
        for &b in &an.rpo {
            if pos[b] == usize::MAX {
                return Err(format!("reachable block {b} missing from the block order"));
            }
        }
        for &u in &an.rpo {
            for &z in succs(self.blocks[u].term).as_slice() {
                if !an.dom(z, u) && pos[u] >= pos[z] {
                    return Err(format!(
                        "forward edge {u} -> {z} goes backwards in the block order"
                    ));
                }
            }
        }

        // phi / predecessor agreement
        for &b in &an.rpo {
            if self.blocks[b].phis.is_empty() {
                continue;
            }
            let want: HashSet<usize> = an.preds[b].iter().copied().collect();
            for &p in &self.blocks[b].phis {
                let have: HashSet<usize> = self
                    .phi_entries(p)
                    .into_iter()
                    .map(|(_, pb)| pb)
                    .filter(|&pb| an.reached[pb])
                    .collect();
                if have != want {
                    return Err(format!(
                        "phi {p} in block {b} disagrees with the predecessors {want:?}"
                    ));
                }
            }
        }

        // merge blocks and continue blocks are all different
        let mut taken: HashSet<usize> = HashSet::new();
        for li in &self.loops {
            if !taken.insert(li.merge) {
                return Err(format!("block {} is a merge block twice", li.merge));
            }
        }
        for &t in self.sel.values() {
            if !taken.insert(t) {
                return Err(format!("block {t} is a merge block twice"));
            }
        }
        for li in &self.loops {
            if taken.contains(&li.cont) || li.cont == li.header {
                return Err(format!(
                    "continue block {} of loop {} is not unique",
                    li.cont, li.header
                ));
            }
            taken.insert(li.cont);
        }

        // loops
        for li in &self.loops {
            let (h, m, c) = (li.header, li.merge, li.cont);
            if !an.reached[h] {
                continue;
            }
            let cont_ok = match self.blocks[c].term {
                Some(Term::Br(t)) => t == h,
                Some(Term::CondBr(_, a, b)) => (a == h && b == m) || (b == h && a == m),
                _ => false,
            };
            if !cont_ok {
                return Err(format!(
                    "continue block {c} of loop {h} must branch to the header (or to the header and the merge)"
                ));
            }
            let back: Vec<usize> = an.preds[h]
                .iter()
                .copied()
                .filter(|&p| an.dom(h, p))
                .collect();
            if back != [c] {
                return Err(format!(
                    "loop {h} has back-edges from {back:?}, want only {c}"
                ));
            }
            if let Some(Term::CondBr(_, a, b)) = self.blocks[h].term {
                if a != m && b != m {
                    return Err(format!(
                        "loop header {h} branches conditionally without its merge"
                    ));
                }
            }
            let in_c = self.construct_of(&an, li);
            if !in_c[c] {
                return Err(format!("continue block {c} is outside loop {h}"));
            }
            for b in 0..n {
                if !in_c[b] {
                    continue;
                }
                for &z in succs(self.blocks[b].term).as_slice() {
                    if !in_c[z] && z != m {
                        return Err(format!(
                            "loop {h}: block {b} exits to {z}, not to the merge {m}"
                        ));
                    }
                }
                if an.reached[m] && pos[m] <= pos[b] {
                    return Err(format!("loop {h}: merge {m} is laid out before block {b}"));
                }
            }
            if an.reached[m] {
                for &p in &an.preds[m] {
                    if !in_c[p] {
                        return Err(format!(
                            "loop {h}: merge {m} has a predecessor {p} outside the loop"
                        ));
                    }
                }
            }
        }

        // selections
        for &b in &an.rpo {
            if let Some(Term::CondBr(..)) = self.blocks[b].term {
                if !self.sel.contains_key(&b) && !self.is_loop_cond(b) && !self.is_cont_cond(b) {
                    return Err(format!("conditional branch in block {b} has no merge"));
                }
            }
        }
        for (&s, &t) in &self.sel {
            if !an.reached[s] {
                continue;
            }
            if !matches!(self.blocks[s].term, Some(Term::CondBr(..))) {
                return Err(format!(
                    "selection header {s} does not end in a conditional branch"
                ));
            }
            if self.loops.iter().any(|l| l.header == s) {
                return Err(format!("block {s} is a loop header and a selection header"));
            }
            let lc = self.loop_ctx(&an, s);
            let in_s: Vec<bool> = (0..n)
                .map(|b| {
                    an.reached[b]
                        && an.dom(s, b)
                        && lc.as_ref().is_none_or(|l| l.in_c[b] && b != l.cont)
                        && !(an.reached[t] && an.dom(t, b))
                })
                .collect();
            for b in 0..n {
                if !in_s[b] {
                    continue;
                }
                if b != s {
                    for &p in &an.preds[b] {
                        if !in_s[p] {
                            return Err(format!(
                                "selection {s}: block {b} is entered from {p} outside the construct"
                            ));
                        }
                    }
                }
                for &z in succs(self.blocks[b].term).as_slice() {
                    if in_s[z] {
                        continue;
                    }
                    let ok = z == t || lc.as_ref().is_some_and(|l| z == l.merge || z == l.cont);
                    if !ok {
                        return Err(format!(
                            "unstructured selection exit {b} -> {z} from header {s}"
                        ));
                    }
                }
                if an.reached[t] && pos[t] <= pos[b] {
                    return Err(format!(
                        "selection {s}: merge {t} is laid out before block {b}"
                    ));
                }
            }
        }
        Ok(())
    }
}
