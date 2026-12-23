//! Selections given one merge each: small tails copied, joins several branches share laddered, and
//! a funnel where the exits are too many for either.

use super::*;

/// Tail duplication: at most this many blocks / instructions per copy.
const MAX_TAIL_BLOCKS: usize = 8;
const MAX_TAIL_INSTS: usize = 16;
/// Funnels per shader; every funnel strictly moves the dispatch downwards,
/// the bound only guards against pathological graphs.
const MAX_FUNNELS: usize = 32;

impl Work {
    // ---- selections ----

    pub(super) fn construct_of(&self, an: &An, li: &LoopInfo) -> Vec<bool> {
        (0..an.n)
            .map(|b| {
                an.reached[b]
                    && an.dom(li.header, b)
                    && !(an.reached[li.merge] && an.dom(li.merge, b))
            })
            .collect()
    }

    /// The innermost loop construct that holds `s` (other than as its header).
    pub(super) fn loop_ctx(&self, an: &An, s: usize) -> Option<LoopCtx> {
        let mut best: Option<&LoopInfo> = None;
        for li in &self.loops {
            if li.header == s || !an.reached[li.header] {
                continue;
            }
            let inside = an.dom(li.header, s) && !(an.reached[li.merge] && an.dom(li.merge, s));
            // Nested loops have strictly nested regions, so the smaller one is the inner.
            if inside && best.is_none_or(|b| li.region.len() < b.region.len()) {
                best = Some(li);
            }
        }
        best.map(|li| LoopCtx {
            merge: li.merge,
            cont: li.cont,
            in_c: self.construct_of(an, li),
        })
    }

    /// Whether everything reachable from arm `x` inside the region stays in
    /// `x`'s dominance region and only returns / breaks / continues from it.
    fn is_terminal(&self, an: &An, x: usize, r: &[bool], legal: &dyn Fn(usize) -> bool) -> bool {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut st = vec![x];
        seen.insert(x);
        while let Some(b) = st.pop() {
            for &z in succs(self.blocks[b].term).as_slice() {
                if r[z] {
                    if !an.dom(x, z) {
                        return false;
                    }
                    if seen.insert(z) {
                        st.push(z);
                    }
                } else if !legal(z) {
                    return false;
                }
            }
        }
        true
    }

    /// Gives selection header `s` its merge block. Returns the new `CondBr`
    /// blocks (tail copies, funnel dispatch) that need a merge as well.
    pub(super) fn structurize_selection(&mut self, s: usize) -> Result<Vec<usize>, String> {
        let an = self.analyze();
        if !an.reached[s] || self.sel.contains_key(&s) {
            return Ok(Vec::new());
        }
        let lc = self.loop_ctx(&an, s);
        let lcs = lc.as_ref().map(|l| (l.merge, l.cont));
        let n = an.n;
        // The region: what the selection owns. The loop's continue block is
        // never part of it (an edge to it is a `continue`, even when this
        // header dominates it).
        let cont = lc.as_ref().map(|l| l.cont);
        let r: Vec<bool> = (0..n)
            .map(|b| {
                an.reached[b]
                    && an.dom(s, b)
                    && Some(b) != cont
                    && lc.as_ref().is_none_or(|l| l.in_c[b])
            })
            .collect();
        let legal = |z: usize| lc.as_ref().is_some_and(|l| z == l.merge || z == l.cont);

        // Edges that leave the region and are not break / continue.
        let mut escapes: Vec<(usize, usize)> = Vec::new();
        for &u in &an.rpo {
            if !r[u] {
                continue;
            }
            for &z in succs(self.blocks[u].term).as_slice() {
                if !r[z] && !legal(z) {
                    escapes.push((u, z));
                }
            }
        }

        // The join: the last dominator-tree child with >= 2 forward preds.
        let fwd = |c: usize| an.preds[c].iter().filter(|&&p| !an.dom(c, p)).count();
        let mut jc: Vec<usize> = an.kids[s]
            .iter()
            .copied()
            .filter(|&c| r[c] && fwd(c) >= 2)
            .collect();
        jc.sort_by_key(|&c| an.rpo_num[c]);
        if self.ladder_mode {
            let mut zs: Vec<usize> = Vec::new();
            for &(_, z) in &escapes {
                if !zs.contains(&z) {
                    zs.push(z);
                }
            }
            // Several joins, or an exit next to a join: the cases the plain
            // merge below can't express.
            let multi =
                jc.len() >= 2 || (jc.len() == 1 && escapes.iter().any(|&(u, _)| !an.dom(jc[0], u)));
            if multi && zs.len() <= 1 {
                if let Some(t) = self.ladder(&an, s, &r, &jc, &zs) {
                    self.sel.insert(s, t);
                    return Ok(Vec::new());
                }
            }
        }
        let mut j = jc.last().copied();
        if j.is_none() {
            let arms: Vec<usize> = succs(self.blocks[s].term)
                .as_slice()
                .iter()
                .copied()
                .filter(|&z| r[z])
                .collect();
            let nonterm: Vec<usize> = arms
                .into_iter()
                .filter(|&x| !self.is_terminal(&an, x, &r, &legal))
                .collect();
            // The continuing arm is the merge point only when every escape
            // starts inside it; otherwise the escapes get a trampoline.
            if nonterm.len() == 1 && escapes.iter().all(|&(u, _)| an.dom(nonterm[0], u)) {
                j = Some(nonterm[0]);
            }
        }

        let t = match j {
            Some(j) => {
                if self.loops.iter().any(|l| l.merge == j || l.cont == j) {
                    return Err(format!(
                        "selection join {j} of header {s} is a loop merge or continue block"
                    ));
                }
                if let Some(&(u, z)) = escapes.iter().find(|(u, _)| !an.dom(j, *u)) {
                    if let Some(h) = self.dup_tails(&r, &escapes, lcs) {
                        return self.restructure(s, h);
                    }
                    return Err(format!(
                        "unstructured selection exit {u} -> {z} from header {s}"
                    ));
                }
                let ps: Vec<usize> = an.preds[j]
                    .iter()
                    .copied()
                    .filter(|&p| !an.dom(j, p))
                    .collect();
                if j != s && !self.is_taken(j) && ps.iter().all(|&p| r[p]) {
                    j
                } else {
                    self.interpose(&ps, j)
                }
            }
            None => {
                let mut zs: Vec<usize> = Vec::new();
                for &(_, z) in &escapes {
                    if !zs.contains(&z) {
                        zs.push(z);
                    }
                }
                match zs.len() {
                    0 => {
                        let t = self.new_block(None);
                        self.unreachable_merges.push(t);
                        t
                    }
                    1 => {
                        let mut us: Vec<usize> = Vec::new();
                        for &(u, _) in &escapes {
                            if !us.contains(&u) {
                                us.push(u);
                            }
                        }
                        self.interpose(&us, zs[0])
                    }
                    _ => {
                        if let Some(h) = self.dup_tails(&r, &escapes, lcs) {
                            return self.restructure(s, h);
                        }
                        if let Some(h) = self.funnel(&an, &zs)? {
                            return self.restructure(s, h);
                        }
                        return Err(format!(
                            "unstructured selection at header {s}: exits to blocks {zs:?}"
                        ));
                    }
                }
            }
        };
        self.sel.insert(s, t);
        Ok(Vec::new())
    }

    /// Runs `structurize_selection(s)` again after a rewrite and adds the new
    /// headers `first` to its result.
    fn restructure(&mut self, s: usize, mut first: Vec<usize>) -> Result<Vec<usize>, String> {
        let mut more = self.structurize_selection(s)?;
        first.append(&mut more);
        Ok(first)
    }

    /// Blocks whose role is fixed (entry, loop header / merge / continue,
    /// selection header / merge, unreachable merge): never copied, never
    /// funnelled.
    fn is_taken(&self, b: usize) -> bool {
        b == self.entry
            || self.sel.contains_key(&b)
            || self.sel.values().any(|&t| t == b)
            || self.unreachable_merges.contains(&b)
            || self
                .loops
                .iter()
                .any(|l| l.header == b || l.merge == b || l.cont == b)
    }

    // ---- multi-exit selections: tail duplication ----

    /// The blocks reachable from `z`, stopping at the loop's break / continue
    /// targets, when they form a small acyclic tail that only ends in `ret` or
    /// in those targets and holds no block with a fixed role.
    fn tail_closure(
        &self,
        r: &[bool],
        z: usize,
        lcs: Option<(usize, usize)>,
    ) -> Option<Vec<usize>> {
        let legal = |x: usize| lcs.is_some_and(|(m, c)| x == m || x == c);
        let mut set: Vec<usize> = vec![z];
        let mut i = 0;
        while i < set.len() {
            let b = set[i];
            i += 1;
            if self.is_taken(b) || r.get(b).copied().unwrap_or(false) {
                return None;
            }
            for &x in succs(self.blocks[b].term).as_slice() {
                if legal(x) || set.contains(&x) {
                    continue;
                }
                set.push(x);
                if set.len() > MAX_TAIL_BLOCKS {
                    return None;
                }
            }
        }
        let insts: usize = set
            .iter()
            .map(|&b| self.blocks[b].phis.len() + self.blocks[b].body.len())
            .sum();
        if insts > MAX_TAIL_INSTS {
            return None;
        }
        // Acyclic: peel blocks without remaining in-tail predecessors.
        let mut indeg: HashMap<usize, usize> = HashMap::new();
        for &b in &set {
            for &x in succs(self.blocks[b].term).as_slice() {
                if set.contains(&x) {
                    *indeg.entry(x).or_insert(0) += 1;
                }
            }
        }
        let mut ready: Vec<usize> = set
            .iter()
            .copied()
            .filter(|b| !indeg.contains_key(b))
            .collect();
        let mut peeled = 0usize;
        while let Some(b) = ready.pop() {
            peeled += 1;
            for &x in succs(self.blocks[b].term).as_slice() {
                if let Some(d) = indeg.get_mut(&x) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push(x);
                    }
                }
            }
        }
        if peeled != set.len() {
            return None;
        }
        Some(set)
    }

    /// Whether every value defined in the tail is only used inside it (or by
    /// the phis of its break / continue targets, which get an entry per copy).
    fn tail_is_local(&self, tail: &[usize]) -> bool {
        let mut defs: HashSet<u32> = HashSet::new();
        for &b in tail {
            defs.extend(self.blocks[b].phis.iter().copied());
            defs.extend(self.blocks[b].body.iter().copied());
        }
        if defs.is_empty() {
            return true;
        }
        for b in 0..self.blocks.len() {
            if tail.contains(&b) {
                continue;
            }
            for &p in &self.blocks[b].phis {
                if let Op::Phi(ents) = &self.insts[p as usize].op {
                    for &(v, pb) in ents {
                        if let V::Inst(d) = v {
                            if defs.contains(&d) && !tail.contains(&pb) {
                                return false;
                            }
                        }
                    }
                }
            }
            let mut bad = false;
            for &i in &self.blocks[b].body {
                for_each_use(&self.insts[i as usize].op, &mut |v| {
                    if let V::Inst(d) = v {
                        bad |= defs.contains(&d);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(d), _, _)) = self.blocks[b].term {
                bad |= defs.contains(&d);
            }
            if bad {
                return false;
            }
        }
        true
    }

    /// Option 1: for every escape target with a small terminal tail, one copy
    /// of the tail per escaping source `u` (so the copy is dominated by the
    /// selection header). `None` when nothing was copied; otherwise the new
    /// `CondBr` blocks.
    fn dup_tails(
        &mut self,
        r: &[bool],
        escapes: &[(usize, usize)],
        lcs: Option<(usize, usize)>,
    ) -> Option<Vec<usize>> {
        let mut targets: Vec<usize> = Vec::new();
        for &(_, z) in escapes {
            if !targets.contains(&z) {
                targets.push(z);
            }
        }
        let mut headers: Vec<usize> = Vec::new();
        let mut any = false;
        for z in targets {
            let Some(tail) = self.tail_closure(r, z, lcs) else {
                continue;
            };
            if !self.tail_is_local(&tail) {
                continue;
            }
            let mut us: Vec<usize> = Vec::new();
            for &(u, zz) in escapes {
                if zz == z && !us.contains(&u) {
                    us.push(u);
                }
            }
            for u in us {
                self.clone_tail(&tail, z, u, &mut headers);
                any = true;
            }
        }
        any.then_some(headers)
    }

    /// Copies `tail` (rooted at `z`) once and sends the edge `u -> z` to the
    /// copy. Phis of the root keep only the entry for `u`; the targets the tail
    /// leaves to (break / continue) get a phi entry for each copied block.
    fn clone_tail(&mut self, tail: &[usize], z: usize, u: usize, headers: &mut Vec<usize>) {
        let mut bmap: HashMap<usize, usize> = HashMap::new();
        for &w in tail {
            let nb = self.new_block(None);
            bmap.insert(w, nb);
        }
        let mut vmap: HashMap<u32, u32> = HashMap::new();
        let mut fresh: Vec<(u32, usize)> = Vec::new();
        for &w in tail {
            let nb = bmap[&w];
            for ph in self.blocks[w].phis.clone() {
                let Inst { ty, op } = self.insts[ph as usize].clone();
                let ni = self.insts.len() as u32;
                self.insts.push(Inst { ty, op });
                self.blocks[nb].phis.push(ni);
                vmap.insert(ph, ni);
                fresh.push((ni, w));
                self.clones.push((ni, ph));
            }
            for i in self.blocks[w].body.clone() {
                let Inst { ty, op } = self.insts[i as usize].clone();
                let ni = self.insts.len() as u32;
                self.insts.push(Inst { ty, op });
                self.blocks[nb].body.push(ni);
                vmap.insert(i, ni);
                fresh.push((ni, w));
                self.clones.push((ni, i));
            }
        }
        let mapv = |vmap: &HashMap<u32, u32>, v: V| -> V {
            match v {
                V::Inst(d) => vmap.get(&d).map_or(v, |&n| V::Inst(n)),
                _ => v,
            }
        };
        for (ni, w) in fresh {
            let mut op = self.insts[ni as usize].op.clone();
            match &mut op {
                Op::Phi(ents) => {
                    let old = std::mem::take(ents);
                    for (v, pb) in old {
                        if w == z {
                            if pb == u {
                                ents.push((mapv(&vmap, v), u));
                            }
                        } else if let Some(&nb) = bmap.get(&pb) {
                            ents.push((mapv(&vmap, v), nb));
                        }
                    }
                }
                _ => map_operands(&mut op, &mut |v| mapv(&vmap, v)),
            }
            self.insts[ni as usize].op = op;
        }
        for &w in tail {
            let nb = bmap[&w];
            let mapb = |x: usize| bmap.get(&x).copied().unwrap_or(x);
            let term = match self.blocks[w].term {
                Some(Term::Br(t)) => Some(Term::Br(mapb(t))),
                Some(Term::CondBr(c, t, f)) => {
                    headers.push(nb);
                    Some(Term::CondBr(mapv(&vmap, c), mapb(t), mapb(f)))
                }
                other => other,
            };
            self.blocks[nb].term = term;
            // The break / continue targets gain the copy as a predecessor.
            for x in succs(self.blocks[w].term).as_slice().to_vec() {
                if bmap.contains_key(&x) {
                    continue;
                }
                for p in self.blocks[x].phis.clone() {
                    let mut ents = self.phi_entries(p);
                    if let Some(&(v, _)) = ents.iter().find(|(_, pb)| *pb == w) {
                        ents.push((mapv(&vmap, v), nb));
                        self.set_phi_entries(p, ents);
                    }
                }
            }
        }
        let nz = bmap[&z];
        self.set_succ(u, z, nz);
        for p in self.blocks[z].phis.clone() {
            let kept: Vec<(V, usize)> = self
                .phi_entries(p)
                .into_iter()
                .filter(|(_, pb)| *pb != u)
                .collect();
            self.set_phi_entries(p, kept);
        }
    }

    // ---- multi-join selections: the ladder ----

    /// Gives selection header `s` one merge block `T` when its arms leave
    /// through several join blocks `x_0 .. x_{n-1}` (the children of `s` in the
    /// dominator tree that two arms enter) and at most one outside target `z`
    /// (the last rung). The edges into the rungs are routed through a ladder
    ///
    /// ```text
    /// B0: sel = phi(..); if sel == 0 { x_0 .. } -> B1
    /// B1: sel = phi(B0: sel, tails of x_0: j); if sel == 1 { x_1 .. } -> B2
    /// ..
    /// B_{n}: -> T -> x_n
    /// ```
    ///
    /// Every edge into a rung `x_i` from outside the construct of an earlier
    /// rung goes to `B0` with selector `i`; an edge from the tail of rung `x_j`
    /// goes to `B_{j+1}`. Each guard `B_m` is an ordinary selection whose merge
    /// is `B_{m+1}`, and every arm of `s` now leaves through `B0` only, so the
    /// selections nested in the arms see a single outside target. Phis of the
    /// rungs are forwarded through the ladder, one phi per stage that gets new
    /// edges. No code is copied.
    ///
    /// `None` (nothing changed) when a join has a fixed role, is a loop
    /// header, or there is more than one outside target. Returns `T`.
    fn ladder(
        &mut self,
        an: &An,
        s: usize,
        r: &[bool],
        joins: &[usize],
        zs: &[usize],
    ) -> Option<usize> {
        if zs.len() > 1 {
            return None;
        }
        let mut xs: Vec<usize> = joins.to_vec();
        xs.sort_by_key(|&c| an.rpo_num[c]);
        let n_in = xs.len();
        xs.extend_from_slice(zs);
        let k = xs.len();
        if k < 2 || n_in == 0 {
            return None;
        }
        for (i, &x) in xs.iter().enumerate() {
            let fixed = x == self.entry
                || self.unreachable_merges.contains(&x)
                || self
                    .loops
                    .iter()
                    .any(|l| l.header == x || l.merge == x || l.cont == x);
            if !an.reached[x] || fixed || x == s {
                return None;
            }
            if i < n_in && an.preds[x].iter().any(|&p| an.dom(x, p)) {
                return None;
            }
        }

        // The edges to reroute: (source, rung, ladder block it goes to).
        let mut redirs: Vec<(usize, usize, usize)> = Vec::new();
        for (i, &x) in xs.iter().enumerate() {
            for &p in &an.preds[x] {
                if an.dom(x, p) || (i >= n_in && !r[p]) {
                    continue;
                }
                // The rungs are siblings in the dominator tree: at most one holds `p`.
                let mut d = 0;
                for j in 0..n_in.min(i) {
                    if an.dom(xs[j], p) {
                        d = j + 1;
                    }
                }
                redirs.push((p, i, d));
            }
        }
        if !redirs.iter().any(|&(_, _, d)| d == 0) {
            return None;
        }
        for &(p, i, _) in &redirs {
            for &ph in &self.blocks[xs[i]].phis {
                if !self.phi_entries(ph).iter().any(|e| e.1 == p) {
                    return None;
                }
            }
        }

        let phis_of: Vec<Vec<u32>> = xs.iter().map(|&x| self.blocks[x].phis.clone()).collect();
        let ents_of: Vec<Vec<Vec<(V, usize)>>> = phis_of
            .iter()
            .map(|ps| ps.iter().map(|&p| self.phi_entries(p)).collect())
            .collect();
        let mut gone: Vec<HashSet<usize>> = vec![HashSet::new(); k];
        let mut per_src: HashMap<usize, usize> = HashMap::new();
        for &(p, i, _) in &redirs {
            gone[i].insert(p);
            *per_src.entry(p).or_insert(0) += 1;
        }

        let i32t = self.ty_int(32);
        let i1t = self.ty_int(1);
        let bl: Vec<usize> = (0..k).map(|_| self.new_block(None)).collect();
        let t_s = self.new_block(Some(Term::Br(xs[k - 1])));

        // Reroute. A source with two such edges gets an edge block per edge.
        let mut inc: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); k];
        for &(p, i, d) in &redirs {
            let src = if per_src[&p] == 1 {
                self.set_succ(p, xs[i], bl[d]);
                p
            } else {
                let e = self.new_block(Some(Term::Br(bl[d])));
                self.set_succ(p, xs[i], e);
                e
            };
            inc[d].push((src, i, p));
        }

        let mut fv: Vec<Vec<Option<V>>> = phis_of.iter().map(|ps| vec![None; ps.len()]).collect();
        let mut sel_cur: Option<V> = None;
        for m in 0..k {
            let incs = inc[m].clone();
            if !incs.is_empty() {
                let mut ents: Vec<(V, usize)> = Vec::new();
                if m > 0 {
                    ents.push((sel_cur.unwrap(), bl[m - 1]));
                }
                for &(src, i, _) in &incs {
                    let kc = self.constant(i32t, Const::Int(i as i64));
                    ents.push((kc, src));
                }
                sel_cur = Some(self.new_phi(bl[m], i32t, ents));
            }
            for i in m..k {
                if !incs.iter().any(|&(_, ti, _)| ti == i) {
                    continue;
                }
                for q in 0..phis_of[i].len() {
                    let ty = self.insts[phis_of[i][q] as usize].ty;
                    let mut ents: Vec<(V, usize)> = Vec::new();
                    if m > 0 {
                        let prev = match fv[i][q] {
                            Some(v) => v,
                            None => self.undef(ty),
                        };
                        ents.push((prev, bl[m - 1]));
                    }
                    for &(src, ti, p) in &incs {
                        let v = if ti == i {
                            ents_of[i][q]
                                .iter()
                                .find(|e| e.1 == p)
                                .map(|e| e.0)
                                .unwrap()
                        } else {
                            self.undef(ty)
                        };
                        ents.push((v, src));
                    }
                    fv[i][q] = Some(self.new_phi(bl[m], ty, ents));
                }
            }
            if m + 1 < k {
                let kc = self.constant(i32t, Const::Int(m as i64));
                let c = self.push_inst(bl[m], i1t, Op::Cmp(pred::EQ, sel_cur.unwrap(), kc));
                self.blocks[bl[m]].term = Some(Term::CondBr(c, xs[m], bl[m + 1]));
            } else {
                self.blocks[bl[m]].term = Some(Term::Br(t_s));
            }
        }

        // Each rung is entered from its guard only (the last one from `T`).
        for i in 0..k {
            let from = if i + 1 == k { t_s } else { bl[i] };
            for q in 0..phis_of[i].len() {
                let ty = self.insts[phis_of[i][q] as usize].ty;
                let mut kept: Vec<(V, usize)> = ents_of[i][q]
                    .iter()
                    .copied()
                    .filter(|e| !gone[i].contains(&e.1))
                    .collect();
                let v = match fv[i][q] {
                    Some(v) => v,
                    None => self.undef(ty),
                };
                kept.push((v, from));
                self.set_phi_entries(phis_of[i][q], kept);
            }
        }
        for m in 0..k - 1 {
            self.sel.insert(bl[m], bl[m + 1]);
        }
        Some(t_s)
    }

    // ---- multi-exit selections: funnel ----

    fn back_edge_count(&self, an: &An) -> usize {
        an.rpo
            .iter()
            .map(|&u| {
                succs(self.blocks[u].term)
                    .as_slice()
                    .iter()
                    .filter(|&&z| an.dom(z, u))
                    .count()
            })
            .sum()
    }

    /// Option 2: sends every forward edge into the escape targets `zs` (from
    /// anywhere, not only from the selection) to one new block `F` that
    /// selects the target with a selector phi and a `CondBr` cascade (the same
    /// `build_exit_dispatch` a multi-exit loop uses). The targets are then
    /// entered only through the cascade, which is an ordinary selection, and
    /// the selection that had several exits has the single exit `F`.
    ///
    /// `Ok(None)` (everything rolled back) when a target has a fixed role, when
    /// the result would contain a new cycle, or when the dispatch can't be built.
    fn funnel(&mut self, an: &An, zs: &[usize]) -> Result<Option<Vec<usize>>, String> {
        if self.funnels >= MAX_FUNNELS || zs.len() < 2 {
            return Ok(None);
        }
        let mut targets: Vec<usize> = zs.to_vec();
        targets.sort_by_key(|&z| an.rpo_num[z]);
        targets.dedup();
        if targets.len() < 2 {
            return Ok(None);
        }
        for &z in &targets {
            if !an.reached[z] || self.is_taken(z) {
                return Ok(None);
            }
        }
        let mut exits: Vec<(usize, usize)> = Vec::new();
        for &z in &targets {
            for &p in &an.preds[z] {
                if !an.dom(z, p) {
                    exits.push((p, z));
                }
            }
        }
        if exits.len() < 2 {
            return Ok(None);
        }
        let before = self.back_edge_count(an);
        let snap = (
            self.blocks.clone(),
            self.insts.clone(),
            self.consts.clone(),
            self.types.clone(),
            self.const_ids.clone(),
        );
        let mut cascade: Vec<usize> = Vec::new();
        let built = self.build_exit_dispatch(&exits, &targets, &mut cascade);
        let good = match &built {
            Ok(_) => {
                let an2 = self.analyze();
                self.check_reducible(&an2).is_ok() && self.back_edge_count(&an2) == before
            }
            Err(_) => false,
        };
        let Ok(m) = built else {
            (
                self.blocks,
                self.insts,
                self.consts,
                self.types,
                self.const_ids,
            ) = snap;
            return Ok(None);
        };
        if !good {
            (
                self.blocks,
                self.insts,
                self.consts,
                self.types,
                self.const_ids,
            ) = snap;
            return Ok(None);
        }
        self.funnels += 1;
        let mut headers = vec![m];
        headers.extend(cascade);
        Ok(Some(headers))
    }
}
