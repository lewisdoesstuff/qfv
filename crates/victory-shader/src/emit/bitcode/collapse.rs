//! Wave 19C (`VICTORY_SHADER_W19C_OPT` bit `WATERFALL`): a waterfall self-loop whose work does
//! not change between its passes runs once.
//!
//! The console compiler wraps an access through a descriptor held per lane in a loop: read the
//! first active lane's dwords (`v_readfirstlane_b32`), compare them with the lane's own, let the
//! lanes that match take the result, and go round with the others. Where the translation has
//! already resolved the access to an index and operands that do not come from those
//! first-lane reads (the tracer's slot of the table entry), each pass computes the same result
//! for every lane; only which lanes keep it changes. The loop then costs its reads, compares
//! and branch, and is a wall the driver cannot schedule across (the world mesh shaders carry
//! 8-16 of them, each around one texture read).
//!
//! The loop qualifies only when all of these hold, which make it exact:
//! - one block `b` that branches to itself or to one exit, entered from one other block;
//! - nothing in it writes, waits or reads other lanes (no store, atomic, barrier, output,
//!   wave or quad operation) but `waveReadLaneFirst`, and every read of memory or a texture
//!   is one whose result is the lane's own for its operands (no implicit derivatives);
//! - what depends on the first-lane reads or on the loop's joins (the "varying" values) is
//!   plain arithmetic, compares and selects; the rest (the "fixed" values: the access and its
//!   operands) depends on neither, so it is the same in every pass;
//! - the loop goes round exactly while not every "match" compare holds, where a match compares
//!   a value made of first-lane reads with the same construction of the lane's own dwords
//!   (true for the first active lane, so each pass lets at least one lane out), apart from
//!   an iteration counter from 0 by 1 whose limit is at least 64 (never reached, a host wave
//!   having at most 64 lanes);
//! - a varying value read after the loop is a select that gives a fixed value when every
//!   match holds (the lane's result on its way out), and nothing reads the joins or the
//!   first-lane reads after it.
//!
//! Then a lane leaves in the pass where it matches, with that pass's fixed values, which are
//! those of the first pass; so the block runs once and the selects' readers take the fixed
//! value. (An idea of Luna's pure-waterfall collapse, VIctory-SandBar 789aab44, which allows
//! plain arithmetic only; this one is written anew and also lets a fixed read of a texture or
//! buffer through.)

use std::collections::{HashMap, HashSet};

use super::super::{Bin, Module, Op, Term, V, for_each_operand, pred, successors};
use super::Effect;

/// Reads whose result is a function of their operands and memory only (no derivatives of
/// neighbouring lanes): kept once in the collapsed loop.
fn lane_read(name: &str) -> bool {
    let name = name.strip_prefix("dx.op.").unwrap_or(name);
    [
        "sampleLevel.",
        "sampleGrad.",
        "sampleCmpLevelZero.",
        "sampleCmpLevel.",
        "textureLoad.",
        "textureGather.",
        "textureGatherCmp.",
        "bufferLoad.",
        "rawBufferLoad.",
        "cbufferLoad",
    ]
    .iter()
    .any(|p| name.starts_with(p))
}

/// A boolean as far as it is known.
fn and3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

fn or3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

struct Loop<'a> {
    m: &'a Module,
    /// The first-lane reads: result -> the lane's own value it read.
    firsts: HashMap<u32, V>,
    varying: HashSet<u32>,
    in_b: HashSet<u32>,
    /// Counter compares and their value while the loop runs (true: below the limit).
    counters: HashMap<u32, bool>,
}

impl Loop<'_> {
    fn fixed(&self, v: V) -> bool {
        !matches!(v, V::Inst(i) if self.varying.contains(&i))
    }

    /// Whether `a` (made of first-lane reads) is `own` built the same way from the lanes'
    /// own values.
    fn same_build(&self, a: V, own: V, depth: u32) -> bool {
        let V::Inst(i) = a else { return false };
        if let Some(&x) = self.firsts.get(&i) {
            return x == own;
        }
        if depth == 0 || !self.in_b.contains(&i) {
            return false;
        }
        let V::Inst(j) = own else { return false };
        let (x, y) = (&self.m.insts[i as usize], &self.m.insts[j as usize]);
        if x.ty != y.ty {
            return false;
        }
        let part = |p: V, q: V| {
            if self.fixed(p) {
                p == q
            } else {
                self.same_build(p, q, depth - 1)
            }
        };
        match (&x.op, &y.op) {
            (Op::Bin(o1, a1, b1), Op::Bin(o2, a2, b2)) => {
                o1 == o2 && part(*a1, *a2) && part(*b1, *b2)
            }
            (Op::Cast(o1, a1), Op::Cast(o2, a2)) => o1 == o2 && part(*a1, *a2),
            _ => false,
        }
    }

    /// Whether compare `i` is a match (first-lane value against the lane's own).
    fn is_match(&self, i: u32) -> bool {
        let Op::Cmp(pred::EQ, a, c) = self.m.insts[i as usize].op else {
            return false;
        };
        let firsty = |v: V| !self.fixed(v);
        (firsty(a) && self.fixed(c) && self.same_build(a, c, 8))
            || (firsty(c) && self.fixed(a) && self.same_build(c, a, 8))
    }

    /// The i1 `v` with the matches in `on` holding and the others not: `None` when it depends
    /// on anything else.
    fn eval(&self, v: V, on: &HashMap<u32, bool>, depth: u32) -> Option<bool> {
        if let Some((1, k)) = self.m.int_k(v) {
            return Some(k != 0);
        }
        let V::Inst(i) = v else { return None };
        if let Some(&x) = on.get(&i) {
            return Some(x);
        }
        if let Some(&x) = self.counters.get(&i) {
            return Some(x);
        }
        let depth = depth.checked_sub(1)?;
        if !self.in_b.contains(&i) || self.fixed(v) {
            return None;
        }
        let e = |x: V| self.eval(x, on, depth);
        match self.m.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => and3(e(a), e(b)),
            Op::Bin(Bin::Or, a, b) => or3(e(a), e(b)),
            Op::Bin(Bin::Xor, a, b) => Some(e(a)? != e(b)?),
            Op::Select(c, a, b) => match e(c) {
                Some(true) => e(a),
                Some(false) => e(b),
                None => {
                    let (x, y) = (e(a), e(b));
                    if x == y { x } else { None }
                }
            },
            _ => None,
        }
    }

    /// With every match holding, which side select `s` (on an i1 condition) takes.
    fn takes_when_matched(&self, c: V, on: &HashMap<u32, bool>) -> Option<bool> {
        self.eval(c, on, 16)
    }
}

impl Module {
    /// See the module's comment: collapses every qualifying waterfall self-loop. Whether any
    /// changed.
    pub(super) fn collapse_waterfalls(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if reached[b] {
                for &s in successors(blk.term).iter() {
                    preds[s].push(b);
                }
            }
        }
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            if let Some(plan) = self.waterfall_plan(b, &preds[b], &effects, &reached) {
                self.apply_collapse(b, plan);
                changed = true;
            }
        }
        changed
    }

    /// What collapsing loop `b` replaces (a value after the loop -> its fixed value), and the
    /// exit, if it qualifies.
    fn waterfall_plan(
        &self,
        b: usize,
        preds: &[usize],
        effects: &[Effect],
        reached: &[bool],
    ) -> Option<(usize, HashMap<u32, V>)> {
        let Some(Term::CondBr(cond, t, f)) = self.blocks[b].term else {
            return None;
        };
        let (round_on, exit) = match (t == b, f == b) {
            (true, false) => (true, f),
            (false, true) => (false, t),
            _ => return None,
        };
        let entry = match *preds {
            [p, q] if p == b && q != b => q,
            [p, q] if q == b && p != b => p,
            _ => return None,
        };
        let blk = &self.blocks[b];
        let mut l = Loop {
            m: self,
            firsts: HashMap::new(),
            varying: blk.phis.iter().copied().collect(),
            in_b: blk.phis.iter().chain(&blk.body).copied().collect(),
            counters: HashMap::new(),
        };
        // Each join: from the entry and from `b`.
        for &p in &blk.phis {
            let Op::Phi(inc) = &self.insts[p as usize].op else {
                return None;
            };
            if inc.len() != 2 || !inc.iter().any(|x| x.1 == entry) || !inc.iter().any(|x| x.1 == b)
            {
                return None;
            }
        }
        // Classify the body.
        for &i in &blk.body {
            let inst = &self.insts[i as usize];
            let mut reads_varying = false;
            for_each_operand(&inst.op, |v| {
                if !l.fixed(v) {
                    reads_varying = true;
                }
            });
            match &inst.op {
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => {
                    if reads_varying {
                        l.varying.insert(i);
                    }
                }
                Op::Call(func, args) => {
                    let fname = &self.funcs[*func as usize].name;
                    let first = fname == "dx.op.waveReadLaneFirst.i32"
                        && args.len() == 2
                        && self.int_k(args[0]).is_some_and(|(_, k)| k == 118);
                    if first {
                        if reads_varying {
                            return None;
                        }
                        l.firsts.insert(i, args[1]);
                        l.varying.insert(i);
                        continue;
                    }
                    let ok = match effects[*func as usize] {
                        Effect::Pure => true,
                        Effect::Reads => lane_read(fname),
                        Effect::Lanes | Effect::Writes => false,
                    };
                    if !ok || reads_varying {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        if l.firsts.is_empty() {
            return None;
        }
        // The iteration counters: a join from 0 that adds 1 each pass, compared below a
        // limit of at least 64.
        let mut counter_vals: HashSet<u32> = HashSet::new();
        for &p in &blk.phis {
            let Op::Phi(inc) = &self.insts[p as usize].op else {
                unreachable!()
            };
            let init = inc.iter().find(|x| x.1 == entry).map(|x| x.0)?;
            let next = inc.iter().find(|x| x.1 == b).map(|x| x.0)?;
            let V::Inst(n) = next else { continue };
            if self.int_k(init).is_some_and(|(_, k)| k == 0)
                && matches!(self.insts[n as usize].op,
                    Op::Bin(Bin::Add, x, one) if x == V::Inst(p) && self.int_k(one).is_some_and(|(_, k)| k == 1))
            {
                counter_vals.insert(p);
                counter_vals.insert(n);
            }
        }
        for &i in &blk.body {
            if let Op::Cmp(pr, x, k) = self.insts[i as usize].op
                && let V::Inst(xi) = x
                && counter_vals.contains(&xi)
                && let Some((bits, lim)) = self.int_k(k)
                && bits == 32
                && (64..=0x7FFF_FFFF).contains(&lim)
            {
                match pr {
                    pred::IULT | pred::SLT | pred::IULE | pred::SLE => {
                        l.counters.insert(i, true);
                    }
                    pred::IUGE | pred::SGE | pred::IUGT | pred::SGT => {
                        l.counters.insert(i, false);
                    }
                    _ => {}
                }
            }
        }
        // The matches.
        let matches: Vec<u32> = blk
            .body
            .iter()
            .copied()
            .filter(|&i| l.varying.contains(&i) && l.is_match(i))
            .collect();
        if matches.is_empty() || matches.len() > 6 {
            return None;
        }
        // Round again exactly while not every match holds.
        for bits in 0..1u32 << matches.len() {
            let on: HashMap<u32, bool> = matches
                .iter()
                .enumerate()
                .map(|(k, &i)| (i, bits >> k & 1 != 0))
                .collect();
            let all = bits == (1 << matches.len()) - 1;
            let c = l.eval(cond, &on, 32)?;
            let rounds = c == round_on;
            if rounds == all {
                return None;
            }
        }
        // What is read after the loop.
        let all_on: HashMap<u32, bool> = matches.iter().map(|&i| (i, true)).collect();
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut bad = false;
        let mut outside = |v: V, repl: &mut HashMap<u32, V>| {
            let V::Inst(i) = v else { return };
            if !l.in_b.contains(&i) || l.fixed(v) || repl.contains_key(&i) {
                return;
            }
            // A select between a fixed value and a join (or anything) that takes the fixed
            // one when every match holds.
            let fixed_side = match self.insts[i as usize].op {
                Op::Select(c, x, y) => match l.takes_when_matched(c, &all_on) {
                    Some(true) if l.fixed(x) => Some(x),
                    Some(false) if l.fixed(y) => Some(y),
                    _ => None,
                },
                _ => None,
            };
            match fixed_side {
                Some(x) => {
                    repl.insert(i, x);
                }
                None => bad = true,
            }
        };
        for (o, blk2) in self.blocks.iter().enumerate() {
            if o == b || !reached[o] {
                continue;
            }
            for &i in blk2.phis.iter().chain(&blk2.body) {
                for_each_operand(&self.insts[i as usize].op, |v| outside(v, &mut repl));
            }
            if let Some(Term::CondBr(c, ..)) = blk2.term {
                outside(c, &mut repl);
            }
        }
        if bad {
            return None;
        }
        Some((exit, repl))
    }

    fn apply_collapse(&mut self, b: usize, (exit, repl): (usize, HashMap<u32, V>)) {
        self.blocks[b].term = Some(Term::Br(exit));
        for k in 0..self.blocks[b].phis.len() {
            let p = self.blocks[b].phis[k];
            if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                inc.retain(|x| x.1 != b);
            }
        }
        let map = |v: V| match v {
            V::Inst(i) => repl.get(&i).copied().unwrap_or(v),
            _ => v,
        };
        for o in 0..self.blocks.len() {
            if o == b {
                continue;
            }
            let ids: Vec<u32> = self.blocks[o]
                .phis
                .iter()
                .chain(&self.blocks[o].body)
                .copied()
                .collect();
            for i in ids {
                super::map_operands(&mut self.insts[i as usize].op, map);
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[o].term {
                self.blocks[o].term = Some(Term::CondBr(map(c), t, f));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::super::super::{Attr, Bin, Cast, Module, Op, Term, V, pred};

    /// How the test loop is built (each a way to break one condition of the collapse).
    #[derive(Clone, Copy, Default)]
    struct Shape {
        /// The counter's limit (0: no counter).
        limit: u32,
        /// The read's index comes from the first-lane reads.
        index_from_first: bool,
        /// A store in the loop.
        store_in_loop: bool,
        /// The join itself (not the select) is read after the loop.
        join_after: bool,
        /// Compare the two dwords as one 64-bit value (the console's `v_cmp_eq_u64`).
        wide: bool,
    }

    /// `entry -> loop (self) -> exit`: the lane's two descriptor dwords are user inputs
    /// (`own0`, `own1`, a function of the lane); the loop reads them from the first lane,
    /// compares, reads a texture at a fixed index and coordinate, keeps it on a match and
    /// leaves; the exit stores the kept value. Returns the module and the block ids.
    fn build(s: Shape) -> (Module, [usize; 3]) {
        let mut m = Module::default();
        let (i32t, i64t, void) = (m.int(32), m.int(64), m.void());
        let f1 = m.func_ty(i32t, vec![i32t]);
        m.ptr(f1);
        let f2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f2);
        let f3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f3);
        let fs = m.func_ty(void, vec![i32t, i32t, i32t]);
        m.ptr(fs);
        let lane = m.function("dx.op.threadId.i32", f1, Some(Attr::ReadNone), false);
        let input = m.function("dx.op.loadInput.i32", f2, Some(Attr::ReadNone), false);
        let first = m.function(
            "dx.op.waveReadLaneFirst.i32",
            f2,
            Some(Attr::NoUnwind),
            false,
        );
        let read = m.function("dx.op.sampleLevel.i32", f3, Some(Attr::ReadOnly), false);
        let store = m.function("dx.op.bufferStore.i32", fs, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let (e, b, x) = (m.new_block(), m.new_block(), m.new_block());
        let k = |m: &mut Module, v: u32| m.i32(v);
        let c93 = k(&mut m, 93);
        let id = m.call(e, lane, vec![c93]);
        let (c0, c1) = (k(&mut m, 0), k(&mut m, 1));
        let own0 = m.call(e, input, vec![c0, id]);
        let own1 = m.call(e, input, vec![c1, id]);
        let coord = m.bin(e, Bin::Mul, id, c93);
        m.terminate(e, Term::Br(b));
        // the loop
        let counter = m.phi(b, i32t);
        let kept = m.phi(b, i32t);
        let c118 = k(&mut m, 118);
        let r0 = m.call(b, first, vec![c118, own0]);
        let r1 = m.call(b, first, vec![c118, own1]);
        let matched = if s.wide {
            let z = |m: &mut Module, v| m.cast(b, Cast::ZExt, v, i64t);
            let k32 = m.int_const(i64t, 32);
            let (a0, a1) = (z(&mut m, r0), z(&mut m, r1));
            let a1 = m.bin(b, Bin::Shl, a1, k32);
            let a = m.bin(b, Bin::Or, a0, a1);
            let (o0, o1) = (z(&mut m, own0), z(&mut m, own1));
            let o1 = m.bin(b, Bin::Shl, o1, k32);
            let o = m.bin(b, Bin::Or, o0, o1);
            m.cmp(b, pred::EQ, a, o)
        } else {
            let e0 = m.cmp(b, pred::EQ, r0, own0);
            let e1 = m.cmp(b, pred::EQ, own1, r1);
            m.bin(b, Bin::And, e0, e1)
        };
        let base = k(&mut m, 3840);
        let index = if s.index_from_first {
            m.bin(b, Bin::Add, r0, base)
        } else {
            m.bin(b, Bin::Add, own0, base)
        };
        let c62 = k(&mut m, 62);
        let texel = m.call(b, read, vec![c62, index, coord]);
        let next = m.select(b, matched, texel, kept);
        if s.store_in_loop {
            let c69 = k(&mut m, 69);
            m.call(b, store, vec![c69, id, texel]);
        }
        let t = m.bool(true);
        let not = m.bin(b, Bin::Xor, matched, t);
        let again = if s.limit != 0 {
            let n = m.bin(b, Bin::Add, counter, c1);
            let lim = k(&mut m, s.limit);
            let under = m.cmp(b, pred::IULT, n, lim);
            m.set_phi(counter, vec![(c0, e), (n, b)]);
            m.bin(b, Bin::And, not, under)
        } else {
            m.set_phi(counter, vec![(c0, e), (c0, b)]);
            not
        };
        let undef = m.undef(i32t);
        m.set_phi(kept, vec![(undef, e), (next, b)]);
        m.terminate(b, Term::CondBr(again, b, x));
        // the exit
        let c69 = k(&mut m, 69);
        let out = if s.join_after { kept } else { next };
        m.call(x, store, vec![c69, id, out]);
        m.terminate(x, Term::Ret);
        (m, [e, b, x])
    }

    fn hash(xs: &[u64]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &x in xs {
            h = (h ^ x).wrapping_mul(0x1000_0000_01b3);
        }
        h & 0xFFFF_FFFF
    }

    /// Runs the module's `entry -> loop -> exit` shape on `lanes` lanes, as a wave does (the
    /// first-lane read is the lowest active lane's), and returns each lane's stores. `own`
    /// gives lane `l`'s two dwords.
    fn run(
        m: &Module,
        blocks: [usize; 3],
        own: &dyn Fn(u64) -> [u64; 2],
        lanes: usize,
    ) -> Vec<Vec<(u64, u64)>> {
        let mut vals: HashMap<u32, Vec<u64>> = HashMap::new();
        let mut stores = vec![Vec::new(); lanes];
        let bits = |m: &Module, ty| match m.types[ty as usize] {
            super::super::super::TypeDef::Int(b) => b,
            _ => 32,
        };
        let mask = |b: u32| if b >= 64 { u64::MAX } else { (1u64 << b) - 1 };
        let get = |vals: &HashMap<u32, Vec<u64>>, m: &Module, v: V, l: usize| -> u64 {
            match v {
                V::Inst(i) => vals[&i][l],
                V::Const(_) => m.int_k(v).map_or(0, |x| x.1),
                _ => 0,
            }
        };
        // Runs block `blk` for the active lanes (from block `from`).
        let exec = |vals: &mut HashMap<u32, Vec<u64>>,
                    blk: usize,
                    from: usize,
                    active: &[usize],
                    stores: &mut Vec<Vec<(u64, u64)>>| {
            let b = &m.blocks[blk];
            // phis first, all at once
            let mut new = Vec::new();
            for &p in &b.phis {
                let Op::Phi(inc) = &m.insts[p as usize].op else {
                    unreachable!()
                };
                let src = inc.iter().find(|x| x.1 == from).map(|x| x.0);
                let col: Vec<(usize, u64)> = active
                    .iter()
                    .map(|&l| (l, src.map_or(0, |v| get(vals, m, v, l))))
                    .collect();
                new.push((p, col));
            }
            for (p, col) in new {
                let e = vals.entry(p).or_insert_with(|| vec![0; lanes]);
                for (l, v) in col {
                    e[l] = v;
                }
            }
            for &i in &b.body {
                let inst = &m.insts[i as usize];
                let w = bits(m, inst.ty.0);
                let mut col = vals.remove(&i).unwrap_or_else(|| vec![0; lanes]);
                let lowest = active[0];
                for &l in active {
                    let g = |v: V| get(vals, m, v, l);
                    let r = match &inst.op {
                        Op::Bin(op, a, c) => {
                            let (a, c) = (g(*a), g(*c));
                            match op {
                                Bin::Add => a.wrapping_add(c),
                                Bin::Mul => a.wrapping_mul(c),
                                Bin::Shl => a << (c & 63),
                                Bin::Or => a | c,
                                Bin::And => a & c,
                                Bin::Xor => a ^ c,
                                _ => unreachable!(),
                            }
                        }
                        Op::Cast(Cast::ZExt, a) => g(*a),
                        Op::Cmp(p, a, c) => u64::from(match *p {
                            pred::EQ => g(*a) == g(*c),
                            pred::IULT => g(*a) < g(*c),
                            _ => unreachable!(),
                        }),
                        Op::Select(c, a, d) => {
                            if g(*c) & 1 != 0 {
                                g(*a)
                            } else {
                                g(*d)
                            }
                        }
                        Op::Call(f, args) => {
                            let name = m.funcs[*f as usize].name.as_str();
                            let a: Vec<u64> = args.iter().map(|&v| g(v)).collect();
                            match name {
                                "dx.op.threadId.i32" => l as u64,
                                "dx.op.loadInput.i32" => own(a[1])[a[0] as usize],
                                "dx.op.waveReadLaneFirst.i32" => get(vals, m, args[1], lowest),
                                "dx.op.sampleLevel.i32" => hash(&a),
                                "dx.op.bufferStore.i32" => {
                                    stores[l].push((a[0], a[2]));
                                    0
                                }
                                _ => unreachable!("{name}"),
                            }
                        }
                        _ => unreachable!(),
                    };
                    col[l] = r & mask(w);
                }
                vals.insert(i, col);
            }
        };
        let [e, b, x] = blocks;
        let all: Vec<usize> = (0..lanes).collect();
        exec(&mut vals, e, usize::MAX, &all, &mut stores);
        let mut active = all.clone();
        let mut from = e;
        let mut passes = 0;
        loop {
            exec(&mut vals, b, from, &active, &mut stores);
            from = b;
            passes += 1;
            match m.blocks[b].term {
                Some(Term::CondBr(c, t, _)) => {
                    let stay: Vec<usize> = active
                        .iter()
                        .copied()
                        .filter(|&l| (get(&vals, m, c, l) & 1 != 0) == (t == b))
                        .collect();
                    active = stay;
                }
                _ => active.clear(),
            }
            if active.is_empty() || passes > 1000 {
                break;
            }
        }
        exec(&mut vals, x, b, &all, &mut stores);
        stores
    }

    /// Before and after, on 32 lanes, for descriptor patterns from uniform to every lane its
    /// own (the clusters a waterfall goes round for).
    fn same_runs(s: Shape) -> bool {
        let (before, blocks) = build(s);
        let (mut after, _) = build(s);
        after.collapse_waterfalls();
        let mut same = true;
        for seed in 0..40u64 {
            let own = move |l: u64| {
                let cluster = match seed % 4 {
                    0 => 0,
                    1 => l % 2,
                    2 => l / 5,
                    _ => hash(&[seed, l]) % 7,
                };
                [hash(&[seed, cluster]), hash(&[cluster, seed, 1]) % 3]
            };
            same &= run(&before, blocks, &own, 32) == run(&after, blocks, &own, 32);
        }
        same
    }

    fn collapses(s: Shape) -> bool {
        let (mut m, [_, b, _]) = build(s);
        let changed = m.collapse_waterfalls();
        assert_eq!(changed, matches!(m.blocks[b].term, Some(Term::Br(_))));
        changed
    }

    #[test]
    fn a_waterfall_whose_work_is_fixed_runs_once_with_the_same_results() {
        for s in [
            Shape {
                limit: 256,
                ..Default::default()
            },
            Shape {
                limit: 0,
                ..Default::default()
            },
            Shape {
                limit: 64,
                wide: true,
                ..Default::default()
            },
        ] {
            assert!(collapses(s));
            assert!(same_runs(s));
        }
        // ... and the module still optimises and writes.
        let (mut m, _) = build(Shape {
            limit: 256,
            wide: true,
            ..Default::default()
        });
        m.optimise(super::super::ALL);
        m.write();
    }

    #[test]
    fn a_waterfall_that_is_not_fixed_or_exact_stays() {
        // the read's index is the first lane's
        assert!(!collapses(Shape {
            limit: 256,
            index_from_first: true,
            ..Default::default()
        }));
        // a counter that could stop before every lane matched
        assert!(!collapses(Shape {
            limit: 16,
            ..Default::default()
        }));
        // a store in the loop
        assert!(!collapses(Shape {
            limit: 256,
            store_in_loop: true,
            ..Default::default()
        }));
        // the join read after the loop (the value of the pass before)
        assert!(!collapses(Shape {
            limit: 256,
            join_after: true,
            ..Default::default()
        }));
        // and each of those runs as before where it stays
        assert!(same_runs(Shape {
            limit: 256,
            index_from_first: true,
            ..Default::default()
        }));
        // The checker itself: the same rewrite forced on the loop whose read takes the first
        // lane's index gives other results where the lanes' descriptors differ.
        let s = Shape {
            limit: 256,
            index_from_first: true,
            ..Default::default()
        };
        let (before, blocks) = build(s);
        let (mut forced, _) = build(s);
        let [_, b, x] = blocks;
        let last = *forced.blocks[b]
            .body
            .iter()
            .rev()
            .find(|&&i| matches!(forced.insts[i as usize].op, Op::Select(..)))
            .unwrap();
        let Op::Select(_, texel, _) = forced.insts[last as usize].op else {
            unreachable!()
        };
        forced.apply_collapse(b, (x, HashMap::from([(last, texel)])));
        let own = |l: u64| [hash(&[l % 3]), 0];
        assert_ne!(
            run(&before, blocks, &own, 32),
            run(&forced, blocks, &own, 32)
        );
    }
}
