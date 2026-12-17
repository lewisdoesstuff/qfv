//! Tests of [`super::simplify`]: modules made the way the structuriser
//! writes guards (each guard an ROBDD spelled out as `OpSelect bool` muxes
//! over opaque compares), checked three ways:
//! - **exactly the same values**: a bool-flow interpreter runs the module
//!   before and after with the same leaf values (every compare, for every
//!   assignment when there are few enough, else for many biased random
//!   ones) and compares every bool any other instruction reads: value
//!   selects, branches, phi edges;
//! - **sound SPIR-V**: ids made once and below the bound, every use
//!   dominated by its definition (phi operands at the end of their edge),
//!   phis first in their block, bool operations on bools;
//! - **smaller**: the trees shrink as the structure says they can.

use std::collections::{HashMap, HashSet};

use super::{
    KEY_SALT, MIN_MODULE_MASS, MIN_MODULE_MUXES, Stats, gated, quick_counts, simplify, switch_on,
};

const SELECT: u16 = 169;
const LOGICAL: std::ops::RangeInclusive<u16> = 164..=169;
const COPY: u16 = 83;
const PHI: u16 = 245;
const LABEL: u16 = 248;
const BRANCH: u16 = 249;
const BRANCH_COND: u16 = 250;
const RETURN: u16 = 253;
const LOOP_MERGE: u16 = 246;
const SELECTION_MERGE: u16 = 247;
const STORE: u16 = 62;
const ULESS: u16 = 176;

fn push(v: &mut Vec<u32>, op: u16, ops: &[u32]) {
    v.push(((ops.len() as u32 + 1) << 16) | u32::from(op));
    v.extend_from_slice(ops);
}

// ------------------------------------------------------------------- BDD

const F: u32 = 0;
const T: u32 = 1;

/// A plain ROBDD (variables ordered by number), as the structuriser keeps
/// guards.
struct Bdd {
    nodes: Vec<(u32, u32, u32)>,
    unique: HashMap<(u32, u32, u32), u32>,
    memo: HashMap<(u8, u32, u32), u32>,
}

impl Bdd {
    fn new() -> Bdd {
        Bdd {
            nodes: vec![(u32::MAX, F, F), (u32::MAX, T, T)],
            unique: HashMap::new(),
            memo: HashMap::new(),
        }
    }

    fn mk(&mut self, v: u32, hi: u32, lo: u32) -> u32 {
        if hi == lo {
            return hi;
        }
        if let Some(&n) = self.unique.get(&(v, hi, lo)) {
            return n;
        }
        let n = self.nodes.len() as u32;
        self.nodes.push((v, hi, lo));
        self.unique.insert((v, hi, lo), n);
        n
    }

    fn var(&mut self, v: u32) -> u32 {
        self.mk(v, T, F)
    }

    fn apply(&mut self, op: u8, a: u32, b: u32) -> u32 {
        if a < 2 && b < 2 {
            let (x, y) = (a == T, b == T);
            return u32::from(match op {
                0 => x && y,
                1 => x || y,
                _ => x != y,
            });
        }
        if let Some(&r) = self.memo.get(&(op, a, b)) {
            return r;
        }
        let (va, a1, a0) = self.nodes[a as usize];
        let (vb, b1, b0) = self.nodes[b as usize];
        let v = va.min(vb);
        let (a1, a0) = if va == v { (a1, a0) } else { (a, a) };
        let (b1, b0) = if vb == v { (b1, b0) } else { (b, b) };
        let hi = self.apply(op, a1, b1);
        let lo = self.apply(op, a0, b0);
        let r = self.mk(v, hi, lo);
        self.memo.insert((op, a, b), r);
        r
    }

    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.apply(0, a, b)
    }

    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.apply(1, a, b)
    }

    fn not(&mut self, a: u32) -> u32 {
        self.apply(2, a, T)
    }

    /// `OR_k (x_{first+k} & x_{first+n+(k+shift)%n})`: pairs whose halves
    /// are `n` apart in the order (exponential in `n`).
    fn pairs(&mut self, first: u32, n: u32, shift: u32) -> u32 {
        let mut f = F;
        for k in 0..n {
            let a = self.var(first + k);
            let b = self.var(first + n + (k + shift) % n);
            let ab = self.and(a, b);
            f = self.or(f, ab);
        }
        f
    }
}

// -------------------------------------------------------------- modules

/// A one-function compute module made a block at a time.
struct Gen {
    next: u32,
    head: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
    main: u32,
    void: u32,
    bool_ty: u32,
    uint: u32,
    fn_ty: u32,
    t: u32,
    f: u32,
    zero: u32,
    one: u32,
    input: u32,
    out: u32,
    consts: u32,
}

impl Gen {
    fn new() -> Gen {
        let mut g = Gen {
            next: 1,
            head: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
            main: 0,
            void: 0,
            bool_ty: 0,
            uint: 0,
            fn_ty: 0,
            t: 0,
            f: 0,
            zero: 0,
            one: 0,
            input: 0,
            out: 0,
            consts: 0,
        };
        g.main = g.id();
        let main = g.main;
        push(&mut g.head, 17, &[1]); // OpCapability Shader
        push(&mut g.head, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        push(&mut g.head, 15, &[5, main, u32::from_le_bytes(*b"main"), 0]);
        push(&mut g.head, 16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
        g.void = g.id();
        g.bool_ty = g.id();
        g.uint = g.id();
        g.fn_ty = g.id();
        let ptr = g.id();
        push(&mut g.globals, 19, &[g.void]);
        push(&mut g.globals, 20, &[g.bool_ty]);
        push(&mut g.globals, 21, &[g.uint, 32, 0]);
        push(&mut g.globals, 33, &[g.fn_ty, g.void]);
        push(&mut g.globals, 32, &[ptr, 6, g.uint]); // Private
        g.t = g.id();
        g.f = g.id();
        push(&mut g.globals, 41, &[g.bool_ty, g.t]);
        push(&mut g.globals, 42, &[g.bool_ty, g.f]);
        g.zero = g.uconst(0);
        g.one = g.uconst(1);
        g.input = g.id();
        g.out = g.id();
        push(&mut g.globals, 59, &[ptr, g.input, 6]);
        push(&mut g.globals, 59, &[ptr, g.out, 6]);
        g
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn uconst(&mut self, v: u32) -> u32 {
        let id = self.id();
        push(&mut self.globals, 43, &[self.uint, id, v]);
        id
    }

    fn op(&mut self, op: u16, ty: u32, ops: &[u32]) -> u32 {
        let id = self.id();
        let mut w = vec![ty, id];
        w.extend_from_slice(ops);
        push(&mut self.body, op, &w);
        id
    }

    fn inst(&mut self, op: u16, ops: &[u32]) {
        push(&mut self.body, op, ops);
    }

    fn label(&mut self, l: u32) {
        self.inst(LABEL, &[l]);
    }

    fn load(&mut self) -> u32 {
        self.op(61, self.uint, &[self.input])
    }

    /// `n` compares of `x` with fresh constants: opaque bools.
    fn leaves(&mut self, x: u32, n: usize) -> Vec<u32> {
        (0..n)
            .map(|_| {
                self.consts += 1;
                let c = self.uconst(self.consts + 1);
                self.op(ULESS, self.bool_ty, &[x, c])
            })
            .collect()
    }

    /// A value select on `c`, stored.
    fn consume(&mut self, c: u32) {
        let s = self.op(SELECT, self.uint, &[c, self.one, self.zero]);
        self.inst(STORE, &[self.out, s]);
    }

    /// `f` spelled out as muxes over `vars` (variable `k` is `vars[k]`),
    /// nodes made once per `memo`.
    fn tree(&mut self, bdd: &Bdd, f: u32, vars: &[u32], memo: &mut HashMap<u32, u32>) -> u32 {
        match f {
            F => return self.f,
            T => return self.t,
            _ => {}
        }
        if let Some(&id) = memo.get(&f) {
            return id;
        }
        let (v, hi, lo) = bdd.nodes[f as usize];
        let h = self.tree(bdd, hi, vars, memo);
        let l = self.tree(bdd, lo, vars, memo);
        let id = self.op(SELECT, self.bool_ty, &[vars[v as usize], h, l]);
        memo.insert(f, id);
        id
    }

    fn finish(self) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0000, 0, self.next, 0];
        w.extend(self.head);
        w.extend(self.globals);
        push(&mut w, 54, &[self.void, self.main, 0, self.fn_ty]);
        w.extend(self.body);
        push(&mut w, 56, &[]);
        w
    }
}

// ---------------------------------------------------------- interpreter

fn decode(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        assert!(n > 0 && at + n <= words.len(), "bad length at word {at}");
        out.push(((words[at] & 0xffff) as u16, words[at + 1..at + n].to_vec()));
        at += n;
    }
    out
}

/// Where an instruction of the test subset has its result id among its
/// operands, `None` without one. Anything else fails the test: the pass
/// must not make instructions outside what it was given and the bool
/// operations.
fn result_pos(o: u16) -> Option<usize> {
    match o {
        19 | 20 | 21 | 32 | 33 | LABEL => Some(0),
        41 | 42 | 43 | 54 | 59 | 61 | COPY | 164..=191 | PHI => Some(1),
        14 | 15 | 16 | 17 | 56 | STORE | LOOP_MERGE | SELECTION_MERGE | BRANCH | BRANCH_COND
        | RETURN => None,
        _ => panic!("opcode {o} outside the test subset"),
    }
}

/// One run: every bool another instruction reads, as (reader, operand,
/// value); a branch is read by its block's label (high bit set), a phi edge
/// by the phi (operand `u32::MAX`). Leaves (compares) take
/// `leaf(id, visit)`.
fn interp(words: &[u32], leaf: &mut dyn FnMut(u32, u32) -> bool) -> Vec<(u32, u32, bool)> {
    let insts = decode(words);
    let mut bool_ty = 0;
    let mut env: HashMap<u32, bool> = HashMap::new();
    let mut ty: HashMap<u32, u32> = HashMap::new();
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    let mut first = None;
    for (i, (o, w)) in insts.iter().enumerate() {
        match *o {
            20 => bool_ty = w[0],
            41 if w[0] == bool_ty => {
                env.insert(w[1], true);
            }
            42 if w[0] == bool_ty => {
                env.insert(w[1], false);
            }
            LABEL => {
                label_at.insert(w[0], i);
                first.get_or_insert(i);
            }
            _ => {}
        }
        if result_pos(*o) == Some(1) {
            ty.insert(w[1], w[0]);
        }
    }
    let is_bool = |id: u32| ty.get(&id) == Some(&bool_ty);
    let mut visits: HashMap<u32, u32> = HashMap::new();
    let mut trace = Vec::new();
    let first = first.expect("a block");
    let mut cur = insts[first].1[0];
    let mut at = first + 1;
    for _ in 0..400_000 {
        let (o, w) = (&insts[at].0, &insts[at].1);
        match *o {
            BRANCH | BRANCH_COND => {
                let next = if *o == BRANCH {
                    w[0]
                } else {
                    let c = env[&w[0]];
                    trace.push((cur | 1 << 31, 0, c));
                    if c { w[1] } else { w[2] }
                };
                let mut j = label_at[&next] + 1;
                let mut vals = Vec::new();
                while insts[j].0 == PHI {
                    let pw = &insts[j].1;
                    let v = pw[2..]
                        .chunks(2)
                        .find(|p| p[1] == cur)
                        .map(|p| p[0])
                        .expect("phi has the edge");
                    if is_bool(pw[1]) {
                        let b = env[&v];
                        trace.push((pw[1], u32::MAX, b));
                        vals.push((pw[1], b));
                    }
                    j += 1;
                }
                env.extend(vals);
                cur = next;
                at = j;
                continue;
            }
            RETURN => return trace,
            PHI | STORE | LOOP_MERGE | SELECTION_MERGE => {}
            _ => {
                let r = w[1];
                let a = &w[2..];
                if is_bool(r) && (LOGICAL.contains(o) || *o == COPY) {
                    let g = |x: u32| env[&x];
                    let v = match *o {
                        164 => g(a[0]) == g(a[1]),
                        165 => g(a[0]) != g(a[1]),
                        166 => g(a[0]) || g(a[1]),
                        167 => g(a[0]) && g(a[1]),
                        168 => !g(a[0]),
                        SELECT => {
                            if g(a[0]) {
                                g(a[1])
                            } else {
                                g(a[2])
                            }
                        }
                        _ => g(a[0]),
                    };
                    env.insert(r, v);
                } else {
                    for (k, &x) in a.iter().enumerate() {
                        if is_bool(x) {
                            trace.push((r, k as u32, env[&x]));
                        }
                    }
                    if is_bool(r) {
                        let n = visits.entry(r).or_insert(0);
                        let v = leaf(r, *n);
                        *n += 1;
                        env.insert(r, v);
                    }
                }
            }
        }
        at += 1;
    }
    trace.push((u32::MAX, 0, false));
    trace
}

// ------------------------------------------------------------ validator

/// Structural soundness of a module of the test subset: the header bound,
/// ids made once, blocks (a label, phis first, one terminator), every use
/// dominated by its definition (a phi operand at the end of its edge's
/// predecessor), bool operations on bools.
fn validate(words: &[u32]) {
    assert_eq!(words[0], 0x0723_0203);
    let bound = words[3];
    let insts = decode(words);
    let mut def: HashMap<u32, usize> = HashMap::new();
    let mut ty: HashMap<u32, u32> = HashMap::new();
    let mut bool_ty = 0;
    for (i, (o, w)) in insts.iter().enumerate() {
        if *o == 20 {
            bool_ty = w[0];
        }
        if let Some(p) = result_pos(*o) {
            let id = w[p];
            assert!(id > 0 && id < bound, "id {id} outside the bound {bound}");
            assert!(def.insert(id, i).is_none(), "id {id} made twice");
            if p == 1 {
                ty.insert(id, w[0]);
            }
        }
    }
    assert_eq!(insts.iter().filter(|i| i.0 == 54).count(), 1);
    let f0 = insts.iter().position(|i| i.0 == 54).unwrap();
    let fe = insts.iter().position(|i| i.0 == 56).unwrap();
    // Blocks: (label id, label index, terminator index).
    let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
    let mut block_of: HashMap<usize, usize> = HashMap::new();
    let mut i = f0 + 1;
    while i < fe {
        assert_eq!(insts[i].0, LABEL, "a block starts with its label");
        let start = i;
        let mut past_phis = false;
        i += 1;
        loop {
            assert!(i < fe, "block without a terminator");
            let o = insts[i].0;
            assert_ne!(o, LABEL, "block without a terminator");
            if o == PHI {
                assert!(!past_phis, "phi after another instruction");
            } else {
                past_phis = true;
            }
            block_of.insert(i, blocks.len());
            if matches!(o, BRANCH | BRANCH_COND | RETURN) {
                break;
            }
            i += 1;
        }
        blocks.push((insts[start].1[0], start, i));
        i += 1;
    }
    let n = blocks.len();
    let lab: HashMap<u32, usize> = blocks.iter().enumerate().map(|(b, x)| (x.0, b)).collect();
    let mut succ = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (b, &(_, _, term)) in blocks.iter().enumerate() {
        let (o, w) = &insts[term];
        let to: Vec<u32> = match *o {
            BRANCH => vec![w[0]],
            BRANCH_COND => vec![w[1], w[2]],
            _ => vec![],
        };
        for t in to {
            let s = lab[&t];
            succ[b].push(s);
            preds[s].push(b);
        }
    }
    // Dominators (sets; the test modules are small).
    let mut reach = vec![false; n];
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut reach[b], true) {
            stack.extend(succ[b].iter().copied());
        }
    }
    let all: HashSet<usize> = (0..n).collect();
    let mut dom: Vec<HashSet<usize>> = vec![all; n];
    dom[0] = HashSet::from([0]);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if !reach[b] {
                continue;
            }
            let mut d: Option<HashSet<usize>> = None;
            for &p in preds[b].iter().filter(|&&p| reach[p]) {
                d = Some(match d {
                    None => dom[p].clone(),
                    Some(d) => d.intersection(&dom[p]).copied().collect(),
                });
            }
            let mut d = d.unwrap_or_default();
            d.insert(b);
            if d != dom[b] {
                dom[b] = d;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, b: usize| dom[b].contains(&a);
    for (b, &(_, start, term)) in blocks.iter().enumerate() {
        for i in start + 1..=term {
            let (o, w) = (&insts[i].0, &insts[i].1);
            let used: Vec<u32> = match *o {
                PHI => {
                    for p in w[2..].chunks(2) {
                        let pb = lab[&p[1]];
                        assert!(
                            preds[b].contains(&pb),
                            "phi names a block that is no predecessor"
                        );
                        let d = *def
                            .get(&p[0])
                            .unwrap_or_else(|| panic!("{} never made", p[0]));
                        if let Some(&db) = block_of.get(&d) {
                            assert!(
                                dominates(db, pb),
                                "phi operand {} is not made on its edge",
                                p[0]
                            );
                        }
                    }
                    vec![]
                }
                BRANCH_COND => vec![w[0]],
                BRANCH | RETURN | LOOP_MERGE | SELECTION_MERGE => vec![],
                STORE => w.clone(),
                _ => w[2..].to_vec(),
            };
            for x in used {
                let d = *def
                    .get(&x)
                    .unwrap_or_else(|| panic!("{x} used, never made"));
                if let Some(&db) = block_of.get(&d) {
                    if db == b {
                        assert!(d < i, "{x} used before it is made");
                    } else {
                        assert!(dominates(db, b), "{x} does not dominate its use");
                    }
                }
            }
            if (LOGICAL.contains(o) || *o == COPY) && w[0] == bool_ty {
                for &x in &w[2..] {
                    assert_eq!(
                        ty.get(&x),
                        Some(&bool_ty),
                        "bool operation on {x}, not a bool"
                    );
                }
            }
            if *o == SELECT {
                assert_eq!(ty.get(&w[2]), Some(&bool_ty), "select on a non-bool");
            }
            if *o == BRANCH_COND {
                assert_eq!(ty.get(&w[0]), Some(&bool_ty), "branch on a non-bool");
            }
        }
    }
}

// -------------------------------------------------------------- helpers

/// The pass's output for `before`, both checked sound.
fn rewrite(before: &[u32]) -> (Vec<u32>, Stats) {
    validate(before);
    assert!(gated(before), "{:?}", quick_counts(before));
    let (after, st) = simplify(before).expect("the pass changes this module");
    validate(&after);
    assert!(after.len() < before.len());
    (after, st)
}

/// The same bools read for every assignment of `leaves` (visits ignored).
fn same_exhaustive(before: &[u32], after: &[u32], leaves: &[u32]) {
    assert!(leaves.len() <= 16);
    let pos: HashMap<u32, usize> = leaves.iter().enumerate().map(|(i, &l)| (l, i)).collect();
    for bits in 0u32..1 << leaves.len() {
        let mut lf = |id: u32, _: u32| pos.get(&id).is_some_and(|&p| bits >> p & 1 == 1);
        let a = interp(before, &mut lf);
        let b = interp(after, &mut lf);
        assert!(a.len() > 1);
        assert_eq!(a, b, "leaf assignment {bits:#x}");
    }
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The same bools read for `runs` random leaf values per (leaf, visit),
/// true with a bias that changes with the run.
fn same_random(before: &[u32], after: &[u32], runs: u64) {
    const BIAS: [f64; 7] = [0.5, 0.1, 0.9, 0.25, 0.75, 0.03, 0.97];
    for seed in 0..runs {
        let p = BIAS[(seed % 7) as usize];
        let mut lf = |id: u32, visit: u32| {
            let h = mix(seed << 40 ^ u64::from(id) << 16 ^ u64::from(visit));
            ((h >> 11) as f64) / ((1u64 << 53) as f64) < p
        };
        let a = interp(before, &mut lf);
        let b = interp(after, &mut lf);
        assert_eq!(a, b, "run {seed}");
    }
}

/// A second pass over the output changes nothing, or changes it soundly.
fn again(after: &[u32], leaves: &[u32]) {
    if let Some((twice, _)) = simplify(after) {
        validate(&twice);
        same_exhaustive(after, &twice, leaves);
    }
}

// ---------------------------------------------------------------- tests

/// Four guards `OR_k (a_k & b_k)` over six interleaved pairs (all `a`
/// before all `b`: exponential muxes; the guards pair the halves
/// differently) come out as their sums of products, exactly, over all 4096
/// assignments.
#[test]
fn interleaved_pairs_are_rewritten_exactly() {
    let mut g = Gen::new();
    let entry = g.id();
    g.label(entry);
    let x = g.load();
    let leaves = g.leaves(x, 12);
    let mut bdd = Bdd::new();
    let mut memo = HashMap::new();
    for shift in 0..4 {
        let f = bdd.pairs(0, 6, shift);
        let r = g.tree(&bdd, f, &leaves, &mut memo);
        g.consume(r);
    }
    g.inst(RETURN, &[]);
    let before = g.finish();
    let q = quick_counts(&before);
    assert!(
        q.muxes >= MIN_MODULE_MUXES && q.mass >= MIN_MODULE_MASS,
        "{q:?}"
    );
    let (after, st) = rewrite(&before);
    same_exhaustive(&before, &after, &leaves);
    // Each guard: 6 ANDs and 5 ORs.
    assert!(st.nodes_after <= 4 * 11 + 4, "{st:?}");
    assert!(quick_counts(&after).nodes <= st.nodes_after);
    again(&after, &leaves);
}

/// Guards that grow one compare at a time (`c1`, `c1&c2`, ... as separate
/// trees, as nested EXEC masks are) become a chain, each made from the one
/// before.
#[test]
fn incremental_guards_become_a_chain() {
    let mut g = Gen::new();
    let entry = g.id();
    g.label(entry);
    let x = g.load();
    let leaves = g.leaves(x, 24);
    let mut bdd = Bdd::new();
    let mut f = T;
    for k in 0..24 {
        let v = bdd.var(k);
        f = bdd.and(f, v);
        let mut memo = HashMap::new();
        let r = g.tree(&bdd, f, &leaves, &mut memo);
        g.consume(r);
    }
    g.inst(RETURN, &[]);
    let before = g.finish();
    let (after, st) = rewrite(&before);
    same_random(&before, &after, 3000);
    assert!(st.nodes_after <= 2 * 24, "{st:?}");
    assert!(st.nodes_before >= 24 * 25 / 2, "{st:?}");
}

/// The outer guard's region: `s` is a branch condition, and every guard
/// inside the region repeats all of `s` (`s & i`). Inside, `s` is known and
/// the guards shrink to their own part; after the merge (two
/// predecessors) nothing is known and `s & i1` must stay exactly that.
#[test]
fn a_known_outer_guard_drops_out_of_its_region() {
    let mut g = Gen::new();
    let (entry, then, els, merge) = (g.id(), g.id(), g.id(), g.id());
    g.label(entry);
    let x = g.load();
    let leaves = g.leaves(x, 12);
    let (i1, i2) = (10, 11);
    let mut bdd = Bdd::new();
    let s = bdd.pairs(0, 5, 0);
    let (v1, v2) = (bdd.var(i1), bdd.var(i2));
    let mut memo = HashMap::new();
    let s_id = g.tree(&bdd, s, &leaves, &mut memo);
    g.inst(SELECTION_MERGE, &[merge, 0]);
    g.inst(BRANCH_COND, &[s_id, then, els]);

    g.label(then);
    let mut memo = HashMap::new();
    let g1 = bdd.and(s, v1);
    let g2 = bdd.and(s, v2);
    let i12 = bdd.or(v1, v2);
    let g3 = bdd.and(s, i12);
    let n1 = bdd.not(v1);
    let g4 = bdd.and(s, n1);
    let r1 = g.tree(&bdd, g1, &leaves, &mut memo);
    let r2 = g.tree(&bdd, g2, &leaves, &mut memo);
    let r3 = g.tree(&bdd, g3, &leaves, &mut memo);
    let r4 = g.tree(&bdd, g4, &leaves, &mut memo);
    g.consume(r1);
    g.consume(r2);
    g.consume(r4);
    g.inst(BRANCH, &[merge]);

    g.label(els);
    g.inst(BRANCH, &[merge]);

    g.label(merge);
    let p = g.op(PHI, g.bool_ty, &[r3, then, g.f, els]);
    g.consume(p);
    let mut memo = HashMap::new();
    let h = g.tree(&bdd, g1, &leaves, &mut memo);
    g.consume(h);
    g.inst(RETURN, &[]);

    let before = g.finish();
    let (after, st) = rewrite(&before);
    same_exhaustive(&before, &after, &leaves);
    assert!(st.facts >= 2, "{st:?}");
    assert!(st.nodes_after * 4 <= st.nodes_before, "{st:?}");
    again(&after, &leaves);
}

/// A loop: a bool phi carried around the back edge, a compare made in the
/// header that the body is entered on (known there), a compare made in the
/// body, guards in the body and the continue block over values from
/// outside and inside the loop.
#[test]
fn loops_and_phis_keep_their_values() {
    let mut g = Gen::new();
    let (entry, head, body, cont, exit) = (g.id(), g.id(), g.id(), g.id(), g.id());
    g.label(entry);
    let x = g.load();
    let mut vars = g.leaves(x, 10);
    g.inst(BRANCH, &[head]);

    g.label(head);
    let nb = g.id();
    let ph = g.id();
    push(&mut g.body, PHI, &[g.bool_ty, ph, g.f, entry, nb, cont]);
    let e = g.leaves(x, 1)[0];
    g.inst(LOOP_MERGE, &[exit, cont, 0]);
    g.inst(BRANCH_COND, &[e, body, exit]);

    g.label(body);
    let l = g.leaves(x, 1)[0];
    vars.extend([ph, e, l]);
    let (vph, ve, vl) = (10, 11, 12);
    let mut bdd = Bdd::new();
    let s = bdd.pairs(0, 5, 0);
    let (bph, be, bl) = (bdd.var(vph), bdd.var(ve), bdd.var(vl));
    let g1 = bdd.and(s, bph);
    let sl = bdd.and(s, bl);
    let g2 = bdd.and(sl, be);
    let sp = bdd.or(s, bph);
    let g3 = bdd.and(sp, be);
    let mut memo = HashMap::new();
    for f in [g1, g2, g3] {
        let r = g.tree(&bdd, f, &vars, &mut memo);
        g.consume(r);
    }
    g.inst(BRANCH, &[cont]);

    g.label(cont);
    let mut memo = HashMap::new();
    let n = g.tree(&bdd, sl, &vars, &mut memo);
    // The phi's incoming value is the tree's root, under the id the phi
    // names.
    push(&mut g.body, COPY, &[g.bool_ty, nb, n]);
    g.inst(BRANCH, &[head]);

    g.label(exit);
    g.consume(ph);
    g.inst(RETURN, &[]);

    let before = g.finish();
    let (after, st) = rewrite(&before);
    same_random(&before, &after, 3000);
    assert!(st.nodes_after * 2 <= st.nodes_before, "{st:?}");
}

/// The df11dcd0 trap: modules without bloat are not looked at. A few small
/// guards fail the mux gate; many small guards fail the mass gate.
#[test]
fn small_trees_are_left_alone() {
    let mut g = Gen::new();
    let entry = g.id();
    g.label(entry);
    let x = g.load();
    let leaves = g.leaves(x, 4);
    let mut bdd = Bdd::new();
    let (a, b, c, d) = (bdd.var(0), bdd.var(1), bdd.var(2), bdd.var(3));
    let ab = bdd.and(a, b);
    let ac = bdd.or(a, c);
    let acd = bdd.and(ac, d);
    let mut memo = HashMap::new();
    for f in [ab, acd] {
        let r = g.tree(&bdd, f, &leaves, &mut memo);
        g.consume(r);
    }
    g.inst(RETURN, &[]);
    let few = g.finish();
    validate(&few);
    assert!(!gated(&few));
    assert!(simplify(&few).is_none());

    let mut g = Gen::new();
    let entry = g.id();
    g.label(entry);
    let x = g.load();
    let leaves = g.leaves(x, 16);
    let mut bdd = Bdd::new();
    for k in 0..80u32 {
        let (p, q) = (bdd.var(k % 16), bdd.var((k * 7 + 3) % 16));
        let f = if k % 2 == 0 {
            bdd.and(p, q)
        } else {
            bdd.or(p, q)
        };
        let mut memo = HashMap::new();
        let r = g.tree(&bdd, f, &leaves, &mut memo);
        g.consume(r);
    }
    g.inst(RETURN, &[]);
    let many = g.finish();
    validate(&many);
    let q = quick_counts(&many);
    assert!(q.muxes >= MIN_MODULE_MUXES, "{q:?}");
    assert!(q.mass < MIN_MODULE_MASS, "{q:?}");
    assert!(!gated(&many));
    assert!(simplify(&many).is_none());
}

/// Not SPIR-V, or not one function: nothing.
#[test]
fn modules_it_does_not_read_are_refused() {
    assert!(simplify(&[]).is_none());
    assert!(simplify(&[1, 2, 3, 4, 5, 6]).is_none());
    assert_eq!(
        quick_counts(&[0x0723_0203, 0, 0, 10, 0, 0]),
        Default::default()
    );
}

#[test]
fn the_switch_and_its_key() {
    assert!(switch_on(None));
    assert!(switch_on(Some("1")));
    assert!(switch_on(Some("")));
    assert!(!switch_on(Some("0")));
    assert!(!switch_on(Some(" 0 ")));
    assert!(KEY_SALT.starts_with(' ') && KEY_SALT.len() > 1);
}
