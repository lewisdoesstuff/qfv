//! CFG structurizer for the direct SPIR-V emitter.
//!
//! [`structurize_cfg`] takes the shader's reducible CFG and returns an
//! equivalent CFG in which every `OpLoopMerge` / `OpSelectionMerge` the
//! emitter needs already has a legal, unique merge block, so `emit_shader`
//! no longer needs to compute post-dominators, trampolines or branch
//! overrides. Nothing is emitted here; the result is a rewritten copy of
//! `blocks` / `insts` / `consts` / `types` plus the merge tables and the block
//! emission order. [`StructuredCfg::install`] swaps the copy into the module.
//!
//! What it does, in order:
//!
//! 1. `CondBr(c, t, t)` becomes `Br(t)`; an entry block with predecessors gets
//!    a new entry block in front of it.
//! 2. Loops, innermost first (a loop's size is its natural body, so an inner
//!    loop is always smaller than the loop that holds it):
//!    * a header with several outside predecessors gets a preheader;
//!    * the back-edges all go through ONE continue block `C` (`C: br H`). An
//!      existing single latch that is already `br H` is reused;
//!    * the loop gets ONE merge block `M`. With one exit target `M` is a
//!      pass-through (`br e`). With `n >= 2` exit targets `M` holds a selector
//!      `OpPhi` (a constant per exit edge), one forwarding `OpPhi` per phi of
//!      each exit target, and a `CondBr(sel == i, e_i, ..)` cascade. A source
//!      with two exit edges gets one edge block per exit. Values defined in
//!      the loop and still used past `M` get an LCSSA phi in `M`;
//!    * a header whose `CondBr` has no successor `M` is split (`H: br H2`,
//!      `H2` takes the `CondBr`) so `H` only ever branches to `M` or the body.
//!    A loop with no exit at all gets a fresh unreachable `M`.
//! 3. Every remaining `CondBr` becomes a selection header, outermost first.
//!    The merge `T` is always a FRESH block: all forward edges of the join
//!    block `J` (the one dominator-tree child of the header with two or more
//!    forward predecessors, else the one arm that does not end in a
//!    return / break / continue) go through `T`; with no join, `T` collects
//!    the single outside target the construct escapes to (a trampoline), or
//!    is an unreachable block when nothing escapes. Edges out of a selection
//!    to the innermost enclosing loop's `M` or `C` are left alone (legal
//!    break / continue). Anything else (two different outside targets, an
//!    escape next to a join) is an unstructured selection: `Err`, and the
//!    caller falls back exactly as it did before. Before giving up on a
//!    selection with several outside targets, two rewrites are tried:
//!    * tail duplication: an escape target whose whole tail is small, acyclic
//!      and ends in `ret` (or in the loop's break / continue) is copied per
//!      escaping source, so the copy is an ordinary dominated arm;
//!    * a funnel: ALL forward edges into the escape targets (not just the
//!      ones from this selection) go to one new block `F` that holds a
//!      selector `OpPhi` and the same `CondBr` cascade a multi-exit loop gets.
//!      The targets are then only reachable through the cascade, so the
//!      cascade is itself a normal selection and this selection has the single
//!      outside target `F`. Rejected (and rolled back) when it would create a
//!      cycle, or when a target is a loop header / merge / continue block.
//! 4. [`Work::validate`] re-derives every construct from the final CFG
//!    (dominance based, independent of how the merges were chosen) and
//!    checks single entry, exits only to merge / break / continue, unique
//!    merge blocks, forward-only block order, phi / predecessor agreement and
//!    that no use lost dominance. Any failure is an `Err`: this never hands
//!    the emitter a CFG that `spirv-val` would reject for structure.
//!
//! # Hook-up in `emit_spirv/mod.rs`
//!
//! ```ignore
//! mod cfg;
//! // lower.rs: `maybe_capture_spirv(&mut self.s)`; here `shader: &mut Shader`.
//! let res = cfg::structurize_and_install(shader)
//!     .and_then(|sc| emit_shader(shader, layout, &sc))
//!     .map(|words| (words, shader.wave_size));
//! // emit_shader(shader, layout, sc: &cfg::StructuredCfg): allocate
//! // `block_labels` from `shader.m.blocks.len()` (after install), then replace
//! // everything from "2. Compute reachability" to the end of the
//! // "Pre-allocate OpPhi IDs inside trampolines" block with:
//! let reached = shader.m.reached();
//! let rpo = &sc.rpo;                // emission order, merges after constructs
//! let loop_merges = &sc.loop_merges; // [Option<(merge, continue)>] per block
//! let sel_merges = &sc.sel_merges;   // [Option<merge>] per block, plain index
//! // trampolines / branch_overrides / unreachable_merges / tramp_phi_ids and
//! // the 0x8000_0000 encoding disappear: `emit_phi_patchable` loses its
//! // `branch_overrides`, `tramps_for_merge`, `trampolines`, `tramp_phi_ids`
//! // arguments; branches use `block_labels[t]` directly; a block with
//! // `term: None` (the unreachable merges) is already emitted as
//! // `OpUnreachable`.
//! ```

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::emit::bitcode::{Block, Const, Inst, Module, Op, Term, Ty, TypeDef, V, pred};
use crate::emit::shader::Shader;

/// The structured CFG: rewritten blocks plus everything `emit_shader` used to
/// compute for itself.
#[allow(dead_code)]
pub(crate) struct StructuredCfg {
    /// All blocks (the original ones keep their index; new ones are appended).
    pub(crate) blocks: Vec<Block>,
    /// All instructions (original indices unchanged; new phis / compares appended).
    pub(crate) insts: Vec<Inst>,
    /// The module's constants, then the ones the structurizer added (selector
    /// values, `undef` for forwarding phis): `V::Const(i)` indexes this.
    pub(crate) consts: Vec<(Ty, Const)>,
    /// The module's types, then `i32` / `i1` when the module had none.
    pub(crate) types: Vec<TypeDef>,
    /// The entry block (a new block when the original entry had predecessors).
    pub(crate) entry: usize,
    /// Emission order: reverse post-order of the real edges plus the merge
    /// edges, so a merge block always comes after every block of its
    /// construct. Holds the reachable blocks and the unreachable merges.
    pub(crate) rpo: Vec<usize>,
    /// Per block: `(merge, continue)` for a loop header.
    pub(crate) loop_merges: Vec<Option<(usize, usize)>>,
    /// Per block: the merge block of a selection header.
    pub(crate) sel_merges: Vec<Option<usize>>,
    /// Merge blocks without predecessors (`term: None`, emitted as `OpUnreachable`).
    pub(crate) unreachable_merges: Vec<usize>,
    /// Instruction copies made for duplicated `ret` blocks: (copy, original).
    pub(crate) clones: Vec<(u32, u32)>,
    /// Block / instruction counts before the structurizer ran.
    pub(crate) orig_blocks: usize,
    pub(crate) orig_insts: usize,
}

impl StructuredCfg {
    /// Replaces the module's `blocks`, `insts`, `consts` and `types` with the
    /// structured ones (leaves them empty here). The module's private intern
    /// tables are not updated: do not call `Module::int` / `i32` / `bool`
    /// afterwards to create new things (looking up old ones is fine).
    pub(crate) fn install(&mut self, m: &mut Module) {
        m.blocks = std::mem::take(&mut self.blocks);
        m.insts = std::mem::take(&mut self.insts);
        m.consts = std::mem::take(&mut self.consts);
        m.types = std::mem::take(&mut self.types);
    }
}

/// Structurizes a copy of the shader's CFG. `Err` for irreducible CFGs and for
/// unstructured selections the structurizer cannot express; the shader itself
/// is not touched.
pub(crate) fn structurize_cfg(shader: &Shader) -> Result<StructuredCfg, String> {
    structurize_parts(
        shader.m.blocks.clone(),
        shader.m.insts.clone(),
        shader.m.consts.clone(),
        shader.m.types.clone(),
        shader.entry,
    )
}

/// [`structurize_cfg`] then [`StructuredCfg::install`].
pub(crate) fn structurize_and_install(shader: &mut Shader) -> Result<StructuredCfg, String> {
    let mut sc = structurize_cfg(shader)?;
    sc.install(&mut shader.m);
    Ok(sc)
}

pub(crate) fn structurize_parts(
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    consts: Vec<(Ty, Const)>,
    types: Vec<TypeDef>,
    entry: usize,
) -> Result<StructuredCfg, String> {
    // First as is. Only when that fails, again with every shared `ret` block
    // (no side effects) copied per predecessor: a returning path then joins
    // nothing, which removes most "unstructured selection" cases. Then twice
    // more with the ladder (see `Work::ladder`) for selections whose arms
    // leave through several joins; shaders that structurize without it are
    // never touched by it.
    #[allow(unused_mut)]
    let mut attempts: Vec<(bool, bool)> =
        vec![(false, false), (true, false), (false, true), (true, true)];
    // Tests: `CFG_FORCE_LADDER=1` runs the ladder first, to check it on random CFGs.
    #[cfg(test)]
    if std::env::var_os("CFG_FORCE_LADDER").is_some() {
        attempts = vec![(false, true)];
    }
    #[cfg(test)]
    let orig_dump = Work::new(
        blocks.clone(),
        insts.clone(),
        consts.clone(),
        types.clone(),
        entry,
    )
    .dump();
    let mut errs: Vec<String> = Vec::new();
    for (i, &(dup, ladder)) in attempts.iter().enumerate() {
        let _ = i;
        let mut w = Work::new(
            blocks.clone(),
            insts.clone(),
            consts.clone(),
            types.clone(),
            entry,
        );
        w.dup_returns = dup;
        w.ladder_mode = ladder;
        match w.run() {
            Ok(sc) => {
                #[cfg(test)]
                if !errs.is_empty() {
                    dump_failure(&orig_dump, &errs, &format!("attempt {i} OK"));
                }
                return Ok(sc);
            }
            Err(e) => errs.push(e),
        }
    }
    #[cfg(test)]
    dump_failure(&orig_dump, &errs, "all attempts failed");
    Err(errs.pop().unwrap_or_default())
}

/// Test builds with `VICTORY_CFG_DUMP_DIR` set write one file per shader that
/// needed more than the first attempt: the original CFG and each error.
#[cfg(test)]
fn dump_failure(orig: &str, errs: &[String], outcome: &str) {
    let Some(dir) = std::env::var_os("VICTORY_CFG_DUMP_DIR") else {
        return;
    };
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut text = format!("ORIG:\n{orig}\nOUTCOME: {outcome}\n");
    for (i, e) in errs.iter().enumerate() {
        text += &format!("\nERR {i}:\n{e}\n");
    }
    let _ = std::fs::write(
        std::path::Path::new(&dir).join(format!("fail{n:03}.txt")),
        text,
    );
}

// ---------------------------------------------------------------------------
// Small graph helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl Succs {
    fn as_slice(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

/// A block's distinct successors.
fn succs(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) if t == f => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn map_operands(op: &mut Op, f: &mut dyn FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => {
            for a in args {
                *a = f(*a);
            }
        }
        Op::Phi(inc) => {
            for e in inc {
                e.0 = f(e.0);
            }
        }
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            for i in idx {
                *i = f(*i);
            }
        }
    }
}

fn for_each_use(op: &Op, f: &mut dyn FnMut(V)) {
    let mut c = op.clone();
    map_operands(&mut c, &mut |v| {
        f(v);
        v
    });
}

/// Dominators and friends over the reachable blocks.
struct An {
    /// The entry and each block's successors: all this was made from.
    of: (usize, Vec<Succs>),
    n: usize,
    reached: Vec<bool>,
    preds: Vec<Vec<usize>>,
    rpo: Vec<usize>,
    rpo_num: Vec<usize>,
    kids: Vec<Vec<usize>>,
    tin: Vec<usize>,
    tout: Vec<usize>,
}

impl An {
    fn dom(&self, a: usize, b: usize) -> bool {
        self.reached[a]
            && self.reached[b]
            && self.tin[a] <= self.tin[b]
            && self.tin[b] <= self.tout[a]
    }
}

fn grow(v: &mut Vec<bool>, n: usize) {
    if v.len() < n {
        v.resize(n, false);
    }
}

/// The natural loop of `h` (blocks that reach a latch without passing `h`).
fn natural_loop(an: &An, h: usize, latches: &[usize]) -> Vec<bool> {
    let mut body = vec![false; an.n];
    body[h] = true;
    let mut st = Vec::new();
    for &l in latches {
        if !body[l] {
            body[l] = true;
            st.push(l);
        }
    }
    while let Some(u) = st.pop() {
        for &p in &an.preds[u] {
            if !body[p] {
                body[p] = true;
                st.push(p);
            }
        }
    }
    body
}

// ---------------------------------------------------------------------------
// The working copy
// ---------------------------------------------------------------------------

struct LoopInfo {
    header: usize,
    merge: usize,
    cont: usize,
    /// Blocks the loop owns structurally once built: dominated by the header
    /// and not by the merge, plus the merge and its dispatch cascade.
    region: Vec<usize>,
}

struct LoopCtx {
    merge: usize,
    cont: usize,
    /// The loop construct: dominated by the header and not by the merge.
    in_c: Vec<bool>,
}

/// One edge leaving a loop, as seen by the dispatch builder.
struct ExitEdge {
    u: usize,
    z: usize,
    /// The block that now branches to the merge for this edge.
    src: usize,
}

struct Work {
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    consts: Vec<(Ty, Const)>,
    types: Vec<TypeDef>,
    const_ids: HashMap<(Ty, Const), u32>,
    entry: usize,
    orig_blocks: usize,
    orig_insts: usize,
    loops: Vec<LoopInfo>,
    /// Selection header -> its merge block.
    sel: HashMap<usize, usize>,
    unreachable_merges: Vec<usize>,
    /// Copy shared pure `ret` blocks per predecessor before structurizing.
    dup_returns: bool,
    /// Use the ladder for selections with several joins (see `Work::ladder`).
    ladder_mode: bool,
    clones: Vec<(u32, u32)>,
    /// Funnels built so far (bounded, see `MAX_FUNNELS`).
    funnels: usize,
    /// What [`Work::analyze`] made last. Each selection asks for it, and most
    /// find the graph as the one before left it.
    last: RefCell<Option<Rc<An>>>,
}

/// Tail duplication: at most this many blocks / instructions per copy.
const MAX_TAIL_BLOCKS: usize = 8;
const MAX_TAIL_INSTS: usize = 16;
/// Funnels per shader; every funnel strictly moves the dispatch downwards,
/// the bound only guards against pathological graphs.
const MAX_FUNNELS: usize = 32;

impl Work {
    fn new(
        blocks: Vec<Block>,
        insts: Vec<Inst>,
        consts: Vec<(Ty, Const)>,
        types: Vec<TypeDef>,
        entry: usize,
    ) -> Work {
        let mut const_ids = HashMap::new();
        for (i, (t, c)) in consts.iter().enumerate() {
            const_ids.entry((*t, c.clone())).or_insert(i as u32);
        }
        Work {
            orig_blocks: blocks.len(),
            orig_insts: insts.len(),
            blocks,
            insts,
            consts,
            types,
            const_ids,
            entry,
            loops: Vec::new(),
            sel: HashMap::new(),
            unreachable_merges: Vec::new(),
            dup_returns: false,
            ladder_mode: false,
            clones: Vec::new(),
            funnels: 0,
            last: RefCell::new(None),
        }
    }

    // ---- analysis ----

    fn analyze(&self) -> Rc<An> {
        let mut last = self.last.borrow_mut();
        if let Some(an) = &*last
            && an.of.0 == self.entry
            && an.of.1.len() == self.blocks.len()
            && an
                .of
                .1
                .iter()
                .zip(&self.blocks)
                .all(|(s, b)| *s == succs(b.term))
        {
            return an.clone();
        }
        let an = Rc::new(self.analyze_anew());
        *last = Some(an.clone());
        an
    }

    fn analyze_anew(&self) -> An {
        let n = self.blocks.len();
        let mut reached = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(self.entry, 0)];
        reached[self.entry] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            let s = succs(self.blocks[b].term);
            if k < s.len {
                let z = s.to[k];
                if !reached[z] {
                    reached[z] = true;
                    stack.push((z, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = post.iter().rev().copied().collect();
        let mut rpo_num = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_num[b] = i;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &rpo {
            for &z in succs(self.blocks[b].term).as_slice() {
                preds[z].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[self.entry] = self.entry;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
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
                            while rpo_num[x] > rpo_num[y] {
                                x = idom[x];
                            }
                            while rpo_num[y] > rpo_num[x] {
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
        let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            kids[idom[b]].push(b);
        }
        let mut tin = vec![0usize; n];
        let mut tout = vec![0usize; n];
        let mut timer = 1usize;
        let mut st: Vec<(usize, usize)> = vec![(self.entry, 0)];
        while let Some(top) = st.last_mut() {
            let (b, k) = *top;
            if k < kids[b].len() {
                top.1 += 1;
                let c = kids[b][k];
                tin[c] = timer;
                timer += 1;
                st.push((c, 0));
            } else {
                tout[b] = timer - 1;
                st.pop();
            }
        }
        An {
            of: (
                self.entry,
                self.blocks.iter().map(|b| succs(b.term)).collect(),
            ),
            n,
            reached,
            preds,
            rpo,
            rpo_num,
            kids,
            tin,
            tout,
        }
    }

    fn check_reducible(&self, an: &An) -> Result<(), String> {
        for &u in &an.rpo {
            for &z in succs(self.blocks[u].term).as_slice() {
                if an.rpo_num[z] <= an.rpo_num[u] && !an.dom(z, u) {
                    return Err(format!(
                        "irreducible CFG: edge {u} -> {z} enters a loop away from its header"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Back-edge sources per header, in reverse post-order of the headers.
    fn headers(&self, an: &An) -> Vec<(usize, Vec<usize>)> {
        let mut out = Vec::new();
        for &h in &an.rpo {
            let latches: Vec<usize> = an.preds[h]
                .iter()
                .copied()
                .filter(|&p| an.dom(h, p))
                .collect();
            if !latches.is_empty() {
                out.push((h, latches));
            }
        }
        out
    }

    // ---- mutation helpers ----

    fn new_block(&mut self, term: Option<Term>) -> usize {
        self.blocks.push(Block {
            phis: Vec::new(),
            body: Vec::new(),
            term,
        });
        self.blocks.len() - 1
    }

    fn set_succ(&mut self, p: usize, old: usize, new: usize) {
        self.blocks[p].term = match self.blocks[p].term {
            Some(Term::Br(t)) if t == old => Some(Term::Br(new)),
            Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(
                c,
                if t == old { new } else { t },
                if f == old { new } else { f },
            )),
            other => other,
        };
    }

    fn ty_int(&mut self, bits: u32) -> Ty {
        if let Some(i) = self.types.iter().position(|t| *t == TypeDef::Int(bits)) {
            return Ty(i as u32);
        }
        self.types.push(TypeDef::Int(bits));
        Ty(self.types.len() as u32 - 1)
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        if let Some(&i) = self.const_ids.get(&(ty, c.clone())) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push((ty, c.clone()));
        self.const_ids.insert((ty, c), i);
        V::Const(i)
    }

    fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }

    fn new_phi(&mut self, b: usize, ty: Ty, entries: Vec<(V, usize)>) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(entries),
        });
        self.blocks[b].phis.push(i);
        V::Inst(i)
    }

    fn push_inst(&mut self, b: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[b].body.push(i);
        V::Inst(i)
    }

    fn phi_entries(&self, phi: u32) -> Vec<(V, usize)> {
        match &self.insts[phi as usize].op {
            Op::Phi(e) => e.clone(),
            _ => Vec::new(),
        }
    }

    fn set_phi_entries(&mut self, phi: u32, entries: Vec<(V, usize)>) {
        self.insts[phi as usize].op = Op::Phi(entries);
    }

    fn rename_phi_pred(&mut self, z: usize, old: usize, new: usize) {
        for p in self.blocks[z].phis.clone() {
            if let Op::Phi(e) = &mut self.insts[p as usize].op {
                for x in e.iter_mut() {
                    if x.1 == old {
                        x.1 = new;
                    }
                }
            }
        }
    }

    /// Puts a new block `N` on every edge `p -> z` for `p` in `preds`
    /// (`N: br z`). `z`'s phi entries from those predecessors move to `N`:
    /// one entry per phi, a new phi in `N` when the values differ.
    fn interpose(&mut self, preds: &[usize], z: usize) -> usize {
        let n = self.new_block(Some(Term::Br(z)));
        let mut set: Vec<usize> = Vec::with_capacity(preds.len());
        for &p in preds {
            if !set.contains(&p) {
                set.push(p);
            }
        }
        for &p in &set {
            self.set_succ(p, z, n);
        }
        for pidx in self.blocks[z].phis.clone() {
            let ty = self.insts[pidx as usize].ty;
            let ents = self.phi_entries(pidx);
            let (moved, mut kept): (Vec<_>, Vec<_>) =
                ents.into_iter().partition(|(_, p)| set.contains(p));
            if moved.is_empty() {
                continue;
            }
            let v = if moved.iter().all(|(v, _)| *v == moved[0].0) {
                moved[0].0
            } else {
                self.new_phi(n, ty, moved)
            };
            kept.push((v, n));
            self.set_phi_entries(pidx, kept);
        }
        n
    }

    // ---- driver ----

    fn run(mut self) -> Result<StructuredCfg, String> {
        match self.run_steps() {
            Ok(order) => Ok(self.assemble(order)),
            Err(e) if cfg!(test) => Err(format!(
                "{e}
{}",
                self.dump()
            )),
            Err(e) => Err(e),
        }
    }

    /// The blocks, terminators and merges, one line each (for test failures).
    #[cfg(test)]
    fn dump(&self) -> String {
        let mut s = String::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            let mut tags = String::new();
            if let Some(li) = self.loops.iter().find(|l| l.header == b) {
                tags += &format!(" LOOP(m={}, c={})", li.merge, li.cont);
            }
            if let Some(t) = self.sel.get(&b) {
                tags += &format!(" SEL(m={t})");
            }
            let term = match blk.term {
                Some(Term::Br(t)) => format!("br {t}"),
                Some(Term::CondBr(_, t, f)) => format!("cond {t} {f}"),
                Some(Term::Ret) => "ret".to_string(),
                None => "unreachable".to_string(),
            };
            s += &format!(
                "  b{b}: {term}{tags}
"
            );
        }
        s
    }

    #[cfg(not(test))]
    fn dump(&self) -> String {
        String::new()
    }

    fn run_steps(&mut self) -> Result<Vec<usize>, String> {
        if self.entry >= self.blocks.len() {
            return Err("entry block out of range".into());
        }
        let an0 = self.analyze();
        self.check_reducible(&an0)?;
        let before = self.ssa_violations(&an0);

        // CondBr(c, t, t) -> Br(t).
        for b in 0..self.blocks.len() {
            if let Some(Term::CondBr(_, t, f)) = self.blocks[b].term {
                if t == f {
                    self.blocks[b].term = Some(Term::Br(t));
                }
            }
        }
        if self.dup_returns {
            self.duplicate_returns();
        }
        // The entry block must not be a branch target.
        if !an0.preds[self.entry].is_empty() {
            let e0 = self.new_block(Some(Term::Br(self.entry)));
            self.entry = e0;
        }

        // Loops, innermost first.
        let mut done: HashSet<usize> = HashSet::new();
        loop {
            let an = self.analyze();
            let mut best: Option<(usize, usize)> = None;
            for (h, latches) in self.headers(&an) {
                if done.contains(&h) {
                    continue;
                }
                let size = natural_loop(&an, h, &latches)
                    .iter()
                    .filter(|&&b| b)
                    .count();
                if best.is_none_or(|(s, _)| size < s) {
                    best = Some((size, h));
                }
            }
            let Some((_, h)) = best else { break };
            self.process_loop(h)?;
            done.insert(h);
        }

        // Selections, outermost first.
        let an = self.analyze();
        let todo: Vec<usize> = an
            .rpo
            .iter()
            .copied()
            .filter(|&b| {
                matches!(self.blocks[b].term, Some(Term::CondBr(..)))
                    && !self.is_loop_cond(b)
                    && !self.is_cont_cond(b)
            })
            .collect();
        // Headers are taken in the current reverse post-order (dominators
        // first); tail copies and funnels add new headers while it runs.
        let mut pending: Vec<usize> = todo;
        let mut rounds = 0usize;
        while !pending.is_empty() {
            rounds += 1;
            if rounds > 200_000 {
                return Err("selection worklist did not converge".into());
            }
            let an = self.analyze();
            let key = |b: usize| {
                if b < an.n && an.reached[b] {
                    an.rpo_num[b]
                } else {
                    usize::MAX
                }
            };
            let mut best = 0usize;
            for (i, &b) in pending.iter().enumerate() {
                if key(b) < key(pending[best]) {
                    best = i;
                }
            }
            let s = pending.remove(best);
            let extra = self.structurize_selection(s)?;
            pending.extend(extra);
        }

        let order = self.compute_order();
        self.validate(&order)?;
        let an = self.analyze();
        let after = self.ssa_violations(&an);
        if let Some(&(u, d)) = after.difference(&before).next() {
            return Err(format!(
                "structurizer broke SSA dominance: user {u:#x} of instruction {d}"
            ));
        }
        Ok(order)
    }

    fn assemble(self, order: Vec<usize>) -> StructuredCfg {
        let an = self.analyze();
        let nb = self.blocks.len();
        let mut loop_merges = vec![None; nb];
        for li in &self.loops {
            loop_merges[li.header] = Some((li.merge, li.cont));
        }
        let mut sel_merges = vec![None; nb];
        for (&s, &t) in &self.sel {
            sel_merges[s] = Some(t);
        }
        let unreachable_merges: Vec<usize> =
            order.iter().copied().filter(|&b| !an.reached[b]).collect();
        StructuredCfg {
            blocks: self.blocks,
            insts: self.insts,
            consts: self.consts,
            types: self.types,
            entry: self.entry,
            rpo: order,
            loop_merges,
            sel_merges,
            unreachable_merges,
            clones: self.clones,
            orig_blocks: self.orig_blocks,
            orig_insts: self.orig_insts,
        }
    }

    /// Gives every predecessor but the first of a shared `ret` block (only
    /// pure instructions, at most 16) its own copy.
    fn duplicate_returns(&mut self) {
        let an = self.analyze();
        for &r in &an.rpo {
            if r == self.entry || !matches!(self.blocks[r].term, Some(Term::Ret) | None) {
                continue;
            }
            let preds = an.preds[r].clone();
            let body = self.blocks[r].body.clone();
            let pure = body.iter().all(|&i| {
                matches!(
                    self.insts[i as usize].op,
                    Op::Bin(..)
                        | Op::Cast(..)
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Extract(..)
                        | Op::Gep(..)
                        | Op::Load(..)
                )
            });
            if preds.len() < 2 || body.len() > 16 || !pure {
                continue;
            }
            for &p in &preds[1..] {
                let mut map: HashMap<V, V> = HashMap::new();
                for ph in self.blocks[r].phis.clone() {
                    if let Some((v, _)) = self.phi_entries(ph).into_iter().find(|(_, pb)| *pb == p)
                    {
                        map.insert(V::Inst(ph), v);
                    }
                }
                let c = self.new_block(self.blocks[r].term);
                for &i in &body {
                    let ty = self.insts[i as usize].ty;
                    let mut op = self.insts[i as usize].op.clone();
                    map_operands(&mut op, &mut |v| map.get(&v).copied().unwrap_or(v));
                    let nv = self.push_inst(c, ty, op);
                    if let V::Inst(n) = nv {
                        self.clones.push((n, i));
                    }
                    map.insert(V::Inst(i), nv);
                }
                self.set_succ(p, r, c);
                for ph in self.blocks[r].phis.clone() {
                    let kept: Vec<(V, usize)> = self
                        .phi_entries(ph)
                        .into_iter()
                        .filter(|(_, pb)| *pb != p)
                        .collect();
                    self.set_phi_entries(ph, kept);
                }
            }
        }
    }

    /// A continue block that branches to the header or the merge (the do-while shape).
    fn is_cont_cond(&self, b: usize) -> bool {
        matches!(self.blocks[b].term, Some(Term::CondBr(..)))
            && self.loops.iter().any(|l| l.cont == b)
    }

    /// A loop header whose `CondBr` keeps one successor `M` (the `while` shape).
    fn is_loop_cond(&self, b: usize) -> bool {
        let Some(li) = self.loops.iter().find(|l| l.header == b) else {
            return false;
        };
        match self.blocks[b].term {
            Some(Term::CondBr(_, t, f)) => t == li.merge || f == li.merge,
            _ => false,
        }
    }

    // ---- loops ----

    fn process_loop(&mut self, h: usize) -> Result<(), String> {
        let an = self.analyze();
        let latches: Vec<usize> = an.preds[h]
            .iter()
            .copied()
            .filter(|&p| an.dom(h, p))
            .collect();
        if latches.is_empty() {
            return Ok(());
        }
        let mut body = natural_loop(&an, h, &latches);
        for li in &self.loops {
            if li.header != h && body[li.header] {
                for &b in &li.region {
                    body[b] = true;
                }
            }
        }

        // A single outside predecessor: the preheader.
        let outside: Vec<usize> = an.preds[h].iter().copied().filter(|&p| !body[p]).collect();
        if outside.len() >= 2 {
            self.interpose(&outside, h);
        }

        // One continue block that holds the only back-edge.
        // A lone latch is reused when it is `br H`, or `cond(c, H, exit)` (the
        // do-while shape: a continue block may branch to the header or the merge).
        let l0 = latches[0];
        let reusable = latches.len() == 1
            && l0 != h
            && match self.blocks[l0].term {
                Some(Term::Br(t)) => t == h,
                Some(Term::CondBr(_, a, b)) => (a == h && !body[b]) || (b == h && !body[a]),
                _ => false,
            }
            && !self.loops.iter().any(|l| l.merge == l0 || l.cont == l0);
        let cont = if reusable {
            l0
        } else {
            self.interpose(&latches, h)
        };
        grow(&mut body, self.blocks.len());
        body[cont] = true;

        // Exit edges, in reverse post-order of their sources.
        let an = self.analyze();
        grow(&mut body, an.n);
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &u in &an.rpo {
            if !body[u] {
                continue;
            }
            for &z in succs(self.blocks[u].term).as_slice() {
                if !body[z] {
                    edges.push((u, z));
                }
            }
        }
        let mut targets: Vec<usize> = Vec::new();
        for &(_, z) in &edges {
            if !targets.contains(&z) {
                targets.push(z);
            }
        }

        let mut cascade: Vec<usize> = Vec::new();
        let m = if edges.is_empty() {
            let m = self.new_block(None);
            self.unreachable_merges.push(m);
            m
        } else if targets.len() == 1 {
            let srcs: Vec<usize> = edges.iter().map(|e| e.0).collect();
            self.interpose(&srcs, targets[0])
        } else {
            self.build_exit_dispatch(&edges, &targets, &mut cascade)?
        };

        // The header only keeps a CondBr that has `M` as a successor.
        if let Some(Term::CondBr(c, a, b)) = self.blocks[h].term {
            if a != m && b != m {
                let h2 = self.new_block(Some(Term::CondBr(c, a, b)));
                self.blocks[h].term = Some(Term::Br(h2));
                self.rename_phi_pred(a, h, h2);
                self.rename_phi_pred(b, h, h2);
            }
        }

        // The loop's region and the LCSSA phis for values used past `M`.
        let an = self.analyze();
        let mut region = vec![false; an.n];
        for b in 0..an.n {
            region[b] = an.reached[b] && an.dom(h, b) && !(an.reached[m] && an.dom(m, b));
        }
        self.repair_lcssa(&an, m, &region)?;
        let mut list: Vec<usize> = (0..an.n).filter(|&b| region[b]).collect();
        list.push(m);
        list.extend(cascade);
        self.loops.push(LoopInfo {
            header: h,
            merge: m,
            cont,
            region: list,
        });
        Ok(())
    }

    /// Builds the merge block `M` of a loop with several exit targets. Every
    /// exit edge `u -> z` ends up as `src -> M` (`src` is `u`, or a new edge
    /// block when `u` has two exit edges); `M` selects the target.
    fn build_exit_dispatch(
        &mut self,
        exits: &[(usize, usize)],
        targets: &[usize],
        cascade: &mut Vec<usize>,
    ) -> Result<usize, String> {
        let m = self.new_block(None);
        let i32t = self.ty_int(32);
        let i1t = self.ty_int(1);

        let mut per_u: HashMap<usize, usize> = HashMap::new();
        for &(u, _) in exits {
            *per_u.entry(u).or_insert(0) += 1;
        }
        let mut edges: Vec<ExitEdge> = Vec::with_capacity(exits.len());
        for &(u, z) in exits {
            let src = if per_u[&u] == 1 {
                self.set_succ(u, z, m);
                u
            } else {
                let x = self.new_block(Some(Term::Br(m)));
                self.set_succ(u, z, x);
                x
            };
            edges.push(ExitEdge { u, z, src });
        }

        // Selector: one constant per target.
        let mut sel_entries = Vec::with_capacity(edges.len());
        for e in &edges {
            let zi = targets.iter().position(|&t| t == e.z).unwrap();
            let k = self.constant(i32t, Const::Int(zi as i64));
            sel_entries.push((k, e.src));
        }
        let sel = self.new_phi(m, i32t, sel_entries);

        // Forwarding phis for the phis of every exit target.
        let mut pending: Vec<(u32, V, usize)> = Vec::new();
        for (zi, &z) in targets.iter().enumerate() {
            let to_z: Vec<usize> = edges.iter().filter(|e| e.z == z).map(|e| e.u).collect();
            for pidx in self.blocks[z].phis.clone() {
                let ty = self.insts[pidx as usize].ty;
                let ents = self.phi_entries(pidx);
                let mut fe = Vec::with_capacity(edges.len());
                for e in &edges {
                    let v = if e.z == z {
                        match ents.iter().find(|(_, p)| *p == e.u) {
                            Some((v, _)) => *v,
                            None => {
                                return Err(format!(
                                    "phi {pidx} in block {z} has no entry for exit edge {} -> {z}",
                                    e.u
                                ));
                            }
                        }
                    } else {
                        self.undef(ty)
                    };
                    fe.push((v, e.src));
                }
                let f = self.new_phi(m, ty, fe);
                let kept: Vec<(V, usize)> = ents
                    .into_iter()
                    .filter(|(_, p)| !to_z.contains(p))
                    .collect();
                self.set_phi_entries(pidx, kept);
                pending.push((pidx, f, zi));
            }
        }

        // The cascade: sel == 0 -> e0, else sel == 1 -> e1, ...
        let mut branch_of = vec![m; targets.len()];
        let mut cur = m;
        for i in 0..targets.len() - 1 {
            let k = self.constant(i32t, Const::Int(i as i64));
            let c = self.push_inst(cur, i1t, Op::Cmp(pred::EQ, sel, k));
            if i + 2 == targets.len() {
                self.blocks[cur].term = Some(Term::CondBr(c, targets[i], targets[i + 1]));
                branch_of[i] = cur;
                branch_of[i + 1] = cur;
            } else {
                let next = self.new_block(None);
                cascade.push(next);
                self.blocks[cur].term = Some(Term::CondBr(c, targets[i], next));
                branch_of[i] = cur;
                cur = next;
            }
        }
        for (pidx, f, zi) in pending {
            let mut ents = self.phi_entries(pidx);
            ents.push((f, branch_of[zi]));
            self.set_phi_entries(pidx, ents);
        }
        Ok(m)
    }

    /// Values defined in `region` (a loop) that are used where their block no
    /// longer dominates the use, but `m` does, go through a phi in `m`.
    fn repair_lcssa(&mut self, an: &An, m: usize, region: &[bool]) -> Result<(), String> {
        let place = self.places();
        let need = |d: u32, ub: usize| -> bool {
            match place[d as usize] {
                Some((db, _)) => region[db] && an.reached[ub] && !an.dom(db, ub) && an.dom(m, ub),
                None => false,
            }
        };
        // Pass 1: which definitions need a phi.
        let mut defs: Vec<u32> = Vec::new();
        let mut noted = vec![false; self.insts.len()];
        let mut note = |d: u32, ub: usize, defs: &mut Vec<u32>| {
            if need(d, ub) && !std::mem::replace(&mut noted[d as usize], true) {
                defs.push(d);
            }
        };
        for &b in &an.rpo {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(ents) = &self.insts[p as usize].op {
                    for &(v, pb) in ents {
                        if let V::Inst(d) = v {
                            note(d, pb, &mut defs);
                        }
                    }
                }
            }
            for &i in &self.blocks[b].body {
                for_each_use(&self.insts[i as usize].op, &mut |v| {
                    if let V::Inst(d) = v {
                        note(d, b, &mut defs);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(d), _, _)) = self.blocks[b].term {
                note(d, b, &mut defs);
            }
        }
        if defs.is_empty() {
            return Ok(());
        }
        // Handles are tracked symbolically by the emitter; a phi of them has no handle.
        for &d in &defs {
            let ty = self.insts[d as usize].ty;
            if matches!(
                self.types.get(ty.0 as usize),
                Some(TypeDef::Struct(Some(name), _)) if name == "dx.types.Handle"
            ) {
                return Err(format!("resource handle {d} is used past a loop exit"));
            }
        }
        // Pass 2: the phis.
        let mut map: HashMap<u32, V> = HashMap::new();
        for d in defs {
            let ty = self.insts[d as usize].ty;
            let db = place[d as usize].unwrap().0;
            let mut ents = Vec::new();
            for &p in &an.preds[m] {
                let v = if an.dom(db, p) {
                    V::Inst(d)
                } else {
                    self.undef(ty)
                };
                ents.push((v, p));
            }
            let phi = self.new_phi(m, ty, ents);
            map.insert(d, phi);
        }
        // Pass 3: rewrite the uses (the new phis name `d` only at the ends of
        // `m`'s predecessors, where `need` is false).
        let rewrite = |v: V, ub: usize| -> V {
            if let V::Inst(d) = v {
                if need(d, ub) {
                    if let Some(&p) = map.get(&d) {
                        return p;
                    }
                }
            }
            v
        };
        let blocks_n = an.n;
        for b in 0..blocks_n {
            if !an.reached[b] {
                continue;
            }
            for p in self.blocks[b].phis.clone() {
                if let Op::Phi(ents) = &mut self.insts[p as usize].op {
                    for e in ents.iter_mut() {
                        e.0 = rewrite(e.0, e.1);
                    }
                }
            }
            for i in self.blocks[b].body.clone() {
                map_operands(&mut self.insts[i as usize].op, &mut |v| rewrite(v, b));
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(rewrite(c, b), t, f));
            }
        }
        Ok(())
    }

    // ---- selections ----

    fn construct_of(&self, an: &An, li: &LoopInfo) -> Vec<bool> {
        (0..an.n)
            .map(|b| {
                an.reached[b]
                    && an.dom(li.header, b)
                    && !(an.reached[li.merge] && an.dom(li.merge, b))
            })
            .collect()
    }

    /// The innermost loop construct that holds `s` (other than as its header).
    fn loop_ctx(&self, an: &An, s: usize) -> Option<LoopCtx> {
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
    fn structurize_selection(&mut self, s: usize) -> Result<Vec<usize>, String> {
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

    // ---- order ----

    /// Reverse post-order over the real edges plus header -> merge / continue
    /// edges, visiting merges first so they land after their construct.
    fn compute_order(&self) -> Vec<usize> {
        let n = self.blocks.len();
        let loop_of: HashMap<usize, (usize, usize)> = self
            .loops
            .iter()
            .map(|l| (l.header, (l.merge, l.cont)))
            .collect();
        let children = |b: usize| -> Vec<usize> {
            let mut v = Vec::new();
            if let Some(&(m, c)) = loop_of.get(&b) {
                v.push(m);
                v.push(c);
            }
            if let Some(&t) = self.sel.get(&b) {
                v.push(t);
            }
            v.extend_from_slice(succs(self.blocks[b].term).as_slice());
            v
        };
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut st: Vec<(usize, Vec<usize>, usize)> = vec![(self.entry, children(self.entry), 0)];
        seen[self.entry] = true;
        while let Some(top) = st.last_mut() {
            if top.2 < top.1.len() {
                let z = top.1[top.2];
                top.2 += 1;
                if !seen[z] {
                    seen[z] = true;
                    let ch = children(z);
                    st.push((z, ch, 0));
                }
            } else {
                post.push(top.0);
                st.pop();
            }
        }
        post.reverse();
        post
    }

    // ---- SSA bookkeeping ----

    fn places(&self) -> Vec<Option<(usize, usize)>> {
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
    fn ssa_violations(&self, an: &An) -> HashSet<(u32, u32)> {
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

    fn validate(&self, order: &[usize]) -> Result<(), String> {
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

// ---------------------------------------------------------------------------
// Tests: random CFGs, checked for the same behaviour and for structure
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Bin;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn chance(&mut self, pct: usize) -> bool {
            self.below(100) < pct
        }
    }

    struct Prog {
        blocks: Vec<Block>,
        insts: Vec<Inst>,
        consts: Vec<(Ty, Const)>,
        types: Vec<TypeDef>,
    }

    /// A random CFG with phis, arithmetic and an "oracle" call in every
    /// conditional block; SSA is valid by construction.
    fn gen_prog(rng: &mut Rng) -> Prog {
        let n = 3 + rng.below(12);
        let mut blocks: Vec<Block> = (0..n).map(|_| Block::default()).collect();
        for b in 0..n {
            let pick = |rng: &mut Rng| -> usize {
                if rng.chance(78) {
                    (b + 1 + rng.below(n - 1)).min(n - 1)
                } else {
                    rng.below(n)
                }
            };
            let r = rng.below(100);
            blocks[b].term = if b == n - 1 || r < 8 {
                Some(Term::Ret)
            } else if r < 45 {
                Some(Term::Br(pick(rng)))
            } else {
                Some(Term::CondBr(V::Const(0), pick(rng), pick(rng)))
            };
        }
        decorate(rng, blocks)
    }

    /// A structured program (nested if / loop with breaks, continues, early
    /// returns and multi-level breaks): what a compiler's output looks like.
    fn gen_struct(rng: &mut Rng) -> Prog {
        struct B {
            blocks: Vec<Block>,
        }
        impl B {
            fn new_block(&mut self) -> usize {
                self.blocks.push(Block::default());
                self.blocks.len() - 1
            }
            fn br(&mut self, a: usize, t: usize) {
                self.blocks[a].term = Some(Term::Br(t));
            }
            fn cond(&mut self, a: usize, t: usize, f: usize) {
                self.blocks[a].term = Some(Term::CondBr(V::Const(0), t, f));
            }
            fn stmts(
                &mut self,
                rng: &mut Rng,
                mut cur: usize,
                depth: u32,
                loops: &mut Vec<(usize, usize)>,
            ) -> Option<usize> {
                for _ in 0..1 + rng.below(3) {
                    let r = rng.below(100);
                    if r < 20 && depth < 4 {
                        // if / else
                        let (t, f, j) = (self.new_block(), self.new_block(), self.new_block());
                        self.cond(cur, t, f);
                        let a = self.stmts(rng, t, depth + 1, loops);
                        let b = self.stmts(rng, f, depth + 1, loops);
                        if let Some(a) = a {
                            self.br(a, j);
                        }
                        if let Some(b) = b {
                            self.br(b, j);
                        }
                        if a.is_none() && b.is_none() {
                            return None;
                        }
                        cur = j;
                    } else if r < 30 && depth < 4 {
                        // if without else
                        let (t, j) = (self.new_block(), self.new_block());
                        self.cond(cur, t, j);
                        if let Some(a) = self.stmts(rng, t, depth + 1, loops) {
                            self.br(a, j);
                        }
                        cur = j;
                    } else if r < 48 && depth < 3 {
                        // loop: while-style, do-while-style or infinite
                        let h = self.new_block();
                        let brk = self.new_block();
                        self.br(cur, h);
                        let kind = rng.below(3);
                        let body = self.new_block();
                        let latch = self.new_block();
                        match kind {
                            0 => {
                                // while: H: if c body else brk
                                self.cond(h, body, brk);
                                loops.push((h, brk));
                                if let Some(e) = self.stmts(rng, body, depth + 1, loops) {
                                    self.br(e, h);
                                }
                            }
                            1 => {
                                // do-while: latch: if c H else brk
                                self.br(h, body);
                                loops.push((latch, brk));
                                if let Some(e) = self.stmts(rng, body, depth + 1, loops) {
                                    self.br(e, latch);
                                }
                                self.cond(latch, h, brk);
                            }
                            _ => {
                                // infinite: exits only by break
                                self.br(h, body);
                                loops.push((h, brk));
                                if let Some(e) = self.stmts(rng, body, depth + 1, loops) {
                                    self.br(e, h);
                                }
                            }
                        }
                        loops.pop();
                        cur = brk;
                    } else if r < 62 && !loops.is_empty() {
                        // conditional break / continue (possibly out of an outer loop)
                        let lvl = if rng.chance(70) {
                            loops.len() - 1
                        } else {
                            rng.below(loops.len())
                        };
                        let target = if rng.chance(55) {
                            loops[lvl].1
                        } else {
                            loops[lvl].0
                        };
                        let next = self.new_block();
                        if rng.chance(50) {
                            self.cond(cur, target, next);
                        } else {
                            self.cond(cur, next, target);
                        }
                        cur = next;
                    } else if r < 68 && !loops.is_empty() {
                        let lvl = if rng.chance(70) {
                            loops.len() - 1
                        } else {
                            rng.below(loops.len())
                        };
                        let target = if rng.chance(55) {
                            loops[lvl].1
                        } else {
                            loops[lvl].0
                        };
                        self.br(cur, target);
                        return None;
                    } else if r < 74 {
                        self.blocks[cur].term = Some(Term::Ret);
                        return None;
                    } else if r < 80 {
                        // early return under a condition
                        let (t, j) = (self.new_block(), self.new_block());
                        self.cond(cur, t, j);
                        self.blocks[t].term = Some(Term::Ret);
                        cur = j;
                    }
                }
                Some(cur)
            }
        }
        let mut b = B { blocks: Vec::new() };
        let e = b.new_block();
        let mut loops = Vec::new();
        if let Some(end) = b.stmts(rng, e, 0, &mut loops) {
            b.blocks[end].term = Some(Term::Ret);
        }
        // blocks that were never terminated (unreachable leftovers) return
        for blk in &mut b.blocks {
            if blk.term.is_none() {
                blk.term = Some(Term::Ret);
            }
        }
        decorate(rng, b.blocks)
    }

    fn decorate(rng: &mut Rng, blocks: Vec<Block>) -> Prog {
        let n = blocks.len();
        let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
        let i32t = Ty(0);
        let i1t = Ty(1);
        let consts: Vec<(Ty, Const)> = (0..4).map(|i| (i32t, Const::Int(i + 1))).collect();
        let mut w = Work::new(blocks, Vec::new(), consts, types, 0);
        let an = w.analyze();
        // values: oracle calls, adds, phis
        let mut insts: Vec<Inst> = Vec::new();
        let mut defs_in: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut phi_list: Vec<(usize, u32)> = Vec::new();
        for &b in &an.rpo {
            if an.preds[b].len() >= 2 && rng.chance(80) || an.preds[b].len() == 1 && rng.chance(10)
            {
                let i = insts.len() as u32;
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Phi(Vec::new()),
                });
                w.blocks[b].phis.push(i);
                defs_in[b].push(i);
                phi_list.push((b, i));
            }
            let avail = |defs_in: &Vec<Vec<u32>>, b: usize| -> Vec<u32> {
                let mut v = Vec::new();
                for &d in &an.rpo {
                    if d == b || an.dom(d, b) && d != b {
                        v.extend(defs_in[d].iter().copied());
                    }
                }
                v
            };
            for _ in 0..rng.below(3) {
                let av = avail(&defs_in, b);
                let op = |rng: &mut Rng| -> V {
                    if av.is_empty() || rng.chance(25) {
                        V::Const(rng.below(4) as u32)
                    } else {
                        V::Inst(av[rng.below(av.len())])
                    }
                };
                let (x, y) = (op(rng), op(rng));
                let i = insts.len() as u32;
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Bin(Bin::Add, x, y),
                });
                w.blocks[b].body.push(i);
                defs_in[b].push(i);
            }
            if let Some(Term::CondBr(_, t, f)) = w.blocks[b].term {
                let i = insts.len() as u32;
                insts.push(Inst {
                    ty: i1t,
                    op: Op::Call(0, Vec::new()),
                });
                w.blocks[b].body.push(i);
                defs_in[b].push(i);
                w.blocks[b].term = Some(Term::CondBr(V::Inst(i), t, f));
            }
        }
        for &(b, i) in &phi_list {
            let mut ents = Vec::new();
            for &p in &an.preds[b] {
                let mut av: Vec<u32> = Vec::new();
                for &d in &an.rpo {
                    if an.dom(d, p) {
                        av.extend(
                            defs_in[d]
                                .iter()
                                .copied()
                                .filter(|&x| insts[x as usize].ty == i32t),
                        );
                    }
                }
                let v = if av.is_empty() || rng.chance(20) {
                    V::Const(rng.below(4) as u32)
                } else {
                    V::Inst(av[rng.below(av.len())])
                };
                ents.push((v, p));
            }
            insts[i as usize].op = Op::Phi(ents);
        }
        Prog {
            blocks: w.blocks,
            insts,
            consts: w.consts,
            types: w.types,
        }
    }

    /// Runs the CFG on an oracle bit stream; the trace holds (instruction,
    /// value) for the instructions below `limit`.
    fn exec(
        blocks: &[Block],
        insts: &[Inst],
        consts: &[(Ty, Const)],
        entry: usize,
        bits: u64,
        cap: usize,
        limit: usize,
        stop_after: usize,
        rename: &HashMap<u32, u32>,
    ) -> (Vec<(u32, i64)>, bool) {
        let mut vals: HashMap<u32, i64> = HashMap::new();
        let mut trace = Vec::new();
        let mut bit = 0u32;
        let mut prev = usize::MAX;
        let mut b = entry;
        let val = |vals: &HashMap<u32, i64>, v: V| -> i64 {
            match v {
                V::Const(i) => match consts[i as usize].1 {
                    Const::Int(x) => x,
                    _ => 0x5a5a,
                },
                V::Inst(i) => *vals.get(&i).unwrap_or(&0x7777),
                _ => 0,
            }
        };
        for _ in 0..cap {
            let blk = &blocks[b];
            let mut newv = Vec::new();
            for &p in &blk.phis {
                if let Op::Phi(ents) = &insts[p as usize].op {
                    let v = ents
                        .iter()
                        .find(|(_, pb)| *pb == prev)
                        .map(|e| val(&vals, e.0))
                        .unwrap_or(0x6666);
                    newv.push((p, v));
                }
            }
            for (p, v) in newv {
                vals.insert(p, v);
                let tp = rename.get(&p).copied().unwrap_or(p);
                if (tp as usize) < limit {
                    trace.push((tp, v));
                }
            }
            for &i in &blk.body {
                let v = match &insts[i as usize].op {
                    Op::Bin(_, a, c) => val(&vals, *a).wrapping_add(val(&vals, *c)),
                    Op::Call(..) => {
                        let r = ((bits >> (bit % 60)) ^ (bit as u64 * 0x9e37)) & 1;
                        bit += 1;
                        r as i64
                    }
                    Op::Cmp(_, a, c) => i64::from(val(&vals, *a) == val(&vals, *c)),
                    _ => 0,
                };
                vals.insert(i, v);
                let ti = rename.get(&i).copied().unwrap_or(i);
                if (ti as usize) < limit {
                    trace.push((ti, v));
                }
            }
            if trace.len() >= stop_after {
                return (trace, false);
            }
            match blk.term {
                Some(Term::Ret) | None => return (trace, true),
                Some(Term::Br(t)) => {
                    prev = b;
                    b = t;
                }
                Some(Term::CondBr(c, t, f)) => {
                    prev = b;
                    b = if val(&vals, c) != 0 { t } else { f };
                }
            }
        }
        (trace, false)
    }

    /// Reachability-based structure check, independent of dominators: every
    /// construct is single-entry and only leaves through its merge / break /
    /// continue.
    fn check_structure(sc: &StructuredCfg) -> Result<(), String> {
        let n = sc.blocks.len();
        let succ = |b: usize| succs(sc.blocks[b].term);
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut reach = vec![false; n];
        let mut st = vec![sc.entry];
        reach[sc.entry] = true;
        while let Some(b) = st.pop() {
            for &z in succ(b).as_slice() {
                preds[z].push(b);
                if !reach[z] {
                    reach[z] = true;
                    st.push(z);
                }
            }
        }
        // innermost enclosing loop per block: the smallest loop whose
        // header-reachable set (stopping at the merge) holds it
        let mut loops: Vec<(usize, usize, usize, Vec<bool>)> = Vec::new();
        for h in 0..n {
            if let Some((m, c)) = sc.loop_merges[h] {
                let mut seen = vec![false; n];
                let mut st = vec![h];
                seen[h] = true;
                while let Some(b) = st.pop() {
                    for &z in succ(b).as_slice() {
                        if z != m && !seen[z] {
                            seen[z] = true;
                            st.push(z);
                        }
                    }
                }
                loops.push((h, m, c, seen));
            }
        }
        for (h, m, c, seen) in &loops {
            for b in 0..n {
                if !seen[b] {
                    continue;
                }
                if b != *h {
                    for &p in &preds[b] {
                        if !seen[p] && reach[p] {
                            return Err(format!("loop {h}: block {b} entered from {p}"));
                        }
                    }
                }
                for &z in succ(b).as_slice() {
                    if !seen[z] && z != *m {
                        return Err(format!("loop {h}: {b} exits to {z}"));
                    }
                }
            }
            let _ = c;
        }
        for s in 0..n {
            let Some(t) = sc.sel_merges[s] else { continue };
            if !reach[s] {
                continue;
            }
            let encl = loops
                .iter()
                .filter(|l| l.3[s] && l.0 != s)
                .min_by_key(|l| l.3.iter().filter(|&&x| x).count());
            let mut seen = vec![false; n];
            let mut st = vec![s];
            seen[s] = true;
            while let Some(b) = st.pop() {
                for &z in succ(b).as_slice() {
                    let legal = encl.is_some_and(|l| z == l.1 || z == l.2);
                    if z != t && !legal && !seen[z] {
                        seen[z] = true;
                        st.push(z);
                    }
                }
            }
            for b in 0..n {
                if !seen[b] {
                    continue;
                }
                if b != s {
                    for &p in &preds[b] {
                        if reach[p] && !seen[p] {
                            return Err(format!("selection {s}: block {b} entered from {p}"));
                        }
                    }
                }
                for &z in succ(b).as_slice() {
                    let legal = encl.is_some_and(|l| z == l.1 || z == l.2);
                    if !seen[z] && z != t && !legal {
                        return Err(format!("selection {s}: {b} exits to {z}"));
                    }
                }
            }
        }
        Ok(())
    }

    fn show(sc: &StructuredCfg) -> String {
        let mut out = String::new();
        for &b in &sc.rpo {
            let blk = &sc.blocks[b];
            let term = match blk.term {
                Some(Term::Br(t)) => format!("br {t}"),
                Some(Term::CondBr(_, t, f)) => format!("cond {t} {f}"),
                Some(Term::Ret) => "ret".into(),
                None => "unreachable".into(),
            };
            let merge = match (sc.loop_merges[b], sc.sel_merges[b]) {
                (Some((m, c)), _) => format!("  OpLoopMerge {m} {c}"),
                (_, Some(m)) => format!("  OpSelectionMerge {m}"),
                _ => String::new(),
            };
            let phis: Vec<String> = blk
                .phis
                .iter()
                .map(|&p| format!("{:?}", sc.insts[p as usize].op))
                .collect();
            out += &format!(
                "b{b}: {term}{merge}  phis={phis:?}
"
            );
        }
        out
    }

    fn plain(terms: Vec<Option<Term>>) -> Vec<Block> {
        terms
            .into_iter()
            .map(|term| Block {
                phis: vec![],
                body: vec![],
                term,
            })
            .collect()
    }

    /// `while (c) { if (d) break_to_B; ... }`: two exit targets that rejoin.
    #[test]
    fn multi_exit_loop_gets_one_merge_and_a_dispatch() {
        let c = V::Const(0);
        let blocks = plain(vec![
            Some(Term::Br(1)),
            Some(Term::CondBr(c, 2, 5)),
            Some(Term::CondBr(c, 3, 4)),
            Some(Term::Br(1)),
            Some(Term::Br(6)),
            Some(Term::Br(7)),
            Some(Term::Br(7)),
            Some(Term::Ret),
        ]);
        let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
        let consts = vec![(Ty(1), Const::Int(1))];
        let sc = structurize_parts(blocks, vec![], consts, types, 0).unwrap();
        eprintln!("{}", show(&sc));
        let (m, cont) = sc.loop_merges[1].unwrap();
        assert_eq!(cont, 3, "the lone `br H` latch is the continue block");
        // every exit goes through the single merge
        for &b in &[1usize, 2] {
            assert!(succs(sc.blocks[b].term).as_slice().contains(&m));
        }
        assert!(sc.sel_merges[m].is_some(), "the dispatch is a selection");
    }

    /// Number of reachable predecessors of `b` in the structured CFG.
    fn pred_count(sc: &StructuredCfg, b: usize) -> usize {
        sc.rpo
            .iter()
            .filter(|&&u| {
                sc.blocks[u].term.is_some() && succs(sc.blocks[u].term).as_slice().contains(&b)
            })
            .count()
    }

    /// `&&` / `||` style early exits: the selection at block 1 leaves through
    /// two blocks (4, 5) that the other arm of block 0 also enters, and their
    /// tails are not small / acyclic (a loop), so they can't be copied. All
    /// forward edges into 4 and 5 go through one funnel instead.
    ///
    /// ```text
    /// 0: c ? 1 : 2     1: c ? 3 : 5     3: c ? 4 : 5     2: c ? 4 : 5
    /// 4 -> 6, 5 -> 6, 6 -> 7, 7: c ? 7 : 8 (self loop), 8: ret
    /// ```
    #[test]
    fn multi_exit_selection_with_shared_targets_gets_a_funnel() {
        let c = V::Const(0);
        let mut blocks = plain(vec![
            Some(Term::CondBr(c, 1, 2)),
            Some(Term::CondBr(c, 3, 5)),
            Some(Term::CondBr(c, 4, 5)),
            Some(Term::CondBr(c, 4, 5)),
            Some(Term::Br(6)),
            Some(Term::Br(6)),
            Some(Term::Br(7)),
            Some(Term::CondBr(c, 7, 8)),
            Some(Term::Ret),
        ]);
        // Block 4 is entered from 3 and 2, block 5 from 1, 3 and 2.
        let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
        let consts = vec![
            (Ty(1), Const::Int(1)),
            (Ty(0), Const::Int(10)),
            (Ty(0), Const::Int(20)),
            (Ty(0), Const::Int(30)),
        ];
        let insts = vec![
            Inst {
                ty: Ty(0),
                op: Op::Phi(vec![(V::Const(1), 3), (V::Const(2), 2)]),
            },
            Inst {
                ty: Ty(0),
                op: Op::Phi(vec![(V::Const(1), 1), (V::Const(2), 3), (V::Const(3), 2)]),
            },
        ];
        blocks[4].phis.push(0);
        blocks[5].phis.push(1);
        let sc = structurize_parts(blocks, insts, consts, types, 0).unwrap();
        eprintln!("{}", show(&sc));
        check_structure(&sc).unwrap();
        // 4 and 5 are only reachable from the dispatch now.
        assert_eq!(pred_count(&sc, 4), 1, "{}", show(&sc));
        assert_eq!(pred_count(&sc, 5), 1, "{}", show(&sc));
        for h in [0usize, 1, 2, 3] {
            assert!(sc.sel_merges[h].is_some(), "block {h} has no merge");
        }
    }

    /// Three outside targets, all small `ret` tails: every escaping source gets
    /// its own copy, no funnel is needed.
    #[test]
    fn multi_exit_selection_with_small_terminal_tails_is_copied() {
        let c = V::Const(0);
        let blocks = plain(vec![
            Some(Term::CondBr(c, 1, 2)), // 0
            Some(Term::CondBr(c, 3, 5)), // 1: exits to 5 and (via 3) to 4, 6
            Some(Term::CondBr(c, 4, 7)), // 2
            Some(Term::CondBr(c, 4, 6)), // 3
            Some(Term::Ret),             // 4
            Some(Term::Ret),             // 5
            Some(Term::Ret),             // 6
            Some(Term::CondBr(c, 5, 6)), // 7
        ]);
        let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
        let consts = vec![(Ty(1), Const::Int(1))];
        let sc = structurize_parts(blocks, vec![], consts, types, 0).unwrap();
        eprintln!("{}", show(&sc));
        check_structure(&sc).unwrap();
        // block 1's region is closed: the copies of the tails are inside it
        assert!(sc.sel_merges[1].is_some() && sc.sel_merges[3].is_some());
    }

    #[test]
    fn random_cfgs_keep_their_behaviour_and_become_structured() {
        let seed = std::env::var("CFG_FUZZ_SEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0x9e37_79b9_7f4a_7c15u64);
        let iters = std::env::var("CFG_FUZZ_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12000usize);
        let mut rng = Rng(seed);
        let mut ok = 0usize;
        let mut smallest: Vec<(usize, String)> = Vec::new();
        let mut errs: HashMap<String, usize> = HashMap::new();
        for it in 0..iters {
            let p = if it % 2 == 0 {
                gen_prog(&mut rng)
            } else {
                gen_struct(&mut rng)
            };
            if p.blocks
                .iter()
                .any(|b| succs(b.term).as_slice().contains(&0))
            {
                continue; // a real function's entry block has no predecessors
            }
            let n_insts = p.insts.len();
            let r = structurize_parts(
                p.blocks.clone(),
                p.insts.clone(),
                p.consts.clone(),
                p.types.clone(),
                0,
            );
            let sc = match r {
                Ok(sc) => sc,
                Err(e) => {
                    if it % 2 == 1 {
                        *errs
                            .entry(format!(
                                "STRUCT {}",
                                e.chars()
                                    .filter(|c| !c.is_ascii_digit())
                                    .take(40)
                                    .collect::<String>()
                            ))
                            .or_default() += 1;
                    }
                    if it % 2 == 1 && std::env::var("CFG_DEBUG").is_ok() {
                        let mut orig = String::new();
                        let an = Work::new(p.blocks.clone(), Vec::new(), Vec::new(), Vec::new(), 0)
                            .analyze();
                        let reach = an.rpo.len();
                        for (i, b) in p.blocks.iter().enumerate() {
                            if an.reached[i] {
                                orig += &format!(
                                    "  b{i}: {:?}
",
                                    b.term
                                );
                            }
                        }
                        smallest.push((
                            reach,
                            format!(
                                "=== {e}
--- original
{orig}"
                            ),
                        ));
                    }
                    if e.starts_with("phi") && std::env::var("CFG_DEBUG").is_ok() {
                        eprintln!("{e}");
                        for (i, b) in p.blocks.iter().enumerate() {
                            eprintln!("  b{i}: phis {:?} body {:?} {:?}", b.phis, b.body, b.term);
                        }
                        for (i, x) in p.insts.iter().enumerate() {
                            eprintln!("  i{i}: {:?}", x.op);
                        }
                        panic!("debug");
                    }
                    let key: String = e.chars().filter(|c| !c.is_ascii_digit()).take(40).collect();
                    *errs.entry(key).or_default() += 1;
                    continue;
                }
            };
            ok += 1;
            if let Err(e) = check_structure(&sc) {
                panic!("structure check failed: {e}");
            }
            for seed in 0..6u64 {
                let bits = rng.next() ^ seed;
                let none = HashMap::new();
                let (a, done_a) = exec(
                    &p.blocks,
                    &p.insts,
                    &p.consts,
                    0,
                    bits,
                    60,
                    n_insts,
                    usize::MAX,
                    &none,
                );
                let rename: HashMap<u32, u32> = sc.clones.iter().copied().collect();
                let (b, done_b) = exec(
                    &sc.blocks,
                    &sc.insts,
                    &sc.consts,
                    sc.entry,
                    bits,
                    60 * 8,
                    n_insts,
                    if done_a { usize::MAX } else { a.len() },
                    &rename,
                );
                // phis of a duplicated `ret` block are replaced by their values
                let skip: HashSet<u32> = p
                    .blocks
                    .iter()
                    .filter(|blk| matches!(blk.term, Some(Term::Ret) | None))
                    .flat_map(|blk| blk.phis.iter().copied())
                    .collect();
                let a: Vec<_> = a.into_iter().filter(|e| !skip.contains(&e.0)).collect();
                let b: Vec<_> = b.into_iter().filter(|e| !skip.contains(&e.0)).collect();
                if done_a {
                    assert!(done_b, "transformed program did not finish");
                    assert_eq!(a, b, "trace differs");
                } else {
                    assert!(b.len() >= a.len() || done_b);
                    let k = a.len().min(b.len());
                    assert_eq!(a[..k], b[..k], "trace prefix differs");
                }
            }
        }
        smallest.sort_by_key(|x| x.0);
        for (_, text) in smallest.iter().take(8) {
            eprintln!("{text}");
        }
        eprintln!("structurized {ok} programs; errors: {errs:?}");
        assert!(ok > 500, "too few programs structurized: {ok}");
    }
}
