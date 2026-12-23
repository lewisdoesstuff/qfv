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

mod check;
mod selections;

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
}

// ---------------------------------------------------------------------------
// Tests: random CFGs, checked for the same behaviour and for structure
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
