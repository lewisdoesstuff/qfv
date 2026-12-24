//! Guard-tree simplification (`VICTORY_SHADER_GUARD_SIMPLIFY`, on by
//! default; `=0` off): a SPIR-V pass over the direct emitter's modules.
//!
//! The structuriser (`victory_shader::structure::Bools`) writes every
//! console EXEC mask as an ROBDD over the program's compare results, and the
//! emitter spells each one out as a tree of `OpSelect bool` muxes and
//! `OpLogical*` operations in front of the guarded instruction. Two things
//! make those trees large (shader-bloat lab, `victory-notes/scratch/
//! shader-bloat-lab/REPORT.md`):
//! - **Outer predicates repeated in every nested region.** A region guarded
//!   by `s` is entered through `OpBranchConditional s`, and every guard
//!   inside it is `s & inner`, again over all of `s`'s compares
//!   (`7bdefdfd`: 18 guards of ~95 nodes over the same 12 compares, all
//!   inside the block the branch on those 12 compares leads to; `5cf00dc3`:
//!   4 outer compares in 112 guards). Every such compare stays live for the
//!   whole region: NVIDIA 255 registers where the console has 156 VGPRs.
//! - **A bad variable order.** Pairs `(a_k, b_k)` of `OR_k (a_k & b_k)` are
//!   interleaved in the BDD order, so the trees are exponential in the
//!   number of pairs.
//!
//! What the pass does, in a module with one function:
//! 1. **Guard roots.** A bool tree node is an `OpLogicalAnd/Or/Not/Equal/
//!    NotEqual`, `OpSelect` or `OpCopyObject` of scalar `bool` type; any
//!    other `bool` value (a compare, a phi, a group operation) is a *leaf*,
//!    an opaque input. A root is a node something other than a node uses
//!    (a value select, a branch, a phi, a ballot ...). Each root's exact
//!    function of its leaves is built as an ROBDD (variables ordered by where
//!    the leaves are made).
//! 2. **Path facts.** A block `T` whose only predecessor `A` ends in
//!    `OpBranchConditional c` with `T` one of two distinct targets knows `c`
//!    (true or false) in every block `T` dominates. That holds in loops too:
//!    every path to such a block takes the edge `A -> T` after the last
//!    time `A` ran, and every value `c` reads was made before that run of `A`
//!    (it dominates `A`), so `c`'s leaves still have the values the branch
//!    tested. The facts of a root's block (those sharing leaves with it,
//!    transitively) give a care set `C`: the root only has to be right where
//!    `C` holds. `C` is first projected onto the root's own leaves (`exists`
//!    of the others), so the new form never reads a leaf the old one did
//!    not, and no new value becomes live.
//! 3. **Fewer leaves.** Leaves are dropped greedily, the earliest made (the
//!    longest live) first: `x` can go when no two points of `C` that differ
//!    only in `x` disagree; the function becomes `C|x=1 ? f|x=1 : f|x=0` and
//!    the care set `exists x. C`.
//! 4. **A small form.** Candidates for the root's new value, any function in
//!    `[f & C, f | !C]`: an irredundant sum of products (Minato-Morreale) of
//!    it or of its complement, factored by its most shared literal; the
//!    BDD itself as muxes (and its Coudert-Madre `restrict`); an existing
//!    value that dominates the root and is the function or its complement
//!    (a table of every tree node's function); an earlier value `h` of the
//!    block chained as `h & r` or `h | r` (the console's incremental
//!    `s_and_saveexec`); and a leaf chained the same way to an existing
//!    value. A candidate costs its new operations times `OP_COST` plus how
//!    far it stretches live ranges: a value it reads costs nothing when
//!    something later reads it anyway, else the instructions from its last
//!    read so far. The cheapest wins, and the root is rewritten only if
//!    that beats its old tree scored the same way. New instructions go just
//!    before the root, which keeps its id (an `OpCopyObject` when the new
//!    value is an existing one), or, when cheaper, right after the last
//!    value they read, the root copying the result; identical new
//!    operations at one place are made once.
//! 5. **Dead code.** Pure instructions nothing uses any more go (bool tree
//!    nodes, copies, compares; never an id a decoration or name refers to).
//!
//! **Selective.** [`gated`] lets a module in only with [`MIN_MODULE_MUXES`]
//! muxes and [`MIN_MODULE_MASS`] nodes whose tree has [`MASS_TREE`] nodes or
//! more (one scan of the words, microseconds); roots under
//! [`MIN_ROOT_NODES`] keep their tree; and the module changes only if its
//! tree nodes drop by [`MIN_SAVED`] and by one part in [`MIN_SAVED_PART`].
//! Otherwise [`simplify`] gives `None` and the stage is used as made.
//!
//! Every new value is exactly the old one wherever the old one is computed:
//! the root's block is reached only where its facts hold, the new function
//! agrees with the old one on every assignment of the leaves satisfying them,
//! and it reads only leaves the old tree read, or existing values that
//! dominate the root.
//!
//! With the switch off the pass does not run. A changed stage is keyed with
//! [`KEY_SALT`] added (`victory-gpu`'s `vkpipe`), and the translation cache
//! keeps the SPIR-V as the emitter made it, so a stage the pass leaves alone
//! keeps its key and its pipelines.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Mixed into the key of a stage the pass changed, so its pipelines are
/// told apart from the unchanged module's.
pub const KEY_SALT: &str = " guard-simplify-v1";

/// `VICTORY_SHADER_GUARD_SIMPLIFY`: on unless `0`.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        switch_on(
            std::env::var("VICTORY_SHADER_GUARD_SIMPLIFY")
                .ok()
                .as_deref(),
        )
    })
}

/// [`enabled`]'s rule for the switch's value.
pub fn switch_on(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0"))
}

/// What [`simplify`] did to one module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Bool tree instructions in the function before and after.
    pub nodes_before: u32,
    pub nodes_after: u32,
    /// Guard roots looked at, and those given a new form.
    pub roots: u32,
    pub rewritten: u32,
    /// Leaves the rewritten roots read before and after.
    pub leaves_before: u32,
    pub leaves_after: u32,
    /// Of the rewritten roots, those whose new form is made early (right
    /// after its last leaf) and copied at the root.
    pub early: u32,
    /// Branch edges whose condition is known below them.
    pub facts: u32,
    /// Dead instructions removed (bool tree nodes and compares).
    pub removed: u32,
}

/// Fewest `OpSelect bool` muxes a module needs for the pass to look at it:
/// the structuriser's BDDs written out are muxes, and a bloated module has
/// hundreds to thousands of them (`7bdefdfd` 1,719, `19acd330` 2,387,
/// `5cf00dc3` 570, `939cfeb9` 235); a module without bloat has a few dozen
/// (`982f3ccc` 84, `0a5d4f90` 6, `df11dcd0` 4). The translator's own passes
/// (`victory_shader::ssa`) take many of them away before this one looks and
/// leave the trees that are large for their number: with 128 `7bdefdfd` was
/// let through as it was, at 219 NVIDIA registers instead of 168.
pub const MIN_MODULE_MUXES: u32 = 32;
/// Tree size ([`Quick::mass`]) from which a node counts as bloated, and the
/// fewest such nodes a module needs.
pub const MASS_TREE: u16 = 8;
pub const MIN_MODULE_MASS: u32 = 32;
/// Fewest tree nodes a root's tree needs to be planned anew: smaller ones
/// are left as they are.
pub const MIN_ROOT_NODES: u32 = 4;
/// Least drop in the module's tree nodes for it to be changed, and the
/// least fraction (one part in `MIN_SAVED_PART`) of them.
pub const MIN_SAVED: u32 = 64;
pub const MIN_SAVED_PART: u32 = 8;
/// Most BDD nodes one module may make before the pass gives up on it.
const MAX_BDD: usize = 1 << 20;
/// Most cubes a sum of products may have.
const MAX_CUBES: usize = 64;
/// Most path facts read for one root (the nearest ones).
const MAX_FACTS: usize = 32;
/// Earlier roots of the block tried for reuse, and for chaining.
const MAX_AVAIL: usize = 12;
const MAX_CHAIN: usize = 4;
/// Leaves a root may read for the pass to rewrite it.
const MAX_SUPPORT: usize = 64;

/// The structuriser's hash (multiply-rotate): small integer keys.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

mod op {
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COPY_OBJECT: u16 = 83;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const PHI: u16 = 245;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const DECORATE_ID: u16 = 332;
    pub const TERMINATE_INVOCATION: u16 = 4416;
    pub const IGNORE_INTERSECTION: u16 = 4448;
    pub const TERMINATE_RAY: u16 = 4449;
    pub const DECORATE_STRING: u16 = 5632;
    pub const MEMBER_DECORATE_STRING: u16 = 5633;
}

const NONE: u32 = u32::MAX;

/// Function-body instructions that make no result (every other one has its
/// type in word 1 and its id in word 2), as `mesh_hoist` reads them.
fn has_no_result(o: u16) -> bool {
    matches!(
        o,
        0 | 8
            | 317
            | 62
            | 63
            | 64
            | 246
            | 247
            | op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SWITCH
            | op::KILL
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | 256
            | 257
            | 99
            | 218..=221
            | 224
            | 225
            | 228
            | op::TERMINATE_INVOCATION
            | 5294
            | 5295
            | 5380
            | 4473..=4476
            | 4445
            | 4446
            | op::IGNORE_INTERSECTION
            | op::TERMINATE_RAY
            | 5364
            | 5365
    )
}

fn is_terminator(o: u16) -> bool {
    matches!(
        o,
        op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SWITCH
            | op::KILL
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::TERMINATE_INVOCATION
            | op::IGNORE_INTERSECTION
            | op::TERMINATE_RAY
    )
}

/// Pure instructions dead code removal may take away: the bool tree
/// operations, `OpCopyObject`, `OpAny`/`OpAll`, the float classifications
/// and every compare.
fn removable(o: u16) -> bool {
    matches!(o, op::COPY_OBJECT | 154..=163 | 164..=191)
}

/// What [`quick_counts`] reads of a module without parsing more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Quick {
    /// Bool tree instructions (scalar `bool` logical operations and
    /// selects), and of them the `OpSelect` muxes.
    pub nodes: u32,
    pub muxes: u32,
    /// Tree nodes whose tree, counted with every shared part as often as
    /// it is reached, has [`MASS_TREE`] nodes or more: what
    /// [`MIN_MODULE_MASS`] counts.
    pub mass: u32,
}

/// [`Quick`] of a module.
pub fn quick_counts(words: &[u32]) -> Quick {
    let mut q = Quick::default();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return q;
    }
    // Each tree node's tree size, shared parts counted each time.
    let mut size: Vec<u16> = vec![0; words[3] as usize];
    let (mut bool_ty, mut at) = (NONE, 5);
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Quick::default();
        }
        let o = (words[at] & 0xffff) as u16;
        if o == op::TYPE_BOOL && len >= 2 {
            bool_ty = words[at + 1];
        } else if (op::LOGICAL_EQUAL..=op::SELECT).contains(&o)
            && len >= 4
            && words[at + 1] == bool_ty
        {
            q.nodes += 1;
            q.muxes += u32::from(o == op::SELECT);
            let mut s: u16 = 1;
            for &x in &words[at + 3..at + len] {
                s = s.saturating_add(size.get(x as usize).copied().unwrap_or(0));
            }
            if let Some(d) = size.get_mut(words[at + 2] as usize) {
                *d = s;
            }
            q.mass += u32::from(s >= MASS_TREE);
        }
        at += len;
    }
    q
}

/// Whether [`simplify`] looks at `words` at all: one linear scan
/// ([`quick_counts`]), at least [`MIN_MODULE_MUXES`] muxes and
/// [`MIN_MODULE_MASS`] bloated nodes. A module it lets through may still be
/// left as it is.
pub fn gated(words: &[u32]) -> bool {
    let q = quick_counts(words);
    q.muxes >= MIN_MODULE_MUXES && q.mass >= MIN_MODULE_MASS
}

/// `words` with its bool guard trees simplified, or `None` when the module
/// is not one the pass reads (one function, sound SPIR-V), is not bloated
/// ([`MIN_MODULE_MUXES`]), or would not shrink by [`MIN_SAVED`] (then it is
/// used as it is).
pub fn simplify(words: &[u32]) -> Option<(Vec<u32>, Stats)> {
    if !gated(words) {
        return None;
    }
    let m = Module::parse(words)?;
    let mut pass = Pass::new(&m)?;
    pass.run()?;
    pass.finish()
}

// ------------------------------------------------------------------ module

struct Module<'a> {
    words: &'a [u32],
    /// First word of each instruction.
    starts: Vec<usize>,
    /// Instruction indices of `OpFunction` and `OpFunctionEnd`.
    f_first: usize,
    f_end: usize,
    bound: u32,
}

impl<'a> Module<'a> {
    fn parse(words: &'a [u32]) -> Option<Module<'a>> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return None;
        }
        let mut starts = Vec::with_capacity(words.len() / 4);
        let (mut at, mut f_first, mut f_end) = (5, None, None);
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            if n == 0 || at + n > words.len() {
                return None;
            }
            match (words[at] & 0xffff) as u16 {
                op::FUNCTION => {
                    if f_first.is_some() {
                        return None;
                    }
                    f_first = Some(starts.len());
                }
                op::FUNCTION_END => f_end = Some(starts.len()),
                _ => {}
            }
            starts.push(at);
            at += n;
        }
        Some(Module {
            words,
            starts,
            f_first: f_first?,
            f_end: f_end?,
            bound: words[3],
        })
    }

    fn inst(&self, i: usize) -> &'a [u32] {
        let s = self.starts[i];
        &self.words[s..s + (self.words[s] >> 16) as usize]
    }

    fn op(&self, i: usize) -> u16 {
        (self.words[self.starts[i]] & 0xffff) as u16
    }
}

struct Block {
    /// Instruction index of the label; the block's instructions follow it,
    /// up to and with `term`.
    label: usize,
    term: usize,
}

// --------------------------------------------------------------------- bdd

const FALSE: u32 = 0;
const TRUE: u32 = 1;
const TERM: u32 = u32::MAX;

/// Reduced ordered BDDs; a variable's level is where its leaf is made (the
/// instruction index), so the order follows the program.
struct Bdd {
    nodes: Vec<(u32, u32, u32)>,
    unique: Map<(u32, u32, u32), u32>,
    memo: Map<(u8, u32, u32), u32>,
    /// Each function's support, once asked.
    supports: Map<u32, Vec<u32>>,
    /// Relations (`rel`) and agreements (`agree`) found so far.
    rels: Map<(u8, u32, u32), bool>,
    agrees: Map<(u32, u32, u32, u32), bool>,
    /// Node marks of the current walk (`epoch`) and a reused memo.
    marks: Vec<u32>,
    epoch: u32,
    scratch: Map<u32, u32>,
    over: bool,
}

const M_AND: u8 = 0;
const M_OR: u8 = 1;
const M_XOR: u8 = 2;
const M_NOT: u8 = 3;
const M_COF0: u8 = 4;
const M_COF1: u8 = 5;
const M_RESTRICT: u8 = 6;
const P_IMP: u8 = 0;
const P_DIS: u8 = 1;
const P_COV: u8 = 2;

impl Bdd {
    fn new() -> Bdd {
        Bdd {
            nodes: vec![(TERM, FALSE, FALSE), (TERM, TRUE, TRUE)],
            unique: Map::default(),
            memo: Map::default(),
            supports: Map::default(),
            rels: Map::default(),
            agrees: Map::default(),
            marks: Vec::new(),
            epoch: 0,
            scratch: Map::default(),
            over: false,
        }
    }

    fn level(&self, f: u32) -> u32 {
        self.nodes[f as usize].0
    }

    fn mk(&mut self, l: u32, lo: u32, hi: u32) -> u32 {
        if lo == hi {
            return lo;
        }
        if let Some(&b) = self.unique.get(&(l, lo, hi)) {
            return b;
        }
        if self.nodes.len() >= MAX_BDD {
            self.over = true;
            return FALSE;
        }
        let b = self.nodes.len() as u32;
        self.nodes.push((l, lo, hi));
        self.unique.insert((l, lo, hi), b);
        b
    }

    fn var(&mut self, l: u32) -> u32 {
        self.mk(l, FALSE, TRUE)
    }

    /// Cofactors of `f` for level `l` (its top level or above it).
    fn split(&self, f: u32, l: u32) -> (u32, u32) {
        let (fl, lo, hi) = self.nodes[f as usize];
        if fl == l { (lo, hi) } else { (f, f) }
    }

    fn not(&mut self, f: u32) -> u32 {
        if f <= TRUE {
            return f ^ 1;
        }
        if let Some(&r) = self.memo.get(&(M_NOT, f, 0)) {
            return r;
        }
        let (l, lo, hi) = self.nodes[f as usize];
        let (a, b) = (self.not(lo), self.not(hi));
        let r = self.mk(l, a, b);
        self.memo.insert((M_NOT, f, 0), r);
        r
    }

    fn apply(&mut self, m: u8, a: u32, b: u32) -> u32 {
        match m {
            M_AND => {
                if a == FALSE || b == FALSE {
                    return FALSE;
                }
                if a == TRUE || a == b {
                    return b;
                }
                if b == TRUE {
                    return a;
                }
            }
            M_OR => {
                if a == TRUE || b == TRUE {
                    return TRUE;
                }
                if a == FALSE || a == b {
                    return b;
                }
                if b == FALSE {
                    return a;
                }
            }
            _ => {
                if a == b {
                    return FALSE;
                }
                if a == FALSE {
                    return b;
                }
                if b == FALSE {
                    return a;
                }
                if a == TRUE {
                    return self.not(b);
                }
                if b == TRUE {
                    return self.not(a);
                }
            }
        }
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        if let Some(&r) = self.memo.get(&(m, a, b)) {
            return r;
        }
        let l = self.level(a).min(self.level(b));
        let (a0, a1) = self.split(a, l);
        let (b0, b1) = self.split(b, l);
        let lo = self.apply(m, a0, b0);
        let hi = self.apply(m, a1, b1);
        let r = self.mk(l, lo, hi);
        self.memo.insert((m, a, b), r);
        r
    }

    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.apply(M_AND, a, b)
    }

    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.apply(M_OR, a, b)
    }

    fn xor(&mut self, a: u32, b: u32) -> u32 {
        self.apply(M_XOR, a, b)
    }

    fn ite(&mut self, c: u32, t: u32, e: u32) -> u32 {
        let x = self.and(c, t);
        let nc = self.not(c);
        let y = self.and(nc, e);
        self.or(x, y)
    }

    /// A relation of `a` and `b` read off their nodes, making none:
    /// [`P_IMP`] `a` implies `b`, [`P_DIS`] `a & b` is false, [`P_COV`]
    /// `a | b` is true.
    fn rel(&mut self, p: u8, a: u32, b: u32) -> bool {
        let t = match p {
            P_IMP if a == FALSE || b == TRUE || a == b => Some(true),
            P_IMP if a == TRUE || b == FALSE => Some(false),
            P_DIS if a == FALSE || b == FALSE => Some(true),
            P_DIS if a == TRUE || b == TRUE || a == b => Some(false),
            P_COV if a == TRUE || b == TRUE => Some(true),
            P_COV if a == FALSE || b == FALSE || a == b => Some(false),
            _ => None,
        };
        if let Some(t) = t {
            return t;
        }
        if let Some(&r) = self.rels.get(&(p, a, b)) {
            return r;
        }
        let l = self.level(a).min(self.level(b));
        let (a0, a1) = self.split(a, l);
        let (b0, b1) = self.split(b, l);
        let r = self.rel(p, a0, b0) && self.rel(p, a1, b1);
        self.rels.insert((p, a, b), r);
        r
    }

    /// `a` implies `b`.
    fn implies(&mut self, a: u32, b: u32) -> bool {
        self.rel(P_IMP, a, b)
    }

    /// `f1` and `f0` agree wherever `c1` and `c0` both hold.
    fn agree(&mut self, f1: u32, f0: u32, c1: u32, c0: u32) -> bool {
        if c1 == FALSE || c0 == FALSE || f1 == f0 {
            return true;
        }
        if f1 <= TRUE && f0 <= TRUE && c1 == TRUE && c0 == TRUE {
            return false;
        }
        let key = (f1, f0, c1, c0);
        if let Some(&r) = self.agrees.get(&key) {
            return r;
        }
        let l = [f1, f0, c1, c0]
            .iter()
            .map(|&x| self.level(x))
            .min()
            .unwrap_or(TERM);
        let (f10, f11) = self.split(f1, l);
        let (f00, f01) = self.split(f0, l);
        let (c10, c11) = self.split(c1, l);
        let (c00, c01) = self.split(c0, l);
        let r = self.agree(f10, f00, c10, c00) && self.agree(f11, f01, c11, c01);
        self.agrees.insert(key, r);
        r
    }

    /// `f` with level `l` set to `v`.
    fn cofactor(&mut self, f: u32, l: u32, v: bool) -> u32 {
        let (fl, lo, hi) = self.nodes[f as usize];
        if fl == TERM || fl > l {
            return f;
        }
        if fl == l {
            return if v { hi } else { lo };
        }
        let key = (if v { M_COF1 } else { M_COF0 }, f, l);
        if let Some(&r) = self.memo.get(&key) {
            return r;
        }
        let a = self.cofactor(lo, l, v);
        let b = self.cofactor(hi, l, v);
        let r = self.mk(fl, a, b);
        self.memo.insert(key, r);
        r
    }

    /// `f` with every level not in `keep` (sorted) quantified away.
    fn exists(&mut self, f: u32, keep: &[u32]) -> u32 {
        let mut memo = std::mem::take(&mut self.scratch);
        memo.clear();
        let r = self.exists_in(f, keep, &mut memo);
        self.scratch = memo;
        r
    }

    fn exists_in(&mut self, f: u32, keep: &[u32], memo: &mut Map<u32, u32>) -> u32 {
        let (l, lo, hi) = self.nodes[f as usize];
        if l == TERM {
            return f;
        }
        if let Some(&r) = memo.get(&f) {
            return r;
        }
        let a = self.exists_in(lo, keep, memo);
        let b = self.exists_in(hi, keep, memo);
        let r = if keep.binary_search(&l).is_ok() {
            self.mk(l, a, b)
        } else {
            self.or(a, b)
        };
        memo.insert(f, r);
        r
    }

    /// Coudert and Madre's `restrict`: a function equal to `f` where `c`
    /// holds (`c` not false), usually with fewer nodes.
    fn restrict(&mut self, f: u32, c: u32) -> u32 {
        if c == TRUE || c == FALSE || f <= TRUE {
            return f;
        }
        if f == c {
            return TRUE;
        }
        if let Some(&r) = self.memo.get(&(M_RESTRICT, f, c)) {
            return r;
        }
        let (fl, cl) = (self.level(f), self.level(c));
        let r = if cl < fl {
            let (c0, c1) = self.split(c, cl);
            let c2 = self.or(c0, c1);
            self.restrict(f, c2)
        } else {
            let l = fl;
            let (f0, f1) = self.split(f, l);
            let (c0, c1) = self.split(c, l);
            if c0 == FALSE {
                self.restrict(f1, c1)
            } else if c1 == FALSE {
                self.restrict(f0, c0)
            } else {
                let a = self.restrict(f0, c0);
                let b = self.restrict(f1, c1);
                self.mk(l, a, b)
            }
        };
        self.memo.insert((M_RESTRICT, f, c), r);
        r
    }

    /// The levels `f` depends on, in order.
    fn support(&mut self, f: u32) -> Vec<u32> {
        if f <= TRUE {
            return Vec::new();
        }
        if let Some(s) = self.supports.get(&f) {
            return s.clone();
        }
        self.epoch += 1;
        if self.marks.len() < self.nodes.len() {
            self.marks.resize(self.nodes.len(), 0);
        }
        let (mut out, mut stack) = (Vec::new(), vec![f]);
        while let Some(x) = stack.pop() {
            let (l, lo, hi) = self.nodes[x as usize];
            if l == TERM || self.marks[x as usize] == self.epoch {
                continue;
            }
            self.marks[x as usize] = self.epoch;
            out.push(l);
            stack.extend([lo, hi]);
        }
        out.sort_unstable();
        out.dedup();
        self.supports.insert(f, out.clone());
        out
    }

    /// Minato and Morreale's irredundant sum of products of a function in
    /// `[lo, up]` (`lo` implies `up`): its cubes (literals `level << 1 |
    /// positive`) and the cover's BDD; `None` past [`MAX_CUBES`].
    fn isop(&mut self, lo: u32, up: u32, memo: &mut Map<(u32, u32), Cover>) -> Option<Cover> {
        if lo == FALSE {
            return Some(Cover {
                cubes: Vec::new(),
                f: FALSE,
            });
        }
        if up == TRUE {
            return Some(Cover {
                cubes: vec![Vec::new()],
                f: TRUE,
            });
        }
        if let Some(c) = memo.get(&(lo, up)) {
            return Some(c.clone());
        }
        let l = self.level(lo).min(self.level(up));
        let (l0, l1) = self.split(lo, l);
        let (u0, u1) = self.split(up, l);
        let nu1 = self.not(u1);
        let a = self.and(l0, nu1);
        let c0 = self.isop(a, u0, memo)?;
        let nu0 = self.not(u0);
        let b = self.and(l1, nu0);
        let c1 = self.isop(b, u1, memo)?;
        let nf0 = self.not(c0.f);
        let nf1 = self.not(c1.f);
        let x = self.and(l0, nf0);
        let y = self.and(l1, nf1);
        let rest = self.or(x, y);
        let both = self.and(u0, u1);
        let cs = self.isop(rest, both, memo)?;
        if c0.cubes.len() + c1.cubes.len() + cs.cubes.len() > MAX_CUBES || self.over {
            return None;
        }
        let hi = self.or(c1.f, cs.f);
        let lo_f = self.or(c0.f, cs.f);
        let f = self.mk(l, lo_f, hi);
        let mut cubes = Vec::with_capacity(c0.cubes.len() + c1.cubes.len() + cs.cubes.len());
        for mut c in c0.cubes {
            c.push(l << 1);
            cubes.push(c);
        }
        for mut c in c1.cubes {
            c.push(l << 1 | 1);
            cubes.push(c);
        }
        cubes.extend(cs.cubes);
        let cover = Cover { cubes, f };
        memo.insert((lo, up), cover.clone());
        Some(cover)
    }
}

#[derive(Clone)]
struct Cover {
    cubes: Vec<Vec<u32>>,
    f: u32,
}

// -------------------------------------------------------------- expressions

/// A new form: hash-consed so a shared part is counted and made once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum E {
    Const(bool),
    /// A leaf (by level), as it is or negated.
    Lit(u32, bool),
    /// An existing value of the block.
    Val(u32),
    And(u32, u32),
    Or(u32, u32),
    Not(u32),
    /// `level ? hi : lo`.
    Mux(u32, u32, u32),
}

#[derive(Default)]
struct Arena {
    e: Vec<E>,
    map: Map<E, u32>,
}

impl Arena {
    fn put(&mut self, e: E) -> u32 {
        if let Some(&i) = self.map.get(&e) {
            return i;
        }
        let i = self.e.len() as u32;
        self.e.push(e);
        self.map.insert(e, i);
        i
    }

    fn konst(&mut self, v: bool) -> u32 {
        self.put(E::Const(v))
    }

    fn not(&mut self, a: u32) -> u32 {
        match self.e[a as usize] {
            E::Const(v) => self.konst(!v),
            E::Lit(l, p) => self.put(E::Lit(l, !p)),
            E::Not(x) => x,
            _ => self.put(E::Not(a)),
        }
    }

    fn and(&mut self, a: u32, b: u32) -> u32 {
        match (self.e[a as usize], self.e[b as usize]) {
            (E::Const(false), _) | (_, E::Const(false)) => self.konst(false),
            (E::Const(true), _) => b,
            (_, E::Const(true)) => a,
            _ if a == b => a,
            _ => self.put(E::And(a.min(b), a.max(b))),
        }
    }

    fn or(&mut self, a: u32, b: u32) -> u32 {
        match (self.e[a as usize], self.e[b as usize]) {
            (E::Const(true), _) | (_, E::Const(true)) => self.konst(true),
            (E::Const(false), _) => b,
            (_, E::Const(false)) => a,
            _ if a == b => a,
            _ => self.put(E::Or(a.min(b), a.max(b))),
        }
    }

    /// Operations `a` takes (a negated leaf is one `OpLogicalNot`) and the
    /// values it reads: leaves by level (`Read::Leaf`) and existing values
    /// by id, each once.
    fn cost(&self, a: u32) -> (u32, Vec<Read>) {
        let (mut seen, mut stack) = (Map::<u32, ()>::default(), vec![a]);
        let (mut ops, mut reads) = (0, Vec::new());
        while let Some(x) = stack.pop() {
            if seen.insert(x, ()).is_some() {
                continue;
            }
            match self.e[x as usize] {
                E::Const(_) => {}
                E::Lit(l, p) => {
                    reads.push(Read::Leaf(l));
                    ops += u32::from(!p);
                }
                E::Val(v) => reads.push(Read::Val(v)),
                E::And(p, q) | E::Or(p, q) => {
                    ops += 1;
                    stack.extend([p, q]);
                }
                E::Not(p) => {
                    ops += 1;
                    stack.push(p);
                }
                E::Mux(l, h, o) => {
                    reads.push(Read::Leaf(l));
                    ops += 1;
                    stack.extend([h, o]);
                }
            }
        }
        reads.sort_unstable();
        reads.dedup();
        (ops, reads)
    }

    /// A sum of products, factored by its most shared literal.
    fn factor(&mut self, cubes: &[Vec<u32>]) -> u32 {
        if cubes.is_empty() {
            return self.konst(false);
        }
        if cubes.iter().any(Vec::is_empty) {
            return self.konst(true);
        }
        let lit = |a: &mut Arena, x: u32| a.put(E::Lit(x >> 1, x & 1 == 1));
        if cubes.len() == 1 {
            let mut c = cubes[0].clone();
            c.sort_unstable();
            let mut r = lit(self, c[0]);
            for &x in &c[1..] {
                let y = lit(self, x);
                r = self.and(r, y);
            }
            return r;
        }
        let mut count: Map<u32, u32> = Map::default();
        for c in cubes {
            for &x in c {
                *count.entry(x).or_insert(0) += 1;
            }
        }
        let (&best, &n) = count
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
            .expect("cubes have literals");
        if n == 1 {
            let mut sorted: Vec<&Vec<u32>> = cubes.iter().collect();
            sorted.sort();
            let mut r = self.konst(false);
            for c in sorted {
                let t = self.factor(std::slice::from_ref(c));
                r = self.or(r, t);
            }
            return r;
        }
        let (mut with, mut without) = (Vec::new(), Vec::new());
        for c in cubes {
            if c.contains(&best) {
                with.push(
                    c.iter()
                        .copied()
                        .filter(|&x| x != best)
                        .collect::<Vec<u32>>(),
                );
            } else {
                without.push(c.clone());
            }
        }
        let q = self.factor(&with);
        let l = lit(self, best);
        let t = self.and(l, q);
        if without.is_empty() {
            return t;
        }
        let r = self.factor(&without);
        self.or(t, r)
    }

    /// The BDD `f` as muxes (and/or where a branch is constant).
    fn mux(&mut self, bdd: &Bdd, f: u32, memo: &mut Map<u32, u32>) -> u32 {
        if f <= TRUE {
            return self.konst(f == TRUE);
        }
        if let Some(&r) = memo.get(&f) {
            return r;
        }
        let (l, lo, hi) = bdd.nodes[f as usize];
        let r = match (lo, hi) {
            (FALSE, TRUE) => self.put(E::Lit(l, true)),
            (TRUE, FALSE) => self.put(E::Lit(l, false)),
            _ => {
                let h = self.mux(bdd, hi, memo);
                let o = self.mux(bdd, lo, memo);
                let x = self.put(E::Lit(l, true));
                let nx = self.put(E::Lit(l, false));
                match (lo, hi) {
                    (FALSE, _) => self.and(x, h),
                    (_, FALSE) => self.and(nx, o),
                    (_, TRUE) => self.or(x, o),
                    (TRUE, _) => self.or(nx, h),
                    _ => self.put(E::Mux(l, h, o)),
                }
            }
        };
        memo.insert(f, r);
        r
    }
}

// -------------------------------------------------------------------- pass

/// A value of a block later roots may reuse: its id and its exact function.
#[derive(Clone, Copy)]
struct Avail {
    id: u32,
    f: u32,
}

/// A value a new form reads: a leaf (by level) or an existing value (by id).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Read {
    Leaf(u32),
    Val(u32),
}

/// The cheapest form `Pass::plan` has found yet: its score, form, exact
/// function and the values it reads.
struct Best {
    score: u32,
    e: u32,
    fun: u32,
    reads: Vec<Read>,
}

/// What one new operation costs in the score of a form, in instructions of
/// live range: a form's score is its operations times this plus how far it
/// stretches the live ranges of the values it reads (`Pass::ext`).
const OP_COST: u32 = 64;

struct Pass<'m, 'a> {
    m: &'m Module<'a>,
    bool_ty: u32,
    true_id: u32,
    false_id: u32,
    /// Ids a debug or annotation instruction names.
    pinned: Vec<bool>,
    /// Instruction index that makes each id (`NONE`: none in the module).
    def: Vec<u32>,
    /// Result type of each id (`0`: none known).
    ty: Vec<u32>,
    blocks: Vec<Block>,
    /// Block of each function instruction (by instruction index).
    block_of: Vec<u32>,
    idom: Vec<u32>,
    /// Dominator tree numbering: `a` dominates `b` when `pre[a] <= pre[b]`
    /// and `post[b] <= post[a]`.
    pre: Vec<u32>,
    post: Vec<u32>,
    reachable: Vec<bool>,
    /// Existing tree values by function: every node that is no root, and
    /// each root once it is planned (with its new function if rewritten).
    exact: Map<u32, Vec<u32>>,
    /// Roots and early values by their support (`Pass::sig`), for finding
    /// a complement.
    index: Map<u64, Vec<(u32, u32)>>,
    /// Per block: the fact its single predecessor's branch gives it.
    fact: Vec<Option<(u32, bool)>>,
    /// Per id: the last instruction other than a tree node that reads it
    /// (`NONE`: none; a root is a node with one).
    ext_last: Vec<u32>,
    /// Per tree node: its tree's size, shared parts counted each time it
    /// is reached (what reading it keeps alive, at most).
    size: Vec<u16>,
    /// Per id: the last place a form planned so far reads it.
    committed: Map<u32, u32>,
    bdd: Bdd,
    /// Each id's function (tree nodes and leaves).
    fun: Map<u32, u32>,
    /// Leaf id of each level.
    leaf_at: Map<u32, u32>,
    /// Replacement instructions per instruction index.
    edits: Map<usize, Vec<Vec<u32>>>,
    /// Instructions made early, after an instruction index, and the
    /// operations made at each such place.
    early: Map<usize, Vec<Vec<u32>>>,
    early_made: Map<usize, Map<(u16, u32, u32, u32), u32>>,
    /// Constants the module lacks, made at the end of its globals.
    new_consts: Vec<Vec<u32>>,
    next_id: u32,
    stats: Stats,
}

impl<'m, 'a> Pass<'m, 'a> {
    fn new(m: &'m Module<'a>) -> Option<Pass<'m, 'a>> {
        let bound = m.bound as usize;
        let mut p = Pass {
            m,
            bool_ty: NONE,
            true_id: NONE,
            false_id: NONE,
            pinned: vec![false; bound],
            def: vec![NONE; bound],
            ty: vec![0; bound],
            blocks: Vec::new(),
            block_of: vec![NONE; m.starts.len()],
            idom: Vec::new(),
            pre: Vec::new(),
            post: Vec::new(),
            reachable: Vec::new(),
            exact: Map::default(),
            index: Map::default(),
            fact: Vec::new(),
            ext_last: vec![NONE; bound],
            size: vec![0; bound],
            committed: Map::default(),
            bdd: Bdd::new(),
            fun: Map::default(),
            leaf_at: Map::default(),
            edits: Map::default(),
            early: Map::default(),
            early_made: Map::default(),
            new_consts: Vec::new(),
            next_id: m.bound,
            stats: Stats::default(),
        };
        let mut int_width: Map<u32, u32> = Map::default();
        // Globals.
        for i in 0..m.f_first {
            let w = m.inst(i);
            let o = m.op(i);
            match o {
                op::NAME
                | op::MEMBER_NAME
                | op::DECORATE
                | op::MEMBER_DECORATE
                | op::DECORATE_ID
                | op::DECORATE_STRING
                | op::MEMBER_DECORATE_STRING => {
                    let t = *w.get(1)? as usize;
                    if t < bound {
                        p.pinned[t] = true;
                    }
                }
                op::TYPE_BOOL => p.bool_ty = *w.get(1)?,
                op::TYPE_INT if w.len() >= 3 => {
                    int_width.insert(w[1], w[2]);
                }
                // Constants, spec constants, undef, variables: (type, id).
                1 | 41..=46 | 48..=52 | 59 if w.len() >= 3 => {
                    let id = w[2] as usize;
                    if id >= bound {
                        return None;
                    }
                    p.ty[id] = w[1];
                    p.def[id] = i as u32;
                    if w[1] == p.bool_ty && o == op::CONSTANT_TRUE {
                        p.true_id = w[2];
                    }
                    if w[1] == p.bool_ty && o == op::CONSTANT_FALSE {
                        p.false_id = w[2];
                    }
                }
                _ => {}
            }
        }
        if p.bool_ty == NONE {
            return None;
        }
        // The function: blocks, definitions, types.
        let mut cur: Option<usize> = None;
        for i in m.f_first + 1..m.f_end {
            let w = m.inst(i);
            let o = m.op(i);
            if o == op::LABEL {
                if cur.is_some() {
                    return None;
                }
                let l = *w.get(1)? as usize;
                if l >= bound || p.def[l] != NONE {
                    return None;
                }
                p.def[l] = i as u32;
                p.blocks.push(Block { label: i, term: 0 });
                cur = Some(p.blocks.len() - 1);
                p.block_of[i] = cur? as u32;
                continue;
            }
            let Some(b) = cur else {
                // Parameters and anything else before the first block.
                if o == 55 {
                    return None;
                }
                continue;
            };
            p.block_of[i] = b as u32;
            if is_terminator(o) {
                p.blocks[b].term = i;
                cur = None;
            }
            if !has_no_result(o) && w.len() >= 3 {
                let id = w[2] as usize;
                if id >= bound || p.def[id] != NONE {
                    return None;
                }
                p.def[id] = i as u32;
                p.ty[id] = w[1];
            }
        }
        if cur.is_some() || p.blocks.is_empty() {
            return None;
        }
        p.cfg(&int_width)?;
        p.uses();
        Some(p)
    }

    /// Successors, reachability, dominators and path facts.
    fn cfg(&mut self, int_width: &Map<u32, u32>) -> Option<()> {
        let m = self.m;
        let n = self.blocks.len();
        let block_of_label = |id: u32| -> Option<usize> {
            let d = *self.def.get(id as usize)?;
            (d != NONE && m.op(d as usize) == op::LABEL).then(|| self.block_of[d as usize] as usize)
        };
        let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, blk) in self.blocks.iter().enumerate() {
            let w = m.inst(blk.term);
            let targets: Vec<u32> = match m.op(blk.term) {
                op::BRANCH => vec![*w.get(1)?],
                op::BRANCH_CONDITIONAL => vec![*w.get(2)?, *w.get(3)?],
                op::SWITCH => {
                    let sel = *w.get(1)?;
                    let width = int_width.get(self.ty.get(sel as usize)?).copied()?;
                    if width != 32 || (w.len() - 3) % 2 != 0 {
                        return None;
                    }
                    let mut v = vec![*w.get(2)?];
                    v.extend(w[3..].chunks(2).map(|c| c[1]));
                    v
                }
                _ => Vec::new(),
            };
            for t in targets {
                let s = block_of_label(t)?;
                if !succ[b].contains(&s) {
                    succ[b].push(s);
                }
            }
        }
        // Reverse postorder.
        let mut reachable = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(0usize, 0usize)];
        reachable[0] = true;
        while let Some(&mut (b, ref mut k)) = stack.last_mut() {
            if *k < succ[b].len() {
                let s = succ[b][*k];
                *k += 1;
                if !reachable[s] {
                    reachable[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = post.iter().rev().copied().collect();
        let mut order = vec![usize::MAX; n];
        for (k, &b) in rpo.iter().enumerate() {
            order[b] = k;
        }
        let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in 0..n {
            if reachable[b] {
                for &s in &succ[b] {
                    pred[s].push(b);
                }
            }
        }
        // Cooper, Harvey and Kennedy's dominators.
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &pred[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        // Facts: a block entered only from one predecessor's conditional
        // branch (two distinct targets) knows the branch's condition.
        let mut fact = vec![None; n];
        let mut facts = 0;
        for b in 0..n {
            if b == 0 || !reachable[b] || pred[b].len() != 1 {
                continue;
            }
            let a = pred[b][0];
            let t = self.blocks[a].term;
            if m.op(t) != op::BRANCH_CONDITIONAL {
                continue;
            }
            let w = m.inst(t);
            let (c, yes, no) = (w[1], block_of_label(w[2])?, block_of_label(w[3])?);
            if yes == no {
                continue;
            }
            fact[b] = Some((c, b == yes));
            facts += 1;
        }
        self.stats.facts = facts;
        // Dominator tree pre/post numbers.
        let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in 1..n {
            if reachable[b] && idom[b] != usize::MAX {
                kids[idom[b]].push(b);
            }
        }
        let (mut pre, mut post) = (vec![0u32; n], vec![0u32; n]);
        let (mut clock, mut stack) = (0u32, vec![(0usize, 0usize)]);
        pre[0] = 0;
        while let Some(&mut (b, ref mut k)) = stack.last_mut() {
            if *k < kids[b].len() {
                let c = kids[b][*k];
                *k += 1;
                clock += 1;
                pre[c] = clock;
                stack.push((c, 0));
            } else {
                clock += 1;
                post[b] = clock;
                stack.pop();
            }
        }
        self.pre = pre;
        self.post = post;
        self.idom = idom.iter().map(|&d| d as u32).collect();
        self.reachable = reachable;
        self.fact = fact;
        Some(())
    }

    /// Notes where ids are read outside the trees (the last place each).
    fn uses(&mut self) {
        let m = self.m;
        for i in m.f_first + 1..m.f_end {
            if self.node_at(i) {
                let w = m.inst(i);
                let mut s: u16 = 1;
                for &x in &w[3..] {
                    s = s.saturating_add(self.size.get(x as usize).copied().unwrap_or(0));
                }
                if let Some(d) = self.size.get_mut(w[2] as usize) {
                    *d = s;
                }
                continue;
            }
            let w = m.inst(i);
            let o = m.op(i);
            let from = if o == op::LABEL {
                2
            } else if has_no_result(o) {
                1
            } else {
                3
            };
            for &x in w.iter().skip(from) {
                if let Some(u) = self.ext_last.get_mut(x as usize) {
                    *u = i as u32;
                }
            }
        }
    }

    /// Instruction `i` (in the function) is a tree node.
    fn node_at(&self, i: usize) -> bool {
        let o = self.m.op(i);
        (o == op::COPY_OBJECT || (op::LOGICAL_EQUAL..=op::SELECT).contains(&o))
            && self.m.inst(i).len() >= 4
            && self.m.inst(i)[1] == self.bool_ty
            && self.block_of[i] != NONE
    }

    fn is_node(&self, id: u32) -> bool {
        match self.def.get(id as usize) {
            Some(&d) if d != NONE && (d as usize) > self.m.f_first => self.node_at(d as usize),
            _ => false,
        }
    }

    /// The function of `id` (a node, leaf or constant), built bottom-up.
    fn fun_of(&mut self, id: u32) -> Option<u32> {
        if let Some(&f) = self.fun.get(&id) {
            return Some(f);
        }
        let mut stack = vec![(id, false)];
        while let Some((x, ready)) = stack.pop() {
            if self.fun.contains_key(&x) {
                continue;
            }
            if x == self.true_id {
                self.fun.insert(x, TRUE);
                continue;
            }
            if x == self.false_id {
                self.fun.insert(x, FALSE);
                continue;
            }
            if *self.ty.get(x as usize)? != self.bool_ty {
                return None;
            }
            let d = self.def[x as usize];
            if d == NONE {
                return None;
            }
            if !self.is_node(x) {
                // A leaf: its level is where it is made.
                self.leaf_at.insert(d, x);
                let v = self.bdd.var(d);
                self.fun.insert(x, v);
                continue;
            }
            let w = self.m.inst(d as usize);
            let args = &w[3..];
            if !ready {
                stack.push((x, true));
                for &a in args {
                    if !self.fun.contains_key(&a) {
                        stack.push((a, false));
                    }
                }
                continue;
            }
            let g = |p: &Pass, a: u32| p.fun.get(&a).copied();
            let f = match self.m.op(d as usize) {
                op::LOGICAL_AND => {
                    let (a, b) = (g(self, *args.first()?)?, g(self, *args.get(1)?)?);
                    self.bdd.and(a, b)
                }
                op::LOGICAL_OR => {
                    let (a, b) = (g(self, *args.first()?)?, g(self, *args.get(1)?)?);
                    self.bdd.or(a, b)
                }
                op::LOGICAL_NOT_EQUAL => {
                    let (a, b) = (g(self, *args.first()?)?, g(self, *args.get(1)?)?);
                    self.bdd.xor(a, b)
                }
                op::LOGICAL_EQUAL => {
                    let (a, b) = (g(self, *args.first()?)?, g(self, *args.get(1)?)?);
                    let x = self.bdd.xor(a, b);
                    self.bdd.not(x)
                }
                op::LOGICAL_NOT => {
                    let a = g(self, *args.first()?)?;
                    self.bdd.not(a)
                }
                op::COPY_OBJECT => g(self, *args.first()?)?,
                _ => {
                    let c = g(self, *args.first()?)?;
                    let (t, e) = (g(self, *args.get(1)?)?, g(self, *args.get(2)?)?);
                    self.bdd.ite(c, t, e)
                }
            };
            if self.bdd.over {
                return None;
            }
            self.fun.insert(x, f);
        }
        self.fun.get(&id).copied()
    }

    /// Tree nodes and leaves of `root` (structurally).
    fn tree(&self, root: u32) -> (u32, Vec<u32>) {
        let (mut seen, mut stack) = (Map::<u32, ()>::default(), vec![root]);
        let (mut nodes, mut leaves) = (0, Vec::new());
        while let Some(x) = stack.pop() {
            if seen.insert(x, ()).is_some() {
                continue;
            }
            if self.is_node(x) {
                nodes += 1;
                let d = self.def[x as usize] as usize;
                stack.extend(self.m.inst(d)[3..].iter().copied());
            } else if x != self.true_id && x != self.false_id {
                leaves.push(x);
            }
        }
        (nodes, leaves)
    }

    /// The nearest facts of block `b` (its own first).
    fn facts_of(&self, mut b: usize) -> Vec<(u32, bool)> {
        let mut out = Vec::new();
        loop {
            if let Some(f) = self.fact[b] {
                out.push(f);
                if out.len() >= MAX_FACTS {
                    break;
                }
            }
            if b == 0 {
                break;
            }
            b = self.idom[b] as usize;
        }
        out
    }

    /// The instruction at `def` is readable at instruction `at`: made in a
    /// block that dominates `at`'s, or earlier in the same block.
    fn reaches(&self, def: usize, at: usize) -> bool {
        if def <= self.m.f_first || self.block_of[def] == NONE {
            return false;
        }
        let (da, db) = (self.block_of[def] as usize, self.block_of[at] as usize);
        if da == db {
            return def < at;
        }
        self.pre[da] <= self.pre[db] && self.post[db] <= self.post[da]
    }

    /// The id a form's read names.
    fn read_id(&self, r: Read) -> u32 {
        match r {
            Read::Leaf(l) => self.leaf_at[&l],
            Read::Val(v) => v,
        }
    }

    /// How far reading `r` at instruction `at` stretches its live range
    /// (in instructions of layout order): nothing when an instruction outside
    /// the trees reads it later anyway, else the way from its last read so
    /// far (outside the trees or by a planned form), or from where it is
    /// made. Reading an inner node of an old tree that nothing else keeps
    /// (no outside read, no planned form's) also keeps its tree:
    /// [`OP_COST`] for each of its nodes.
    fn weight(&self, r: Read, at: usize) -> u32 {
        let id = self.read_id(r) as usize;
        let last_ext = self.ext_last.get(id).copied().unwrap_or(NONE);
        if last_ext != NONE && last_ext as usize >= at {
            return 0;
        }
        let keep = if last_ext == NONE && !self.committed.contains_key(&(id as u32)) {
            u32::from(self.size.get(id).copied().unwrap_or(0)) * OP_COST
        } else {
            0
        };
        let mut from = self.def[id];
        if from == NONE || from as usize <= self.m.f_first {
            from = self.blocks[0].label as u32;
        }
        for x in [
            last_ext,
            self.committed.get(&(id as u32)).copied().unwrap_or(NONE),
        ] {
            if x != NONE {
                from = from.max(x);
            }
        }
        (at as u32).saturating_sub(from) + keep
    }

    /// Notes that a planned form reads `r` at instruction `at`.
    fn commit(&mut self, r: Read, at: usize) {
        let id = self.read_id(r);
        let c = self.committed.entry(id).or_insert(0);
        *c = (*c).max(at as u32);
    }

    /// The index key of a function: a hash of its support (a function and
    /// its complement share it).
    fn sig(&mut self, f: u32) -> u64 {
        let mut h = Fx::default();
        for l in self.bdd.support(f) {
            h.write_u32(l);
        }
        h.write_u32(u32::from(f <= TRUE) + f.min(2));
        h.finish()
    }

    /// The nearest existing value readable at `at` whose function is `f`
    /// (`false`) or its complement (`true`, roots and early values only),
    /// the former first.
    fn lookup_any(&mut self, f: u32, at: usize) -> Option<(u32, bool)> {
        if let Some(v) = self.lookup(f, at) {
            return Some((v, false));
        }
        let key = self.sig(f);
        let cands = self.index.get(&key)?.clone();
        let mut best: Option<(u32, bool)> = None;
        for (v, h) in cands {
            if !self.reaches(self.def[v as usize] as usize, at) {
                continue;
            }
            let neg = if h == f {
                false
            } else if self.bdd.rel(P_DIS, f, h) && self.bdd.rel(P_COV, f, h) {
                true
            } else {
                continue;
            };
            let better = match best {
                None => true,
                Some((b, bn)) => {
                    (neg, std::cmp::Reverse(self.def[v as usize]))
                        < (bn, std::cmp::Reverse(self.def[b as usize]))
                }
            };
            if better {
                best = Some((v, neg));
            }
        }
        best
    }

    /// The nearest existing value with function `f` readable at `at`.
    fn lookup(&self, f: u32, at: usize) -> Option<u32> {
        self.exact
            .get(&f)?
            .iter()
            .copied()
            .filter(|&v| self.reaches(self.def[v as usize] as usize, at))
            .max_by_key(|&v| self.def[v as usize])
    }

    /// `id` computes `f`: findable by `f`, and with `sig`, by its
    /// complement too.
    fn register(&mut self, id: u32, f: u32, sig: bool) {
        let at = self.exact.entry(f).or_default();
        if !at.contains(&id) {
            at.push(id);
        }
        if sig {
            let key = self.sig(f);
            let at = self.index.entry(key).or_default();
            if !at.iter().any(|&(v, _)| v == id) {
                at.push((id, f));
            }
        }
    }

    /// Block `b`'s facts as functions, with their leaves.
    fn block_facts(&mut self, b: usize) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        for (c, pol) in self.facts_of(b) {
            let Some(cf) = self.fun_of(c) else {
                continue;
            };
            let cf = if pol { cf } else { self.bdd.not(cf) };
            let s = self.bdd.support(cf);
            out.push((cf, s));
        }
        out
    }

    fn run(&mut self) -> Option<()> {
        let m = self.m;
        // Every node that is no root is an existing value from the start.
        for i in m.f_first + 1..m.f_end {
            if !self.node_at(i) || !self.reachable[self.block_of[i] as usize] {
                continue;
            }
            let id = m.inst(i)[2];
            if self.ext_last[id as usize] == NONE
                && let Some(f) = self.fun_of(id)
            {
                self.register(id, f, false);
            }
        }
        if self.bdd.over {
            return None;
        }
        for b in 0..self.blocks.len() {
            if !self.reachable[b] {
                continue;
            }
            let mut facts: Option<Vec<(u32, Vec<u32>)>> = None;
            let mut avail: Vec<Avail> = Vec::new();
            let mut made: Map<(u16, u32, u32, u32), u32> = Map::default();
            for i in self.blocks[b].label + 1..self.blocks[b].term {
                if !self.node_at(i) {
                    continue;
                }
                let root = m.inst(i)[2];
                if self.ext_last[root as usize] == NONE {
                    continue;
                }
                let Some(f) = self.fun_of(root) else {
                    continue;
                };
                self.stats.roots += 1;
                let (old_nodes, old_leaves) = self.tree(root);
                let old_reads: Vec<Read> = old_leaves
                    .iter()
                    .map(|&l| Read::Leaf(self.def[l as usize]))
                    .collect();
                if old_nodes < MIN_ROOT_NODES {
                    // A small tree stays: its leaves are read here.
                    for &r in &old_reads {
                        self.commit(r, i);
                    }
                    self.register(root, f, true);
                    avail.push(Avail { id: root, f });
                    continue;
                }
                let old_score =
                    old_nodes * OP_COST + old_reads.iter().map(|&r| self.weight(r, i)).sum::<u32>();
                if facts.is_none() {
                    facts = Some(self.block_facts(b));
                }
                let fs = facts.as_deref().unwrap_or_default();
                match self.plan(f, i, fs, &avail, old_nodes, old_score) {
                    Some((arena, e, g, reads, early)) => {
                        let out = match early {
                            Some(p) => {
                                let v = self.emit_early(&arena, e, p);
                                for &r in &reads {
                                    self.commit(r, p);
                                }
                                self.commit(Read::Val(v), i);
                                self.register(v, g, true);
                                self.stats.early += 1;
                                vec![vec![
                                    (4 << 16) | u32::from(op::COPY_OBJECT),
                                    self.bool_ty,
                                    root,
                                    v,
                                ]]
                            }
                            None => {
                                for &r in &reads {
                                    self.commit(r, i);
                                }
                                self.emit(&arena, e, root, &mut made)
                            }
                        };
                        self.edits.insert(i, out);
                        self.stats.rewritten += 1;
                        self.stats.leaves_before += old_leaves.len() as u32;
                        self.stats.leaves_after += if early.is_some() {
                            1
                        } else {
                            reads.len() as u32
                        };
                        self.register(root, g, true);
                        avail.push(Avail { id: root, f: g });
                    }
                    None => {
                        for &r in &old_reads {
                            self.commit(r, i);
                        }
                        self.register(root, f, true);
                        avail.push(Avail { id: root, f });
                    }
                }
                if self.bdd.over {
                    return None;
                }
            }
        }
        (self.stats.rewritten > 0).then_some(())
    }

    /// Scores form `e` at instruction `at` (operations plus weighted reads)
    /// and keeps it in `best` if it is the cheapest yet.
    fn offer(&self, best: &mut Option<Best>, arena: &Arena, e: u32, fun: u32, at: usize) {
        let (ops, reads) = arena.cost(e);
        let score = ops * OP_COST + reads.iter().map(|&r| self.weight(r, at)).sum::<u32>();
        if best.as_ref().is_none_or(|b| score < b.score) {
            *best = Some(Best {
                score,
                e,
                fun,
                reads,
            });
        }
    }

    /// The best new form of a root with function `f` at instruction `at`,
    /// in a block with `facts` and earlier roots `avail`, if it scores below
    /// `old_score`: (form, its root, the exact function it computes, values
    /// it reads).
    fn plan(
        &mut self,
        f: u32,
        at: usize,
        facts: &[(u32, Vec<u32>)],
        avail: &[Avail],
        old_nodes: u32,
        old_score: u32,
    ) -> Option<(Arena, u32, u32, Vec<Read>, Option<usize>)> {
        let supp = self.bdd.support(f);
        if supp.len() > MAX_SUPPORT {
            return None;
        }
        // The care set: facts sharing leaves with `f`, transitively,
        // projected onto `f`'s leaves.
        let mut cone = supp.clone();
        let mut used = vec![false; facts.len()];
        let mut care = TRUE;
        loop {
            let mut grew = false;
            for (k, (cf, s)) in facts.iter().enumerate() {
                if used[k] || !s.iter().any(|x| cone.binary_search(x).is_ok()) {
                    continue;
                }
                used[k] = true;
                grew = true;
                care = self.bdd.and(care, *cf);
                for &x in s {
                    if let Err(p) = cone.binary_search(&x) {
                        cone.insert(p, x);
                    }
                }
            }
            if !grew || cone.len() > 4 * MAX_SUPPORT {
                break;
            }
        }
        if self.bdd.over {
            return None;
        }
        let care0 = self.bdd.exists(care, &supp);
        if care0 == FALSE {
            // The block cannot run: leave the root alone.
            return None;
        }
        // Every function equal to `f` where the care set holds is right.
        let lo0 = self.bdd.and(f, care0);
        let nc0 = self.bdd.not(care0);
        let up0 = self.bdd.or(f, nc0);
        // Drop leaves, the longest live (earliest made) first (none can go
        // without a care set).
        let (mut g, mut care) = (f, care0);
        for &x in supp.iter().filter(|_| care0 != TRUE) {
            let f1 = self.bdd.cofactor(g, x, true);
            let f0 = self.bdd.cofactor(g, x, false);
            let c1 = self.bdd.cofactor(care, x, true);
            let c0 = self.bdd.cofactor(care, x, false);
            if !self.bdd.agree(f1, f0, c1, c0) {
                continue;
            }
            g = self.bdd.ite(c1, f1, f0);
            care = self.bdd.or(c1, c0);
        }
        let lo = self.bdd.and(g, care);
        let nc = self.bdd.not(care);
        let up = self.bdd.or(g, nc);
        let r = self.bdd.restrict(g, care);
        if self.bdd.over {
            return None;
        }
        let mut arena = Arena::default();
        let mut best: Option<Best> = None;
        // `q` (or its complement) is a right value for the root.
        let inside = |p: &mut Pass, q: u32| p.bdd.implies(lo0, q) && p.bdd.implies(q, up0);
        let inside_not =
            |p: &mut Pass, q: u32| p.bdd.rel(P_DIS, lo0, q) && p.bdd.rel(P_COV, q, up0);
        // Existing values with the function (or its complement, negated).
        let mut reps = vec![g, f, r];
        reps.dedup();
        for &q in &reps {
            if let Some((v, neg)) = self.lookup_any(q, at) {
                let x = arena.put(E::Val(v));
                let e = if neg { arena.not(x) } else { x };
                self.offer(&mut best, &arena, e, q, at);
            }
        }
        // Earlier roots of the block, as they are or negated.
        let recent = &avail[avail.len().saturating_sub(MAX_AVAIL)..];
        for a in recent.iter().rev() {
            if inside(self, a.f) {
                let e = arena.put(E::Val(a.id));
                self.offer(&mut best, &arena, e, a.f, at);
            }
            if inside_not(self, a.f) {
                let na = self.bdd.not(a.f);
                let v = arena.put(E::Val(a.id));
                let e = arena.not(v);
                self.offer(&mut best, &arena, e, na, at);
            }
        }
        // Forms of leaves only (they may also be made early: below).
        let mut pure: Vec<(u32, u32)> = Vec::new();
        // Sums of products of the function and of its complement (not for
        // a tree of one or two nodes that no fact or dropped leaf changes).
        let small = old_nodes <= 2 && care0 == TRUE && g == f;
        let mut memo = Map::default();
        if !small && let Some(c) = self.bdd.isop(lo, up, &mut memo) {
            let e = arena.factor(&c.cubes);
            self.offer(&mut best, &arena, e, c.f, at);
            pure.push((e, c.f));
        }
        let nlo = self.bdd.not(up);
        let nup = self.bdd.not(lo);
        if !small && let Some(c) = self.bdd.isop(nlo, nup, &mut memo) {
            let x = arena.factor(&c.cubes);
            let e = arena.not(x);
            let nf = self.bdd.not(c.f);
            self.offer(&mut best, &arena, e, nf, at);
            pure.push((e, nf));
        }
        // The BDD as muxes, and restricted to the care set.
        let e = arena.mux(&self.bdd, g, &mut Map::default());
        self.offer(&mut best, &arena, e, g, at);
        pure.push((e, g));
        if r != g {
            let e = arena.mux(&self.bdd, r, &mut Map::default());
            self.offer(&mut best, &arena, e, r, at);
            pure.push((e, r));
        }
        // An existing value `h` and one leaf: `h` is the function with the
        // leaf fixed (the console's incremental masks, across blocks too).
        if best.as_ref().is_some_and(|b| b.score > OP_COST) {
            let gs = self.bdd.support(g);
            if gs.len() >= 2 {
                for &x in &gs {
                    for v in [true, false] {
                        let h = self.bdd.cofactor(g, x, v);
                        let Some(val) = self.lookup(h, at) else {
                            continue;
                        };
                        for (p, and) in [(true, true), (false, true), (true, false), (false, false)]
                        {
                            let lit = self.bdd.var(x);
                            let lit = if p { lit } else { self.bdd.not(lit) };
                            let fun = if and {
                                self.bdd.and(lit, h)
                            } else {
                                self.bdd.or(lit, h)
                            };
                            if !inside(self, fun) {
                                continue;
                            }
                            let hv = arena.put(E::Val(val));
                            let l = arena.put(E::Lit(x, p));
                            let e = if and {
                                arena.and(l, hv)
                            } else {
                                arena.or(l, hv)
                            };
                            self.offer(&mut best, &arena, e, fun, at);
                        }
                    }
                }
            }
        }
        // Chains on an earlier root `h` of the block: `h & r` (the root
        // implies `h`) or `h | r` (`h` implies the root).
        if best.as_ref().is_some_and(|b| b.score > 2 * OP_COST) {
            for a in recent.iter().rev().take(MAX_CHAIN) {
                for neg in [false, true] {
                    // `lo` implies `h`, or `h` implies `up` (else no chain).
                    let usable = if neg {
                        self.bdd.rel(P_DIS, lo, a.f) || self.bdd.rel(P_COV, a.f, up)
                    } else {
                        self.bdd.implies(lo, a.f) || self.bdd.implies(a.f, up)
                    };
                    if !usable {
                        continue;
                    }
                    let h = if neg { self.bdd.not(a.f) } else { a.f };
                    if self.bdd.implies(lo, h) {
                        // r in [lo, up | !h]
                        let nh = self.bdd.not(h);
                        let u = self.bdd.or(up, nh);
                        if let Some(c) = self.bdd.isop(lo, u, &mut memo) {
                            let v = arena.put(E::Val(a.id));
                            let hv = if neg { arena.not(v) } else { v };
                            let rr = arena.factor(&c.cubes);
                            let e = arena.and(hv, rr);
                            let fun = self.bdd.and(h, c.f);
                            self.offer(&mut best, &arena, e, fun, at);
                        }
                    }
                    if self.bdd.implies(h, up) {
                        // r in [lo & !h, up]
                        let nh = self.bdd.not(h);
                        let l = self.bdd.and(lo, nh);
                        if let Some(c) = self.bdd.isop(l, up, &mut memo) {
                            let v = arena.put(E::Val(a.id));
                            let hv = if neg { arena.not(v) } else { v };
                            let rr = arena.factor(&c.cubes);
                            let e = arena.or(hv, rr);
                            let fun = self.bdd.or(h, c.f);
                            self.offer(&mut best, &arena, e, fun, at);
                        }
                    }
                }
            }
        }
        if self.bdd.over {
            return None;
        }
        // A form of leaves only, made right after its last leaf instead:
        // one value live up to the root rather than every leaf it reads.
        let mut early: Option<usize> = None;
        for &(e, fun) in &pure {
            let (ops, reads) = arena.cost(e);
            if ops == 0 || reads.len() < 2 {
                continue;
            }
            let last = reads
                .iter()
                .map(|r| match *r {
                    Read::Leaf(l) => l as usize,
                    Read::Val(_) => usize::MAX,
                })
                .max()
                .unwrap_or(usize::MAX);
            if last == usize::MAX {
                continue;
            }
            let p = self.early_point(last);
            if p >= at {
                continue;
            }
            // The new value itself is live from `p` to the root.
            let score = ops * OP_COST
                + reads.iter().map(|&r| self.weight(r, p)).sum::<u32>()
                + (at - p) as u32;
            if best.as_ref().is_none_or(|b| score < b.score) {
                best = Some(Best {
                    score,
                    e,
                    fun,
                    reads,
                });
                // The last place `best` changes: it stays early.
                early = Some(p);
            }
        }
        let b = best?;
        (b.score < old_score).then_some((arena, b.e, b.fun, b.reads, early))
    }

    /// Where a value of leaves whose last is made at instruction `last` may
    /// be made: right after it (after its block's phis; in the entry block,
    /// after its variables, for a leaf made outside the function).
    fn early_point(&self, last: usize) -> usize {
        let m = self.m;
        let mut p = if last <= m.f_first {
            self.blocks[0].label
        } else {
            last
        };
        while p + 1 < m.f_end
            && self.block_of[p + 1] == self.block_of[p]
            && matches!(m.op(p + 1), op::PHI | 59 | 8 | 317)
        {
            p += 1;
        }
        p
    }

    fn fresh(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.def.push(NONE);
        self.ty.push(self.bool_ty);
        id
    }

    /// Form `e` made right after instruction `p`: its value.
    fn emit_early(&mut self, arena: &Arena, e: u32, p: usize) -> u32 {
        let mut made = self.early_made.remove(&p).unwrap_or_default();
        let mut out = Vec::new();
        let v = self.emit_one(arena, e, None, &mut made, &mut out);
        for w in &out {
            self.def[w[2] as usize] = p as u32;
        }
        self.early.entry(p).or_default().extend(out);
        self.early_made.insert(p, made);
        v
    }

    fn konst(&mut self, v: bool) -> u32 {
        let have = if v { self.true_id } else { self.false_id };
        if have != NONE {
            return have;
        }
        let id = self.fresh();
        let o = if v {
            op::CONSTANT_TRUE
        } else {
            op::CONSTANT_FALSE
        };
        self.new_consts
            .push(vec![(3 << 16) | u32::from(o), self.bool_ty, id]);
        if v {
            self.true_id = id;
        } else {
            self.false_id = id;
        }
        id
    }

    /// The instructions that make form `e` with its value in `root`.
    fn emit(
        &mut self,
        arena: &Arena,
        e: u32,
        root: u32,
        made: &mut Map<(u16, u32, u32, u32), u32>,
    ) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let v = self.emit_one(arena, e, Some(root), made, &mut out);
        if v != root {
            out.push(vec![
                (4 << 16) | u32::from(op::COPY_OBJECT),
                self.bool_ty,
                root,
                v,
            ]);
        }
        out
    }

    fn emit_one(
        &mut self,
        arena: &Arena,
        e: u32,
        want: Option<u32>,
        made: &mut Map<(u16, u32, u32, u32), u32>,
        out: &mut Vec<Vec<u32>>,
    ) -> u32 {
        let (o, a, b, c) = match arena.e[e as usize] {
            E::Const(v) => return self.konst(v),
            E::Val(id) => return id,
            E::Lit(l, true) => return self.leaf_at[&l],
            E::Lit(l, false) => (op::LOGICAL_NOT, self.leaf_at[&l], 0, 0),
            E::Not(x) => (
                op::LOGICAL_NOT,
                self.emit_one(arena, x, None, made, out),
                0,
                0,
            ),
            E::And(x, y) => {
                let p = self.emit_one(arena, x, None, made, out);
                let q = self.emit_one(arena, y, None, made, out);
                (op::LOGICAL_AND, p.min(q), p.max(q), 0)
            }
            E::Or(x, y) => {
                let p = self.emit_one(arena, x, None, made, out);
                let q = self.emit_one(arena, y, None, made, out);
                (op::LOGICAL_OR, p.min(q), p.max(q), 0)
            }
            E::Mux(l, h, lo) => {
                let p = self.emit_one(arena, h, None, made, out);
                let q = self.emit_one(arena, lo, None, made, out);
                (op::SELECT, self.leaf_at[&l], p, q)
            }
        };
        if let Some(&id) = made.get(&(o, a, b, c)) {
            return id;
        }
        let id = match want {
            Some(r) => r,
            None => self.fresh(),
        };
        let mut w = vec![0, self.bool_ty, id, a];
        if o != op::LOGICAL_NOT {
            w.push(b);
        }
        if o == op::SELECT {
            w.push(c);
        }
        w[0] = ((w.len() as u32) << 16) | u32::from(o);
        out.push(w);
        made.insert((o, a, b, c), id);
        id
    }

    /// The new module: edits applied, dead tree code removed.
    fn finish(mut self) -> Option<(Vec<u32>, Stats)> {
        let m = self.m;
        // The function body, edited: each instruction a range of the
        // module's words or of `extra` (no copy of the unchanged ones).
        let mut extra: Vec<u32> = Vec::new();
        let mut body: Vec<(bool, u32, u32)> = Vec::with_capacity(m.f_end - m.f_first + 64);
        let add_new =
            |extra: &mut Vec<u32>, body: &mut Vec<(bool, u32, u32)>, new: Vec<Vec<u32>>| {
                for w in new {
                    body.push((true, extra.len() as u32, w.len() as u32));
                    extra.extend_from_slice(&w);
                }
            };
        for i in m.f_first + 1..m.f_end {
            match self.edits.remove(&i) {
                Some(new) => add_new(&mut extra, &mut body, new),
                None => {
                    let s = m.starts[i];
                    body.push((false, s as u32, (m.words[s] >> 16)));
                }
            }
            if let Some(new) = self.early.remove(&i) {
                add_new(&mut extra, &mut body, new);
            }
        }
        let words = |it: (bool, u32, u32)| -> &[u32] {
            let (s, n) = (it.1 as usize, it.2 as usize);
            if it.0 {
                &extra[s..s + n]
            } else {
                &m.words[s..s + n]
            }
        };
        let bound = self.next_id as usize;
        let bool_ty = self.bool_ty;
        let is_node = |w: &[u32]| -> bool {
            let o = (w[0] & 0xffff) as u16;
            w.len() >= 4
                && w[1] == bool_ty
                && (o == op::COPY_OBJECT || (op::LOGICAL_EQUAL..=op::SELECT).contains(&o))
        };
        // Dead code: uses counted over every operand word (a literal that
        // happens to equal an id only keeps more).
        let mut uses = vec![0u32; bound];
        let mut def_at: Vec<u32> = vec![NONE; bound];
        for (k, &it) in body.iter().enumerate() {
            let w = words(it);
            let o = (w[0] & 0xffff) as u16;
            let from = if o == op::LABEL {
                2
            } else if has_no_result(o) {
                1
            } else {
                if w.len() >= 3
                    && let Some(d) = def_at.get_mut(w[2] as usize)
                {
                    *d = k as u32;
                }
                3
            };
            for &x in w.iter().skip(from) {
                if let Some(u) = uses.get_mut(x as usize) {
                    *u += 1;
                }
            }
        }
        let mut gone = vec![false; body.len()];
        let before = (m.f_first + 1..m.f_end)
            .filter(|&i| is_node(m.inst(i)))
            .count() as u32;
        let mut work: Vec<u32> = (0..bound as u32)
            .filter(|&id| uses[id as usize] == 0 && def_at[id as usize] != NONE)
            .collect();
        while let Some(id) = work.pop() {
            let k = def_at[id as usize];
            if k == NONE || gone[k as usize] || uses[id as usize] != 0 {
                continue;
            }
            if self.pinned.get(id as usize).copied().unwrap_or(false) {
                continue;
            }
            let w = words(body[k as usize]);
            if !removable((w[0] & 0xffff) as u16) {
                continue;
            }
            gone[k as usize] = true;
            self.stats.removed += 1;
            for &x in &w[3..] {
                if let Some(u) = uses.get_mut(x as usize) {
                    *u -= 1;
                    if *u == 0 {
                        work.push(x);
                    }
                }
            }
        }
        self.stats.nodes_before = before;
        self.stats.nodes_after = body
            .iter()
            .zip(&gone)
            .filter(|&(&it, g)| !*g && is_node(words(it)))
            .count() as u32;
        // The module's trees must shrink clearly, else it stays as it was.
        let (before, after) = (self.stats.nodes_before, self.stats.nodes_after);
        let saved = before.saturating_sub(after);
        if saved < MIN_SAVED || saved < before / MIN_SAVED_PART {
            return None;
        }
        // Reassemble.
        let mut out = Vec::with_capacity(m.words.len() + extra.len());
        out.extend_from_slice(&m.words[..5]);
        out[3] = self.next_id;
        out.extend_from_slice(&m.words[5..m.starts[m.f_first]]);
        for c in &self.new_consts {
            out.extend_from_slice(c);
        }
        out.extend_from_slice(m.inst(m.f_first));
        for (&it, g) in body.iter().zip(&gone) {
            if !g {
                out.extend_from_slice(words(it));
            }
        }
        out.extend_from_slice(&m.words[m.starts[m.f_end]..]);
        Some((out, self.stats))
    }
}

#[cfg(test)]
#[path = "guard_simplify_tests.rs"]
mod tests;
