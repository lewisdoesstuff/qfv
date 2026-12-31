//! Mesh output store placement (`VICTORY_SHADER_MESH_HOIST`, on by default;
//! `=0` off): a SPIR-V pass over the direct emitter's mesh modules.
//!
//! The console's NGG code exports `pos0`/`param0..7` at the very end, after
//! the primitive section (and its `s_barrier`), and the emitter stores each
//! output where its export sits. Every exported value is then live from where
//! it is made to the end of the program, across the primitive section and any
//! `OpControlBarrier`, and NVIDIA does not move output stores across those
//! (Scarlett lab, `victory-notes/scratch/scarlett-diff-lab/REPORT.md`: the
//! synthetic meshlet shader 197 -> 118 registers with the stores moved up).
//!
//! What the pass does, in a module with one function:
//! 1. **The output counts.** The title's mesh programs call
//!    `OpSetMeshOutputsEXT` late, where the console asked for its buffer
//!    space, with counts made much earlier. Outputs may only be written after
//!    it, so it moves up, with the pure computation of its two counts, to the
//!    earliest point of the function's top level (a block every invocation
//!    runs exactly once, outside every loop) where those counts' inputs are
//!    made. Pure means arithmetic, compares, selects, conversions, composites,
//!    `GLSL.std.450` (not interpolation, not `Modf`/`Frexp`), subgroup
//!    `BroadcastFirst` (a top-level block runs with every invocation, so it
//!    sees the same lanes as before) and loads of `Input` variables. Anything
//!    else (a load of memory, a phi, a value made in a loop) pins it.
//! 2. **The stores.** Each store to a per-vertex or per-primitive output
//!    (`Position`, `PointSize`, `ClipDistance`, `CullDistance`, or a
//!    `Location`) of a value `f(v)` (`f` a few pure operations, cloned; `v`
//!    one value) is placed at the end of the block that makes `v` (or of the
//!    first block below it, on the way to the store, where a store may go);
//!    when `v` is a phi, one store per incoming edge is placed so for that
//!    edge's value (a constant edge, such as a "this lane had no vertex"
//!    zero, at the end of its predecessor). The original store goes.
//!
//! Why it is exact (the rules every placement passes):
//! - **One owner per slot.** Every store to the variable indexes it with the
//!   invocation's own `LocalInvocationIndex` first (then constants only), and
//!   the variable has no other use (no load, no copy, no store through another
//!   index). Each slot is thus written by one invocation, and by that
//!   invocation at one store (identical duplicate stores in one block, as the
//!   emitter makes for `ClipDistance`, count as one). An output that is not
//!   written is undefined, so writing it on a path where the original did not
//!   (the lane later finds it has no vertex, or the group's counts turned out
//!   invalid) only refines an undefined value: a slot below the count that the
//!   original leaves unwritten may hold anything, one at or past it is
//!   ignored, and no other invocation ever writes it.
//! - **The last write is the original's value.** On every path that reaches
//!   the original store through a phi's edge `k`, the placement for `k` runs
//!   (it dominates the edge's predecessor) and no placement for another edge
//!   runs between it and the edge (checked on the CFG; a placement that could
//!   is put at the end of its predecessor instead, and those never conflict).
//!   Neither the phi, the original store nor any placement is inside a loop,
//!   so each runs at most once.
//! - **In bounds.** When the workgroup has more invocations than the array
//!   has slots, the placed stores sit behind `LocalInvocationIndex < length`.
//! - **After the counts.** Every placement is dominated by (and in its block
//!   after) `OpSetMeshOutputsEXT`'s new place, which runs exactly once, in
//!   uniform control flow, with the same counts.
//!
//! With the switch off the pass does not run, and the stage's cache key has no
//! [`KEY_SALT`], so mesh SPIR-V and its key are what they were. Pixel, compute
//! and vertex stages are never touched.

use std::collections::{BTreeMap, HashMap, HashSet};

/// Added to a mesh stage's translation-cache revision when the pass runs, so
/// only mesh entries are made again.
pub const KEY_SALT: &str = " mesh-hoist-v1";

/// `VICTORY_SHADER_MESH_HOIST`: on unless `0`.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var("VICTORY_SHADER_MESH_HOIST").ok().as_deref()))
}

/// `VICTORY_VK_MESH_HOIST_MULTI`: on unless `0`. Allows `value_tree` to hoist
/// multi-leaf pure SSA DAGs (up to [`MAX_MULTI_LEAVES`] leaves and
/// [`MAX_MULTI_TREE`] nodes) to the deepest leaf's defining block (clamped to
/// `>= set_at`).
pub fn multi_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var("VICTORY_VK_MESH_HOIST_MULTI").ok().as_deref()))
}

/// [`enabled`]'s rule for the switch's value.
pub fn switch_on(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0"))
}

/// What [`place`] did to one module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Original output stores replaced (duplicates counted once).
    pub stores: u32,
    /// Stores written in their place.
    pub placements: u32,
    /// Of those, behind an index guard.
    pub guarded: u32,
    /// Output stores of eligible variables left where they were.
    pub kept: u32,
    /// `OpSetMeshOutputsEXT` moved up.
    pub set_moved: bool,
}

/// `words` (a SPIR-V mesh module) with its output stores placed early, or
/// `None` when the module is not a single-function mesh module or nothing
/// could move (then it is used as it is).
pub fn place(words: &[u32]) -> Option<(Vec<u32>, Stats)> {
    place_with_multi(words, multi_enabled())
}

/// [`place`] with an explicit choice of multi-leaf hoisting (used by unit tests).
pub(crate) fn place_with_multi(words: &[u32], multi: bool) -> Option<(Vec<u32>, Stats)> {
    let mut m = Module::parse(words)?;
    let plan = Plan::make(&m, multi)?;
    let stats = plan.stats;
    Some((m.emit(plan), stats))
}

mod op {
    pub const LINE: u16 = 8;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_POINTER: u16 = 32;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const DECORATE: u16 = 71;
    pub const DECORATE_ID: u16 = 332;
    pub const DECORATE_STRING: u16 = 5632;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_INSERT_DYNAMIC: u16 = 78;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const BITCAST: u16 = 124;
    pub const ULESS_THAN: u16 = 176;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const NO_LINE: u16 = 317;
    pub const BROADCAST_FIRST: u16 = 338;
    pub const TERMINATE_INVOCATION: u16 = 4416;
    pub const SET_MESH_OUTPUTS: u16 = 5295;
}

const MODEL_MESH: u32 = 5365;
const MODE_LOCAL_SIZE: u32 = 17;
const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const DECO_BUILTIN: u32 = 11;
const DECO_LOCATION: u32 = 30;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
/// Per-vertex built-ins the pass may place: Position, PointSize,
/// ClipDistance, CullDistance.
const PLACEABLE_BUILTINS: [u32; 4] = [0, 1, 3, 4];
const SCOPE_SUBGROUP: u32 = 3;
/// The most pure operations cloned for one single-leaf store's value.
const MAX_TREE: usize = 24;
/// Limits for multi-leaf pure SSA DAGs (`VICTORY_VK_MESH_HOIST_MULTI`).
const MAX_MULTI_LEAVES: usize = 16;
const MAX_MULTI_TREE: usize = 48;
const NONE: usize = usize::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Inst {
    w: Vec<u32>,
}

impl Inst {
    fn new(op: u16, args: &[u32]) -> Inst {
        let mut w = Vec::with_capacity(args.len() + 1);
        w.push(((args.len() as u32 + 1) << 16) | u32::from(op));
        w.extend_from_slice(args);
        Inst { w }
    }

    fn op(&self) -> u16 {
        (self.w[0] & 0xffff) as u16
    }
}

/// Function-body instructions that make no result (every other one is taken
/// to have its result id in word 2; a wrong guess only makes the pass give
/// up or move less).
fn has_no_result(op: u16) -> bool {
    matches!(
        op,
        0 | op::LINE
            | op::NO_LINE
            | op::STORE
            | 63
            | 64
            | op::LOOP_MERGE
            | op::SELECTION_MERGE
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
            | op::SET_MESH_OUTPUTS
            | 5380
            | 4473..=4476
            | 4445
            | 4446
            | 4448
            | 4449
            | 5364
            | 5365
    )
}

/// Block terminators.
fn is_terminator(op: u16) -> bool {
    matches!(
        op,
        op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SWITCH
            | op::KILL
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::TERMINATE_INVOCATION
    )
}

#[derive(Clone, Debug)]
struct Block {
    label: u32,
    insts: Vec<Inst>,
}

/// A place in the function: before instruction `i` of block `b` (`i` up to
/// the block's end, its merge or terminator).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Pos {
    b: usize,
    i: usize,
}

struct Module {
    header: [u32; 5],
    globals: Vec<Inst>,
    head: Vec<Inst>,
    blocks: Vec<Block>,
    tail: Vec<Inst>,
}

impl Module {
    fn parse(words: &[u32]) -> Option<Module> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return None;
        }
        let mut insts = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            if n == 0 || at + n > words.len() {
                return None;
            }
            insts.push(Inst {
                w: words[at..at + n].to_vec(),
            });
            at += n;
        }
        let first = insts.iter().position(|i| i.op() == op::FUNCTION)?;
        if insts[first + 1..].iter().any(|i| i.op() == op::FUNCTION) {
            return None;
        }
        let end = first
            + insts[first..]
                .iter()
                .position(|i| i.op() == op::FUNCTION_END)?;
        let mut m = Module {
            header: words[..5].try_into().ok()?,
            globals: insts[..first].to_vec(),
            head: vec![insts[first].clone()],
            blocks: Vec::new(),
            tail: insts[end..].to_vec(),
        };
        for inst in &insts[first + 1..end] {
            match inst.op() {
                op::FUNCTION_PARAMETER => return None,
                op::LABEL => m.blocks.push(Block {
                    label: *inst.w.get(1)?,
                    insts: Vec::new(),
                }),
                _ => m.blocks.last_mut()?.insts.push(inst.clone()),
            }
        }
        if m.blocks.is_empty()
            || m.blocks
                .iter()
                .any(|b| b.insts.last().is_none_or(|t| !is_terminator(t.op())))
        {
            return None;
        }
        Some(m)
    }
}

/// What the module declares outside its function.
struct Globals {
    /// Ids defined outside the function (types, constants, variables, ...).
    ids: HashSet<u32>,
    /// `OpConstant` with one value word: id -> (type, value).
    consts: HashMap<u32, (u32, u32)>,
    /// Pointer types: id -> (storage class, pointee).
    pointers: HashMap<u32, (u32, u32)>,
    /// Array types: id -> length (when a known constant).
    arrays: HashMap<u32, u32>,
    /// Global variables: id -> (pointer type, storage class).
    vars: HashMap<u32, (u32, u32)>,
    /// Ids with any decoration.
    decorated: HashSet<u32>,
    builtin: HashMap<u32, u32>,
    located: HashSet<u32>,
    glsl: Option<u32>,
    bool_ty: Option<u32>,
    /// Integer types: id -> width.
    int_width: HashMap<u32, u32>,
    mesh: bool,
    local_size: Option<u32>,
}

impl Globals {
    fn read(globals: &[Inst]) -> Globals {
        let mut g = Globals {
            ids: HashSet::new(),
            consts: HashMap::new(),
            pointers: HashMap::new(),
            arrays: HashMap::new(),
            vars: HashMap::new(),
            decorated: HashSet::new(),
            builtin: HashMap::new(),
            located: HashSet::new(),
            glsl: None,
            bool_ty: None,
            int_width: HashMap::new(),
            mesh: false,
            local_size: None,
        };
        let mut entries = 0;
        let mut array_len_ids = Vec::new();
        for inst in globals {
            let w = &inst.w;
            let o = inst.op();
            match o {
                op::EXT_INST_IMPORT | 7 => {
                    if let Some(&id) = w.get(1) {
                        g.ids.insert(id);
                    }
                    if o == op::EXT_INST_IMPORT && w.len() > 2 {
                        let name: Vec<u8> = w[2..].iter().flat_map(|x| x.to_le_bytes()).collect();
                        if name.starts_with(b"GLSL.std.450\0") {
                            g.glsl = Some(w[1]);
                        }
                    }
                }
                op::ENTRY_POINT => {
                    entries += 1;
                    g.mesh = w.get(1) == Some(&MODEL_MESH);
                }
                op::EXECUTION_MODE if w.len() >= 6 && w[2] == MODE_LOCAL_SIZE => {
                    g.local_size = Some(w[3].saturating_mul(w[4]).saturating_mul(w[5]));
                }
                op::DECORATE | op::DECORATE_ID | op::DECORATE_STRING if w.len() >= 3 => {
                    g.decorated.insert(w[1]);
                    if o == op::DECORATE && w[2] == DECO_BUILTIN && w.len() >= 4 {
                        g.builtin.insert(w[1], w[3]);
                    }
                    if o == op::DECORATE && w[2] == DECO_LOCATION {
                        g.located.insert(w[1]);
                    }
                }
                // Types: result in word 1 (OpTypeForwardPointer has none).
                19..=38 | 322 | 4472 | 5341 | 5358 | 5398 => {
                    if let Some(&id) = w.get(1) {
                        g.ids.insert(id);
                    }
                    if o == op::TYPE_BOOL {
                        g.bool_ty = Some(w[1]);
                    }
                    if o == op::TYPE_POINTER && w.len() >= 4 {
                        g.pointers.insert(w[1], (w[2], w[3]));
                    }
                    if o == op::TYPE_ARRAY && w.len() >= 4 {
                        array_len_ids.push((w[1], w[3]));
                    }
                    if o == op::TYPE_INT && w.len() >= 3 {
                        g.int_width.insert(w[1], w[2]);
                    }
                }
                // Constants, spec constants, undef, variables: (type, id).
                1 | 41..=46 | 48..=52 | op::VARIABLE => {
                    if let Some(&id) = w.get(2) {
                        g.ids.insert(id);
                    }
                    if o == op::CONSTANT && w.len() == 4 {
                        g.consts.insert(w[2], (w[1], w[3]));
                    }
                    if o == op::VARIABLE && w.len() >= 4 {
                        g.vars.insert(w[2], (w[1], w[3]));
                    }
                }
                _ => {}
            }
        }
        for (arr, len) in array_len_ids {
            if let Some(&(_, n)) = g.consts.get(&len) {
                g.arrays.insert(arr, n);
            }
        }
        if entries != 1 {
            g.mesh = false;
        }
        g
    }

    fn is_const(&self, id: u32, value: u32) -> bool {
        self.consts.get(&id).is_some_and(|&(_, v)| v == value)
    }
}

/// The function's control flow and definitions.
struct Cfg {
    label: HashMap<u32, usize>,
    succ: Vec<Vec<usize>>,
    reachable: Vec<bool>,
    idom: Vec<usize>,
    dom_depth: Vec<u32>,
    in_loop: Vec<bool>,
    /// Result id -> where it is made.
    def: HashMap<u32, Pos>,
    /// Top-level blocks in dominance order (each dominates the next).
    top: Vec<usize>,
    top_at: HashMap<usize, usize>,
}

impl Cfg {
    fn make(blocks: &[Block], g: &Globals) -> Option<Cfg> {
        let n = blocks.len();
        let label: HashMap<u32, usize> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label, i))
            .collect();
        let mut def = HashMap::new();
        for (bi, b) in blocks.iter().enumerate() {
            if g.ids.contains(&b.label) || def.insert(b.label, Pos { b: bi, i: NONE }).is_some() {
                return None;
            }
            for (ii, inst) in b.insts.iter().enumerate() {
                if has_no_result(inst.op()) || inst.w.len() < 3 {
                    continue;
                }
                let id = inst.w[2];
                if g.ids.contains(&id) || def.insert(id, Pos { b: bi, i: ii }).is_some() {
                    return None;
                }
            }
        }
        // A switch selector's width (its literals are one word each at 32).
        let width_of = |id: u32| -> Option<u32> {
            let ty = match def.get(&id) {
                Some(p) if p.i != NONE => *blocks[p.b].insts[p.i].w.get(1)?,
                _ => g.consts.get(&id)?.0,
            };
            g.int_width.get(&ty).copied()
        };
        let mut succ = vec![Vec::new(); n];
        let mut returns = Vec::new();
        for (bi, b) in blocks.iter().enumerate() {
            let t = b.insts.last()?;
            let w = &t.w;
            let targets: Vec<u32> = match t.op() {
                op::BRANCH => vec![*w.get(1)?],
                op::BRANCH_CONDITIONAL => vec![*w.get(2)?, *w.get(3)?],
                op::SWITCH => {
                    // Selector widths other than 32 bits are not met in the
                    // emitter's modules; give up rather than misread one.
                    if width_of(*w.get(1)?)? != 32 || (w.len() - 3) % 2 != 0 {
                        return None;
                    }
                    let mut v = vec![*w.get(2)?];
                    v.extend(w[3..].chunks(2).map(|c| c[1]));
                    v
                }
                op::RETURN => {
                    returns.push(bi);
                    Vec::new()
                }
                op::UNREACHABLE => Vec::new(),
                _ => return None,
            };
            for l in targets {
                let s = *label.get(&l)?;
                if !succ[bi].contains(&s) {
                    succ[bi].push(s);
                }
            }
        }
        if returns.len() != 1 {
            return None;
        }
        let ret = returns[0];
        // Reverse postorder from the entry.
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
        if !reachable[ret] {
            return None;
        }
        let rpo: Vec<usize> = post.iter().rev().copied().collect();
        let mut order = vec![NONE; n];
        for (k, &b) in rpo.iter().enumerate() {
            order[b] = k;
        }
        let mut pred = vec![Vec::new(); n];
        for b in 0..n {
            if reachable[b] {
                for &s in &succ[b] {
                    pred[s].push(b);
                }
            }
        }
        // Cooper, Harvey and Kennedy's dominators.
        let mut idom = vec![NONE; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = NONE;
                for &p in &pred[b] {
                    if idom[p] == NONE {
                        continue;
                    }
                    new = if new == NONE {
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
        let mut cfg = Cfg {
            label,
            succ,
            reachable,
            idom,
            dom_depth: vec![0; n],
            in_loop: vec![false; n],
            def,
            top: Vec::new(),
            top_at: HashMap::new(),
        };
        // Dominator tree depth (entry = 0) in RPO so every idom precedes its children.
        for &b in &rpo {
            if b != 0 && cfg.idom[b] != NONE {
                cfg.dom_depth[b] = cfg.dom_depth[cfg.idom[b]].saturating_add(1);
            }
        }
        // Natural loops of the back edges (an edge to a dominator).
        for b in 0..n {
            if !cfg.reachable[b] {
                continue;
            }
            for h in cfg.succ[b].clone() {
                if !cfg.dominates(h, b) {
                    continue;
                }
                // The header and every block that reaches the back edge
                // without passing the header.
                let mut body = vec![false; n];
                body[h] = true;
                let mut work = vec![b];
                while let Some(x) = work.pop() {
                    if !body[x] {
                        body[x] = true;
                        work.extend(pred[x].iter().copied());
                    }
                }
                for (x, inside) in body.into_iter().enumerate() {
                    if inside {
                        cfg.in_loop[x] = true;
                    }
                }
            }
        }
        let mut top: Vec<usize> = (0..n)
            .filter(|&b| cfg.reachable[b] && !cfg.in_loop[b] && cfg.dominates(b, ret))
            .collect();
        top.sort_by_key(|&b| order[b]);
        cfg.top_at = top.iter().enumerate().map(|(k, &b)| (b, k)).collect();
        cfg.top = top;
        Some(cfg)
    }

    /// `a` dominates `b` (both reachable).
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            if b == 0 || self.idom[b] == NONE {
                return false;
            }
            b = self.idom[b];
        }
    }

    /// `to` is reached from the end of `from` along at least one edge,
    /// never passing through `avoid`.
    fn block_reach(&self, from: usize, to: usize, avoid: usize) -> bool {
        let mut seen = vec![false; self.succ.len()];
        let mut work: Vec<usize> = self.succ[from].clone();
        while let Some(x) = work.pop() {
            if x == avoid || seen[x] {
                continue;
            }
            if x == to {
                return true;
            }
            seen[x] = true;
            work.extend(self.succ[x].iter().copied());
        }
        false
    }
}

/// The first instruction of a block that is not a phi, a function variable
/// or a debug line.
fn start(b: &Block) -> usize {
    b.insts
        .iter()
        .position(|i| !matches!(i.op(), op::PHI | op::VARIABLE | op::LINE | op::NO_LINE))
        .unwrap_or(b.insts.len() - 1)
}

/// The block's merge instruction, else its terminator.
fn end(b: &Block) -> usize {
    let n = b.insts.len();
    if n >= 2 && matches!(b.insts[n - 2].op(), op::SELECTION_MERGE | op::LOOP_MERGE) {
        n - 2
    } else {
        n - 1
    }
}

/// Id operands of a pure instruction the pass may clone or move, or `None`
/// when it is not one. `glsl` is the `GLSL.std.450` import.
fn pure_operands(inst: &Inst, glsl: Option<u32>) -> Option<Vec<u32>> {
    let w = &inst.w;
    if w.len() < 3 {
        return None;
    }
    let o = inst.op();
    let all = || w[3..].to_vec();
    Some(match o {
        // Negates, add/sub/mul (no divisions: a zero divisor is undefined
        // behaviour), vector times scalar.
        126..=133 | 142 => all(),
        // Conversions, bitcast, copy.
        109..=116 | op::BITCAST | op::COPY_OBJECT => all(),
        // IsNan/IsInf, logical ops, select, integer and float compares.
        156 | 157 | 164..=191 => all(),
        // Shifts, bitwise ops, bit-field insert/extract, reverse, count.
        194..=205 => all(),
        op::COMPOSITE_CONSTRUCT => all(),
        op::COMPOSITE_EXTRACT => vec![*w.get(3)?],
        op::COMPOSITE_INSERT | op::VECTOR_SHUFFLE => vec![*w.get(3)?, *w.get(4)?],
        op::VECTOR_EXTRACT_DYNAMIC => vec![*w.get(3)?, *w.get(4)?],
        op::VECTOR_INSERT_DYNAMIC => vec![*w.get(3)?, *w.get(4)?, *w.get(5)?],
        op::EXT_INST => {
            // Not interpolation (reads inputs at a sample), not Modf/Frexp
            // (pointer results).
            if Some(*w.get(3)?) != glsl || matches!(*w.get(4)?, 35 | 52 | 76..=78) {
                return None;
            }
            w[5..].to_vec()
        }
        _ => return None,
    })
}

/// One output store the pass may place.
struct Store {
    at: Pos,
    /// Identical stores to the same slot in the same block, removed with it.
    dups: Vec<Pos>,
    ptr_ty: u32,
    var: u32,
    lanes: u32,
    /// The access chain's constant index ids after the invocation index.
    const_ids: Vec<u32>,
    value: u32,
}

/// Where one store's copies go.
struct Placed {
    store: usize,
    /// (place, value of the phi edge or the leaf/root there).
    copies: Vec<(Pos, u32)>,
    /// Single-leaf: replaced per copy with `copies[ci].1`.
    /// Multi-leaf: left in place (every leaf already dominates the placement).
    leaves: Vec<u32>,
    /// `f`'s instructions, in topological order (operands before users), and where they are.
    tree: Vec<(u32, Pos)>,
}

struct Plan {
    stats: Stats,
    /// The moved count computation (instructions in order) and the set, to
    /// go before `set_at`.
    moved: Vec<Pos>,
    set: Option<Pos>,
    set_at: Pos,
    stores: Vec<Store>,
    placed: Vec<Placed>,
    lii_var: u32,
    uint_ty: u32,
    local_size: u32,
}

impl Plan {
    fn make(m: &Module, multi: bool) -> Option<Plan> {
        let g = Globals::read(&m.globals);
        if !g.mesh {
            return None;
        }
        let cfg = Cfg::make(&m.blocks, &g)?;
        let local_size = g.local_size?;
        let inst_at = |p: Pos| -> &Inst { &m.blocks[p.b].insts[p.i] };

        // The invocation index variable and its loads.
        let lii_var = *g
            .builtin
            .iter()
            .find(|&(&id, &b)| {
                b == BUILTIN_LOCAL_INVOCATION_INDEX
                    && g.vars.get(&id).is_some_and(|&(_, sc)| sc == STORAGE_INPUT)
            })?
            .0;
        let (_, uint_ty) = *g.pointers.get(&g.vars.get(&lii_var)?.0)?;
        let is_lii = |id: u32| -> bool {
            cfg.def.get(&id).is_some_and(|p| {
                p.i != NONE && {
                    let i = inst_at(*p);
                    i.op() == op::LOAD && i.w.len() == 4 && i.w[3] == lii_var
                }
            })
        };

        // Output variables that may be placed: per-vertex built-ins or
        // locations, arrays (one slot per vertex or primitive).
        let mut eligible: HashMap<u32, u32> = HashMap::new();
        for (&var, &(ptr, sc)) in &g.vars {
            if sc != STORAGE_OUTPUT {
                continue;
            }
            let ok_deco = match g.builtin.get(&var) {
                Some(b) => PLACEABLE_BUILTINS.contains(b),
                None => g.located.contains(&var),
            };
            let len = g
                .pointers
                .get(&ptr)
                .and_then(|&(_, pointee)| g.arrays.get(&pointee).copied());
            if let (true, Some(len)) = (ok_deco, len) {
                eligible.insert(var, len);
            }
        }
        if eligible.is_empty() {
            return None;
        }

        // Every use of those variables: access chains led by the invocation
        // index, then constants, used only as store pointers.
        // Access chain -> (variable, index, constant values, pointer type,
        // constant ids).
        #[allow(clippy::type_complexity)]
        let mut chains: HashMap<u32, (u32, u32, Vec<u32>, u32, Vec<u32>)> = HashMap::new();
        let mut bad: HashSet<u32> = HashSet::new();
        for b in &m.blocks {
            for inst in &b.insts {
                let o = inst.op();
                let w = &inst.w;
                if matches!(o, op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN)
                    && w.len() >= 5
                    && eligible.contains_key(&w[3])
                {
                    let consts: Option<Vec<u32>> = w[5..]
                        .iter()
                        .map(|id| g.consts.get(id).map(|&(_, v)| v))
                        .collect();
                    match consts {
                        Some(c) if is_lii(w[4]) => {
                            chains.insert(w[2], (w[3], w[4], c, w[1], w[5..].to_vec()));
                        }
                        _ => {
                            bad.insert(w[3]);
                        }
                    }
                }
            }
        }
        let mut stores_of: BTreeMap<(u32, Vec<u32>), Vec<(Pos, u32)>> = BTreeMap::new();
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                let o = inst.op();
                let w = &inst.w;
                let skip_from = match o {
                    op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN
                        if w.len() >= 4 && eligible.contains_key(&w[3]) =>
                    {
                        // Its own words were read above; its result is
                        // checked where it is used.
                        continue;
                    }
                    op::STORE if w.len() >= 3 => {
                        if let Some((var, _, consts, ..)) = chains.get(&w[1]) {
                            if cfg.reachable[bi] {
                                stores_of
                                    .entry((*var, consts.clone()))
                                    .or_default()
                                    .push((Pos { b: bi, i: ii }, w[2]));
                            }
                            2
                        } else {
                            1
                        }
                    }
                    _ => 1,
                };
                for &x in &w[skip_from..] {
                    if eligible.contains_key(&x) {
                        bad.insert(x);
                    } else if let Some((var, ..)) = chains.get(&x) {
                        bad.insert(*var);
                    }
                }
            }
        }
        // One depth of constants per variable.
        let mut depth: HashMap<u32, usize> = HashMap::new();
        for (var, consts) in stores_of.keys() {
            if *depth.entry(*var).or_insert(consts.len()) != consts.len() {
                bad.insert(*var);
            }
        }
        let mut stores: Vec<Store> = Vec::new();
        let mut kept = 0u32;
        for ((var, _), list) in &stores_of {
            if bad.contains(var) {
                kept += 1;
                continue;
            }
            let (first, value) = list[0];
            // One store a slot (identical copies in one block count as one).
            if list.iter().any(|&(p, v)| p.b != first.b || v != value) {
                kept += 1;
                continue;
            }
            let ac = &chains[&inst_at(first).w[1]];
            stores.push(Store {
                at: first,
                dups: list[1..].iter().map(|&(p, _)| p).collect(),
                ptr_ty: ac.3,
                var: *var,
                lanes: eligible[var],
                const_ids: ac.4.clone(),
                value,
            });
        }
        if stores.is_empty() {
            return None;
        }

        // The output counts.
        let mut sets = Vec::new();
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst.op() == op::SET_MESH_OUTPUTS {
                    sets.push(Pos { b: bi, i: ii });
                }
            }
        }
        let [set_pos] = sets[..] else { return None };
        if !cfg.reachable[set_pos.b] {
            return None;
        }
        let (moved, set_at) = Self::move_set(m, &g, &cfg, set_pos);
        let moved_ids: HashSet<u32> = moved.iter().map(|&p| inst_at(p).w[2]).collect();

        let blk = |b: usize| &m.blocks[b];
        let valid = |x: Pos| -> bool {
            cfg.reachable[x.b]
                && !cfg.in_loop[x.b]
                && x.i <= end(blk(x.b))
                && if x.b == set_at.b {
                    x.i >= set_at.i
                } else {
                    cfg.dominates(set_at.b, x.b)
                }
        };
        // The block a function value is made in.
        let def_block = |id: u32| -> Option<usize> {
            let p = *cfg.def.get(&id)?;
            (p.i != NONE).then_some(p.b)
        };
        // The first valid block end on the dominator path from block `from`
        // (where the value is made) down to block `to`. Copies go at block
        // ends: one index load (and guard) for all the block's copies, and
        // the card's compiler orders the stores within the block itself
        // (placing each right after its value measured the same, +-3
        // registers over the 13 hot mesh programs).
        let earliest = |from: usize, to: usize| -> Option<Pos> {
            let mut path = vec![to];
            let mut b = to;
            while b != from {
                if b == 0 || cfg.idom[b] == NONE {
                    return None;
                }
                b = cfg.idom[b];
                path.push(b);
            }
            path.into_iter()
                .rev()
                .map(|b| Pos { b, i: end(blk(b)) })
                .find(|&x| valid(x))
        };
        let end_of = |b: usize| Pos { b, i: end(blk(b)) };
        let reach = |a: Pos, b: Pos, avoid: usize| -> bool {
            if a.b == b.b {
                a.i <= b.i
            } else {
                cfg.block_reach(a.b, b.b, avoid)
            }
        };

        let mut placed = Vec::new();
        for (si, s) in stores.iter().enumerate() {
            let fail = || None::<Placed>;
            let attempt = || -> Option<Placed> {
                if cfg.in_loop[s.at.b] {
                    return fail();
                }
                let (leaves, tree) = value_tree(m, &g, &cfg, s.value, multi)?;
                if leaves.iter().any(|l| moved_ids.contains(l))
                    || tree.iter().any(|t| moved_ids.contains(t))
                {
                    return fail();
                }
                let tree: Vec<(u32, Pos)> = tree.into_iter().map(|t| (t, cfg.def[&t])).collect();
                if leaves.len() == 1 {
                    let leaf = leaves[0];
                    let lp = *cfg.def.get(&leaf)?;
                    if lp.i != NONE && inst_at(lp).op() == op::PHI {
                        // One copy per incoming edge.
                        let phi_b = lp.b;
                        if cfg.in_loop[phi_b] {
                            return fail();
                        }
                        let w = &inst_at(lp).w;
                        let mut edges = Vec::new();
                        for c in w[3..].chunks(2) {
                            let [v, parent] = c else { return fail() };
                            let p = *cfg.label.get(parent)?;
                            if !cfg.reachable[p] {
                                continue;
                            }
                            if moved_ids.contains(v) {
                                return fail();
                            }
                            let x = if cfg.def.get(v).is_some_and(|d| d.i != NONE) {
                                earliest(def_block(*v)?, p)
                            } else {
                                Some(end_of(p)).filter(|&e| valid(e))
                            }?;
                            edges.push((x, *v, p));
                        }
                        if edges.is_empty() {
                            return fail();
                        }
                        // No other edge's copy between a copy and its edge.
                        for _ in 0..=edges.len() {
                            let mut clash = vec![false; edges.len()];
                            for k in 0..edges.len() {
                                for j in 0..edges.len() {
                                    if j != k
                                        && reach(edges[k].0, edges[j].0, phi_b)
                                        && reach(edges[j].0, end_of(edges[k].2), phi_b)
                                    {
                                        clash[k] = true;
                                        clash[j] = true;
                                    }
                                }
                            }
                            if !clash.contains(&true) {
                                return Some(Placed {
                                    store: si,
                                    copies: edges.iter().map(|&(x, v, _)| (x, v)).collect(),
                                    leaves,
                                    tree,
                                });
                            }
                            let mut changed = false;
                            for (k, e) in edges.iter_mut().enumerate() {
                                let last = end_of(e.2);
                                if clash[k] && e.0 != last {
                                    if !valid(last) {
                                        return fail();
                                    }
                                    e.0 = last;
                                    changed = true;
                                }
                            }
                            if !changed {
                                return fail();
                            }
                        }
                        fail()
                    } else {
                        // One copy where the value is made.
                        let x = earliest(def_block(leaf)?, s.at.b)?;
                        if x.b == s.at.b && x.i >= s.at.i {
                            return fail();
                        }
                        Some(Placed {
                            store: si,
                            copies: vec![(x, leaf)],
                            leaves,
                            tree,
                        })
                    }
                } else {
                    // Multi-leaf pure SSA DAG: every leaf dominates `s.at.b`, so all
                    // leaf defining blocks lie on the single dominator chain entry -> s.at.b.
                    // The earliest block where all leaves are defined is the one with
                    // maximum `dom_depth`.
                    let mut deepest_b = None;
                    let mut max_depth = 0u32;
                    for &l in &leaves {
                        let b = def_block(l)?;
                        if !cfg.dominates(b, s.at.b) {
                            return fail();
                        }
                        let d = cfg.dom_depth[b];
                        if deepest_b.is_none() || d > max_depth {
                            deepest_b = Some(b);
                            max_depth = d;
                        }
                    }
                    let x = earliest(deepest_b?, s.at.b)?;
                    if x.b == s.at.b && x.i >= s.at.i {
                        return fail();
                    }
                    Some(Placed {
                        store: si,
                        copies: vec![(x, s.value)],
                        leaves,
                        tree,
                    })
                }
            };
            match attempt() {
                Some(p) => placed.push(p),
                None => kept += 1,
            }
        }
        if placed.is_empty() {
            return None;
        }
        let mut stats = Stats {
            stores: placed.len() as u32,
            placements: placed.iter().map(|p| p.copies.len() as u32).sum(),
            guarded: 0,
            kept,
            set_moved: !moved.is_empty()
                || set_at
                    != Pos {
                        b: set_pos.b,
                        i: set_pos.i + 1,
                    },
        };
        stats.guarded = placed
            .iter()
            .filter(|p| local_size > stores[p.store].lanes)
            .map(|p| p.copies.len() as u32)
            .sum();
        let set = stats.set_moved.then_some(set_pos);
        Some(Plan {
            stats,
            moved,
            set,
            set_at,
            stores,
            placed,
            lii_var,
            uint_ty,
            local_size,
        })
    }

    /// Where `OpSetMeshOutputsEXT` at `set` can go: the instructions of its
    /// counts that move with it (in order) and the place they and it go
    /// before. Unmoved: nothing, and the place just after it.
    fn move_set(m: &Module, g: &Globals, cfg: &Cfg, set: Pos) -> (Vec<Pos>, Pos) {
        let stay = (
            Vec::new(),
            Pos {
                b: set.b,
                i: set.i + 1,
            },
        );
        let Some(&set_top) = cfg.top_at.get(&set.b) else {
            return stay;
        };
        let inst_at = |p: Pos| -> &Inst { &m.blocks[p.b].insts[p.i] };
        // Places on the top level, ordered: (top index, instruction index).
        let key = |p: Pos| -> (usize, usize) { (cfg.top_at[&p.b], p.i) };
        let first = Pos {
            b: cfg.top[0],
            i: start(&m.blocks[cfg.top[0]]),
        };
        // The earliest place each value is available at, and whether it
        // moves (pure and on the top level).
        let mut memo: HashMap<u32, (Pos, bool)> = HashMap::new();
        fn visit(
            id: u32,
            m: &Module,
            g: &Globals,
            cfg: &Cfg,
            first: Pos,
            memo: &mut HashMap<u32, (Pos, bool)>,
            depth: usize,
        ) -> Option<(Pos, bool)> {
            if let Some(&r) = memo.get(&id) {
                return Some(r);
            }
            let Some(&p) = cfg.def.get(&id) else {
                // Defined outside the function.
                return Some((first, false));
            };
            if p.i == NONE || depth > 4096 {
                return None;
            }
            let inst = &m.blocks[p.b].insts[p.i];
            let key = |q: Pos| (cfg.top_at[&q.b], q.i);
            let pinned = |cfg: &Cfg| -> Option<Pos> {
                if cfg.top_at.contains_key(&p.b) {
                    Some(if inst.op() == op::PHI {
                        Pos {
                            b: p.b,
                            i: start(&m.blocks[p.b]),
                        }
                    } else {
                        Pos { b: p.b, i: p.i + 1 }
                    })
                } else {
                    // Made in a loop: from the first top-level block it
                    // dominates.
                    cfg.top
                        .iter()
                        .find(|&&t| t != p.b && cfg.dominates(p.b, t))
                        .map(|&t| Pos {
                            b: t,
                            i: start(&m.blocks[t]),
                        })
                }
            };
            let operands: Option<Vec<u32>> = if !cfg.top_at.contains_key(&p.b) {
                None
            } else {
                match inst.op() {
                    op::LOAD
                        if inst.w.len() == 4
                            && g.vars
                                .get(&inst.w[3])
                                .is_some_and(|&(_, sc)| sc == STORAGE_INPUT) =>
                    {
                        Some(Vec::new())
                    }
                    op::BROADCAST_FIRST
                        if inst.w.len() == 5 && g.is_const(inst.w[3], SCOPE_SUBGROUP) =>
                    {
                        Some(vec![inst.w[4]])
                    }
                    _ => pure_operands(inst, g.glsl),
                }
            };
            let r = match operands {
                Some(ops) => {
                    let mut at = first;
                    for o in ops {
                        let (q, _) = visit(o, m, g, cfg, first, memo, depth + 1)?;
                        if key(q) > key(at) {
                            at = q;
                        }
                    }
                    (at, true)
                }
                None => (pinned(cfg)?, false),
            };
            memo.insert(id, r);
            Some(r)
        }
        let w = &inst_at(set).w;
        let (Some(&a), Some(&b)) = (w.get(1), w.get(2)) else {
            return stay;
        };
        let mut at = first;
        for id in [a, b] {
            match visit(id, m, g, cfg, first, &mut memo, 0) {
                Some((q, _)) if cfg.top_at.contains_key(&q.b) => {
                    if key(q) > key(at) {
                        at = q;
                    }
                }
                _ => return stay,
            }
        }
        if key(at) >= (set_top, set.i) {
            return stay;
        }
        // The moving instructions: the counts' pure closure made after `at`.
        let mut moved = Vec::new();
        let mut seen = HashSet::new();
        let mut work = vec![a, b];
        while let Some(id) = work.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(&(_, true)) = memo.get(&id) else {
                continue;
            };
            let p = cfg.def[&id];
            if key(p) < key(at) {
                continue;
            }
            moved.push(p);
            let inst = inst_at(p);
            let ops = match inst.op() {
                op::LOAD => Vec::new(),
                op::BROADCAST_FIRST => vec![inst.w[4]],
                _ => pure_operands(inst, g.glsl).unwrap_or_default(),
            };
            work.extend(ops);
        }
        moved.sort_by_key(|&p| key(p));
        (moved, at)
    }
}

/// The store value as `f(leaves)`: `f` the pure, undecorated instructions
/// (in topological order, deduplicated so DAGs do not blow up) between it and
/// up to `max_leaves` non-constant leaves. `None` for a value made of constants
/// only, or a tree exceeding the leaf/node limits.
fn value_tree(
    m: &Module,
    g: &Globals,
    cfg: &Cfg,
    value: u32,
    multi: bool,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let (max_leaves, max_tree) = if multi {
        (MAX_MULTI_LEAVES, MAX_MULTI_TREE)
    } else {
        (1, MAX_TREE)
    };
    fn walk(
        id: u32,
        m: &Module,
        g: &Globals,
        cfg: &Cfg,
        max_leaves: usize,
        max_tree: usize,
        leaves: &mut Vec<u32>,
        nodes: &mut Vec<u32>,
    ) -> Option<()> {
        if nodes.contains(&id) || leaves.contains(&id) {
            return Some(());
        }
        let Some(&p) = cfg.def.get(&id) else {
            // A constant or another global: cloned as it is.
            return Some(());
        };
        if p.i == NONE {
            return None;
        }
        let inst = &m.blocks[p.b].insts[p.i];
        let ops = (inst.op() != op::PHI && !g.decorated.contains(&id))
            .then(|| pure_operands(inst, g.glsl))
            .flatten();
        match ops {
            Some(ops) => {
                for o in ops {
                    walk(o, m, g, cfg, max_leaves, max_tree, leaves, nodes)?;
                }
                if nodes.len() >= max_tree {
                    return None;
                }
                nodes.push(id);
                Some(())
            }
            None => {
                if leaves.len() >= max_leaves {
                    return None;
                }
                leaves.push(id);
                Some(())
            }
        }
    }
    let mut leaves = Vec::new();
    let mut nodes = Vec::new();
    walk(
        value,
        m,
        g,
        cfg,
        max_leaves,
        max_tree,
        &mut leaves,
        &mut nodes,
    )?;
    if leaves.is_empty() {
        return None;
    }
    Some((leaves, nodes))
}

impl Module {
    fn emit(&mut self, plan: Plan) -> Vec<u32> {
        let mut bound = self.header[3];
        let mut fresh = || {
            let id = bound;
            bound += 1;
            id
        };
        let g = Globals::read(&self.globals);
        let bool_ty = match g.bool_ty {
            Some(t) => t,
            None => {
                let t = fresh();
                self.globals.push(Inst::new(op::TYPE_BOOL, &[t]));
                t
            }
        };
        // The first declared constant of each value (in module order, so
        // the output is the same every time).
        let mut uint_consts: HashMap<u32, u32> = HashMap::new();
        for inst in &self.globals {
            let w = &inst.w;
            if inst.op() == op::CONSTANT && w.len() == 4 && w[1] == plan.uint_ty {
                uint_consts.entry(w[3]).or_insert(w[2]);
            }
        }
        // Insertions per block: (before index, order, group).
        struct Group {
            insts: Vec<Inst>,
            guard: Option<(u32, u32)>,
        }
        let mut ins: BTreeMap<usize, Vec<(usize, usize, Group)>> = BTreeMap::new();
        let mut gone: HashSet<Pos> = HashSet::new();
        if let Some(set) = plan.set {
            let mut insts: Vec<Inst> = plan
                .moved
                .iter()
                .map(|&p| self.blocks[p.b].insts[p.i].clone())
                .collect();
            insts.push(self.blocks[set.b].insts[set.i].clone());
            gone.extend(plan.moved.iter().copied());
            gone.insert(set);
            ins.entry(plan.set_at.b).or_default().push((
                plan.set_at.i,
                0,
                Group { insts, guard: None },
            ));
        }
        // Copies grouped by place and guard.
        let mut groups: BTreeMap<(Pos, Option<u32>), Vec<(usize, usize)>> = BTreeMap::new();
        for (pi, p) in plan.placed.iter().enumerate() {
            let s = &plan.stores[p.store];
            gone.insert(s.at);
            gone.extend(s.dups.iter().copied());
            let guard = (plan.local_size > s.lanes).then_some(s.lanes);
            for (ci, &(x, _)) in p.copies.iter().enumerate() {
                groups.entry((x, guard)).or_default().push((pi, ci));
            }
        }
        for (idx, ((x, guard), copies)) in groups.into_iter().enumerate() {
            let order = idx + 1;
            let lii = fresh();
            let mut insts = vec![Inst::new(op::LOAD, &[plan.uint_ty, lii, plan.lii_var])];
            let guard = guard.map(|len| {
                let c = *uint_consts.entry(len).or_insert_with(|| {
                    let id = fresh();
                    self.globals
                        .push(Inst::new(op::CONSTANT, &[plan.uint_ty, id, len]));
                    id
                });
                (c, lii)
            });
            let mut body = Vec::new();
            for (pi, ci) in copies {
                let p = &plan.placed[pi];
                let s = &plan.stores[p.store];
                let (_, v) = p.copies[ci];
                // f(v): the tree cloned with the single leaf replaced (or all
                // leaves kept intact for multi-leaf pure SSA DAGs).
                let mut map: HashMap<u32, u32> = HashMap::new();
                if p.leaves.len() == 1 {
                    map.insert(p.leaves[0], v);
                }
                for &(node, at) in &p.tree {
                    let mut inst = self.blocks[at.b].insts[at.i].clone();
                    let id = fresh();
                    let ops: Vec<usize> = operand_slots(&inst);
                    for k in ops {
                        if let Some(&r) = map.get(&inst.w[k]) {
                            inst.w[k] = r;
                        }
                    }
                    inst.w[2] = id;
                    map.insert(node, id);
                    body.push(inst);
                }
                let value = *map.get(&s.value).unwrap_or(&v);
                let ac = fresh();
                let mut args = vec![s.ptr_ty, ac, s.var, lii];
                args.extend_from_slice(&s.const_ids);
                body.push(Inst::new(op::ACCESS_CHAIN, &args));
                body.push(Inst::new(op::STORE, &[ac, value]));
            }
            insts.extend(body);
            ins.entry(x.b)
                .or_default()
                .push((x.i, order, Group { insts, guard }));
        }

        // Rebuild the blocks, splitting a guarded group into its own block.
        let old = std::mem::take(&mut self.blocks);
        let mut tail_of: HashMap<u32, u32> = HashMap::new();
        for (bi, b) in old.into_iter().enumerate() {
            let mut groups = ins.remove(&bi).unwrap_or_default();
            groups.sort_by_key(|g| (g.0, g.1));
            let mut groups = groups.into_iter().peekable();
            let mut label = b.label;
            let mut cur: Vec<Inst> = Vec::new();
            for (i, inst) in b.insts.into_iter().enumerate() {
                while let Some((_, _, gr)) = groups.next_if(|g| g.0 == i) {
                    match gr.guard {
                        None => cur.extend(gr.insts),
                        Some((len, lii)) => {
                            let (cond, then, merge) = (fresh(), fresh(), fresh());
                            let mut insts = gr.insts.into_iter();
                            // The index load leads the group: before the test.
                            cur.extend(insts.next());
                            cur.push(Inst::new(op::ULESS_THAN, &[bool_ty, cond, lii, len]));
                            cur.push(Inst::new(op::SELECTION_MERGE, &[merge, 0]));
                            cur.push(Inst::new(op::BRANCH_CONDITIONAL, &[cond, then, merge]));
                            self.blocks.push(Block {
                                label,
                                insts: std::mem::take(&mut cur),
                            });
                            let mut body: Vec<Inst> = insts.collect();
                            body.push(Inst::new(op::BRANCH, &[merge]));
                            self.blocks.push(Block {
                                label: then,
                                insts: body,
                            });
                            label = merge;
                        }
                    }
                }
                if !gone.contains(&Pos { b: bi, i }) {
                    cur.push(inst);
                }
            }
            if label != b.label {
                tail_of.insert(b.label, label);
            }
            self.blocks.push(Block { label, insts: cur });
        }
        // Phis name the block that now ends with the old terminator.
        if !tail_of.is_empty() {
            for b in &mut self.blocks {
                for inst in &mut b.insts {
                    if inst.op() == op::PHI {
                        for k in (4..inst.w.len()).step_by(2) {
                            if let Some(&t) = tail_of.get(&inst.w[k]) {
                                inst.w[k] = t;
                            }
                        }
                    }
                }
            }
        }

        let mut out = self.header.to_vec();
        out[3] = bound;
        for i in self.globals.iter().chain(&self.head) {
            out.extend_from_slice(&i.w);
        }
        for b in &self.blocks {
            out.extend_from_slice(&Inst::new(op::LABEL, &[b.label]).w);
            for i in &b.insts {
                out.extend_from_slice(&i.w);
            }
        }
        for i in &self.tail {
            out.extend_from_slice(&i.w);
        }
        out
    }
}

/// The word slots of a pure instruction that hold id operands
/// ([`pure_operands`]'s, as positions).
fn operand_slots(inst: &Inst) -> Vec<usize> {
    let n = inst.w.len();
    match inst.op() {
        op::COMPOSITE_EXTRACT => vec![3],
        op::COMPOSITE_INSERT | op::VECTOR_SHUFFLE | op::VECTOR_EXTRACT_DYNAMIC => vec![3, 4],
        op::VECTOR_INSERT_DYNAMIC => vec![3, 4, 5],
        op::EXT_INST => (5..n).collect(),
        _ => (3..n).collect(),
    }
}

#[cfg(test)]
#[path = "mesh_hoist_tests.rs"]
mod tests;
