//! `VICTORY_PAIR_TURNS` (on unless `=0`; in the translation settings while on): a console wave64
//! program run two console lanes per host thread ([`super::with_pairs`]) runs the stretches of
//! it that need no other lane one console lane at a time.
//!
//! The paired form gives each host thread two lanes, and lowers every vector instruction twice.
//! For code that reads other lanes that is what makes it exact; for the rest it only doubles the
//! code, and the host's branches there are the whole wave's, so EXEC stays a select on every
//! result. The largest programs of the frame are such programs, the driver compiles them to
//! 0.7 to 1 MB, and the card then runs them no faster than it can fetch their code (long steps,
//! 12-22: the light cache's shade pass issued in 15% of the cycles it had lanes for).
//!
//! A stretch ([`Turn`]) is entered from one block, left for one other, and holds nothing that
//! needs other lanes where it stands. It is lowered once, inside a loop of two passes: the lower
//! half's lane, then the upper half's. The lane's own branches are branches again there, so what
//! no lane needs is skipped and the selects go. What the two lanes bring along is joined at the
//! loop's header; what they leave is the second pass's value for the upper half's lane and, for
//! the lower half's, what the first pass left ([`Lower::turn_end`]).
//!
//! While a stretch is lowered, [`Lower`]'s per-lane fields are those of "the lane whose turn it
//! is" ([`Loop::state`]), which starts empty: what it reads from before the stretch is looked up
//! in both halves' and joined on the way ([`Lower::turn_take`]). The other way round, a half that
//! reads what a stretch wrote gets it from the loop ([`Lower::turn_give`]).
//!
//! A program whose stretches cannot be lowered so keeps the plain paired form (`emit::pairs`).

use super::*;
use crate::ir::{Block, Phi};
use crate::structure::Turn;

/// Whether stretches run one lane at a time (`VICTORY_PAIR_TURNS` unset or not `0`).
pub(in crate::emit) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PAIR_TURNS").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(in crate::emit) static TEST_ON: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// A test's [`least`], for its thread only.
    pub(in crate::emit) static TEST_LEAST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// The last lowering on this thread: whether two console lanes per host thread, and the
    /// stretches it ran one lane at a time.
    pub(in crate::emit) static LAST: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((false, 0)) };
}

/// What the switch adds to [`crate::emit::translation_settings`]: on by default, so unset keys
/// apart from before; `=0` adds nothing (the translation as before, byte for byte).
pub(in crate::emit) fn settings_key() -> &'static str {
    if on() { " pair-turns=1" } else { "" }
}

/// The vector instructions a stretch must have at least: the loop and its joins cost some
/// themselves.
const LEAST: usize = 24;

fn least() -> usize {
    #[cfg(test)]
    if let Some(n) = TEST_LEAST.get() {
        return n;
    }
    LEAST
}

/// Whether an instruction needs the wave's other lanes where it stands.
enum Together {
    No,
    Yes,
    /// It reads lane masks as numbers: not if they were all written outside the stretch, where
    /// the wave's ballot of them stands.
    Masks(Vec<Value>),
}

fn together(st: &Structured, own: &HashSet<Value>, i: &Inst) -> Together {
    let n = i.name();
    let lanes = match &i.fields {
        // (group memory: the console's lanes share it instruction by instruction, one wave's
        // often without a barrier)
        Fields::Ds { .. } => true,
        Fields::Sopp { .. } => n == "s_barrier" || n.starts_with("s_sendmsg"),
        Fields::Valu(v) => {
            v.dpp.is_some()
                || n.starts_with("v_permlane")
                || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                // (a waterfall loop's reads are the lane's own dwords)
                || n == "v_readfirstlane_b32"
                    && !i.writes.first().is_some_and(|w| own.contains(&w.1))
        }
        _ => false,
    };
    if lanes {
        return Together::Yes;
    }
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut masks: Vec<Value> = Vec::new();
    if reads_mask_as_data(st, i) {
        masks.extend(i.reads.iter().map(|r| r.1).filter(|&v| is_mask(v)));
    }
    // SCC of a mask operation read as "some lane has its bit" (a branch on it is each lane's).
    if !matches!(i.fields, Fields::Sopp { .. }) {
        masks.extend(
            i.reads
                .iter()
                .map(|r| r.1)
                .filter(|v| st.scc_some.contains_key(v)),
        );
    }
    if masks.is_empty() {
        Together::No
    } else {
        Together::Masks(masks)
    }
}

/// Whether a lane going its own way could bring a join in SCC something else than the wave does:
/// the SCC of a mask operation is about all its lanes.
fn joins_some_lane(st: &Structured, phi: &Phi) -> bool {
    phi.reg == Reg::Scc && phi.args.iter().any(|a| st.scc_some.contains_key(a))
}

/// Whether the paired form lowers `i` once per lane.
fn per_lane(i: &Inst) -> bool {
    !matches!(
        i.fields,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    )
}

/// The stretches of `p` to run one lane at a time: the outermost and longest first, none sharing
/// a block. `own` are the first-lane reads that are the lane's own value
/// ([`crate::resource::Waterfall::reads`]).
pub(in crate::emit) fn find(p: &Program, st: &Structured, own: &[Value]) -> Vec<Turn> {
    if st.exits.contains(&LaneExit::Indirect) {
        return Vec::new();
    }
    let n = p.blocks.len();
    let own: HashSet<Value> = own.iter().copied().collect();
    let facts = Facts::new(p, st, &own);
    let Facts {
        succ, place, after, ..
    } = &facts;
    let mut taken = vec![false; n];
    let mut turns: Vec<Turn> = Vec::new();
    for &from in &facts.order {
        if taken[from] {
            continue;
        }
        // the blocks every way on from `from` goes through, the nearest first
        let mut ends: Vec<usize> = (0..n)
            .filter(|&j| j != from && after[from][j / 64] >> (j % 64) & 1 == 1)
            .collect();
        ends.sort_by_key(|&j| std::cmp::Reverse(count(&after[j])));
        let mut best: Option<Turn> = None;
        for to in ends {
            let mut blocks = vec![false; n];
            let mut work: Vec<usize> = succ[from].iter().copied().filter(|&s| s != to).collect();
            while let Some(b) = work.pop() {
                if !std::mem::replace(&mut blocks[b], true) {
                    work.extend(succ[b].iter().copied().filter(|&s| s != to));
                }
            }
            let inside = || (0..n).filter(|&b| blocks[b]);
            // (what holds of a stretch's blocks holds of the longer one's too)
            if blocks[from] || inside().any(|b| taken[b] || facts.together(b, &blocks)) {
                break;
            }
            let entered = inside().all(|b| {
                p.blocks[b]
                    .preds
                    .iter()
                    .all(|&q| q == from || blocks[q] || place[q] == usize::MAX)
            });
            let turn = Turn { from, to, blocks };
            if entered && place[to] > place[from] && facts.scalars_are_the_waves(&turn) {
                best = Some(turn);
            }
        }
        let Some(turn) = best else { continue };
        let long: usize = (0..n)
            .filter(|&b| turn.blocks[b])
            .map(|b| p.blocks[b].insts.iter().filter(|i| per_lane(i)).count())
            .sum();
        if long < least() {
            continue;
        }
        for (t, &b) in taken.iter_mut().zip(&turn.blocks) {
            *t |= b;
        }
        turns.push(turn);
    }
    turns
}

/// `p` with its blocks cut around what needs other lanes in them, so that what lies between can
/// be (part of) a stretch; None where nothing is to cut. Block numbers below `p`'s count stay the
/// same; `st` and `own` as for [`find`].
pub(in crate::emit) fn cut(p: &Program, st: &Structured, own: &[Value]) -> Option<Program> {
    let own: HashSet<Value> = own.iter().copied().collect();
    let mut out = p.clone();
    for (b, block) in p.blocks.iter().enumerate() {
        let mut insts = block.insts.iter().cloned();
        let (mut here, mut done) = (b, 0);
        for at in cuts(p, st, &own, b) {
            let next = out.blocks.len();
            out.blocks[here].insts = insts.by_ref().take(at - done).collect();
            out.blocks[here].exit = Exit::Jump(next);
            out.blocks.push(Block {
                offset: block.insts[at].machine.offset,
                preds: vec![here],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: block.exit,
            });
            (here, done) = (next, at);
        }
        if here == b {
            continue;
        }
        out.blocks[here].insts = insts.collect();
        for to in block.exit.successors() {
            for q in out.blocks[to].preds.iter_mut().filter(|q| **q == b) {
                *q = here;
            }
        }
    }
    // (predecessors, and the values of joins with them, go by block number)
    for block in &mut out.blocks {
        let mut order: Vec<usize> = (0..block.preds.len()).collect();
        order.sort_by_key(|&k| block.preds[k]);
        block.preds = order.iter().map(|&k| block.preds[k]).collect();
        for phi in &mut block.phis {
            phi.args = order.iter().map(|&k| phi.args[k]).collect();
        }
    }
    (out.blocks.len() > p.blocks.len()).then_some(out)
}

/// Where [`cut`] cuts block `b`: the instructions that start a block of their own.
fn cuts(p: &Program, st: &Structured, own: &HashSet<Value>, b: usize) -> Vec<usize> {
    let insts = &p.blocks[b].insts;
    let mut all: Vec<bool> = insts
        .iter()
        .map(|i| !matches!(together(st, own, i), Together::No))
        .collect();
    for (start, section) in crate::emit::wave::sections(p, b) {
        all[start..=section.end].fill(true);
    }
    let mut at = Vec::new();
    let mut i = 0;
    while all.contains(&true) && i < insts.len() {
        let end = (i..insts.len()).find(|&k| all[k]).unwrap_or(insts.len());
        let long = insts[i..end].iter().filter(|i| per_lane(i)).count();
        // (what begins or ends the block can lengthen a stretch over its neighbours)
        let edge = i == 0 || end == insts.len();
        if long >= if edge { 1 } else { least().max(1) } {
            at.extend([i, end].into_iter().filter(|&k| k > 0 && k < insts.len()));
        }
        i = end + 1;
    }
    at
}

/// Leaves out of `turns` those that do not hold in `st`, the structure with their branches the
/// lanes' own again (`own` as for [`find`], of that structure).
pub(in crate::emit) fn keep(p: &Program, st: &Structured, own: &[Value], turns: &mut Vec<Turn>) {
    let own: HashSet<Value> = own.iter().copied().collect();
    let facts = Facts::new(p, st, &own);
    turns.retain(|t| {
        let mut inside = (0..p.blocks.len()).filter(|&b| t.blocks[b]);
        // The wave takes a lane outside EXEC in; the lane has to find its own way out. A test of
        // what a lane's register holds is one if another lane may have written it, not where the
        // lane reads its own.
        let trap = |loops: &[usize]| loops.iter().any(|&h| t.blocks[h]);
        let mut insts = inside.clone().flat_map(|b| &p.blocks[b].insts);
        let reads_own = insts.any(|i| i.writes.first().is_some_and(|w| own.contains(&w.1)));
        !(trap(&st.stuck) || reads_own && trap(&st.needs_a_lane))
            && !inside.any(|b| facts.together(b, &t.blocks))
            && facts.scalars_are_the_waves(t)
    });
}

/// The stretch of each block (empty without any).
pub(super) fn by_block(st: &Structured) -> Vec<Option<usize>> {
    if st.turns.is_empty() {
        return Vec::new();
    }
    (0..st.exits.len())
        .map(|b| st.turns.iter().position(|t| t.blocks[b]))
        .collect()
}

fn count(set: &[u64]) -> u32 {
    set.iter().map(|w| w.count_ones()).sum()
}

/// Per block, as a set: the blocks every way from it to the program's end goes through (itself
/// among them).
fn post_dominators(succ: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let n = succ.len();
    let words = n.div_ceil(64);
    let only = |b: usize| {
        let mut v = vec![0u64; words];
        v[b / 64] |= 1 << (b % 64);
        v
    };
    let mut after: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            if succ[b].is_empty() {
                only(b)
            } else {
                vec![u64::MAX; words]
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev().filter(|&b| !succ[b].is_empty()) {
            let mut v = vec![u64::MAX; words];
            for &t in &succ[b] {
                for (x, y) in v.iter_mut().zip(&after[t]) {
                    *x &= y;
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != after[b] {
                after[b] = v;
                changed = true;
            }
        }
    }
    after
}

/// What [`find`] asks about the program's blocks and values.
struct Facts<'p> {
    p: &'p Program,
    succ: Vec<Vec<usize>>,
    /// The blocks in reverse postorder, and each one's place in it.
    order: Vec<usize>,
    place: Vec<usize>,
    /// [`post_dominators`].
    after: Vec<Vec<u64>>,
    /// Per block: whether it ends in a branch each lane decides for itself.
    parts: Vec<bool>,
    /// Per block: an instruction that needs the other lanes whatever the stretch.
    lanes: Vec<bool>,
    /// Per block: the lane masks it reads as numbers.
    masks: Vec<Vec<Value>>,
    /// Per block: its joins of [`joins_some_lane`].
    some_lane: Vec<Vec<Value>>,
    /// The block writing each value (inputs: none).
    made: HashMap<Value, usize>,
    /// Joins whose value something reads.
    read: HashSet<Value>,
    /// Scalars that are numbers (no lane masks).
    number: HashSet<Value>,
    own: &'p HashSet<Value>,
}

impl<'p> Facts<'p> {
    fn new(p: &'p Program, st: &Structured, own: &'p HashSet<Value>) -> Self {
        let mut lanes = vec![false; p.blocks.len()];
        let mut masks = vec![Vec::new(); p.blocks.len()];
        let mut some_lane = vec![Vec::new(); p.blocks.len()];
        let mut made = HashMap::new();
        let mut number = HashSet::new();
        let mut args: HashMap<Value, &[Value]> = HashMap::new();
        let mut read = HashSet::new();
        let mut work = Vec::new();
        let scalar = |r: Reg, v: Value| {
            !matches!(r, Reg::V(_)) && !st.masks.contains_key(&v) && !st.highs.contains_key(&v)
        };
        for (b, block) in p.blocks.iter().enumerate() {
            // (a whole-wave section is followed as one, `super::wave`)
            lanes[b] = !crate::emit::wave::sections(p, b).is_empty();
            for phi in &block.phis {
                made.insert(phi.value, b);
                args.insert(phi.value, &phi.args);
                if scalar(phi.reg, phi.value) {
                    number.insert(phi.value);
                }
                if joins_some_lane(st, phi) {
                    some_lane[b].push(phi.value);
                }
            }
            for i in &block.insts {
                for &(r, w) in &i.writes {
                    made.insert(w, b);
                    if scalar(r, w) {
                        number.insert(w);
                    }
                }
                work.extend(i.reads.iter().map(|r| r.1));
                match together(st, own, i) {
                    Together::No => {}
                    Together::Yes => lanes[b] = true,
                    Together::Masks(m) => masks[b].extend(m),
                }
            }
        }
        while let Some(v) = work.pop() {
            if let Some(a) = args.get(&v)
                && read.insert(v)
            {
                work.extend(a.iter().copied());
            }
        }
        let succ: Vec<Vec<usize>> = st
            .exits
            .iter()
            .map(|e| match *e {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch {
                    taken, not_taken, ..
                } => vec![taken, not_taken],
                _ => Vec::new(),
            })
            .collect();
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut place = vec![usize::MAX; p.blocks.len()];
        for (k, &b) in order.iter().enumerate() {
            place[b] = k;
        }
        let mut parts = vec![false; p.blocks.len()];
        for b in lane_branches(st).into_iter().chain(st.wide.iter().copied()) {
            parts[b] = true;
        }
        Facts {
            p,
            after: post_dominators(&succ),
            succ,
            order,
            place,
            parts,
            lanes,
            masks,
            some_lane,
            made,
            read,
            number,
            own,
        }
    }

    /// Whether block `b` needs the wave's other lanes where it stands, in the stretch `blocks`.
    fn together(&self, b: usize, blocks: &[bool]) -> bool {
        self.lanes[b]
            || self.some_lane[b].iter().any(|v| self.read.contains(v))
            || self.masks[b]
                .iter()
                .any(|m| self.made.get(m).is_some_and(|&d| blocks[d]))
    }

    /// Whether every number read from a scalar register in the stretch or after it is the wave's,
    /// one value for all lanes. A scalar joined behind a branch the lanes take each for
    /// themselves is not: the console's wave ran the code behind it if one lane wanted it, and
    /// every lane has its scalar then. (Programs of one lane per thread read their own; the
    /// paired form is there for those that need the console's.)
    fn scalars_are_the_waves(&self, t: &Turn) -> bool {
        self.leaves_no_lane_scalar(t) && self.reads_no_lane_scalar(t)
    }

    /// The block all ways on from `b` meet at, if they do.
    fn meeting(&self, b: usize) -> Option<usize> {
        (0..self.succ.len())
            .filter(|&j| j != b && self.after[b][j / 64] >> (j % 64) & 1 == 1)
            .max_by_key(|&j| count(&self.after[j]))
    }

    /// [`Self::scalars_are_the_waves`] for the reads in the stretch itself.
    fn reads_no_lane_scalar(&self, t: &Turn) -> bool {
        let (p, n) = (self.p, self.p.blocks.len());
        let inside: Vec<usize> = (0..n).filter(|&b| t.blocks[b]).collect();
        // Blocks where ways that lanes part on meet again: from each such branch, the blocks of
        // either way carry its name; one two names come to is such a meeting, and goes on
        // under its own.
        let mut meets = vec![false; n];
        // Loops (header, blocks) with an edge out that lanes may take in different rounds.
        let mut loops: HashMap<usize, Vec<bool>> = HashMap::new();
        for &x in &inside {
            for &h in &self.succ[x] {
                if t.blocks[h] && self.place[h] <= self.place[x] {
                    let body = loops.entry(h).or_insert_with(|| vec![false; n]);
                    body[h] = true;
                    let mut work = vec![x];
                    while let Some(b) = work.pop() {
                        if !std::mem::replace(&mut body[b], true) {
                            work.extend(p.blocks[b].preds.iter().filter(|&&q| t.blocks[q]));
                        }
                    }
                }
            }
        }
        let mut uneven = vec![false; n];
        for b in inside
            .iter()
            .copied()
            .chain([t.from])
            .filter(|&b| self.parts[b])
        {
            let end = self.meeting(b);
            let mut way = vec![usize::MAX; n];
            for &s in &self.succ[b] {
                way[s] = s;
            }
            let mut changed = self.succ[b].windows(2).any(|w| w[0] != w[1]);
            while std::mem::replace(&mut changed, false) {
                for &x in &self.order {
                    if x == b || Some(x) == end || way[x] == usize::MAX || !t.blocks[x] {
                        continue;
                    }
                    for &y in self.succ[x].iter().filter(|&&y| y != b) {
                        let name = if way[y] == usize::MAX {
                            way[x]
                        } else if way[y] != way[x] && way[y] != y {
                            y
                        } else {
                            meets[y] |= way[y] != way[x];
                            continue;
                        };
                        meets[y] |= name == y;
                        way[y] = name;
                        changed = true;
                    }
                }
            }
            for (&h, body) in &loops {
                uneven[h] |= body[b]
                    && inside
                        .iter()
                        .filter(|&&x| body[x] && (x == b || way[x] != usize::MAX) && Some(x) != end)
                        .any(|&x| self.succ[x].iter().any(|&y| !body[y]));
            }
        }
        loops.retain(|&h, _| uneven[h]);
        // The numbers that may be each lane's own there.
        let left = |v: Value, b: usize| {
            self.made
                .get(&v)
                .is_some_and(|&d| loops.values().any(|body| body[d] && !body[b]))
        };
        let mut lanes: HashSet<Value> = HashSet::new();
        loop {
            let before = lanes.len();
            for &b in &inside {
                let block = &p.blocks[b];
                for phi in block.phis.iter().filter(|f| self.number.contains(&f.value)) {
                    let parted = meets[b] && phi.args.windows(2).any(|w| w[0] != w[1]);
                    if parted || phi.args.iter().any(|a| lanes.contains(a) || left(*a, b)) {
                        lanes.insert(phi.value);
                    }
                }
                for i in block.insts.iter().filter(|i| !per_lane(i)) {
                    if i.reads.iter().any(|r| lanes.contains(&r.1)) {
                        let numbers = i.writes.iter().map(|w| w.1);
                        lanes.extend(numbers.filter(|v| self.number.contains(v)));
                    }
                }
            }
            if lanes.len() == before {
                break;
            }
        }
        inside.iter().all(|&b| {
            p.blocks[b]
                .insts
                .iter()
                .flat_map(|i| &i.reads)
                .all(|r| !self.number.contains(&r.1) || !lanes.contains(&r.1) && !left(r.1, b))
        })
    }

    /// [`Self::scalars_are_the_waves`] for what the stretch leaves: every scalar joined in it, of
    /// different numbers, counts as the lanes' own here.
    fn leaves_no_lane_scalar(&self, t: &Turn) -> bool {
        let (p, from, to, blocks) = (self.p, t.from, t.to, &t.blocks);
        if self.some_lane[to].iter().any(|v| self.read.contains(v)) {
            return false;
        }
        // the numbers of the stretch that may be a lane's own
        let mut lanes: HashSet<Value> = HashSet::new();
        loop {
            let before = lanes.len();
            for b in (0..blocks.len()).filter(|&b| blocks[b]) {
                for phi in &p.blocks[b].phis {
                    if self.number.contains(&phi.value)
                        && (phi.args.iter().any(|a| lanes.contains(a))
                            || phi.args.windows(2).any(|w| w[0] != w[1]))
                    {
                        lanes.insert(phi.value);
                    }
                }
                for i in &p.blocks[b].insts {
                    let from_lane = i.writes.first().is_some_and(|w| self.own.contains(&w.1))
                        || !per_lane(i) && i.reads.iter().any(|r| lanes.contains(&r.1));
                    if from_lane {
                        lanes.extend(
                            i.writes
                                .iter()
                                .map(|w| w.1)
                                .filter(|v| self.number.contains(v)),
                        );
                    }
                }
            }
            if lanes.len() == before {
                break;
            }
        }
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| !blocks[*b]) {
            if block
                .insts
                .iter()
                .flat_map(|i| &i.reads)
                .any(|r| lanes.contains(&r.1))
            {
                return false;
            }
            for phi in block.phis.iter().filter(|f| self.read.contains(&f.value)) {
                if b != to {
                    if phi.args.iter().any(|a| lanes.contains(a)) {
                        return false;
                    }
                    continue;
                }
                if !self.number.contains(&phi.value) {
                    continue;
                }
                // one value over every edge out of the stretch
                let mut one = None;
                for (a, &q) in phi.args.iter().zip(&block.preds) {
                    if !(blocks[q] || q == from) {
                        continue;
                    }
                    if lanes.contains(a) || one.is_some_and(|o| o != *a) {
                        return false;
                    }
                    one = Some(*a);
                }
            }
        }
        true
    }
}

/// A stretch's loop, from when it is entered.
pub(super) struct Loop {
    /// The module block it is entered from, its header, the last block of a pass (where the
    /// stretch ends) and the block after it.
    entry: usize,
    header: usize,
    latch: usize,
    exit: usize,
    /// The per-lane fields of the lane whose turn it is; the lower half's while such a turn is
    /// lowered ([`Lower::in_turn`]).
    state: HalfState,
    /// [`Lower::block`] of the stretch's `to` block in a turn, exchanged with it alike.
    to: Option<usize>,
    /// The header's joins of what the two halves bring, by (lower's, upper's).
    merged: HashMap<(V, V), V>,
    /// And back: what a value of the loop is in either half.
    halves: HashMap<V, (V, V)>,
    /// What the first pass left of a value, as the header keeps it for after the loop.
    kept: HashMap<V, V>,
}

/// The joins of `p` in scalar registers that hold the wave's numbers. Not those a lane's own
/// dword comes into (a waterfall loop's `v_readfirstlane_b32`): each half has its own of these.
pub(super) fn wave_joins(p: &Program) -> HashSet<Value> {
    let mut lanes: HashSet<Value> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| per_lane(i))
        .flat_map(|i| i.writes.iter().map(|w| w.1))
        .collect();
    let joins = || p.blocks.iter().flat_map(|b| &b.phis);
    loop {
        let more: Vec<Value> = joins()
            .filter(|f| !lanes.contains(&f.value) && f.args.iter().any(|a| lanes.contains(a)))
            .map(|f| f.value)
            .collect();
        if more.is_empty() {
            break;
        }
        lanes.extend(more);
    }
    joins()
        .filter(|f| !matches!(f.reg, Reg::V(_)) && !lanes.contains(&f.value))
        .map(|f| f.value)
        .collect()
}

impl Lower<'_> {
    /// The stretch entered from IR block `b`.
    pub(super) fn turns_after(&self, b: usize) -> Option<usize> {
        self.x.st.turns.iter().position(|t| t.from == b)
    }

    fn turn_loop(&mut self, k: usize) -> &mut Loop {
        self.turns[k].as_mut().expect("an entered stretch")
    }

    fn swap_turn(&mut self, k: usize) {
        let to = self.x.st.turns[k].to;
        let mut l = self.turns[k].take().expect("an entered stretch");
        self.swap_state(&mut l.state);
        std::mem::swap(&mut self.block[to], &mut l.to);
        self.turns[k] = Some(l);
        self.turn = match self.turn {
            None => Some(k),
            Some(_) => None,
        };
    }

    /// `f` run as the lane whose turn it is in stretch `k`.
    fn in_turn<R>(&mut self, k: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        if self.half == 1 {
            self.swap_half();
            let r = self.in_turn(k, f);
            self.swap_half();
            return r;
        }
        self.swap_turn(k);
        let r = f(self);
        self.swap_turn(k);
        r
    }

    /// In a turn: `f` run as the lower half's lane before the loop, where its code goes.
    pub(super) fn out_of_turn<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let k = self.turn.expect("a turn");
        let entry = self.turn_loop(k).entry;
        self.swap_turn(k);
        let here = std::mem::replace(&mut self.cur, entry);
        let r = f(self);
        self.cur = here;
        self.swap_turn(k);
        r
    }

    /// In a turn: what `f` gives before the loop, for the lane whose turn it is.
    pub(super) fn turn_value(&mut self, f: impl Fn(&mut Self) -> Result<V, Why>) -> Result<V, Why> {
        let (lower, upper) = self.out_of_turn(|l| l.both_halves(&f))?;
        Ok(self.turn_merge(lower, upper))
    }

    /// In a turn: `lower` in the lower half's, `upper` in the upper half's (both made before the
    /// loop).
    fn turn_merge(&mut self, lower: V, upper: V) -> V {
        let k = self.turn.expect("a turn");
        let l = self.turns[k].as_mut().expect("an entered stretch");
        if lower == upper {
            l.halves.insert(lower, (lower, lower));
            return lower;
        }
        if let Some(&v) = l.merged.get(&(lower, upper)) {
            return v;
        }
        let ty = self.s.m.type_of(lower);
        let v = self.s.m.phi(l.header, ty);
        self.s
            .m
            .set_phi(v, vec![(lower, l.entry), (upper, l.latch)]);
        l.merged.insert((lower, upper), v);
        l.halves.insert(v, (lower, upper));
        v
    }

    /// `x`, a value of stretch `k`'s loop, as the lane of `half` had it in its turn: after the
    /// loop, whose last pass was the upper half's.
    fn turn_end(&mut self, k: usize, x: V, half: u32) -> V {
        let l = self.turns[k].as_mut().expect("an entered stretch");
        if !matches!(x, V::Inst(_)) {
            return x;
        }
        if let Some(&(lower, upper)) = l.halves.get(&x) {
            return if half == 0 { lower } else { upper };
        }
        if half == 1 {
            return x;
        }
        if let Some(&v) = l.kept.get(&x) {
            return v;
        }
        let ty = self.s.m.type_of(x);
        let none = if ty == self.s.t.i1 {
            self.s.m.bool(false)
        } else if ty == self.s.t.f32 {
            self.s.m.f32(0)
        } else {
            self.s.m.int_const(ty, 0)
        };
        let v = self.s.m.phi(l.header, ty);
        self.s.m.set_phi(v, vec![(none, l.entry), (x, l.latch)]);
        l.kept.insert(x, v);
        v
    }

    /// What `f` gives the lane whose turn it is in stretch `k`, for the current half after the
    /// loop.
    pub(super) fn turn_result(
        &mut self,
        k: usize,
        f: impl FnOnce(&mut Self) -> Result<V, Why>,
    ) -> Result<V, Why> {
        let half = self.half;
        let x = self.in_turn(k, f)?;
        Ok(self.turn_end(k, x, half))
    }

    /// The entered stretch that has IR block `b`.
    pub(super) fn turn_with(&self, b: usize) -> Option<usize> {
        let k = self.turn_of.get(b).copied().flatten()?;
        self.turns[k].is_some().then_some(k)
    }

    /// The block after the loop of stretch `k`.
    fn turn_exit(&self, k: usize) -> usize {
        self.turns[k].as_ref().expect("an entered stretch").exit
    }

    /// The module block where all that IR block `b` wrote can be read: the one it ends in, or
    /// the one after the loop it is in.
    pub(super) fn past(&self, b: usize) -> Option<usize> {
        match self.turn_with(b) {
            Some(k) if self.turn != Some(k) => Some(self.turn_exit(k)),
            _ => self.tail.get(b).copied().flatten(),
        }
    }

    /// In a turn: what `f` says of the wave's lanes and `v`, a mask or SCC written before the
    /// stretch.
    pub(super) fn turn_wave(
        &mut self,
        v: Value,
        f: impl FnOnce(&mut Self) -> Result<V, Why>,
    ) -> Result<V, Why> {
        let made = self.def_block.get(&v).and_then(|&b| self.turn_with(b));
        if made.is_some() && made == self.turn {
            return Err("all lanes' bits of a mask read in the turn that wrote it");
        }
        self.out_of_turn(f)
    }

    /// What `f` makes at the join of IR block `b`, one value for the whole wave, when that join
    /// is not among those of the lane whose fields are the current ones.
    pub(super) fn turn_join(
        &mut self,
        b: usize,
        f: impl FnOnce(&mut Self) -> Result<V, Why>,
    ) -> Option<Result<V, Why>> {
        let made = self.turn_with(b);
        match self.turn {
            Some(k) => (made != Some(k)).then(|| self.out_of_turn(f)),
            None => made.map(|k| self.in_turn(k, f)),
        }
    }

    /// In a turn: what `f` works out of the scalar load at `load`, one before the stretch. None:
    /// for the current lane to work out.
    pub(super) fn turn_load(
        &mut self,
        load: Site,
        f: impl Fn(&mut Self) -> Result<V, Why>,
    ) -> Option<Result<V, Why>> {
        let k = self.turn?;
        if self.turn_of[load.0] == Some(k) {
            return None;
        }
        Some(if self.x.res.waterfall.loads.contains(&load) {
            self.turn_value(f)
        } else {
            self.out_of_turn(f)
        })
    }

    /// Whose the view of the descriptor load at `load` is: the wave's, but a waterfall loop's
    /// load reads each lane its own ([`crate::resource::Waterfall::loads`]), so one for each half
    /// and one for the lane whose turn it is.
    pub(super) fn view_of(&self, load: Site) -> u8 {
        if !self.paired || !self.x.res.waterfall.loads.contains(&load) {
            0
        } else if self.turn.is_some() {
            3
        } else {
            1 + self.half as u8
        }
    }

    /// An `i1` made in IR block `b`, which the current lane's fields do not hold: from both
    /// halves' or from the loop's lane, as `f` gives it there. None where `b` is the lane's own.
    pub(super) fn turn_bit(
        &mut self,
        b: Option<usize>,
        f: impl Fn(&mut Self) -> Result<V, Why>,
    ) -> Option<Result<V, Why>> {
        let made = b.and_then(|b| self.turn_with(b));
        match self.turn {
            Some(k) => (made != Some(k)).then(|| self.turn_value(f)),
            None => made.map(|k| self.turn_result(k, f)),
        }
    }

    /// The value `v`, which the current lane's fields do not hold, from those that do; kept in
    /// the lane's. None where it is the lane's own to make.
    pub(super) fn turn_lookup(&mut self, v: Value) -> Option<Result<Val, Why>> {
        let made = self
            .def_block
            .get(&v)
            .copied()
            .and_then(|b| self.turn_with(b));
        match self.turn {
            Some(k) => (made != Some(k)).then(|| self.turn_take(v)),
            None => made.map(|k| self.turn_give(k, v)),
        }
    }

    /// In a turn: `v` from before the stretch.
    fn turn_take(&mut self, v: Value) -> Result<Val, Why> {
        type Form = (Val, Option<V>);
        fn form(l: &mut Lower<'_>, v: Value) -> Result<Form, Why> {
            Ok((l.get(v)?, l.floats.get(&v).copied()))
        }
        // (a scalar is one number for both halves, whichever half's join of it is read)
        let wave = self.wave_joins.contains(&v);
        let (lower, upper) = self.out_of_turn(|l| -> Result<(Form, Form), Why> {
            let lower = form(l, v)?;
            let upper = if wave {
                lower
            } else {
                l.in_other(|l| form(l, v))?
            };
            Ok((lower, upper))
        })?;
        let val = match (lower, upper) {
            ((Val::I32(a), Some(fa)), (Val::I32(b), Some(fb))) => {
                let f = self.turn_merge(fa, fb);
                self.floats.insert(v, f);
                Val::I32(if a == b {
                    self.turn_merge(a, b)
                } else {
                    let header = self.turn_loop(self.turn.expect("a turn")).header;
                    self.s.m.cast(header, Cast::Bitcast, f, self.s.t.i32)
                })
            }
            ((Val::I32(a), _), (Val::I32(b), _)) => Val::I32(self.turn_merge(a, b)),
            ((Val::Bit(a), _), (Val::Bit(b), _)) => Val::Bit(self.turn_merge(a, b)),
            ((Val::Missing(why), _), _) | (_, (Val::Missing(why), _)) => return Err(why),
            _ => return Err("a register of two kinds in the halves of a wave"),
        };
        self.vals.insert(v, val);
        Ok(val)
    }

    /// After stretch `k`: `v`, which it wrote, for the current half.
    fn turn_give(&mut self, k: usize, v: Value) -> Result<Val, Why> {
        let half = self.half;
        let (val, float) = self.in_turn(k, |l| -> Result<_, Why> {
            Ok((l.get(v)?, l.floats.get(&v).copied()))
        })?;
        // (a number in a scalar register is the wave's, the same in both passes: the stretches
        // are chosen so, `Facts::leaves_no_lane_scalar`)
        let val = if self.wave_number(v) {
            val
        } else {
            match (val, float) {
                (_, Some(f)) => {
                    let f = self.turn_end(k, f, half);
                    self.floats.insert(v, f);
                    let exit = self.turn_exit(k);
                    Val::I32(self.s.m.cast(exit, Cast::Bitcast, f, self.s.t.i32))
                }
                (Val::I32(x), _) => Val::I32(self.turn_end(k, x, half)),
                (Val::Bit(x), _) => Val::Bit(self.turn_end(k, x, half)),
                (Val::Missing(why), _) => return Err(why),
            }
        };
        self.vals.insert(v, val);
        Ok(val)
    }

    /// Makes `v` known to the current lane if it is a number it has elsewhere, for a join that
    /// may not be read (so `v`'s own join, if it is one, is not taken for read).
    pub(super) fn turn_peek(&mut self, v: Value) {
        let st = self.x.st;
        if self.turns.is_empty()
            || self.vals.contains_key(&v)
            || st.masks.contains_key(&v)
            || st.highs.contains_key(&v)
        {
            return;
        }
        let read = self.read_phis.contains(&v);
        let _ = self.turn_lookup(v);
        if !read {
            self.read_phis.remove(&v);
        }
    }

    /// Whether `v` is a number to the current lane, or to one whose fields are put away.
    pub(super) fn has_number(&self, v: Value) -> bool {
        let number = |m: &HashMap<Value, Val>| matches!(m.get(&v), Some(Val::I32(_)));
        number(&self.vals) || self.turns.iter().flatten().any(|l| number(&l.state.vals))
    }

    /// Whether `v` was written to a scalar register by a scalar instruction, or joined from such.
    fn wave_number(&self, v: Value) -> bool {
        if self.wave_joins.contains(&v) {
            return true;
        }
        let Some(&b) = self.def_block.get(&v) else {
            return false;
        };
        self.x.p.blocks[b]
            .insts
            .iter()
            .any(|i| !per_lane(i) && i.writes.iter().any(|w| w.1 == v))
    }

    /// The float form of `v`, where the lane has one.
    pub(super) fn float_known(&mut self, v: Value) -> Option<V> {
        if !self.turns.is_empty() && !self.vals.contains_key(&v) {
            let _ = self.turn_lookup(v);
        }
        self.floats.get(&v).copied()
    }

    /// Ends the block before stretch `k` with its loop: the header takes the branch the block
    /// had, for the lane whose turn it is.
    pub(super) fn enter_turns(&mut self, k: usize) -> Result<(), Stop> {
        let (from, to) = (self.x.st.turns[k].from, self.x.st.turns[k].to);
        let entry = self.cur;
        let after = self.block[to].expect("reachable");
        let i1t = self.s.t.i1;
        let m = &mut self.s.m;
        let (header, latch, exit) = (m.new_block(), m.new_block(), m.new_block());
        let (lower, upper) = (m.bool(false), m.bool(true));
        let turn = m.phi(header, i1t);
        m.set_phi(turn, vec![(lower, entry), (upper, latch)]);
        m.whole_loop(turn);
        m.terminate(entry, Term::Br(header));
        m.terminate(latch, Term::CondBr(turn, exit, header));
        m.terminate(exit, Term::Br(after));
        // (the block after may be a loop's header: its rounds are counted from here)
        self.enter_loop(from, to, exit);
        // The condition as one bit of each half.
        let when = match self.x.st.exits[from] {
            LaneExit::Branch { when, .. } => Some(when),
            _ => None,
        };
        let bits = when.and_then(|w| self.both_halves(|l| l.boolean(w, entry)).ok());
        self.turns[k] = Some(Loop {
            entry,
            header,
            latch,
            exit,
            state: HalfState::default(),
            to: Some(latch),
            merged: HashMap::new(),
            halves: HashMap::new(),
            kept: HashMap::new(),
        });
        let next = self.x.p.blocks[from].exit.successors();
        let here = self.cur;
        self.in_turn(k, |l| -> Result<(), Stop> {
            l.cur = header;
            if let (Some(w), Some((lower, upper))) = (when, bits) {
                let x = l.turn_merge(lower, upper);
                l.bools.insert((header, w), x);
            }
            l.exit(from)?;
            // (what its edges bring comes from the header, not from the block's end)
            for to in next {
                l.edges.entry((from, to)).or_insert(header);
            }
            Ok(())
        })?;
        self.cur = here;
        Ok(())
    }

    /// Lowers IR block `b` of stretch `k`, once for both console lanes.
    pub(super) fn turn_block(&mut self, k: usize, b: usize) -> Result<(), Stop> {
        self.in_turn(k, |l| {
            l.cur = l.block[b].expect("reachable");
            l.cur_ir = b;
            l.block_phis(b);
            for i in 0..l.x.p.blocks[b].insts.len() {
                l.inst(b, i)?;
            }
            l.mask_ok = l.mask_data == MaskData::Console;
            l.tail[b] = Some(l.cur);
            l.exit(b)
        })
    }

    /// The stretch whose loop IR block `b`'s `n`th edge leaves, and whether it is the first such
    /// edge of that stretch. None in a turn, where it is an edge as any other.
    pub(super) fn turn_edge(&self, n: usize, b: usize) -> Option<(usize, bool)> {
        if self.turn.is_some() {
            return None;
        }
        let preds = &self.x.p.blocks[b].preds;
        let turns = &self.x.st.turns;
        let k = turns
            .iter()
            .position(|t| t.to == b && t.leaves_from(preds[n]))?;
        let first = preds
            .iter()
            .position(|&q| turns[k].leaves_from(q) && self.tail[q].is_some());
        Some((k, first == Some(n)))
    }

    /// What stretch `k` brings to a join of the block it leaves for, in the current half, and the
    /// module block it comes from: `arg` of each edge (its number among the block's edges, the
    /// module block it leaves), asked of the lane whose turn it is, joined at the pass's end.
    /// `wave`: a number of the wave, the same in both passes.
    pub(super) fn turn_joined<E: From<Why>>(
        &mut self,
        k: usize,
        wave: bool,
        arg: impl Fn(&mut Self, usize, usize) -> Result<V, E>,
    ) -> Result<(V, usize), E> {
        let half = self.half;
        let x = self.x;
        let t = &x.st.turns[k];
        let preds = &x.p.blocks[t.to].preds;
        let x = self.in_turn(k, |l| -> Result<V, E> {
            let mut incoming = Vec::new();
            for (n, &q) in preds.iter().enumerate() {
                if !t.leaves_from(q) {
                    continue;
                }
                let Some(tail) = l.tail[q] else { continue };
                let at = l.edges.get(&(q, t.to)).copied().unwrap_or(tail);
                incoming.push((arg(l, n, at)?, at));
            }
            let Some(&(one, _)) = incoming.first() else {
                return Err("a stretch no edge leaves".into());
            };
            if incoming.iter().all(|&(x, _)| x == one) {
                return Ok(one);
            }
            let ty = l.s.m.type_of(one);
            let latch = l.turn_loop(k).latch;
            let v = l.s.m.phi(latch, ty);
            l.s.m.set_phi(v, incoming);
            Ok(v)
        })?;
        let x = if wave { x } else { self.turn_end(k, x, half) };
        Ok((x, self.turn_exit(k)))
    }

    /// Gives every join its values: the halves' and the stretches', which ask one another for
    /// more joins until none is left without.
    pub(super) fn fill_all_phis(&mut self) -> Result<(), Stop> {
        loop {
            self.in_other(|l| l.fill_phis())?;
            self.fill_phis()?;
            for k in 0..self.turns.len() {
                if self.turns[k].is_some() {
                    self.in_turn(k, |l| l.fill_phis())?;
                }
            }
            let none = |s: &HalfState| s.pending_masks.is_empty() && s.data_phis.is_empty();
            if self.pending_masks.is_empty()
                && self.data_phis.is_empty()
                && self.other.as_deref().is_none_or(none)
                && self.turns.iter().flatten().all(|l| none(&l.state))
            {
                return Ok(());
            }
        }
    }

    /// Checks the finished loops: nothing in them asks other lanes, and every value is made on
    /// every way to where it is read. A refusal leaves the program to the next form of
    /// `emit::pairs`.
    pub(super) fn check_turns(&self) -> Result<(), Why> {
        if self.turn_broken {
            return Err("a turn of one console lane that asked for the other");
        }
        let m = &self.s.m;
        for l in self.turns.iter().flatten() {
            let mut seen = HashSet::from([l.exit]);
            let mut work = vec![l.header];
            while let Some(b) = work.pop() {
                if !seen.insert(b) {
                    continue;
                }
                if m.asks_other_lanes(b) {
                    return Err("a turn of one console lane with a wave operation");
                }
                work.extend(m.next_blocks(b));
            }
        }
        if !m.values_precede_uses() {
            return Err("a turn of one console lane that reads past its loop");
        }
        Ok(())
    }
}
