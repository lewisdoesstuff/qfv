//! What each value is needed for: a choice whose value is only read where its condition holds is
//! the arm that condition picks.
//!
//! The translation writes a register under the lane mask as `mask ? new : old`, and reads it back
//! under the same mask: `mask ? f(mask ? new : old) : other`. Where `mask` is false nobody looks at
//! what `f` was given, so it may as well be given `new`.
//!
//! For every value this finds the *facts* (bools and what they are) that hold whenever somebody
//! looks at it, from its readers back:
//!
//! - what does something (a store, a branch, a load, a subgroup operation) needs its operands
//!   wherever its block runs, so all that holds there are the branches on the way to it;
//! - a pure operation needs its operands where it is needed itself;
//! - a choice needs its first arm only where the condition also holds, the second where it does
//!   not; `a and b` needs `b` only where `a` holds (and not the other way round too: each would
//!   rely on the other), `a or b` where it does not;
//! - a join needs what comes from a block by what that block's branch decided, and by its own
//!   facts, as they were at the end of that block.
//!
//! Given its facts, a value may be seen through: a choice they decide, a join whose ways in they
//! tell apart ([`Need::settle`]). What is left undefined there is whatever is handiest.
//!
//! What a value is needed for is what *all* its readers agree on. Round a loop that is a fixed
//! point, looked for from above: a value starts needed for nothing, and facts are only taken away
//! until nothing changes.
//!
//! Why the result is right: say a rewritten program differs from the old one in some value `v`,
//! the first in time of those that do while their facts hold. Its operands came before it, and
//! wherever `v`'s facts hold theirs do, so they are the same; and what `v` became is, given its
//! facts, what it was. So there is no such value; and what something visible is made of has facts
//! that hold. A fact speaks of the last value its bool had: every way from there to the reader
//! goes through the value (its bool stands above it, or no rule can use it), so both mean the
//! same turn of a loop. Joins are where that would break, so a fact goes through one only if its
//! bool stands in a block above the join's, or is a join beside it, which is then followed too.

use crate::ssa::cfg::{self, Cfg};
use crate::ssa::module::*;
use crate::ssa::op::{Class, Op};
use crate::ssa::small::FastMap;

/// A bool and what it is.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Fact(u32);

impl Fact {
    fn new(v: Value, x: bool) -> Fact {
        Fact(v.0 << 1 | u32::from(x))
    }
    fn of(self) -> (Value, bool) {
        (Value(self.0 >> 1), self.0 & 1 != 0)
    }
}

/// Facts, in order.
type Facts = Box<[Fact]>;

/// A set of facts, by its place in [`Need::sets`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Set(u32);

/// No facts.
const NONE: Set = Set(0);
/// Nobody reads it.
const UNREAD: Set = Set(u32::MAX);
/// Some fact and its opposite: it is never looked at.
const NEVER: Set = Set(u32::MAX - 1);

/// The most facts kept of one value.
const MOST: usize = 64;
/// The most turns over the program before it is left as it is.
const TURNS: usize = 12;

struct Need<'a> {
    m: &'a Module,
    cfg: &'a Cfg,
    sets: Vec<Facts>,
    /// The one being put together.
    list: Vec<Fact>,
    ids: FastMap<Facts, Set>,
    both: FastMap<(Set, Set), Set>,
    with: FastMap<(Set, Value, bool), Set>,
    all: FastMap<(Set, Set), Set>,
    /// By the join's facts, its block and the way in ([`Need::through`]).
    ways: FastMap<(Set, BlockId, u32), Set>,
    of: Vec<Set>,
    here: Vec<Set>,
    /// Questions of [`Need::settle`] that are answered, and those being asked.
    found: FastMap<(Value, Set), Found>,
    open: Vec<(Value, Set)>,
    /// For each open question, the blocks of the joins it was met again through: what it is
    /// found to be must stand above them all, or it is the turn before's.
    round: Vec<Vec<BlockId>>,
    steps: u32,
}

/// Runs the pass; whether it changed anything.
pub fn run(m: &mut Module, cfg: &Cfg) -> bool {
    let mut n = Need {
        sets: vec![Box::new([])],
        list: Vec::new(),
        ids: FastMap::from_iter([(Facts::default(), NONE)]),
        both: FastMap::default(),
        with: FastMap::default(),
        all: FastMap::default(),
        ways: FastMap::default(),
        of: vec![UNREAD; m.insts.len()],
        here: vec![NONE; m.blocks.len()],
        found: FastMap::default(),
        open: Vec::new(),
        round: Vec::new(),
        steps: 0,
        m,
        cfg,
    };
    n.blocks();
    let mut turns = 0;
    while n.turn() {
        turns += 1;
        if turns == TURNS {
            return false;
        }
    }
    let new = n.choose();
    apply(m, new)
}

impl Need<'_> {
    // ---- sets ----

    /// The set of the facts in `list`.
    fn set(&mut self) -> Set {
        self.list.sort_unstable();
        self.list.dedup();
        if self.list.windows(2).any(|w| w[0].0 | 1 == w[1].0) {
            return NEVER;
        }
        // (the oldest are the likeliest to be asked for again)
        self.list.truncate(MOST);
        if let Some(&s) = self.ids.get(&self.list[..]) {
            return s;
        }
        let s = Set(self.sets.len() as u32);
        let f: Facts = self.list[..].into();
        self.sets.push(f.clone());
        self.ids.insert(f, s);
        s
    }

    fn start(&mut self, s: Set) {
        self.list.clear();
        self.list.extend_from_slice(&self.sets[s.0 as usize]);
    }

    /// `s`, and that `v` is `x`, with what that says of what `v` is made of.
    fn and(&mut self, s: Set, v: Value, x: bool) -> Set {
        if s == NEVER || s == UNREAD {
            return s;
        }
        if let Some(b) = self.m.bool_value(v) {
            return if b == x { s } else { NEVER };
        }
        if let Some(&r) = self.with.get(&(s, v, x)) {
            return r;
        }
        self.start(s);
        self.add(v, x, 8);
        let r = self.set();
        self.with.insert((s, v, x), r);
        r
    }

    fn add(&mut self, v: Value, x: bool, depth: u32) {
        let fact = Fact::new(v, x);
        if self.m.is_const(v) || self.list.contains(&fact) {
            return;
        }
        self.list.push(fact);
        if depth == 0 {
            return;
        }
        let m = self.m;
        let i = m.inst(v);
        match (i.op, x) {
            (Op::LogicalNot, _) => self.add(i.args[0], !x, depth - 1),
            (Op::LogicalAnd, true) | (Op::LogicalOr, false) => {
                self.add(i.args[0], x, depth - 1);
                self.add(i.args[1], x, depth - 1);
            }
            (Op::Select, _) => {
                // The arm that cannot be was not picked.
                for (arm, picked) in [(i.args[1], false), (i.args[2], true)] {
                    if m.bool_value(arm) == Some(!x) {
                        self.add(i.args[0], picked, depth - 1);
                        let other = if picked { i.args[1] } else { i.args[2] };
                        self.add(other, x, depth - 1);
                    }
                }
            }
            _ => {}
        }
    }

    /// The facts of both.
    fn union(&mut self, a: Set, b: Set) -> Set {
        if a == b || b == NONE {
            return a;
        }
        if a == NONE {
            return b;
        }
        if [a, b].contains(&NEVER) {
            return NEVER;
        }
        if [a, b].contains(&UNREAD) {
            return UNREAD;
        }
        if let Some(&s) = self.all.get(&(a, b)) {
            return s;
        }
        self.start(a);
        self.list.extend_from_slice(&self.sets[b.0 as usize]);
        let s = self.set();
        self.all.insert((a, b), s);
        s
    }

    /// The facts the two have in common.
    fn common(&mut self, a: Set, b: Set) -> Set {
        if a == b || b == UNREAD || b == NEVER && a != UNREAD {
            return a;
        }
        if a == UNREAD || a == NEVER {
            return b;
        }
        if a == NONE || b == NONE {
            return NONE;
        }
        let key = (Set(a.0.min(b.0)), Set(a.0.max(b.0)));
        if let Some(&s) = self.both.get(&key) {
            return s;
        }
        self.list.clear();
        let mut y = self.sets[b.0 as usize].iter().copied().peekable();
        for &x in &self.sets[a.0 as usize] {
            while y.next_if(|y| *y < x).is_some() {}
            if y.next_if_eq(&x).is_some() {
                self.list.push(x);
            }
        }
        let s = self.set();
        self.both.insert(key, s);
        s
    }

    // ---- from the readers back ----

    /// What the branches on the way to each block decided.
    fn blocks(&mut self) {
        for &b in &self.cfg.tree.rpo {
            let mut s = self.cfg.tree.idom[b.at()].map_or(NONE, |d| self.here[d.at()]);
            if let Some(p) = cfg::only_way(self.m, b) {
                s = self.edge(s, p, b);
            }
            self.here[b.at()] = s;
        }
    }

    /// `s`, and what the branch from `from` to `to` says.
    fn edge(&mut self, s: Set, from: BlockId, to: BlockId) -> Set {
        match self.m.block(from).term {
            Term::CondBranch { cond, yes, no } if yes != no => self.and(s, cond, yes == to),
            _ => s,
        }
    }

    fn reads(&mut self, v: Value, s: Set) -> bool {
        let now = self.of[v.at()];
        let new = self.common(now, s);
        self.of[v.at()] = new;
        new != now
    }

    /// One turn over the program, last block first; whether anything changed.
    fn turn(&mut self) -> bool {
        let m = self.m;
        let mut changed = false;
        for k in (0..self.cfg.tree.rpo.len()).rev() {
            let b = self.cfg.tree.rpo[k];
            let here = self.here[b.at()];
            let block = m.block(b);
            if let Some(c) = block.term.cond() {
                changed |= self.reads(c, here);
            }
            for &v in block.insts.iter().rev() {
                let i = m.inst(v);
                if !self.passes_on(v) {
                    for &a in i.args.iter() {
                        changed |= self.reads(a, here);
                    }
                    continue;
                }
                let s = self.of[v.at()];
                if s == UNREAD {
                    continue;
                }
                let s = self.union(s, here);
                for (k, &a) in i.args.iter().enumerate() {
                    let s = self.operand(v, k, s);
                    changed |= self.reads(a, s);
                }
            }
            for &v in block.phis.iter() {
                let s = self.of[v.at()];
                if s == UNREAD {
                    continue;
                }
                let s = self.union(s, here);
                for k in 0..block.preds.len() {
                    let s = self.through(s, b, k);
                    changed |= self.reads(m.arg(v, k), s);
                }
            }
        }
        changed
    }

    /// Whether `v` does nothing but make its value of its operands, so that they matter only
    /// where it does. (Not what asks a descriptor: a wrong index there may be worse than a wrong
    /// value. Nor a division that may be by zero: that is undefined, wanted or not.)
    fn passes_on(&self, v: Value) -> bool {
        self.m.movable(v)
            && !self.m.may_divide_by_zero(v)
            && self.m.op(v).class() == Class::Pure
            && !matches!(
                self.m.op(v),
                Op::ArrayLength
                    | Op::ImageQuerySize
                    | Op::ImageQuerySizeLod
                    | Op::ImageQueryLevels
                    | Op::ImageQuerySamples
                    | Op::ConvertUToAccel
            )
    }

    /// What `v`'s operand `k` is needed for, where `v` is for `s`.
    fn operand(&mut self, v: Value, k: usize, s: Set) -> Set {
        let i = self.m.inst(v);
        if !self.m.is_bool(self.m.type_of(i.args[0])) {
            return s;
        }
        match (i.op, k) {
            (Op::Select, 1 | 2) => {
                let c = i.args[0];
                self.and(s, c, k == 1)
            }
            (Op::LogicalAnd | Op::LogicalOr, _) => {
                // The older of the two is asked first.
                let first = usize::from(i.args[1] < i.args[0]);
                if k == first || i.args[0] == i.args[1] {
                    return s;
                }
                let c = i.args[first];
                self.and(s, c, i.op == Op::LogicalAnd)
            }
            _ => s,
        }
    }

    /// What a join of `b` needs of predecessor `k`, where the join is needed for `s`.
    fn through(&mut self, s: Set, b: BlockId, k: usize) -> Set {
        let p = self.m.block(b).preds[k];
        if s == NEVER || !self.cfg.reached(p) {
            return NEVER;
        }
        if let Some(&r) = self.ways.get(&(s, b, k as u32)) {
            return r;
        }
        let mut out = self.edge(self.here[p.at()], p, b);
        for n in 0..self.sets[s.0 as usize].len() {
            let (c, x) = self.sets[s.0 as usize][n].of();
            match self.m.inst(c).place {
                Place::Block(d) if d == b => {
                    if self.m.op(c) == Op::Phi {
                        out = self.and(out, self.m.arg(c, k), x);
                    }
                }
                Place::Block(d) if !self.cfg.dominates(d, b) => {}
                _ => out = self.and(out, c, x),
            }
        }
        self.ways.insert((s, b, k as u32), out);
        out
    }

    // ---- what that makes of them ----

    /// What the bool `v` is where the facts `s` hold.
    fn value(&self, v: Value, s: Set, depth: u32) -> Option<bool> {
        if let Some(b) = self.m.bool_value(v) {
            return Some(b);
        }
        let f = &self.sets[s.0 as usize];
        let k = f.partition_point(|x| *x < Fact::new(v, false));
        if let Some((_, x)) = f.get(k).map(|f| f.of()).filter(|f| f.0 == v) {
            return Some(x);
        }
        if depth == 0 {
            return None;
        }
        let i = self.m.inst(v);
        let ask = |k: usize| self.value(i.args[k], s, depth - 1);
        match i.op {
            Op::LogicalNot => ask(0).map(|x| !x),
            Op::LogicalAnd | Op::LogicalOr => {
                let ends = i.op == Op::LogicalOr;
                match (ask(0), ask(1)) {
                    (Some(x), _) | (_, Some(x)) if x == ends => Some(ends),
                    (Some(_), Some(_)) => Some(!ends),
                    _ => None,
                }
            }
            Op::Select if self.m.is_bool(self.m.type_of(i.args[0])) => match ask(0) {
                Some(true) => ask(1),
                Some(false) => ask(2),
                None => ask(1).filter(|x| Some(*x) == ask(2)),
            },
            _ => None,
        }
    }

    /// What `v` is where the facts `s` hold, looking through choices they decide and joins whose
    /// ways in they tell apart.
    ///
    /// A join round a loop is asked about itself: that turn before it was already what it is
    /// found to be now, or the answer is thrown away.
    fn settle(&mut self, v: Value, s: Set) -> Found {
        self.steps = 200;
        self.look(v, s).0
    }

    /// The answer, and the depth of the outermost open question it leans on.
    fn look(&mut self, v: Value, s: Set) -> (Found, usize) {
        const ALONE: usize = usize::MAX;
        let m = self.m;
        if s == NEVER || m.is_undef(v) {
            return (Found::Any, ALONE);
        }
        if m.is_bool(m.type_of(v))
            && let Some(b) = self.value(v, s, 4)
        {
            return (Found::Bool(b), ALONE);
        }
        let i = m.inst(v);
        if !matches!(i.op, Op::Select | Op::LogicalAnd | Op::LogicalOr | Op::Phi) || self.steps == 0
        {
            return (Found::Is(v), ALONE);
        }
        if let Some(&r) = self.found.get(&(v, s)) {
            return (r, ALONE);
        }
        if let Some(k) = self.open.iter().position(|q| *q == (v, s)) {
            return (Found::Same, k);
        }
        self.steps -= 1;
        let depth = self.open.len();
        self.open.push((v, s));
        self.round.push(Vec::new());
        let mut leans = ALONE;
        let mut all = Found::Same;
        let mut take = |r: (Found, usize)| {
            leans = leans.min(r.1);
            all = all.with(r.0);
            all != Found::Differ
        };
        match i.op {
            Op::Select if m.is_bool(m.type_of(i.args[0])) => match self.value(i.args[0], s, 4) {
                Some(x) => {
                    take(self.look(i.args[if x { 1 } else { 2 }], s));
                }
                None => {
                    for k in [1, 2] {
                        let s = self.and(s, i.args[0], k == 1);
                        if !take(self.look(i.args[k], s)) {
                            break;
                        }
                    }
                }
            },
            Op::LogicalAnd | Op::LogicalOr => {
                // (where one is known not to decide, it is the other)
                let ends = i.op == Op::LogicalOr;
                match [0, 1].map(|k| self.value(i.args[k], s, 4) == Some(!ends)) {
                    [true, _] => {
                        take(self.look(i.args[1], s));
                    }
                    [_, true] => {
                        take(self.look(i.args[0], s));
                    }
                    _ => {
                        take((Found::Differ, ALONE));
                    }
                }
            }
            Op::Phi => {
                let Place::Block(b) = i.place else {
                    unreachable!("a join in no block")
                };
                for k in 0..i.args.len() {
                    let s = self.through(s, b, k);
                    let r = self.look(i.args[k], s);
                    if r.1 != ALONE {
                        self.round[r.1].push(b);
                    }
                    // (what it is must be there before the join, and be the same every turn)
                    let here = match r.0 {
                        Found::Is(x) => match m.inst(x).place {
                            Place::Block(d) => d != b && self.cfg.dominates(d, b),
                            _ => true,
                        },
                        _ => true,
                    };
                    if !take(if here { r } else { (Found::Differ, r.1) }) {
                        break;
                    }
                }
            }
            _ => {
                take((Found::Differ, ALONE));
            }
        }
        self.open.pop();
        let round = self.round.pop().unwrap_or_default();
        // (what comes round must be what it was the turn before: made above the join)
        let above = |x: Value| match m.inst(x).place {
            Place::Block(d) => round.iter().all(|&b| d != b && self.cfg.dominates(d, b)),
            _ => true,
        };
        let r = match all {
            Found::Differ => Found::Is(v),
            Found::Is(x) if leans >= depth && !above(x) => Found::Is(v),
            // (nothing ever came in: it is never looked at)
            Found::Same if leans >= depth => Found::Any,
            r => r,
        };
        if leans < depth {
            self.round[leans].extend(round);
        }
        if leans >= depth {
            self.found.insert((v, s), r);
            leans = ALONE;
        }
        (r, leans)
    }

    fn choose(&mut self) -> Vec<New> {
        let m = self.m;
        let mut out = Vec::new();
        for &b in &self.cfg.tree.rpo {
            let block = m.block(b);
            for &v in block.phis.iter().chain(&block.insts) {
                let s = self.of[v.at()];
                let i = m.inst(v);
                let plain = i.op == Op::Phi || self.passes_on(v);
                if s == UNREAD || !plain || !whole(m, i.ty) {
                    continue;
                }
                let s = self.union(s, self.here[b.at()]);
                let r = self.settle(v, s);
                if r != Found::Is(v) {
                    out.push(New::Value(v, r));
                    continue;
                }
                for (k, &a) in i.args.iter().enumerate() {
                    let s = match i.op {
                        Op::Phi => self.through(s, b, k),
                        Op::Select if k > 0 => self.operand(v, k, s),
                        _ => break,
                    };
                    let r = self.settle(a, s);
                    // (a join keeps what it is given: another value there is one more to move)
                    let r = match r {
                        Found::Any => r,
                        _ if i.op == Op::Phi => continue,
                        r => r,
                    };
                    if r != Found::Is(a) && !m.is_undef(a) && (r == Found::Any || !m.is_const(a)) {
                        out.push(New::Operand(v, k, r));
                    }
                }
            }
        }
        out
    }
}

/// Whether `t` is a number, a bool or a vector: what may be left undefined.
fn whole(m: &Module, t: TypeId) -> bool {
    m.scalar_bits(t).is_some() || m.is_bool(t) || matches!(m.ty(t), Type::Vector(..))
}

/// What a value was found to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Found {
    /// Nothing yet: what the others are.
    Same,
    /// Anything will do.
    Any,
    Bool(bool),
    Is(Value),
    /// Now one thing, now another.
    Differ,
}

impl Found {
    fn with(self, o: Found) -> Found {
        use Found::*;
        match (self, o) {
            (a, b) if a == b => a,
            (Same, x) | (x, Same) | (Any, x) | (x, Any) => x,
            _ => Differ,
        }
    }
}

/// What to do about a value, or about one of its operands.
enum New {
    Value(Value, Found),
    Operand(Value, usize, Found),
}

fn apply(m: &mut Module, new: Vec<New>) -> bool {
    if new.is_empty() {
        return false;
    }
    let made = |m: &mut Module, v: Value, r: Found| match r {
        Found::Bool(x) => m.bool_const(x),
        Found::Is(x) => {
            // (what was marked non-uniform stays marked)
            if m.inst(v).non_uniform && m.inst(x).place != Place::Module {
                m.inst_mut(x).non_uniform = true;
            }
            x
        }
        _ => m.undef(m.type_of(v)),
    };
    let mut to: FastMap<Value, Value> = FastMap::default();
    for n in new {
        match n {
            New::Value(v, r) => {
                let x = made(m, v, r);
                to.insert(v, x);
            }
            New::Operand(v, k, r) => {
                let x = made(m, m.arg(v, k), r);
                m.inst_mut(v).args[k] = x;
            }
        }
    }
    // (what a value becomes stands above it, so this ends)
    let find = |mut v: Value| {
        while let Some(&x) = to.get(&v) {
            v = x;
        }
        v
    };
    for k in 0..m.order.len() {
        let b = m.order[k];
        let block = m.block(b);
        let all: Vec<Value> = block.phis.iter().chain(&block.insts).copied().collect();
        for v in all {
            for a in m.inst_mut(v).args.iter_mut() {
                *a = find(*a);
            }
        }
        if let Term::CondBranch { cond, .. } = &mut m.block_mut(b).term {
            *cond = find(*cond);
        }
    }
    for b in m.order.clone() {
        let block = &mut m.blocks[b.at()];
        for list in [&mut block.phis, &mut block.insts] {
            list.retain(|v| {
                let keep = !to.contains_key(v);
                if !keep {
                    m.insts[v.at()].place = Place::Nowhere;
                }
                keep
            });
        }
    }
    true
}
