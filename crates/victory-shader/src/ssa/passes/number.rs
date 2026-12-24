//! Value numbering: each instruction is simplified ([`super::simplify`]) and then looked up among
//! those before it; an equal one that every way here has passed takes its place.
//!
//! One walk over the blocks in reverse postorder, so everything but what comes round a loop is
//! known when it is used. What may be merged is the operation's own business ([`Class`]):
//!
//! - pure operations anywhere below the first one;
//! - loads and image reads where the memory they read is the same ([`super::memory`]);
//! - subgroup operations and derivatives only within one block, where the same invocations run
//!   both, and not across a demotion;
//! - what must stand in the block that uses it (`OpSampledImage`) only there.
//!
//! On the way a branch decided on a value makes that value known in the blocks the branch alone
//! leads to.

use std::collections::HashMap;

use super::memory::Memory;
use crate::ssa::cfg::{self, Cfg};
use crate::ssa::known::Knowledge;
use crate::ssa::module::*;
use crate::ssa::op::{Class, Op, deco, glsl};
use crate::ssa::small::Small;

/// What makes two instructions equal. `at` tells apart what the operands do not: the state of the
/// memory read, or the block.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    op: Op,
    ty: TypeId,
    args: Args,
    lits: Lits,
    at: (u32, u32),
    non_uniform: bool,
    exact: bool,
}

/// What a rule did with an instruction.
pub enum Step {
    /// No rule applies.
    Keep,
    /// It was changed in place; look again.
    Again,
    /// Its value is this one's.
    Is(Value),
}

pub struct Number<'a> {
    pub m: &'a mut Module,
    cfg: &'a Cfg,
    pub know: Knowledge,
    /// The value that stands for each value.
    leader: Vec<Value>,
    uses: Vec<u32>,
    table: HashMap<Key, Small<Value, 2>>,
    /// Bools decided by a branch: the block it holds from, and which way.
    facts: HashMap<Value, Small<(BlockId, bool), 2>>,
    /// Integers a decided comparison found equal to a constant.
    equals: HashMap<Value, Small<(BlockId, Value), 2>>,
    block: BlockId,
    /// The current block's instructions so far.
    out: Vec<Value>,
    origin: Origin,
    exact: bool,
    memory: Memory,
    helper: Option<Value>,
    pub changed: bool,
}

/// Runs the pass; whether it changed anything.
pub fn run(m: &mut Module, cfg: &Cfg) -> bool {
    let n = m.insts.len();
    let know = Knowledge::new(m);
    let uses = cfg::uses(m);
    // (`HelperInvocation` changes when the invocation is demoted)
    let helper = m.decorations.iter().find_map(|d| match d.target {
        Decl::Value(v) if d.kind == deco::BUILTIN && d.lits[0] == 23 => Some(v),
        _ => None,
    });
    let memory = Memory::new(m, cfg);
    let mut p = Number {
        cfg,
        know,
        leader: (0..n as u32).map(Value).collect(),
        uses,
        table: HashMap::with_capacity(n),
        facts: HashMap::new(),
        equals: HashMap::new(),
        block: m.entry(),
        out: Vec::new(),
        origin: Origin::NONE,
        exact: false,
        memory,
        helper,
        changed: false,
        m,
    };
    for &b in &cfg.tree.rpo {
        p.run_block(b);
    }
    // What came round the loops.
    for &b in &cfg.tree.rpo {
        for k in 0..p.m.block(b).phis.len() {
            let v = p.m.block(b).phis[k];
            for j in 0..p.m.inst(v).args.len() {
                let a = p.m.arg(v, j);
                let to = p.resolve(a);
                if to != a {
                    p.m.inst_mut(v).args[j] = to;
                }
            }
        }
    }
    p.changed
}

impl Number<'_> {
    fn run_block(&mut self, b: BlockId) {
        self.block = b;
        self.memory.enter(self.m, self.cfg, b);
        self.learn_from_edge(b);
        let phis = std::mem::take(&mut self.m.block_mut(b).phis);
        let mut kept = Vec::with_capacity(phis.len());
        for v in phis {
            if self.phi(v) == v {
                kept.push(v);
            }
        }
        self.m.block_mut(b).phis = kept;
        let insts = std::mem::take(&mut self.m.block_mut(b).insts);
        self.out = Vec::with_capacity(insts.len());
        for v in insts {
            (self.origin, self.exact) = (self.m.inst(v).origin, self.m.inst(v).exact);
            self.visit(v);
        }
        self.m.block_mut(b).insts = std::mem::take(&mut self.out);
        if let Term::CondBranch { cond, .. } = self.m.block(b).term {
            let to = self.operand(cond);
            if to != cond {
                self.changed = true;
                if let Term::CondBranch { cond, .. } = &mut self.m.block_mut(b).term {
                    *cond = to;
                }
            }
        }
        self.memory.leave(b);
    }

    // ---- leaders ----

    /// The value that stands for `v`.
    pub fn resolve(&mut self, mut v: Value) -> Value {
        self.grow();
        let mut root = v;
        while self.leader[root.at()] != root {
            root = self.leader[root.at()];
        }
        while self.leader[v.at()] != root {
            v = std::mem::replace(&mut self.leader[v.at()], root);
        }
        root
    }

    /// Room for what the rules made since: instructions, and constants.
    fn grow(&mut self) {
        while self.leader.len() < self.m.insts.len() {
            self.leader.push(Value(self.leader.len() as u32));
            self.uses.push(1);
        }
    }

    /// `v` as an operand here: its leader, or the constant it is known to be.
    fn operand(&mut self, v: Value) -> Value {
        let v = self.resolve(v);
        if self.m.is_const(v) {
            return v;
        }
        if let Some(x) = self.truth(v) {
            return self.m.bool_const(x);
        }
        if let Some(k) = self.equals.get(&v)
            && let Some(&(_, k)) = k.iter().find(|f| self.cfg.dominates(f.0, self.block))
        {
            return k;
        }
        v
    }

    /// What a branch on the way here decided the bool `v` to be.
    fn truth(&self, v: Value) -> Option<bool> {
        self.facts
            .get(&v)?
            .iter()
            .find(|f| self.cfg.dominates(f.0, self.block))
            .map(|f| f.1)
    }

    fn learn_from_edge(&mut self, b: BlockId) {
        let Some(p) = cfg::only_way(self.m, b) else {
            return;
        };
        if let Term::CondBranch { cond, yes, no } = self.m.block(p).term
            && yes != no
        {
            self.learn(cond, yes == b, 8);
        }
    }

    /// `v` is `x` in this block and those below it.
    fn learn(&mut self, v: Value, x: bool, depth: u32) {
        let v = self.resolve(v);
        if self.m.is_const(v) || depth == 0 {
            return;
        }
        let here = self.block;
        self.facts.entry(v).or_default().push((here, x));
        let i = self.m.inst(v);
        let (op, args) = (i.op, i.args.clone());
        match (op, x) {
            (Op::LogicalNot, _) => self.learn(args[0], !x, depth - 1),
            (Op::LogicalAnd, true) | (Op::LogicalOr, false) => {
                self.learn(args[0], x, depth - 1);
                self.learn(args[1], x, depth - 1);
            }
            (Op::IEqual, true) | (Op::INotEqual, false) => {
                for (a, b) in [(args[0], args[1]), (args[1], args[0])] {
                    let alike = self.m.type_of(a) == self.m.type_of(b);
                    if alike && self.m.is_const(b) && !self.m.is_const(a) {
                        self.equals.entry(a).or_default().push((here, b));
                    }
                }
            }
            _ => {}
        }
    }

    // ---- instructions ----

    /// A join: its operands are what they are at the end of the block they come from.
    fn phi(&mut self, v: Value) -> Value {
        let b = self.block;
        for k in 0..self.m.inst(v).args.len() {
            let a = self.m.arg(v, k);
            let p = self.m.block(b).preds[k];
            let mut to = self.resolve(a);
            // (a predecessor not seen yet: round a loop)
            if !self.m.is_const(to) && self.m.is_bool(self.m.type_of(to)) {
                self.block = p;
                let mut known = self.truth(to);
                if known.is_none()
                    && let Term::CondBranch { cond, yes, no } = self.m.block(p).term
                    && yes != no
                    && self.resolve(cond) == to
                {
                    known = Some(yes == b);
                }
                self.block = b;
                if let Some(x) = known {
                    to = self.m.bool_const(x);
                }
            }
            if to != a {
                self.m.inst_mut(v).args[k] = to;
                self.know.forget(v);
            }
        }
        if let Some(to) = super::parts::join(self, v) {
            return self.replace(v, to);
        }
        let i = self.m.inst(v);
        let key = Key {
            op: Op::Phi,
            ty: i.ty,
            args: i.args.clone(),
            lits: Lits::new(),
            at: (b.0, 0),
            non_uniform: false,
            exact: false,
        };
        self.look_up(key, v)
    }

    /// Settles `v` and puts it at the end of the current block, unless another value stands for
    /// it. Gives the value to use.
    fn visit(&mut self, v: Value) -> Value {
        for k in 0..self.m.inst(v).args.len() {
            let a = self.m.arg(v, k);
            let to = self.operand(a);
            if to != a {
                self.m.inst_mut(v).args[k] = to;
            }
        }
        for _ in 0..16 {
            match super::simplify::step(self, v) {
                Step::Keep => break,
                Step::Again => {
                    self.changed = true;
                    self.know.forget(v);
                }
                Step::Is(to) => return self.replace(v, to),
            }
        }
        let place = Place::Block(self.block);
        if let Some(key) = self.key(v) {
            let to = self.look_up(key, v);
            if to != v {
                return to;
            }
        }
        self.m.inst_mut(v).place = place;
        self.out.push(v);
        self.memory.effect(self.m, v);
        if self.m.op(v) == Op::Store {
            self.forward(v);
        }
        v
    }

    fn replace(&mut self, v: Value, to: Value) -> Value {
        let to = self.resolve(to);
        debug_assert_ne!(v, to);
        debug_assert_eq!(self.m.type_of(v), self.m.type_of(to));
        self.changed = true;
        self.leader[v.at()] = to;
        self.uses[to.at()] += self.uses[v.at()].saturating_sub(1);
        self.m.inst_mut(v).place = Place::Nowhere;
        // (what was marked non-uniform stays marked)
        if self.m.inst(v).non_uniform && self.m.inst(to).place != Place::Module {
            self.m.inst_mut(to).non_uniform = true;
        }
        to
    }

    fn look_up(&mut self, key: Key, v: Value) -> Value {
        let here = self.block;
        let same = self.table.entry(key).or_default();
        for &w in same.iter() {
            if w != v
                && match self.m.inst(w).place {
                    Place::Block(b) => self.cfg.dominates(b, here),
                    Place::Module | Place::Local => true,
                    Place::Nowhere => false,
                }
            {
                return self.replace(v, w);
            }
        }
        // (the latest are the likeliest to be above what follows; a value in many places keeps
        // few)
        if same.len() >= 6 {
            same.remove(0);
        }
        same.push(v);
        v
    }

    fn key(&mut self, v: Value) -> Option<Key> {
        let m = &*self.m;
        let i = m.inst(v);
        let here = (self.block.0 + 1, self.memory.demotions());
        let (at, mark) = match i.op.class() {
            Class::Pure if m.movable(v) => ((0, 0), false),
            // (interpolation, and what must stand where it is used)
            Class::Pure | Class::Convergent => (here, true),
            Class::Read if i.op.is_implicit_lod() => {
                // (the neighbours' coordinates count: the same block only)
                ((here.0, self.memory.seen(m, v)?.1), true)
            }
            Class::Read => {
                if self.helper.is_some() && self.helper == i.args.first().map(|&p| m.base(p)) {
                    (here, true)
                } else {
                    (self.memory.seen(m, v)?, true)
                }
            }
            _ => return None,
        };
        // Pointers and what is read through them keep their mark apart: a marked access is made
        // another way.
        let mark = mark
            || matches!(
                m.ty(i.ty),
                Type::Pointer(..) | Type::Image { .. } | Type::SampledImage(_) | Type::Sampler
            );
        let mut args = i.args.clone();
        let swap = i.op.commutes() || i.op == Op::Ext && glsl::commutes(i.lits[0]);
        if swap && args[1] < args[0] {
            let (a, b) = (args[0], args[1]);
            (args[0], args[1]) = (b, a);
        }
        Some(Key {
            op: i.op,
            ty: i.ty,
            args,
            lits: i.lits.clone(),
            at,
            non_uniform: mark && i.non_uniform,
            exact: i.exact,
        })
    }

    /// What a store to the invocation's own memory wrote is what a load there gives.
    fn forward(&mut self, store: Value) {
        let i = self.m.inst(store);
        let (ptr, x) = (i.args[0], i.args[1]);
        let Some((c, ty)) = self.m.pointer(ptr) else {
            return;
        };
        if !Module::is_private_class(c) || !i.lits.is_empty() {
            return;
        }
        let Some(at) = self.memory.of(self.m, ptr) else {
            return;
        };
        let key = Key {
            op: Op::Load,
            ty,
            args: Args::from(&[ptr][..]),
            lits: Lits::new(),
            at,
            non_uniform: false,
            exact: false,
        };
        self.table.entry(key).or_default().push(x);
    }

    // ---- for the rules ----

    /// Makes an instruction here (or finds one that is the same).
    pub fn make(&mut self, op: Op, ty: TypeId, args: &[Value], lits: &[u32]) -> Value {
        let v = self.m.make(op, ty, args, lits);
        self.m.inst_mut(v).origin = self.origin;
        self.m.inst_mut(v).exact = self.exact && op.may_fuse();
        self.visit(v)
    }

    /// Makes `v` another instruction with the same value.
    pub fn turn(&mut self, v: Value, op: Op, args: &[Value], lits: &[u32]) -> Step {
        let i = self.m.inst_mut(v);
        i.op = op;
        i.args = Args::from(args);
        i.lits = Lits::from(lits);
        Step::Again
    }

    /// Whether `v` is read once at most (as far as is known: some of the readers may be gone).
    pub fn once(&self, v: Value) -> bool {
        self.uses.get(v.at()).is_none_or(|&n| n <= 1)
    }

    /// The block the rules work in.
    pub fn here(&self) -> BlockId {
        self.block
    }

    /// Whether `v` can be used here.
    pub fn at_hand(&self, v: Value) -> bool {
        match self.m.inst(v).place {
            Place::Module | Place::Local => true,
            Place::Block(b) => self.cfg.dominates(b, self.block),
            Place::Nowhere => false,
        }
    }

    /// The nearest block every way to `b` goes through.
    pub fn above_all(&self, b: BlockId) -> Option<BlockId> {
        self.cfg.tree.idom[b.at()]
    }

    /// Whether `a` dominates `b`.
    pub fn above(&self, a: BlockId, b: BlockId) -> bool {
        self.cfg.dominates(a, b)
    }
}
