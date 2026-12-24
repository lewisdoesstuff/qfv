//! Runs a program of the SSA form on a few invocations of one subgroup, to compare a program
//! with what the passes made of it ([`same`]).
//!
//! **Together.** The invocations run block by block; of all blocks they wait at, the one that
//! comes first in the structured order runs next, for every invocation waiting there. They so
//! split at a branch and meet again at the merge block, as the subgroup operations expect.
//!
//! **Memory** is made up: what a word holds is a hash of where it is, so every address can be
//! read. An invocation sees its own writes; words others may write change (for everyone alike)
//! at each barrier and each turn of a loop, so a read moved across either gives another value.
//! Images, atomics and ray queries answer with hashes of all they were asked. With
//! [`Setup::buffers`] the storage buffers are real instead, and hold what the program puts there:
//! that is what a card is compared with.
//!
//! **What is compared** is each invocation's list of [`Event`]s: writes, atomics, barriers,
//! demotion and the stage outputs at its end, with their addresses and values. An undefined value
//! ([`Op::Undef`] and what is computed from it) may become anything; where the first program has
//! one in an event, the second may have what it likes.

use std::collections::HashMap;

use super::cfg::Cfg;
use super::eval::{self, Kind};
use super::module::*;
use super::op::{Class, Op, class, deco, glsl};

/// Something an invocation does that others can see.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub op: Op,
    /// The numbers it was done with, and which of them were defined.
    pub with: Vec<(u64, bool)>,
}

/// How a run is set up.
#[derive(Debug, Clone)]
pub struct Setup {
    pub seed: u64,
    /// The subgroup's size, and which of its lanes run.
    pub size: u32,
    pub lanes: Vec<u32>,
    /// Instructions to run at most (over all lanes).
    pub steps: u64,
    /// The words of the storage buffers of the one binding there is, if they are to be real.
    pub buffers: Vec<Vec<u32>>,
}

impl Setup {
    pub fn new(seed: u64, size: Option<u32>) -> Setup {
        // (a whole quad, and two lanes apart from it)
        Setup {
            seed,
            size: size.unwrap_or(32),
            lanes: vec![0, 1, 2, 3, 6, 9],
            steps: 400_000,
            buffers: Vec::new(),
        }
    }
}

/// What a run did.
pub struct Outcome {
    pub events: Vec<Vec<Event>>,
    /// Whether every lane came to its end.
    pub done: bool,
    pub steps: u64,
    /// [`Setup::buffers`] as they were left.
    pub buffers: Vec<Vec<u32>>,
}

fn mix(mut h: u64, x: u64) -> u64 {
    h ^= x
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= h >> 31;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ h >> 29
}

/// A word a program is likely to find something to do with: small numbers, floats around one,
/// zeros, and some of everything.
fn word(h: u64) -> u32 {
    let r = (h >> 8) as u32;
    match h & 15 {
        0..=1 => 0,
        2..=5 => r % 70,
        6 => 1,
        7..=12 => ((r % 4001) as f32 / 500.0 - 4.0).to_bits(),
        13 => (1.0f32).to_bits(),
        14 => r & 0xffff,
        _ => r,
    }
}

/// One component: its bits, and whether it is defined.
type Cell = (u64, bool);

/// The memory words of one invocation's own writes.
type Overlay = HashMap<(u64, u64), Cell>;

struct Lane {
    id: u32,
    block: BlockId,
    from: Option<BlockId>,
    alive: bool,
    demoted: bool,
    /// Writes to memory others share, since the last barrier or turn.
    shared: Overlay,
    /// Variables of its own.
    own: Overlay,
    epoch: u64,
    /// Barriers so far: what views that are only read may show.
    views: u64,
    images: u64,
    events: Vec<Event>,
    queries: HashMap<u64, u64>,
}

struct Run<'m> {
    m: &'m Module,
    setup: Setup,
    values: Vec<Vec<Cell>>,
    /// How many components each type has, and how many bytes in memory.
    count: Vec<u32>,
    bytes: Vec<u64>,
    lanes: Vec<Lane>,
    steps: u64,
    /// Where a type's parts are in memory: (array stride) or (member offsets).
    stride: HashMap<TypeId, u64>,
    offsets: HashMap<(TypeId, u32), u64>,
    /// What names a variable, whatever its place in the module, and whether it is only read.
    named: HashMap<Value, (u64, bool)>,
    /// Which of the real buffers a memory is.
    real: HashMap<u64, usize>,
}

/// Runs `m`.
pub fn run(m: &Module, setup: &Setup) -> Outcome {
    let cfg = Cfg::new(m);
    let mut place = vec![u32::MAX; m.blocks.len()];
    for (i, b) in cfg.frame.rpo.iter().enumerate() {
        place[b.at()] = i as u32;
    }
    let mut r = Run {
        m,
        setup: setup.clone(),
        values: vec![Vec::new(); m.insts.len()],
        count: vec![0; m.types.len()],
        bytes: vec![0; m.types.len()],
        lanes: setup
            .lanes
            .iter()
            .map(|&id| Lane {
                id,
                block: m.entry(),
                from: None,
                alive: true,
                demoted: false,
                shared: HashMap::new(),
                own: HashMap::new(),
                epoch: 1,
                views: 0,
                images: 0,
                events: Vec::new(),
                queries: HashMap::new(),
            })
            .collect(),
        steps: 0,
        stride: HashMap::new(),
        offsets: HashMap::new(),
        named: HashMap::new(),
        real: HashMap::new(),
    };
    r.layout();
    for d in &m.decls {
        if let Decl::Value(v) = *d {
            r.constant(v);
        }
    }
    for &v in &m.locals {
        r.variable(v);
    }
    let mut turn = 0u64;
    while let Some(b) = r
        .lanes
        .iter()
        .filter(|l| l.alive)
        .map(|l| l.block)
        .min_by_key(|b| place[b.at()])
    {
        if r.steps > setup.steps {
            break;
        }
        turn += 1;
        r.block(b, turn);
    }
    Outcome {
        done: r.lanes.iter().all(|l| !l.alive),
        events: r.lanes.into_iter().map(|l| l.events).collect(),
        steps: r.steps,
        buffers: r.setup.buffers,
    }
}

impl Run<'_> {
    // ---- types and memory layout ----

    fn layout(&mut self) {
        let m = self.m;
        for d in &m.decorations {
            match (d.target, d.member, d.kind) {
                (Decl::Type(t), None, 6) => {
                    self.stride.insert(t, u64::from(d.lits[0]));
                }
                (Decl::Type(t), Some(k), 35) => {
                    self.offsets.insert((t, k), u64::from(d.lits[0]));
                }
                (Decl::Value(v), None, deco::NON_WRITABLE) => {
                    self.named.entry(v).or_default().1 = true
                }
                // Built-in, location, component, binding, set.
                (Decl::Value(v), None, kind @ (deco::BUILTIN | 30 | 31 | 33 | 34)) => {
                    let name = &mut self.named.entry(v).or_default().0;
                    *name = name.wrapping_add(mix(u64::from(kind), u64::from(d.lits[0])));
                }
                _ => {}
            }
        }
        for d in &m.decls {
            let Decl::Type(t) = *d else { continue };
            let i = t.at();
            let (n, size) = match m.ty(t) {
                Type::Bool => (1, 4),
                Type::Int { bits, .. } | Type::Float(bits) => (1, u64::from(bits / 8)),
                Type::Vector(e, n) | Type::Matrix(e, n) => {
                    (n * self.count[e.at()], u64::from(*n) * self.bytes[e.at()])
                }
                Type::Array(e, n) => {
                    let n = m.int_value(*n).unwrap_or(0);
                    let step = self.stride.get(&t).copied().unwrap_or(self.bytes[e.at()]);
                    (n as u32 * self.count[e.at()], n * step)
                }
                Type::Struct(f) => {
                    let mut at = 0;
                    for (k, e) in f.iter().enumerate() {
                        at = self.offsets.get(&(t, k as u32)).copied().unwrap_or(at);
                        at += self.bytes[e.at()];
                    }
                    (f.iter().map(|e| self.count[e.at()]).sum(), at)
                }
                Type::Pointer(..) => (2, 8),
                Type::Void => (0, 0),
                _ => (1, 8),
            };
            (self.count[i], self.bytes[i]) = (n, size);
        }
    }

    fn constant(&mut self, v: Value) {
        let m = self.m;
        let i = m.inst(v);
        let n = self.count[i.ty.at()] as usize;
        let cells: Vec<Cell> = match i.op {
            Op::Variable => return self.variable(v),
            Op::Undef => vec![(0, false); n],
            Op::ConstantNull => vec![(0, true); n],
            Op::ConstantComposite => i
                .args
                .iter()
                .flat_map(|a| {
                    self.values[a.at()][..self.count[m.type_of(*a).at()] as usize].to_vec()
                })
                .collect(),
            _ => vec![(m.const_bits(v).unwrap_or(0), true)],
        };
        self.values[v.at()] = cells.repeat(self.lanes.len());
    }

    /// A variable's address: which memory, and 0 bytes into it.
    fn variable(&mut self, v: Value) {
        let i = self.m.inst(v);
        let c = i.lits[0];
        // (views of buffers are one memory, whatever they are declared as)
        let kind = if c == class::STORAGE_BUFFER {
            0
        } else {
            u64::from(c)
        };
        let space = match self.named.get(&v) {
            Some((name, _)) => mix(mix(1000, kind), *name),
            // (its own memory is in no event)
            None if Module::is_private_class(c) => mix(2000, u64::from(v.0)),
            None => mix(3000, kind),
        };
        if c == class::STORAGE_BUFFER {
            for k in 0..self.setup.buffers.len() {
                self.real.insert(mix(space, k as u64), k);
            }
        }
        self.values[v.at()] = [(space, true), (0, true)].repeat(self.lanes.len());
        if let Some(&init) = i.args.first() {
            let ty = self.m.type_of(init);
            for k in 0..self.lanes.len() {
                let x = self.get(init, k).to_vec();
                self.store(k, c, space, 0, ty, &x);
            }
        }
    }

    fn get(&self, v: Value, lane: usize) -> &[Cell] {
        let n = self.count[self.m.type_of(v).at()] as usize;
        &self.values[v.at()][lane * n..(lane + 1) * n]
    }

    fn set(&mut self, v: Value, lane: usize, x: &[Cell]) {
        let n = self.count[self.m.type_of(v).at()] as usize;
        debug_assert_eq!(x.len(), n, "{}", super::print::inst(self.m, v));
        let all = &mut self.values[v.at()];
        if all.is_empty() {
            all.resize(n * self.lanes.len(), (0, false));
        }
        all[lane * n..(lane + 1) * n].copy_from_slice(x);
    }

    /// Whether nothing the program does changes what is behind `ptr`.
    fn read_only(&self, c: u32, ptr: Value) -> bool {
        matches!(
            c,
            class::INPUT | class::UNIFORM | class::PUSH_CONSTANT | class::UNIFORM_CONSTANT
        ) || self.named.get(&self.m.base(ptr)).is_some_and(|b| b.1)
    }

    /// Each scalar of a value of type `t` at byte `at`: its type and address.
    fn scalars(&self, t: TypeId, at: u64, out: &mut Vec<(TypeId, u64)>) {
        match self.m.ty(t) {
            Type::Vector(e, n) | Type::Matrix(e, n) => {
                for k in 0..u64::from(*n) {
                    self.scalars(*e, at.wrapping_add(k * self.bytes[e.at()]), out);
                }
            }
            Type::Array(e, n) => {
                let step = self.stride.get(&t).copied().unwrap_or(self.bytes[e.at()]);
                for k in 0..self.m.int_value(*n).unwrap_or(0) {
                    self.scalars(*e, at.wrapping_add(k * step), out);
                }
            }
            Type::Struct(f) => {
                let mut next = 0;
                for (k, e) in f.iter().enumerate() {
                    next = self.offsets.get(&(t, k as u32)).copied().unwrap_or(next);
                    self.scalars(*e, at.wrapping_add(next), out);
                    next += self.bytes[e.at()];
                }
            }
            _ => out.push((t, at)),
        }
    }

    fn load(&self, lane: usize, c: u32, fixed: bool, space: u64, at: u64, ty: TypeId) -> Vec<Cell> {
        let mut parts = Vec::new();
        self.scalars(ty, at, &mut parts);
        let l = &self.lanes[lane];
        let seed = self.setup.seed;
        if let Some(&k) = self.real.get(&space) {
            let words = &self.setup.buffers[k];
            let word = |(t, at): (TypeId, u64)| {
                assert_eq!(self.bytes[t.at()], 4, "real buffers are read by the word");
                let w = words.get((at / 4) as usize).copied();
                (u64::from(w.unwrap_or(0)), w.is_some())
            };
            return parts.into_iter().map(word).collect();
        }
        parts
            .into_iter()
            .map(|(t, at)| {
                let size = self.bytes[t.at()].max(1);
                let half = |at: u64| -> Cell {
                    // (halfwords: the smallest thing the emitter reads)
                    let own = if Module::is_private_class(c) || c == class::TASK_PAYLOAD {
                        &l.own
                    } else {
                        &l.shared
                    };
                    if let Some(&x) = own.get(&(space, at / 2)) {
                        return x;
                    }
                    let w = match c {
                        class::FUNCTION | class::PRIVATE | class::OUTPUT => return (0, false),
                        class::INPUT => word(mix(mix(mix(seed, space), at / 4), u64::from(l.id))),
                        class::STORAGE_BUFFER if fixed => {
                            word(mix(mix(mix(seed, space), at / 4), l.views))
                        }
                        _ if fixed => word(mix(mix(seed, space), at / 4)),
                        class::WORKGROUP | class::TASK_PAYLOAD => {
                            word(mix(mix(mix(seed, space), at / 4), l.epoch))
                        }
                        _ => word(mix(mix(mix(seed, space), at / 4), mix(l.epoch, l.images))),
                    };
                    (u64::from(w >> (at / 2 % 2 * 16) & 0xffff), true)
                };
                let mut x: Cell = (0, true);
                for k in (0..size.div_ceil(2)).rev() {
                    let h = half(at.wrapping_add(k * 2));
                    x = (x.0 << 16 | h.0, x.1 && h.1);
                }
                if self.m.is_bool(t) {
                    x.0 = (x.0 & 0xffff_ffff != 0) as u64;
                }
                x
            })
            .collect()
    }

    fn store(&mut self, lane: usize, c: u32, space: u64, at: u64, ty: TypeId, x: &[Cell]) {
        let mut parts = Vec::new();
        self.scalars(ty, at, &mut parts);
        for ((t, at), x) in parts.into_iter().zip(x) {
            let size = self.bytes[t.at()].max(1);
            if let Some(&k) = self.real.get(&space) {
                assert_eq!(size, 4, "real buffers are written by the word");
                if let Some(w) = self.setup.buffers[k].get_mut((at / 4) as usize) {
                    *w = x.0 as u32;
                }
                continue;
            }
            let l = &mut self.lanes[lane];
            let own = if Module::is_private_class(c) || c == class::TASK_PAYLOAD {
                &mut l.own
            } else {
                &mut l.shared
            };
            for k in 0..size.div_ceil(2) {
                own.insert(
                    (space, at.wrapping_add(k * 2) / 2),
                    (x.0 >> (k * 16) & 0xffff, x.1),
                );
            }
        }
    }

    // ---- running ----

    fn event(&mut self, lane: usize, op: Op, with: Vec<Cell>) {
        let l = &mut self.lanes[lane];
        if !l.demoted || matches!(op, Op::DemoteToHelperInvocation | Op::Undef) {
            l.events.push(Event { op, with });
        }
    }

    fn block(&mut self, b: BlockId, turn: u64) {
        let m = self.m;
        let block = m.block(b);
        let mut group: Vec<usize> = (0..self.lanes.len())
            .filter(|&k| self.lanes[k].alive && self.lanes[k].block == b)
            .collect();
        for &k in &group {
            let from = self.lanes[k].from;
            if matches!(block.merge, Merge::Loop { .. }) {
                self.turn(k);
            }
            let made: Vec<Vec<Cell>> = block
                .phis
                .iter()
                .map(|&v| {
                    let at = block.preds.iter().position(|&p| Some(p) == from);
                    let at = at.expect("came from a predecessor");
                    self.get(m.arg(v, at), k).to_vec()
                })
                .collect();
            for (&v, x) in block.phis.iter().zip(&made) {
                self.set(v, k, x);
            }
        }
        for &v in &block.insts {
            self.steps += group.len() as u64;
            let op = m.op(v);
            if op.is_wave() || op.class() == Class::Convergent {
                self.wave(v, &group, turn);
            } else {
                for &k in &group {
                    if self.lanes[k].alive {
                        self.one(v, k);
                    }
                }
            }
            group.retain(|&k| self.lanes[k].alive);
        }
        for &k in &group {
            let next = match block.term {
                Term::Branch(t) => Some(t),
                Term::CondBranch { cond, yes, no } => {
                    let (c, defined) = self.get(cond, k)[0];
                    if !defined {
                        // Anything may follow.
                        self.event(k, Op::Undef, Vec::new());
                        self.lanes[k].alive = false;
                        continue;
                    }
                    Some(if c != 0 { yes } else { no })
                }
                Term::Return => {
                    self.outputs(k, Op::Phi);
                    None
                }
                Term::Unreachable => {
                    self.event(k, Op::Undef, Vec::new());
                    None
                }
            };
            let l = &mut self.lanes[k];
            l.from = Some(b);
            match next {
                Some(t) => l.block = t,
                None => l.alive = false,
            }
        }
        self.steps += 1;
    }

    /// Others had their turn: what they may write is something else now.
    fn turn(&mut self, lane: usize) {
        let l = &mut self.lanes[lane];
        l.epoch += 1;
        l.shared.clear();
    }

    /// The stage outputs as they are now, as one event.
    fn outputs(&mut self, lane: usize, op: Op) {
        let m = self.m;
        let mut all = Vec::new();
        for &v in &m.interface {
            if let Some((c @ class::OUTPUT, t)) = m.pointer(v) {
                let space = self.get(v, lane)[0].0;
                all.extend(self.load(lane, c, false, space, 0, t));
            }
        }
        self.event(lane, op, all);
    }

    /// A made-up answer of type `ty` for a question with this hash.
    fn answer(&self, ty: TypeId, h: u64, defined: bool) -> Vec<Cell> {
        let mut parts = Vec::new();
        self.scalars(ty, 0, &mut parts);
        parts
            .iter()
            .enumerate()
            .map(|(k, &(t, _))| {
                let h = mix(h, k as u64);
                let x = match self.m.ty(t) {
                    Type::Bool => h >> 7 & 1,
                    Type::Float(32) => u64::from(((h >> 9) % 4001) as f32 as u32),
                    Type::Int { bits, .. } => u64::from(word(h)) & eval::ones(*bits),
                    _ => h,
                };
                let x = match self.m.ty(t) {
                    Type::Float(32) => u64::from((x as f32 / 1000.0 - 1.0).to_bits()),
                    _ => x,
                };
                (x, defined)
            })
            .collect()
    }

    /// All operands' components, with a hash of them. (Which variable a ray query is does not
    /// count: it is nobody else's.)
    fn asked(&self, v: Value, lane: usize) -> (Vec<Cell>, u64, bool) {
        let i = self.m.inst(v);
        let mut all: Vec<Cell> = Vec::new();
        for a in i.args.iter() {
            let scalar = match *self.m.ty(self.m.type_of(*a)) {
                Type::Vector(e, _) => e,
                _ => self.m.type_of(*a),
            };
            let float = self.m.float_bits(scalar) == Some(32);
            // (which NaN it is, nothing says)
            all.extend(self.get(*a, lane).iter().map(|c| match c.0 {
                x if float && f32::from_bits(x as u32).is_nan() => (u64::from(eval::NAN), c.1),
                x => (x, c.1),
            }));
        }
        let mut h = mix(self.setup.seed, u64::from(i.op.code()));
        for l in i.lits.iter() {
            h = mix(h, u64::from(*l));
        }
        let ray = i.op.is_ray_step() || i.op.is_ray_getter();
        for c in &all[if ray { 2 } else { 0 }..] {
            h = mix(h, c.0);
        }
        let defined = all.iter().all(|c| c.1);
        (all, h, defined)
    }

    /// An instruction one invocation runs by itself.
    fn one(&mut self, v: Value, lane: usize) {
        let m = self.m;
        let i = m.inst(v);
        match i.op {
            Op::Load => {
                let ptr = i.args[0];
                let (c, ty) = m.pointer(ptr).expect("a pointer");
                let &[(space, d1), (at, d2)] = self.get(ptr, lane) else {
                    unreachable!()
                };
                let x = if c == class::UNIFORM_CONSTANT {
                    // A descriptor: itself.
                    vec![(mix(space, at), d1 && d2)]
                } else if c == class::INPUT {
                    self.input(ptr, lane, space, at, ty)
                } else {
                    let fixed = self.read_only(c, ptr);
                    let mut x = self.load(lane, c, fixed, space, at, ty);
                    x.iter_mut().for_each(|x| x.1 &= d1 && d2);
                    x
                };
                self.set(v, lane, &x);
            }
            Op::Store => {
                let ptr = i.args[0];
                let (c, ty) = m.pointer(ptr).expect("a pointer");
                let &[(space, d1), (at, d2)] = self.get(ptr, lane) else {
                    unreachable!()
                };
                let x = self.get(i.args[1], lane).to_vec();
                if !(d1 && d2) {
                    self.event(lane, Op::Undef, Vec::new());
                }
                self.store(lane, c, space, at, ty, &x);
                if !Module::is_private_class(c) {
                    let mut with = vec![(space, d1), (at, d2)];
                    with.extend(x);
                    self.event(lane, Op::Store, with);
                }
            }
            Op::AccessChain => {
                let x = self.chain(v, lane);
                self.set(v, lane, &x);
            }
            Op::ConvertUToPtr => {
                let (at, d) = self.get(i.args[0], lane)[0];
                self.set(v, lane, &[(7777, true), (at, d)]);
            }
            Op::ImageTexelPointer => {
                let (_, h, d) = self.asked(v, lane);
                self.set(v, lane, &[(h, d), (0, true)]);
            }
            Op::CompositeConstruct => {
                let x: Vec<Cell> = i
                    .args
                    .iter()
                    .flat_map(|a| self.get(*a, lane).to_vec())
                    .collect();
                self.set(v, lane, &x);
            }
            Op::CompositeExtract | Op::CompositeInsert => {
                let from = *i.args.last().expect("an operand");
                let (mut ty, mut at) = (m.type_of(from), 0usize);
                for &k in i.lits.iter() {
                    for j in 0..k {
                        at += self.count[m.part_type(ty, j).expect("a part").at()] as usize;
                    }
                    ty = m.part_type(ty, k).expect("a part");
                }
                let n = self.count[ty.at()] as usize;
                let mut x = self.get(from, lane).to_vec();
                if i.op == Op::CompositeExtract {
                    let x = x[at..at + n].to_vec();
                    self.set(v, lane, &x);
                } else {
                    x[at..at + n].copy_from_slice(self.get(i.args[0], lane));
                    self.set(v, lane, &x);
                }
            }
            Op::VectorShuffle => {
                let mut all = self.get(i.args[0], lane).to_vec();
                all.extend(self.get(i.args[1], lane));
                let x: Vec<Cell> = i
                    .lits
                    .iter()
                    .map(|&l| all.get(l as usize).copied().unwrap_or((0, false)))
                    .collect();
                self.set(v, lane, &x);
            }
            Op::VectorExtractDynamic => {
                let (k, d) = self.get(i.args[1], lane)[0];
                let all = self.get(i.args[0], lane);
                let x = all.get(k as usize).map_or((0, false), |x| (x.0, x.1 && d));
                self.set(v, lane, &[x]);
            }
            Op::UMulExtended | Op::SMulExtended => {
                let (a, b) = (self.get(i.args[0], lane)[0], self.get(i.args[1], lane)[0]);
                let p = if i.op == Op::UMulExtended {
                    u128::from(a.0) * u128::from(b.0)
                } else {
                    (i128::from(eval::sign_extend(a.0, 32))
                        * i128::from(eval::sign_extend(b.0, 32))) as u128
                };
                let d = a.1 && b.1;
                let x = [
                    (p as u64 & 0xffff_ffff, d),
                    ((p >> 32) as u64 & 0xffff_ffff, d),
                ];
                self.set(v, lane, &x);
            }
            Op::Dot => {
                let (a, b) = (self.get(i.args[0], lane), self.get(i.args[1], lane));
                let mut s = 0.0f32;
                for (a, b) in a.iter().zip(b) {
                    s += f32::from_bits(a.0 as u32) * f32::from_bits(b.0 as u32);
                }
                let d = a.iter().chain(b).all(|c| c.1);
                let s = if s.is_nan() { eval::NAN } else { s.to_bits() };
                self.set(v, lane, &[(u64::from(s), d)]);
            }
            Op::Any | Op::All => {
                let a = self.get(i.args[0], lane);
                let d = a.iter().all(|c| c.1);
                let x = if i.op == Op::Any {
                    a.iter().any(|c| c.0 != 0)
                } else {
                    a.iter().all(|c| c.0 != 0)
                };
                self.set(v, lane, &[(u64::from(x), d)]);
            }
            Op::DemoteToHelperInvocation => {
                self.event(lane, i.op, Vec::new());
                self.lanes[lane].demoted = true;
            }
            Op::ControlBarrier | Op::MemoryBarrier => {
                self.lanes[lane].views += 1;
                self.turn(lane);
                self.event(lane, i.op, Vec::new());
            }
            Op::EmitVertex | Op::EmitStreamVertex => self.outputs(lane, i.op),
            op if op.is_atomic() => {
                let (mut asked, h, d) = self.asked(v, lane);
                let n = self.lanes[lane].events.len() as u64;
                let real = self.real.get(&asked[0].0).copied();
                let made = if op == Op::AtomicStore {
                    asked[4].0
                } else if let Some(k) = real {
                    let at = (asked[1].0 / 4) as usize;
                    let old = self.setup.buffers[k].get(at).copied().unwrap_or(0);
                    self.set(v, lane, &[(u64::from(old), d)]);
                    let by = asked.get(4).map_or(0, |x| x.0 as u32);
                    u64::from(match op {
                        Op::AtomicIAdd => old.wrapping_add(by),
                        op => unimplemented!("{op:?} on a real buffer"),
                    })
                } else {
                    let x = self.answer(i.ty, mix(mix(h, n), u64::from(self.lanes[lane].id)), d);
                    self.set(v, lane, &x);
                    x[0].0 ^ 1
                };
                // What the word holds after it.
                let c = m.pointer(i.args[0]).expect("a pointer").0;
                let ty = if op == Op::AtomicStore {
                    m.type_of(i.args[3])
                } else {
                    i.ty
                };
                self.store(lane, c, asked[0].0, asked[1].0, ty, &[(made, d)]);
                asked.push((u64::from(op.code()), true));
                self.event(lane, op, asked);
            }
            op if op.is_ray_step() || op.is_ray_getter() => {
                let (asked, h, d) = self.asked(v, lane);
                let l = &mut self.lanes[lane];
                let (demoted, state) = (l.demoted, l.queries.entry(asked[0].0).or_insert(0));
                let mut answer = mix(h, *state);
                if op.is_ray_step() {
                    if !demoted || op != Op::RayInitialize {
                        *state = mix(*state, h);
                    }
                    if op == Op::RayInitialize {
                        *state = h & !7;
                    } else if op == Op::RayProceed {
                        // (a few candidates and then none)
                        let n = l.queries.get_mut(&asked[0].0).expect("just made");
                        *n = (*n & !7) | (l.epoch & 7);
                        answer = if answer % 3 == 0 { answer | 1 << 7 } else { 0 };
                    }
                }
                if op.has_result() {
                    let mut x = self.answer(i.ty, answer, d);
                    if op == Op::RayProceed {
                        x[0].0 = answer >> 7 & 1;
                    }
                    self.set(v, lane, &x);
                }
            }
            op if op.is_image_read() || matches!(op, Op::SampledImage) => {
                let (_, mut h, d) = self.asked(v, lane);
                if op == Op::ImageRead {
                    h = mix(h, mix(self.lanes[lane].epoch, self.lanes[lane].images));
                } else if op != Op::SampledImage {
                    h = mix(h, self.lanes[lane].views);
                }
                let x = self.answer(i.ty, h, d);
                self.set(v, lane, &x);
            }
            Op::ImageQuerySize
            | Op::ImageQuerySizeLod
            | Op::ImageQueryLevels
            | Op::ImageQuerySamples
            | Op::ArrayLength
            | Op::ConvertUToAccel => {
                let (_, h, d) = self.asked(v, lane);
                let x = self.answer(i.ty, h, d);
                self.set(v, lane, &x);
            }
            op if op.class() == Class::Effect || op == Op::ImageWrite => {
                let (asked, _, _) = self.asked(v, lane);
                self.event(lane, op, asked);
                if op == Op::ImageWrite {
                    // (later reads of read-write images may see it)
                    self.lanes[lane].images += 1;
                }
            }
            Op::Ext if glsl::is_interpolate(i.lits[0]) => {
                let (_, h, d) = self.asked(v, lane);
                let x = self.answer(i.ty, mix(h, u64::from(self.lanes[lane].id)), d);
                self.set(v, lane, &x);
            }
            Op::Ext if i.lits[0] == glsl::PACK_HALF => {
                let a = self.get(i.args[0], lane);
                let h = |k: usize| u64::from(eval::f32_to_half(f32::from_bits(a[k].0 as u32)));
                let x = [(h(0) | h(1) << 16, a[0].1 && a[1].1)];
                self.set(v, lane, &x);
            }
            Op::Ext if i.lits[0] == glsl::UNPACK_HALF => {
                let (a, d) = self.get(i.args[0], lane)[0];
                let h = |k: u32| {
                    u64::from(eval::half_to_f32((a >> (k * 16)) as u32 & 0xffff).to_bits())
                };
                let x = [(h(0), d), (h(1), d)];
                self.set(v, lane, &x);
            }
            _ => self.arithmetic(v, lane),
        }
    }

    /// Scalar arithmetic, component by component.
    fn arithmetic(&mut self, v: Value, lane: usize) {
        let m = self.m;
        let i = m.inst(v);
        let scalar = |t: TypeId| match *m.ty(t) {
            Type::Vector(e, _) => e,
            _ => t,
        };
        // (pointers and handles pass through copies and selects)
        let kind = |t: TypeId| {
            Kind::of(m, scalar(t)).unwrap_or(Kind::Int {
                bits: 64,
                signed: false,
            })
        };
        let first = if i.op == Op::Select { 1 } else { 0 };
        let (to, from) = (kind(i.ty), kind(m.type_of(i.args[first])));
        let args: Vec<&[Cell]> = i.args.iter().map(|&a| self.get(a, lane)).collect();
        let n = self.count[i.ty.at()] as usize;
        let mut out = Vec::with_capacity(n);
        if i.op == Op::Bitcast {
            // (between vectors of other counts: bits in order)
            let all: Vec<(u64, bool)> = args[0]
                .iter()
                .flat_map(|c| (0..from.bits() / 16).map(move |k| (c.0 >> (k * 16) & 0xffff, c.1)))
                .collect();
            for c in all.chunks((to.bits() / 16) as usize) {
                let x = c.iter().rev().fold(0, |x, h| x << 16 | h.0);
                out.push((x, c.iter().all(|h| h.1)));
            }
            self.set(v, lane, &out);
            return;
        }
        for k in 0..n {
            let a: Vec<Cell> = args
                .iter()
                .map(|a| if a.len() == 1 { a[0] } else { a[k] })
                .collect();
            let bits: Vec<u64> = a.iter().map(|c| c.0).collect();
            let x = eval::run(i.op, &i.lits, to, from, &bits)
                .unwrap_or_else(|| panic!("cannot run {}", super::print::inst(m, v)));
            // What does not depend on an undefined operand is defined.
            let d = match i.op {
                Op::Select => a[0].1 && a[if a[0].0 != 0 { 1 } else { 2 }].1,
                Op::LogicalAnd | Op::BitwiseAnd => {
                    a[0].1 && a[1].1 || a.iter().any(|c| c.1 && c.0 == 0)
                }
                Op::LogicalOr => a[0].1 && a[1].1 || a.iter().any(|c| c.1 && c.0 == 1),
                _ => a.iter().all(|c| c.1),
            };
            out.push((x, d));
        }
        self.set(v, lane, &out);
    }

    fn chain(&self, v: Value, lane: usize) -> Vec<Cell> {
        let m = self.m;
        let i = m.inst(v);
        let (c, mut ty) = m.pointer(i.args[0]).expect("a pointer");
        let mut x = self.get(i.args[0], lane).to_vec();
        for &a in &i.args[1..] {
            let (k, d) = self.get(a, lane)[0];
            let bits = m.int_bits(m.type_of(a)).unwrap_or(32);
            let k = eval::sign_extend(k, bits) as u64;
            let (next, step) = match m.ty(ty) {
                Type::Struct(f) => {
                    let at = (0..k as u32).fold(0, |at, j| {
                        self.offsets
                            .get(&(ty, j))
                            .copied()
                            .unwrap_or(at)
                            .wrapping_add(self.bytes[f[j as usize].at()])
                    });
                    let at = self.offsets.get(&(ty, k as u32)).copied().unwrap_or(at);
                    x[1].0 = x[1].0.wrapping_add(at);
                    ty = f[k as usize];
                    continue;
                }
                Type::Array(e, _) | Type::RuntimeArray(e) => {
                    let of_descriptors = c == class::UNIFORM_CONSTANT
                        || matches!(c, class::STORAGE_BUFFER | class::UNIFORM)
                            && !self.stride.contains_key(&ty);
                    if of_descriptors {
                        x[0] = (mix(x[0].0, k), x[0].1 && d);
                        ty = *e;
                        continue;
                    }
                    (
                        *e,
                        self.stride.get(&ty).copied().unwrap_or(self.bytes[e.at()]),
                    )
                }
                Type::Vector(e, _) | Type::Matrix(e, _) => (*e, self.bytes[e.at()]),
                _ => unreachable!("an index into a scalar"),
            };
            x[1] = (x[1].0.wrapping_add(k.wrapping_mul(step)), x[1].1 && d);
            ty = next;
        }
        x
    }

    /// A stage input: the built-in ones the passes know something about are as they should be.
    fn input(&self, ptr: Value, lane: usize, space: u64, at: u64, ty: TypeId) -> Vec<Cell> {
        let var = self.m.base(ptr);
        let builtin = self.m.decorations.iter().find_map(|d| {
            (d.target == Decl::Value(var) && d.kind == deco::BUILTIN).then(|| d.lits[0])
        });
        let id = self.lanes[lane].id;
        let k = (at / 4) as u32;
        let n = self.count[ty.at()];
        let all = |f: &dyn Fn(u32) -> u32| (0..n).map(|j| (u64::from(f(k + j)), true)).collect();
        let mask = |m: u32| move |j: u32| if j == 0 { m } else { 0 };
        let size_mask = eval::ones(self.setup.size) as u32;
        match builtin {
            // WorkgroupId, SubgroupSize, SubgroupLocalInvocationId, LocalInvocationIndex.
            Some(26) => all(&|j| (self.setup.seed >> (j * 4) & 7) as u32),
            Some(36) => all(&|_| self.setup.size),
            Some(41) => all(&|_| id),
            Some(29) => all(&|_| id),
            // SubgroupEqMask, GeMask, GtMask, LeMask, LtMask.
            Some(4416) => all(&mask(1 << id)),
            Some(4417) => all(&mask(size_mask & (u32::MAX << id))),
            Some(4418) => all(&mask(size_mask & (u32::MAX << id) & !(1 << id))),
            Some(4419) => all(&mask((1 << id) | ((1 << id) - 1))),
            Some(4420) => all(&mask((1 << id) - 1)),
            _ => self.load(lane, class::INPUT, true, space, at, ty),
        }
    }

    /// An instruction the invocations of `group` run together.
    fn wave(&mut self, v: Value, group: &[usize], turn: u64) {
        let m = self.m;
        let i = m.inst(v);
        let _ = turn;
        // (demoted ones take no part)
        let part: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&k| !self.lanes[k].demoted)
            .collect();
        let ids: Vec<u32> = part.iter().map(|&k| self.lanes[k].id).collect();
        let by_id = |id: u64| {
            part.iter()
                .copied()
                .find(|&k| u64::from(self.lanes[k].id) == id)
        };
        let ballot = |f: &dyn Fn(usize) -> bool| -> u64 {
            part.iter()
                .filter(|&&k| f(k))
                .fold(0, |m, &k| m | 1 << self.lanes[k].id)
        };
        let n = self.count[i.ty.at()] as usize;
        let mut made: Vec<(usize, Vec<Cell>)> = Vec::new();
        let undefined = vec![(0u64, false); n];
        // An operand's value in lane `k`, defined only if it is in every lane.
        let every = |a: Value| part.iter().all(|&k| self.get(a, k).iter().all(|c| c.1));
        for &k in group {
            let id = self.lanes[k].id;
            let a = |j: usize| self.get(i.args[j], k);
            let from = |k2: Option<usize>, j: usize, d: bool| match k2 {
                Some(k2) => {
                    let mut x = self.get(i.args[j], k2).to_vec();
                    x.iter_mut().for_each(|c| c.1 &= d);
                    x
                }
                None => undefined.clone(),
            };
            let one = |x: u64, d: bool| vec![(x, d)];
            let bits128 = |x: &[Cell]| x[0].0 | x[1].0 << 32;
            let all = |f: &dyn Fn(u32) -> bool, op: Op| self.reduce(v, &part, f, op);
            let first = ids.iter().min().copied();
            let x: Vec<Cell> = match i.op {
                Op::IsHelperInvocation => one(u64::from(self.lanes[k].demoted), true),
                Op::ImageQueryLod => {
                    let (_, h, d) = self.asked(v, k);
                    self.answer(i.ty, h, d)
                }
                op if !op.is_wave() => {
                    // Derivatives: the difference to the neighbour, and none without it.
                    let step = match op {
                        Op::DPdx | Op::DPdxFine | Op::DPdxCoarse => 1,
                        _ => 2,
                    };
                    let base = if matches!(op, Op::DPdxFine | Op::DPdyFine) {
                        id
                    } else {
                        id & !3
                    };
                    let other = |id: u32| {
                        group
                            .iter()
                            .copied()
                            .find(|&k| self.lanes[k].id == id)
                            .unwrap_or(k)
                    };
                    let (p, q) = (other(base & !step), other(base | step));
                    let (p, q) = (self.get(i.args[0], p), self.get(i.args[0], q));
                    p.iter()
                        .zip(q)
                        .map(|(p, q)| {
                            let d = f32::from_bits(q.0 as u32) - f32::from_bits(p.0 as u32);
                            let d = if d.is_nan() { eval::NAN } else { d.to_bits() };
                            (u64::from(d), p.1 && q.1)
                        })
                        .collect()
                }
                _ if self.lanes[k].demoted => undefined.clone(),
                Op::WaveElect => one(u64::from(Some(id) == first), true),
                Op::WaveAll => {
                    let any_false = part.iter().any(|&k| self.get(i.args[1], k)[0] == (0, true));
                    one(
                        u64::from(part.iter().all(|&k| self.get(i.args[1], k)[0].0 != 0)),
                        any_false || every(i.args[1]),
                    )
                }
                Op::WaveAny => {
                    let any_true = part.iter().any(|&k| self.get(i.args[1], k)[0] == (1, true));
                    one(
                        u64::from(part.iter().any(|&k| self.get(i.args[1], k)[0].0 != 0)),
                        any_true || every(i.args[1]),
                    )
                }
                Op::WaveAllEqual => {
                    let x = self.get(i.args[1], part[0]);
                    let same = part.iter().all(|&k| {
                        self.get(i.args[1], k)
                            .iter()
                            .zip(x)
                            .all(|(p, q)| p.0 == q.0)
                    });
                    one(u64::from(same), every(i.args[1]))
                }
                Op::WaveBroadcast | Op::WaveShuffle => {
                    let (want, d) = a(2)[0];
                    from(by_id(want), 1, d)
                }
                Op::WaveBroadcastFirst => from(part.first().copied(), 1, true),
                Op::WaveBallot => {
                    let x = ballot(&|k| self.get(i.args[1], k)[0].0 != 0);
                    let d = every(i.args[1]);
                    vec![(x & 0xffff_ffff, d), (x >> 32, d), (0, d), (0, d)]
                }
                Op::WaveInverseBallot => {
                    let x = a(1);
                    one(bits128(x) >> id & 1, x.iter().all(|c| c.1))
                }
                Op::WaveBallotBitExtract => {
                    let (x, (at, d)) = (a(1), a(2)[0]);
                    one(bits128(x) >> (at & 63) & 1, d && x.iter().all(|c| c.1))
                }
                Op::WaveBallotBitCount => {
                    let x = a(1);
                    let below = match i.lits[0] {
                        0 => eval::ones(self.setup.size),
                        1 => eval::ones(id + 1),
                        _ => eval::ones(id),
                    };
                    one(
                        u64::from((bits128(x) & below).count_ones()),
                        x.iter().all(|c| c.1),
                    )
                }
                Op::WaveBallotFindLsb | Op::WaveBallotFindMsb => {
                    let x = a(1);
                    let b = bits128(x);
                    let at = if i.op == Op::WaveBallotFindLsb {
                        b.trailing_zeros()
                    } else {
                        63u32.wrapping_sub(b.leading_zeros())
                    };
                    one(u64::from(at), b != 0 && x.iter().all(|c| c.1))
                }
                Op::WaveShuffleXor => from(by_id(u64::from(id) ^ a(2)[0].0), 1, a(2)[0].1),
                Op::WaveShuffleUp => {
                    from(by_id(u64::from(id).wrapping_sub(a(2)[0].0)), 1, a(2)[0].1)
                }
                Op::WaveShuffleDown => {
                    from(by_id(u64::from(id).wrapping_add(a(2)[0].0)), 1, a(2)[0].1)
                }
                Op::WaveQuadBroadcast => {
                    from(by_id(u64::from(id & !3) + (a(2)[0].0 & 3)), 1, a(2)[0].1)
                }
                Op::WaveQuadSwap => {
                    let how = [1, 2, 3][a(2)[0].0.min(2) as usize];
                    from(by_id(u64::from(id ^ how)), 1, a(2)[0].1)
                }
                op => {
                    // Reductions and scans.
                    let size = i.args.get(2).map(|&c| self.get(c, k)[0].0 as u32);
                    match (i.lits[0], size) {
                        (0, _) => all(&|_| true, op),
                        (1, _) => all(&|o| o <= id, op),
                        (2, _) => all(&|o| o < id, op),
                        (_, Some(size)) => all(&|o| o / size == id / size, op),
                        _ => unreachable!("a clustered reduction without a size"),
                    }
                }
            };
            made.push((k, x));
        }
        for (k, x) in made {
            self.set(v, k, &x);
        }
    }

    /// Operand 1 of the lanes `take` takes, put together by the scalar operation of `op`.
    fn reduce(&self, v: Value, part: &[usize], take: &dyn Fn(u32) -> bool, op: Op) -> Vec<Cell> {
        use Op::*;
        let m = self.m;
        let i = m.inst(v);
        let scalar = match *m.ty(i.ty) {
            Type::Vector(e, _) => e,
            _ => i.ty,
        };
        let kind = Kind::of(m, scalar).expect("a number");
        let mask = eval::ones(kind.bits());
        let ext = |n: u32| (Ext, n);
        let one = u64::from(1f32.to_bits());
        let inf = u64::from(f32::INFINITY.to_bits());
        let (step, start) = match op {
            WaveIAdd => ((IAdd, 0), 0),
            WaveFAdd => ((FAdd, 0), u64::from((-0.0f32).to_bits())),
            WaveIMul => ((IMul, 0), 1),
            WaveFMul => ((FMul, 0), one),
            WaveSMin => (ext(glsl::S_MIN), mask >> 1),
            WaveUMin => (ext(glsl::U_MIN), mask),
            WaveFMin => (ext(glsl::N_MIN), inf),
            WaveSMax => (ext(glsl::S_MAX), mask ^ mask >> 1),
            WaveUMax => (ext(glsl::U_MAX), 0),
            WaveFMax => (ext(glsl::N_MAX), inf | 0x8000_0000),
            WaveBitwiseAnd => ((BitwiseAnd, 0), mask),
            WaveBitwiseOr => ((BitwiseOr, 0), 0),
            _ => ((BitwiseXor, 0), 0),
        };
        let n = self.count[i.ty.at()] as usize;
        (0..n)
            .map(|j| {
                let mut acc = (start, true);
                for &k in part {
                    if take(self.lanes[k].id) {
                        let x = self.get(i.args[1], k)[j];
                        let r = eval::run(step.0, &[step.1], kind, kind, &[acc.0, x.0]);
                        acc = (r.expect("scalar arithmetic"), acc.1 && x.1);
                    }
                }
                acc
            })
            .collect()
    }
}

/// Whether `new` does what `old` does, on this run; `Err` tells the first difference.
pub fn same(old: &Module, new: &Module, setup: &Setup) -> Result<Outcome, String> {
    let (a, b) = (run(old, setup), run(new, setup));
    for (lane, (x, y)) in a.events.iter().zip(&b.events).enumerate() {
        let id = setup.lanes[lane];
        for (n, e) in x.iter().enumerate() {
            if e.op == Op::Undef {
                // (undefined from here on)
                break;
            }
            let Some(f) = y.get(n) else {
                if a.done && b.done {
                    return Err(format!("lane {id}: event {n} {e:x?} is missing"));
                }
                break;
            };
            let nan = |x: u64| x & 0x7fff_ffff > 0x7f80_0000 && x >> 32 == 0;
            let alike = e.op == f.op
                && e.with.len() == f.with.len()
                && e.with
                    .iter()
                    .zip(&f.with)
                    .all(|(p, q)| !p.1 || q.1 && (p.0 == q.0 || nan(p.0) && nan(q.0)));
            if !alike {
                return Err(format!("lane {id}: event {n} was {e:x?} and is {f:x?}"));
            }
        }
        if a.done && b.done && y.len() > x.len() && x.last().is_none_or(|e| e.op != Op::Undef) {
            return Err(format!(
                "lane {id}: event {} {:x?} is new",
                x.len(),
                y[x.len()]
            ));
        }
    }
    if a.done && !b.done && b.steps > a.steps * 2 {
        return Err(format!(
            "did not end after {} steps, not {}",
            b.steps, a.steps
        ));
    }
    Ok(a)
}
