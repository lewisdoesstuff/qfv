//! Made-up programs, for tests: what translated console code looks like, with everything in it
//! chosen by a seed.
//!
//! A program is a machine of a few 32-bit registers, some of them floats, and a lane mask. It
//! runs instructions that write a register under the mask (`mask ? new : old`), narrows the mask
//! by comparisons, branches on it, loops, keeps words in memory, and asks the subgroup; between
//! them stand the idioms the translation is full of (guarded multiplies, half-word moves, 64-bit
//! pairs, vectors taken apart and put together). At the end every register is written out.
//!
//! [`Kind::Card`] programs keep to what every card computes alike, so that a program and what
//! the passes made of it give the same bits on a real one: floats that are whole numbers small
//! enough for sums and products to be exact, whether or not the driver fuses them, and subgroup
//! operations only where all invocations are together. The sign of a zero is hidden there:
//! NVIDIA's compiler (595.99) minds it only so far (it makes a saturate of `min(max(x, -0), 1)`,
//! and some `y * (1 - x)` of `fma(x, -y, y)`), whatever `SignedZeroInfNanPreserve` says. The
//! interpreter does see it, in the programs of the other kind.

use super::build::{Build, OWN};
use super::module::*;
use super::op::{Op, glsl};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Anything the interpreter runs.
    Any,
    /// Only what has one right answer on a card.
    Card,
}

/// A small generator of numbers (SplitMix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d_4c95_7f2d)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
    pub fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

/// Integer registers, and float ones after them.
const INTS: usize = 5;
const FLOATS: usize = 4;
const REGS: usize = INTS + FLOATS;
/// The largest whole number a float register holds in a [`Kind::Card`] program.
const LARGEST: f32 = 1024.0;

struct Machine {
    b: Build,
    r: Rng,
    kind: Kind,
    /// All as integers: a float register holds a float's bits.
    regs: Vec<Value>,
    mask: Value,
    /// Bools made so far that can be read here.
    bools: Vec<Value>,
    /// Instructions left to make.
    left: usize,
    /// How deep in branches, and in loops.
    depth: usize,
    loops: usize,
    outs: u32,
    local: Value,
}

/// The program of `seed`, of about `size` instructions of the machine.
pub fn program(seed: u64, size: usize, kind: Kind) -> Module {
    let mut b = Build::new();
    let mut r = Rng::new(seed);
    let u32 = b.u32;
    let local = b.local(u32);
    let mut regs = Vec::new();
    for k in 0..REGS {
        let at = b.k(r.below(64) as u32 * 4 + k as u32);
        let at = b.int(Op::IAdd, &[at, b.lane]);
        let x = b.read(at);
        regs.push(if k < INTS {
            x
        } else if kind == Kind::Card {
            // A small whole number.
            let m = b.k(127);
            let x = b.int(Op::BitwiseAnd, &[x, m]);
            let x = b.op(Op::ConvertUToF, b.f32, &[x], &[]);
            let k = b.kf(63.0);
            let x = b.float(Op::FSub, &[x, k]);
            b.as_int(x)
        } else {
            x
        });
    }
    b.effect(Op::Store, &[local, regs[0]]);
    let mask = b.m.bool_const(true);
    let mut g = Machine {
        b,
        r,
        kind,
        regs,
        mask,
        bools: Vec::new(),
        left: size,
        depth: 0,
        loops: 0,
        outs: 0,
        local,
    };
    while g.left > 0 {
        g.step();
    }
    for k in 0..REGS {
        let v = if k < INTS {
            g.regs[k]
        } else {
            g.tidy(g.regs[k])
        };
        g.b.out(OWN - REGS as u32 + k as u32, v);
    }
    g.b.finish()
}

impl Machine {
    // ---- registers ----

    /// An integer: a register, or a number.
    fn int(&mut self) -> Value {
        if self.r.one_in(4) {
            let k = self.r.pick(&[
                0,
                1,
                2,
                3,
                4,
                7,
                8,
                15,
                16,
                31,
                32,
                0xff,
                0xffff,
                0x7fff_ffff,
                !0,
            ]);
            return self.b.k(k);
        }
        let k = self.r.below(REGS);
        if k < INTS {
            return self.regs[k];
        }
        self.tidy(self.regs[k])
    }

    fn float(&mut self) -> Value {
        if self.r.one_in(5) {
            let k = self.r.pick(&[0.0, -0.0, 1.0, -1.0, 2.0, 4.0, -3.0]);
            return self.b.kf(k);
        }
        let k = if self.kind == Kind::Any {
            self.r.below(REGS)
        } else {
            INTS + self.r.below(FLOATS)
        };
        let v = self.regs[k];
        let v = self.b.as_float(v);
        match self.r.below(6) {
            0 => self.b.float(Op::FNegate, &[v]),
            1 => self.b.ext(glsl::F_ABS, &[v]),
            _ => v,
        }
    }

    fn bool(&mut self) -> Value {
        if self.bools.is_empty() || self.r.one_in(3) {
            return self.compare();
        }
        // (the latest are the likeliest to be nested in each other)
        let n = self.bools.len();
        let k = n - 1 - self.r.below(n.min(6));
        self.bools[k]
    }

    /// Writes register `k` under the mask.
    fn write(&mut self, k: usize, v: Value) {
        let v = if self.b.m.bool_value(self.mask) == Some(true) {
            v
        } else {
            self.b.select(self.mask, v, self.regs[k])
        };
        self.regs[k] = v;
    }
    fn write_int(&mut self, v: Value) {
        let k = self.r.below(INTS);
        self.write(k, v);
    }
    /// Writes a float, brought back among those the card adds and multiplies exactly.
    fn write_float(&mut self, v: Value) {
        let v = if self.kind == Kind::Card {
            let (lo, hi) = (self.b.kf(-LARGEST), self.b.kf(LARGEST));
            self.b.ext(glsl::N_CLAMP, &[v, lo, hi])
        } else {
            v
        };
        let v = self.b.as_int(v);
        let k = INTS + self.r.below(FLOATS);
        self.write(k, v);
    }
    /// The bits of a float register, with one NaN for all: which one it is, nobody promises.
    /// For a card, with one zero as well.
    fn tidy(&mut self, v: Value) -> Value {
        let f = self.b.as_float(v);
        let v = if self.kind == Kind::Card {
            let zero = self.b.kf(0.0);
            let is = self.b.is(Op::FOrdEqual, &[f, zero]);
            let zero = self.b.k(0);
            self.b.select(is, zero, v)
        } else {
            v
        };
        let nan = self.b.is(Op::IsNan, &[f]);
        let one = self.b.k(0x7fc0_0000);
        self.b.select(nan, one, v)
    }

    // ---- instructions ----

    fn step(&mut self) {
        self.left = self.left.saturating_sub(1);
        match self.r.below(40) {
            0..=6 => self.integer(),
            7..=12 => self.arithmetic(),
            13..=15 => self.idiom(),
            16..=19 => {
                let c = self.compare();
                let c = if self.r.one_in(2) {
                    let d = self.bool();
                    let op = self
                        .r
                        .pick(&[Op::LogicalAnd, Op::LogicalOr, Op::LogicalNotEqual]);
                    self.b.is(op, &[c, d])
                } else {
                    c
                };
                self.bools.push(c);
            }
            20..=22 => {
                let (c, x, y) = (self.bool(), self.int(), self.int());
                let v = self.b.select(c, x, y);
                self.write_int(v);
            }
            23..=26 if self.depth < 5 => self.masked(),
            27..=30 if self.depth < 5 => self.branch(),
            31..=32 if self.depth < 4 && self.loops < 2 => self.turn(),
            33..=36 => self.memory(),
            37 => self.subgroup(),
            38 => self.vector(),
            _ => self.wide(),
        }
    }

    /// One register of a kind takes what another holds: round a loop, that is what it held the
    /// turn before.
    fn move_one(&mut self) {
        let (from, n) = if self.r.one_in(2) {
            (0, INTS)
        } else {
            (INTS, REGS - INTS)
        };
        let (to, k) = (self.r.below(n), self.r.below(n));
        self.regs[from + to] = self.regs[from + k];
    }

    fn integer(&mut self) {
        let (x, y) = (self.int(), self.int());
        let b = &mut self.b;
        let v = match self.r.below(20) {
            0..=9 => {
                let op = self.r.pick(&[
                    Op::IAdd,
                    Op::IAdd,
                    Op::ISub,
                    Op::IMul,
                    Op::BitwiseAnd,
                    Op::BitwiseAnd,
                    Op::BitwiseOr,
                    Op::BitwiseXor,
                ]);
                b.int(op, &[x, y])
            }
            10..=12 => {
                let op = self.r.pick(&[
                    Op::ShiftLeftLogical,
                    Op::ShiftRightLogical,
                    Op::ShiftRightArithmetic,
                ]);
                // (the console takes five bits of the count)
                let m = b.k(31);
                let y = b.int(Op::BitwiseAnd, &[y, m]);
                b.int(op, &[x, y])
            }
            13..=14 => {
                let at = self.r.below(32) as u32;
                let n = self.r.below(33 - at as usize) as u32;
                let (at, n) = (b.k(at), b.k(n));
                b.int(Op::BitFieldUExtract, &[x, at, n])
            }
            15..=16 => {
                let at = self.r.below(32) as u32;
                let n = self.r.below(33 - at as usize) as u32;
                let (at, n) = (b.k(at), b.k(n));
                b.int(Op::BitFieldInsert, &[x, y, at, n])
            }
            17 => b.int(Op::Not, &[x]),
            18 => b.int(Op::BitCount, &[x]),
            _ => {
                let n = self
                    .r
                    .pick(&[glsl::U_MIN, glsl::U_MAX, glsl::S_MIN, glsl::S_MAX]);
                b.ext(n, &[x, y])
            }
        };
        self.write_int(v);
    }

    fn arithmetic(&mut self) {
        let (x, y) = (self.float(), self.float());
        let v = match self.r.below(8) {
            0..=2 => {
                let op = self.r.pick(&[Op::FAdd, Op::FAdd, Op::FSub, Op::FMul]);
                self.b.float(op, &[x, y])
            }
            3 => {
                let z = self.float();
                self.b.ext(glsl::FMA, &[x, y, z])
            }
            4..=5 => {
                let n = self.r.pick(&[glsl::N_MIN, glsl::N_MAX]);
                self.b.ext(n, &[x, y])
            }
            6 => {
                let (lo, hi) = (self.b.kf(0.0), self.b.kf(1.0));
                self.b.ext(glsl::N_CLAMP, &[x, lo, hi])
            }
            _ if self.kind == Kind::Any && self.r.one_in(2) => {
                let n = self
                    .r
                    .pick(&[glsl::FLOOR, glsl::TRUNC, glsl::FRACT, glsl::SQRT]);
                self.b.ext(n, &[x])
            }
            _ => {
                let u = self.int();
                let m = self.b.k(0xff);
                let u = self.b.int(Op::BitwiseAnd, &[u, m]);
                self.b.op(Op::ConvertUToF, self.b.f32, &[u], &[])
            }
        };
        self.write_float(v);
    }

    /// What the translation writes over and over.
    fn idiom(&mut self) {
        let b = &mut self.b;
        match self.r.below(6) {
            // The multiply where nothing times anything is nothing.
            0 | 1 => {
                let (x, y) = (self.float(), self.float());
                let b = &mut self.b;
                let zero = b.kf(0.0);
                let p = b.float(Op::FMul, &[x, y]);
                let (cx, cy) = (
                    b.is(Op::FOrdEqual, &[x, zero]),
                    b.is(Op::FOrdEqual, &[y, zero]),
                );
                let c = b.is(Op::LogicalOr, &[cx, cy]);
                let v = b.select(c, zero, p);
                self.write_float(v);
            }
            // Half a register moved into half another.
            2 => {
                let (x, y) = (self.int(), self.int());
                let b = &mut self.b;
                let (low, up) = (b.k(0xffff), b.k(16));
                let x = b.int(Op::BitwiseAnd, &[x, low]);
                let y = b.int(Op::ShiftLeftLogical, &[y, up]);
                let v = b.int(Op::BitwiseOr, &[y, x]);
                self.write_int(v);
            }
            // The larger half, by a choice.
            3 => {
                let (x, y) = (self.int(), self.int());
                let b = &mut self.b;
                let c = b.is(Op::ULessThan, &[x, y]);
                let v = b.select(c, y, x);
                self.write_int(v);
            }
            // A bit of a mask, and back to a bool.
            4 => {
                let c = self.bool();
                let b = &mut self.b;
                let (one, zero) = (b.k(1), b.k(0));
                let v = b.select(c, one, zero);
                let d = b.is(Op::INotEqual, &[v, zero]);
                self.bools.push(d);
                self.write_int(v);
            }
            _ => {
                let ptr = self.local;
                let v = b.op(Op::Load, b.u32, &[ptr], &[]);
                let x = self.int();
                if self.r.one_in(2) {
                    self.b.effect(Op::Store, &[ptr, x]);
                }
                self.write_int(v);
            }
        }
    }

    fn compare(&mut self) -> Value {
        if self.r.one_in(2) {
            let (x, y) = (self.int(), self.int());
            let op = self.r.pick(&[
                Op::IEqual,
                Op::INotEqual,
                Op::ULessThan,
                Op::UGreaterThanEqual,
                Op::SLessThan,
                Op::SGreaterThan,
            ]);
            self.b.is(op, &[x, y])
        } else {
            let (x, y) = (self.float(), self.float());
            let op = self.r.pick(&[
                Op::FOrdEqual,
                Op::FUnordNotEqual,
                Op::FOrdLessThan,
                Op::FOrdGreaterThanEqual,
                Op::FUnordLessThan,
                Op::FOrdLessThanEqual,
            ]);
            self.b.is(op, &[x, y])
        }
    }

    /// A few instructions, at most those that are left.
    fn some(&mut self) {
        let n = 1 + self.r.below(6);
        for _ in 0..n {
            if self.left == 0 {
                break;
            }
            self.step();
        }
    }

    /// A narrower mask for a while.
    fn masked(&mut self) {
        let c = self.bool();
        let old = self.mask;
        self.mask = if self.b.m.bool_value(old) == Some(true) {
            c
        } else {
            self.b.is(Op::LogicalAnd, &[old, c])
        };
        self.depth += 1;
        self.some();
        self.depth -= 1;
        self.mask = old;
    }

    /// Runs `f` and gives the registers it leaves; what else it made is out of reach after.
    fn inside(&mut self, f: impl FnOnce(&mut Machine)) -> Vec<Value> {
        let (regs, bools, mask) = (self.regs.clone(), self.bools.len(), self.mask);
        self.depth += 1;
        f(self);
        self.depth -= 1;
        self.bools.truncate(bools);
        self.mask = mask;
        std::mem::replace(&mut self.regs, regs)
    }

    fn branch(&mut self) {
        // On the mask itself, on a condition with the mask left alone (as when a branch only
        // skips), or on both.
        let c = self.bool();
        let on_mask = self.r.one_in(2);
        let c = if on_mask {
            self.b.is(Op::LogicalAnd, &[self.mask, c])
        } else {
            c
        };
        let (a, b, merge) = (self.b.block(), self.b.block(), self.b.block());
        let two = self.r.one_in(2);
        self.b.end(
            Merge::Selection { merge, control: 0 },
            Term::CondBranch {
                cond: c,
                yes: a,
                no: if two { b } else { merge },
            },
        );
        self.b.enter(a);
        let x = self.inside(|g| {
            if on_mask {
                g.mask = c;
            }
            g.some();
        });
        self.b.go(merge);
        let y = if two {
            self.b.enter(b);
            let y = self.inside(Machine::some);
            self.b.go(merge);
            y
        } else {
            self.regs.clone()
        };
        self.b.enter(merge);
        for k in 0..REGS {
            // (in the order the ways here were made: the header's own first)
            let args = if two { [x[k], y[k]] } else { [y[k], x[k]] };
            if x[k] != y[k] {
                self.regs[k] = self.b.join(&args);
            }
        }
    }

    /// A loop of a few turns, that may also be left in the middle.
    fn turn(&mut self) {
        let turns = 1 + self.r.below(4) as u32;
        let (header, start, next, merge) = (
            self.b.block(),
            self.b.block(),
            self.b.block(),
            self.b.block(),
        );
        let zero = self.b.k(0);
        self.b.go(header);
        self.b.enter(header);
        let count = self.b.join(&[zero]);
        // (two turns, told apart by a bool: how the halves of a wave of 64 take theirs)
        let halves = self.r.one_in(3).then(|| {
            let no = self.b.m.bool_const(false);
            self.b.join(&[no])
        });
        let regs = self.regs.clone();
        let joins: Vec<Value> = regs.iter().map(|&v| self.b.join(&[v])).collect();
        self.regs = joins.clone();
        let bools = self.bools.len();
        // (some of the work in the header itself, as the translation has it)
        if self.r.one_in(2) {
            for _ in 0..1 + self.r.below(4) {
                match self.r.below(3) {
                    0 => self.integer(),
                    1 => self.arithmetic(),
                    _ => self.move_one(),
                }
            }
        }
        self.b.end(
            Merge::Loop {
                merge,
                next,
                control: 0,
            },
            Term::Branch(start),
        );
        self.b.enter(start);
        self.loops += 1;
        let outer = self.mask;
        let mut ways: Vec<Vec<Value>> = Vec::new();
        self.depth += 1;
        self.some();
        if self.r.one_in(2) {
            self.move_one();
        }
        if self.r.one_in(2) {
            let c = self.bool();
            let on = self.b.block();
            self.b.end(
                Merge::None,
                Term::CondBranch {
                    cond: c,
                    yes: merge,
                    no: on,
                },
            );
            ways.push(self.regs.clone());
            self.b.enter(on);
            self.some();
        }
        let (one, last) = (self.b.k(1), self.b.k(turns));
        let more = self.b.int(Op::IAdd, &[count, one]);
        let again = match halves {
            Some(second) => self.b.is(Op::LogicalNot, &[second]),
            None => self.b.is(Op::ULessThan, &[more, last]),
        };
        self.b.end(
            Merge::None,
            Term::CondBranch {
                cond: again,
                yes: next,
                no: merge,
            },
        );
        ways.push(self.regs.clone());
        self.b.enter(next);
        self.b.go(header);
        self.b.m.inst_mut(count).args.push(more);
        if let Some(second) = halves {
            let yes = self.b.m.bool_const(true);
            self.b.m.inst_mut(second).args.push(yes);
        }
        for (&j, &v) in joins.iter().zip(&self.regs) {
            self.b.m.inst_mut(j).args.push(v);
        }
        self.b.enter(merge);
        self.depth -= 1;
        self.loops -= 1;
        self.bools.truncate(bools);
        self.mask = outer;
        for k in 0..REGS {
            let args: Vec<Value> = ways.iter().map(|w| w[k]).collect();
            self.regs[k] = self.b.join(&args);
        }
    }

    fn memory(&mut self) {
        // (few words, so that they are met again)
        let at = if self.r.one_in(2) {
            self.b.k(self.r.below(4) as u32)
        } else {
            let (x, m) = (self.int(), self.b.k(3));
            self.b.int(Op::BitwiseAnd, &[x, m])
        };
        match self.r.below(8) {
            0..=1 => {
                let v = self.b.read(at);
                self.write_int(v);
            }
            2..=3 => {
                let v = self.b.load(at);
                self.write_int(v);
            }
            4 => {
                let v = self.int();
                // (a plain read after an atomic of the same word may find what the card had of
                // it before: cards get such words to themselves)
                let at = if self.kind == Kind::Card {
                    let k = self.b.k(4);
                    self.b.int(Op::IAdd, &[at, k])
                } else {
                    at
                };
                let p = self.b.own(at);
                let (scope, order) = (self.b.k(1), self.b.k(0));
                let old = self
                    .b
                    .op(Op::AtomicIAdd, self.b.u32, &[p, scope, order, v], &[]);
                self.write_int(old);
            }
            5 if self.depth == 0 => {
                let (scope, order) = (self.b.k(1), self.b.k(0x48));
                self.b.effect(Op::MemoryBarrier, &[scope, order]);
            }
            _ => {
                // Only where the mask is set.
                let v = self.int();
                let to_result = self.outs < OWN - REGS as u32 && self.r.one_in(2);
                let out = self.outs;
                if to_result {
                    self.outs += 1;
                }
                let mask = self.mask;
                self.b.choose(
                    mask,
                    |b| {
                        if to_result {
                            b.out(out, v);
                        } else {
                            b.store(at, v);
                        }
                        vec![]
                    },
                    |_| vec![],
                );
            }
        }
    }

    fn subgroup(&mut self) {
        if self.kind == Kind::Card && self.depth > 0 {
            return self.integer();
        }
        let scope = self.b.k(3);
        let x = self.int();
        let c = self.bool();
        let b = &mut self.b;
        let v = match self.r.below(7) {
            0 => b.op(Op::WaveBroadcastFirst, b.u32, &[scope, x], &[]),
            1 | 2 => {
                let u4 = b.m.vector(b.u32, 4);
                let ballot = b.op(Op::WaveBallot, u4, &[scope, c], &[]);
                b.op(Op::CompositeExtract, b.u32, &[ballot], &[0])
            }
            3 | 4 => {
                let op = self.r.pick(&[
                    Op::WaveIAdd,
                    Op::WaveUMax,
                    Op::WaveBitwiseOr,
                    Op::WaveBitwiseAnd,
                ]);
                b.op(op, b.u32, &[scope, x], &[0])
            }
            _ => {
                let op = self.r.pick(&[Op::WaveAll, Op::WaveAny]);
                let any = b.op(op, b.bool, &[scope, c], &[]);
                self.bools.push(any);
                return;
            }
        };
        self.write_int(v);
    }

    fn vector(&mut self) {
        let parts: Vec<Value> = (0..4).map(|_| self.int()).collect();
        let b = &mut self.b;
        let u4 = b.m.vector(b.u32, 4);
        let mut v = b.op(Op::CompositeConstruct, u4, &parts, &[]);
        for _ in 0..self.r.below(3) {
            let k = self.r.below(4) as u32;
            v = if self.r.one_in(2) {
                let x = parts[self.r.below(4)];
                b.op(Op::CompositeInsert, u4, &[x, v], &[k])
            } else {
                let lits: Vec<u32> = (0..4).map(|_| self.r.below(8) as u32).collect();
                b.op(Op::VectorShuffle, u4, &[v, v], &lits)
            };
        }
        let k = self.r.below(4) as u32;
        let x = b.op(Op::CompositeExtract, b.u32, &[v], &[k]);
        self.write_int(x);
    }

    /// A pair of registers as one number of 64 bits.
    fn wide(&mut self) {
        let (x, y, z) = (self.int(), self.int(), self.int());
        let b = &mut self.b;
        let (u2, u64) = (b.m.vector(b.u32, 2), b.m.u64());
        let pair = b.op(Op::CompositeConstruct, u2, &[x, y], &[]);
        let pair = b.op(Op::Bitcast, u64, &[pair], &[]);
        let z = b.op(Op::UConvert, u64, &[z], &[]);
        let r = match self.r.below(4) {
            0 => b.op(Op::IAdd, u64, &[pair, z], &[]),
            1 => {
                let k = self.r.below(64) as u64;
                let k = b.m.scalar(u64, k);
                let op = self.r.pick(&[Op::ShiftLeftLogical, Op::ShiftRightLogical]);
                b.op(op, u64, &[pair, k], &[])
            }
            2 => b.op(Op::BitwiseAnd, u64, &[pair, z], &[]),
            _ => {
                let c = b.is(Op::ULessThan, &[pair, z]);
                self.bools.push(c);
                return;
            }
        };
        let low = if self.r.one_in(2) {
            b.op(Op::UConvert, b.u32, &[r], &[])
        } else {
            let r = b.op(Op::Bitcast, u2, &[r], &[]);
            b.op(Op::CompositeExtract, b.u32, &[r], &[1])
        };
        self.write_int(low);
    }
}

/// Which programs: `SSA_PROGRAMS`, a number of them or `from..to`.
pub fn seeds(default: u64) -> std::ops::Range<u64> {
    let Ok(s) = std::env::var("SSA_PROGRAMS") else {
        return 0..default;
    };
    match s.split_once("..") {
        Some((a, b)) => a.parse().unwrap()..b.parse().unwrap(),
        None => 0..s.parse().unwrap(),
    }
}

mod tests {
    use super::super::interp::{Setup, same};
    use super::super::{Module, Pass, Passes, passes, print, read, verify, write};
    use super::*;

    /// What is wrong with what `on` makes of the program, if anything.
    fn wrong(seed: u64, size: usize, kind: Kind, on: Passes) -> Option<String> {
        let old = program(seed, size, kind);
        for wave in [None, Some(32), Some(64)] {
            let mut new = old.clone();
            new.wave_size = wave;
            let both = |e: String, new: &Module| {
                Some(format!(
                    "program {seed} of {size}, wave {wave:?}: {e}\nbefore:\n{}\nafter:\n{}",
                    print::program(&old),
                    print::program(new)
                ))
            };
            if let Err(e) = passes::run(&mut new, on, true) {
                return both(e, &new);
            }
            for s in 0..4 {
                match same(&old, &new, &Setup::new(s, wave)) {
                    Err(e) => return both(format!("input {s}: {e}"), &new),
                    Ok(r) if !r.done => return both("does not end".into(), &new),
                    Ok(_) => {}
                }
            }
            let words = write::write(&new);
            let again = crate::emit_spirv::tests::validate_spirv_structure(&words)
                .and_then(|()| read::read(&words))
                .and_then(|m| verify::verify(&m));
            if let Err(e) = again {
                return both(format!("written: {e}"), &new);
            }
        }
        None
    }

    fn one(seed: u64, size: usize, kind: Kind, on: Passes) {
        if let Some(e) = wrong(seed, size, kind, on) {
            panic!("{e}");
        }
    }

    /// For when a test here fails: the smallest program that does, and which passes it takes.
    #[test]
    #[ignore = "a tool"]
    fn smallest() {
        for size in 1..60 {
            for seed in seeds(400) {
                let Some(mut e) = wrong(seed, size, Kind::Any, Passes::ALL) else {
                    continue;
                };
                let mut on = Passes::ALL;
                for p in Pass::ALL {
                    if let Some(f) = wrong(seed, size, Kind::Any, on.without(p)) {
                        (on, e) = (on.without(p), f);
                    }
                }
                let left: Vec<_> = Pass::ALL.iter().filter(|&&p| on.has(p)).collect();
                panic!("with {left:?}: {e}");
            }
        }
    }

    /// All passes together, on small programs and large.
    #[test]
    fn made_up_programs_keep_their_meaning() {
        let n = if cfg!(debug_assertions) { 12 } else { 60 };
        for seed in seeds(n) {
            one(seed, 12, Kind::Any, Passes::ALL);
            one(seed, 60, Kind::Any, Passes::ALL);
        }
    }

    /// Each pass alone, and all but each.
    #[test]
    fn made_up_programs_keep_their_meaning_through_each_pass() {
        let n = if cfg!(debug_assertions) { 3 } else { 12 };
        for p in Pass::ALL {
            for seed in seeds(n) {
                one(seed, 40, Kind::Any, Passes::NONE.with(p));
                one(seed, 40, Kind::Any, Passes::ALL.without(p));
            }
        }
    }

    /// The passes find something to do in them, and a second run finds next to nothing.
    #[test]
    fn made_up_programs_shrink() {
        let (mut before, mut after, mut twice) = (0, 0, 0);
        for seed in 0..30 {
            let mut m: Module = program(seed, 60, Kind::Any);
            before += m.size();
            passes::run(&mut m, Passes::ALL, true).unwrap();
            after += m.size();
            passes::run(&mut m, Passes::ALL, true).unwrap();
            twice += m.size();
        }
        assert!(after * 100 < before * 85, "{before} -> {after}");
        assert!(twice * 100 >= after * 97, "{after} -> {twice}");
    }

    /// The comparison these tests stand on notices: one operation of a tidied program changed,
    /// or two operands swapped, and most such programs are told apart.
    #[test]
    fn a_wrong_operation_is_noticed() {
        let (mut tried, mut noticed) = (0, 0);
        for seed in 0..40 {
            let mut good = program(seed, 30, Kind::Any);
            passes::run(&mut good, Passes::ALL, true).unwrap();
            let mut r = Rng::new(seed);
            let all: Vec<Value> = good.placed().collect();
            for _ in 0..4 {
                let v = r.pick(&all);
                let mut bad = good.clone();
                let i = bad.inst_mut(v);
                match i.op {
                    Op::IAdd => i.op = Op::ISub,
                    Op::BitwiseAnd => i.op = Op::BitwiseOr,
                    Op::FAdd => i.op = Op::FMul,
                    Op::Select => (i.args[1], i.args[2]) = (i.args[2], i.args[1]),
                    Op::Phi if i.args.len() == 2 => {
                        (i.args[0], i.args[1]) = (i.args[1], i.args[0]);
                    }
                    Op::LogicalAnd => i.op = Op::LogicalOr,
                    op => match op.opposite() {
                        Some(o) => i.op = o,
                        None => continue,
                    },
                }
                if i.args.len() > 1 && i.args[i.args.len() - 1] == i.args[i.args.len() - 2]
                    || verify::verify(&bad).is_err()
                {
                    continue;
                }
                tried += 1;
                let differs = (0..8).any(|s| same(&good, &bad, &Setup::new(s, Some(32))).is_err());
                noticed += usize::from(differs);
            }
        }
        assert!(tried > 30, "{tried}");
        assert!(noticed * 10 >= tried * 7, "{noticed} of {tried}");
    }
}
