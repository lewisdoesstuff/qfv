//! A second kind of made-up programs ([`super::random`] has the first), of what those lack: half
//! floats, 16- and 64-bit integers and float vectors in registers, images, derivatives, demotion,
//! barriers, workgroup, private and output memory, physical addresses and ray queries; and loops
//! left at the header, in the middle or at the end, by all lanes or one by one, with joins that
//! start undefined or true.
//!
//! `SSA_PROGRAMS` says which (a number of them, or `from..to`), `SSA_SIZE` how large. With
//! `SSA_PLAIN` they keep to what a compute shader may have, for the validation layer.

use super::build::{Build, OWN};
use super::interp::{Outcome, Setup, run as run_it, same as same_it};
use super::module::*;
use super::op::{Op, class, deco, glsl};
use super::random::{Rng, seeds};
use super::{Pass, Passes, passes, print, verify};

/// [`same_it`], but nothing is said where a branch of `old` hangs on an undefined value: the
/// other lanes then miss the lane that stopped there.
fn same(old: &Module, new: &Module, setup: &Setup) -> Result<Outcome, String> {
    let setup = &Setup {
        steps: 30_000,
        ..setup.clone()
    };
    let o = run_it(old, setup);
    // (nor where it writes who knows where)
    let lost = |e: &super::interp::Event| {
        e.op == Op::Undef
            || (e.op == Op::Store || e.op.is_atomic()) && !e.with[1].1
            || e.op == Op::ImageWrite && e.with.iter().any(|c| !c.1)
    };
    if o.events.iter().flatten().any(lost) || !o.done {
        return Ok(o);
    }
    same_it(old, new, setup)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum T {
    U,
    F,
    B,
    L,
    H, // u16
    G, // f16
    V2,
    V4F,
    V3F,
}
const REGS: [T; 15] = [
    T::U,
    T::U,
    T::U,
    T::F,
    T::F,
    T::F,
    T::B,
    T::B,
    T::L,
    T::H,
    T::G,
    T::V2,
    T::V4F,
    T::V3F,
    T::U,
];

struct Vars {
    private: Value,
    group: Value,
    push: Value,
    group_id: Value,
    size: Value,
    tex: Value,
    img: Value,
    samp: Value,
    sampled: TypeId,
    helper: Value,
    output: Value,
    query: Value,
}

struct G {
    b: Build,
    r: Rng,
    regs: Vec<Value>,
    mask: Value,
    left: usize,
    depth: usize,
    loops: usize,
    outs: u32,
    v: Vars,
    wild: bool,
    plain: bool,
}

pub fn program(seed: u64, size: usize) -> Module {
    let mut b = Build::new();
    let mut r = Rng::new(seed ^ 0xabc);
    let m = &mut b.m;
    let (u32, f32) = (m.u32(), m.f32());
    let deco = |m: &mut Module, target, member, kind, lits: &[u32]| {
        m.decorations.push(Decoration {
            target,
            member,
            kind,
            lits: lits.to_vec(),
        });
    };
    let var = |m: &mut Module, ty, c| {
        let p = m.intern(Type::Pointer(c, ty));
        let v = m.make(Op::Variable, p, &[], &[c]);
        m.declare(v);
        m.interface.push(v);
        v
    };
    let four = m.u32_const(4);
    let arr = m.declare_type(Type::Array(u32, four));
    let private = var(m, arr, class::PRIVATE);
    let group = var(m, arr, class::WORKGROUP);
    let blk = m.declare_type(Type::Struct(vec![u32, u32, f32, f32]));
    for k in 0..4 {
        deco(m, Decl::Type(blk), Some(k), 35, &[k * 4]);
    }
    deco(m, Decl::Type(blk), None, 2, &[]);
    let push = var(m, blk, class::PUSH_CONSTANT);
    let u3 = m.vector(u32, 3);
    let group_id = var(m, u3, class::INPUT);
    deco(m, Decl::Value(group_id), None, deco::BUILTIN, &[26]);
    let sz = var(m, u32, class::INPUT);
    deco(m, Decl::Value(sz), None, deco::BUILTIN, &[36]);
    let image = |m: &mut Module, usage| {
        m.intern(Type::Image {
            sampled: f32,
            dim: 1,
            depth: 0,
            arrayed: 0,
            ms: 0,
            usage,
            format: 0,
        })
    };
    let (ti, si) = (image(m, 1), image(m, 2));
    let sampler = m.intern(Type::Sampler);
    let sampled = m.intern(Type::SampledImage(ti));
    let tex = var(m, ti, class::UNIFORM_CONSTANT);
    let img = var(m, si, class::UNIFORM_CONSTANT);
    let samp = var(m, sampler, class::UNIFORM_CONSTANT);
    for (n, v) in [tex, img, samp].into_iter().enumerate() {
        deco(m, Decl::Value(v), None, 34, &[1]);
        deco(m, Decl::Value(v), None, 33, &[n as u32]);
    }
    let plain = std::env::var("SSA_PLAIN").is_ok();
    let helper = if plain {
        sz
    } else {
        let bt = m.bool();
        let helper = var(m, bt, class::INPUT);
        deco(m, Decl::Value(helper), None, deco::BUILTIN, &[23]);
        helper
    };
    if plain {
        // Int16, Float16, SubgroupBallot's builtins come with what is there
        m.header.capabilities.extend([22, 9]);
    }
    let output = if plain {
        private
    } else {
        var(m, arr, class::OUTPUT)
    };
    let rq = m.intern(Type::RayQuery);
    let query = b.local(rq);
    let v = Vars {
        output,
        query,
        private,
        group,
        push,
        group_id,
        size: sz,
        tex,
        img,
        samp,
        sampled,
        helper,
    };
    let mask = b.m.bool_const(true);
    let wild = r.one_in(2) && !plain;
    let mut g = G {
        b,
        r,
        regs: Vec::new(),
        mask,
        left: size,
        depth: 0,
        loops: 0,
        outs: 0,
        v,
        wild,
        plain,
    };
    // private memory starts written
    for k in 0..4 {
        let x = g.word(k);
        let kk = g.b.k(k);
        let p = g.chain(g.v.private, kk);
        g.b.effect(Op::Store, &[p, x]);
        let p = g.chain(g.v.output, kk);
        g.b.effect(Op::Store, &[p, x]);
    }
    if !g.plain {
        g.ray(0);
    }
    for k in 0..REGS.len() {
        let x = g.start(REGS[k], k as u32);
        g.regs.push(x);
    }
    while g.left > 0 {
        g.step();
    }
    for k in 0..REGS.len() {
        let x = g.regs[k];
        g.put(x, REGS[k]);
    }
    g.b.finish()
}

impl G {
    fn ty(&mut self, t: T) -> TypeId {
        let m = &mut self.b.m;
        let (u, f) = (m.u32(), m.f32());
        match t {
            T::U => u,
            T::F => f,
            T::B => m.bool(),
            T::L => m.u64(),
            T::H => m.intern(Type::Int {
                bits: 16,
                signed: false,
            }),
            T::G => m.intern(Type::Float(16)),
            T::V2 => m.vector(u, 2),
            T::V4F => m.vector(f, 4),
            T::V3F => m.vector(f, 3),
        }
    }
    fn word(&mut self, k: u32) -> Value {
        let k = self.b.k(k * 3 + 1);
        let at = self.b.int(Op::IAdd, &[k, self.b.lane]);
        self.b.read(at)
    }
    fn chain(&mut self, base: Value, at: Value) -> Value {
        let (c, t) = self.b.m.pointer(base).unwrap();
        let e = match *self.b.m.ty(t) {
            Type::Array(e, _) => e,
            Type::Struct(ref f) => f[self.b.m.int_value(at).unwrap() as usize],
            Type::Vector(e, _) => e,
            _ => unreachable!(),
        };
        let p = self.b.m.intern(Type::Pointer(c, e));
        self.b.op(Op::AccessChain, p, &[base, at], &[])
    }
    /// A `t` made of a word.
    fn of_word(&mut self, t: T, x: Value) -> Value {
        let ty = self.ty(t);
        let b = &mut self.b;
        match t {
            T::U => x,
            T::F => b.as_float(x),
            T::B => {
                let k = b.k(30);
                b.is(Op::ULessThan, &[x, k])
            }
            T::L => {
                let y = b.int(Op::Not, &[x]);
                let u2 = b.m.vector(b.u32, 2);
                let p = b.op(Op::CompositeConstruct, u2, &[x, y], &[]);
                b.op(Op::Bitcast, ty, &[p], &[])
            }
            T::H => b.op(Op::UConvert, ty, &[x], &[]),
            T::G => {
                let h = b.m.intern(Type::Int {
                    bits: 16,
                    signed: false,
                });
                let x = b.op(Op::UConvert, h, &[x], &[]);
                // (a number: no denormals)
                let (m, o) = (b.m.scalar(h, 0xb3ff), b.m.scalar(h, 0x2000));
                let x = b.op(Op::BitwiseAnd, h, &[x, m], &[]);
                let x = b.op(Op::BitwiseOr, h, &[x, o], &[]);
                b.op(Op::Bitcast, ty, &[x], &[])
            }
            T::V2 => {
                let y = b.int(Op::Not, &[x]);
                b.op(Op::CompositeConstruct, ty, &[x, y], &[])
            }
            T::V4F | T::V3F => {
                let f = b.as_float(x);
                let (one, n) = (b.kf(1.5), b.float(Op::FNegate, &[f]));
                let parts = [f, one, n, one];
                b.op(
                    Op::CompositeConstruct,
                    ty,
                    &parts[..if t == T::V4F { 4 } else { 3 }],
                    &[],
                )
            }
        }
    }
    fn start(&mut self, t: T, k: u32) -> Value {
        let x = self.word(k + 5);
        self.of_word(t, x)
    }
    /// Puts a register among the results.
    fn put(&mut self, x: Value, t: T) {
        let at = self.outs;
        self.outs += 1;
        let b = &mut self.b;
        let tidy = |b: &mut Build, f: Value| {
            let nan = b.is(Op::IsNan, &[f]);
            let i = b.as_int(f);
            let k = b.k(0x7fc0_0000);
            b.select(nan, k, i)
        };
        let words: Vec<Value> = match t {
            T::U => vec![x],
            T::F => vec![tidy(b, x)],
            T::B => {
                let (p, q) = (b.k(11), b.k(12));
                vec![b.select(x, p, q)]
            }
            T::L => {
                let u2 = b.m.vector(b.u32, 2);
                let p = b.op(Op::Bitcast, u2, &[x], &[]);
                (0..2)
                    .map(|k| b.op(Op::CompositeExtract, b.u32, &[p], &[k]))
                    .collect()
            }
            T::H => vec![b.op(Op::UConvert, b.u32, &[x], &[])],
            T::G => {
                let f = b.op(Op::FConvert, b.f32, &[x], &[]);
                vec![tidy(b, f)]
            }
            T::V2 => (0..2)
                .map(|k| b.op(Op::CompositeExtract, b.u32, &[x], &[k]))
                .collect(),
            T::V4F | T::V3F => (0..if t == T::V4F { 4 } else { 3 })
                .map(|k| {
                    let f = b.op(Op::CompositeExtract, b.f32, &[x], &[k]);
                    tidy(b, f)
                })
                .collect(),
        };
        for w in words {
            self.b.out(at % OWN, w);
        }
    }
    fn undef(&mut self, t: T) -> Value {
        let ty = self.ty(t);
        self.b.m.undef(ty)
    }

    // ---- operands ----
    fn reg(&mut self, t: T) -> Value {
        let all: Vec<usize> = (0..REGS.len()).filter(|&k| REGS[k] == t).collect();
        self.regs[all[self.r.below(all.len())]]
    }
    fn u(&mut self) -> Value {
        match self.r.below(12) {
            0..=2 => {
                let k = self.r.pick(&[
                    0,
                    1,
                    2,
                    3,
                    7,
                    15,
                    16,
                    24,
                    31,
                    0xff,
                    0xffff,
                    0xffff_0000,
                    0x8000_0000,
                    0x7fff_ffff,
                    !0,
                ]);
                self.b.k(k)
            }
            3 => {
                let f = self.reg(T::F);
                let nan = self.b.is(Op::IsNan, &[f]);
                let i = self.b.as_int(f);
                let z = self.b.k(5);
                self.b.select(nan, z, i)
            }
            4 => {
                let v = self.reg(T::V2);
                let k = self.r.below(2) as u32;
                self.b.op(Op::CompositeExtract, self.b.u32, &[v], &[k])
            }
            5 => {
                let l = self.reg(T::L);
                self.b.op(Op::UConvert, self.b.u32, &[l], &[])
            }
            6 => {
                let h = self.reg(T::H);
                let op = self.r.pick(&[Op::UConvert, Op::SConvert]);
                self.b.op(op, self.b.u32, &[h], &[])
            }
            7 => {
                // what all have alike
                match self.r.below(3) {
                    0 => {
                        let k = self.b.k(0);
                        let p = self.chain(self.v.push, k);
                        self.b.op(Op::Load, self.b.u32, &[p], &[])
                    }
                    1 => {
                        let k = self.b.k(0);
                        let p = self.chain(self.v.group_id, k);
                        self.b.op(Op::Load, self.b.u32, &[p], &[])
                    }
                    _ => {
                        let p = self.v.size;
                        self.b.op(Op::Load, self.b.u32, &[p], &[])
                    }
                }
            }
            _ => self.reg(T::U),
        }
    }
    fn f(&mut self) -> Value {
        match self.r.below(9) {
            0..=1 => {
                let k = self.r.pick(&[
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                    2.0,
                    0.5,
                    -3.0,
                    255.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ]);
                self.b.kf(k)
            }
            2 => {
                let u = self.u();
                self.b.as_float(u)
            }
            3 => {
                let v = self.reg(T::V4F);
                let k = self.r.below(4) as u32;
                self.b.op(Op::CompositeExtract, self.b.f32, &[v], &[k])
            }
            4 => {
                let v = self.reg(T::F);
                let n = self.r.below(3);
                match n {
                    0 => self.b.float(Op::FNegate, &[v]),
                    1 => self.b.ext(glsl::F_ABS, &[v]),
                    _ => {
                        let a = self.b.ext(glsl::F_ABS, &[v]);
                        self.b.float(Op::FNegate, &[a])
                    }
                }
            }
            _ => self.reg(T::F),
        }
    }
    fn c(&mut self) -> Value {
        match self.r.below(8) {
            0..=3 => self.reg(T::B),
            4 => self.mask,
            5 => {
                let (x, y) = (self.reg(T::B), self.reg(T::B));
                let op = self.r.pick(&[
                    Op::LogicalAnd,
                    Op::LogicalOr,
                    Op::LogicalEqual,
                    Op::LogicalNotEqual,
                ]);
                self.b.is(op, &[x, y])
            }
            6 => {
                let x = self.reg(T::B);
                self.b.is(Op::LogicalNot, &[x])
            }
            _ => self.compare(),
        }
    }
    fn compare(&mut self) -> Value {
        match self.r.below(5) {
            0..=1 => {
                let (x, y) = (self.u(), self.u());
                let op = self.r.pick(&[
                    Op::IEqual,
                    Op::INotEqual,
                    Op::ULessThan,
                    Op::UGreaterThan,
                    Op::ULessThanEqual,
                    Op::UGreaterThanEqual,
                    Op::SLessThan,
                    Op::SGreaterThan,
                    Op::SLessThanEqual,
                    Op::SGreaterThanEqual,
                ]);
                self.b.is(op, &[x, y])
            }
            2..=3 => {
                let (x, y) = (self.f(), self.f());
                let op = self.r.pick(&[
                    Op::FOrdEqual,
                    Op::FUnordEqual,
                    Op::FOrdNotEqual,
                    Op::FUnordNotEqual,
                    Op::FOrdLessThan,
                    Op::FUnordLessThan,
                    Op::FOrdGreaterThan,
                    Op::FUnordGreaterThan,
                    Op::FOrdLessThanEqual,
                    Op::FUnordLessThanEqual,
                    Op::FOrdGreaterThanEqual,
                    Op::FUnordGreaterThanEqual,
                ]);
                self.b.is(op, &[x, y])
            }
            _ => {
                let (x, y) = (self.reg(T::L), self.reg(T::L));
                let op = self.r.pick(&[
                    Op::IEqual,
                    Op::ULessThan,
                    Op::SLessThan,
                    Op::SGreaterThanEqual,
                ]);
                self.b.is(op, &[x, y])
            }
        }
    }

    // ---- writes ----
    fn write(&mut self, t: T, v: Value) {
        let all: Vec<usize> = (0..REGS.len()).filter(|&k| REGS[k] == t).collect();
        let k = all[self.r.below(all.len())];
        self.regs[k] = if self.b.m.bool_value(self.mask) == Some(true) || self.r.one_in(6) {
            v
        } else {
            self.b.select(self.mask, v, self.regs[k])
        };
    }

    fn step(&mut self) {
        self.left = self.left.saturating_sub(1);
        match self.r.below(34) {
            0..=5 => self.integer(),
            6..=10 => self.floating(),
            11..=12 => {
                let c = self.c();
                self.write(T::B, c);
            }
            13 => {
                let t = self.r.pick(&REGS);
                let (c, x, y) = (self.c(), self.reg(t), self.reg(t));
                let v = self.b.select(c, x, y);
                self.write(t, v);
            }
            14..=16 if self.depth < 5 => self.masked(),
            17..=20 if self.depth < 5 => self.branch(),
            21..=23 if self.depth < 4 && self.loops < 2 => self.turns(),
            24..=26 => self.memory(),
            27 => self.wave(),
            28..=29 => self.vector(),
            30 => self.wide(),
            31 => self.halves(),
            32 if !self.plain => match self.r.below(4) {
                0..=1 => self.image(),
                2 => {
                    let k = 1 + self.r.below(6);
                    self.ray(k)
                }
                _ => self.address(),
            },
            _ => {
                let t = self.r.pick(&REGS);
                let x = self.reg(t);
                self.write(t, x);
            }
        }
    }

    fn integer(&mut self) {
        let (x, y) = (self.u(), self.u());
        let b = &mut self.b;
        let v = match self.r.below(20) {
            0..=8 => {
                let op = self.r.pick(&[
                    Op::IAdd,
                    Op::ISub,
                    Op::IMul,
                    Op::BitwiseAnd,
                    Op::BitwiseOr,
                    Op::BitwiseXor,
                    Op::IAdd,
                    Op::BitwiseAnd,
                ]);
                b.int(op, &[x, y])
            }
            9..=11 => {
                let op = self.r.pick(&[
                    Op::ShiftLeftLogical,
                    Op::ShiftRightLogical,
                    Op::ShiftRightArithmetic,
                ]);
                let y = if self.r.one_in(2) {
                    b.k(self.r.below(32) as u32)
                } else {
                    let k = b.k(31);
                    b.int(Op::BitwiseAnd, &[y, k])
                };
                b.int(op, &[x, y])
            }
            12..=14 => {
                let at = self.r.below(33) as u32;
                let n = self.r.below(33 - at as usize) as u32;
                let (at, n) = (b.k(at), b.k(n));
                match self.r.below(3) {
                    0 => b.int(Op::BitFieldUExtract, &[x, at, n]),
                    1 => b.int(Op::BitFieldSExtract, &[x, at, n]),
                    _ => b.int(Op::BitFieldInsert, &[x, y, at, n]),
                }
            }
            15 => {
                let op = self
                    .r
                    .pick(&[Op::Not, Op::BitCount, Op::BitReverse, Op::SNegate]);
                b.int(op, &[x])
            }
            16 => {
                let n = self.r.pick(&[
                    glsl::FIND_I_LSB,
                    glsl::FIND_U_MSB,
                    glsl::FIND_S_MSB,
                    glsl::S_ABS,
                ]);
                b.ext(n, &[x])
            }
            17 => {
                let one = b.k(1);
                let y = b.int(Op::BitwiseOr, &[y, one]);
                let op = self.r.pick(&[Op::UDiv, Op::UMod]);
                b.int(op, &[x, y])
            }
            18 => {
                let u2 = b.m.vector(b.f32, 2);
                let p = b.op(Op::Ext, u2, &[x], &[glsl::UNPACK_HALF]);
                let q = b.op(Op::Ext, u2, &[y], &[glsl::UNPACK_HALF]);
                let zero = b.kf(0.0);
                let mut parts = Vec::new();
                for _ in 0..2 {
                    let k = self.r.below(2) as u32;
                    let from = self.r.pick(&[p, q]);
                    parts.push(if self.r.one_in(4) {
                        zero
                    } else {
                        b.op(Op::CompositeExtract, b.f32, &[from], &[k])
                    });
                }
                // (which NaN a half becomes is open)
                for p in &mut parts {
                    let nan = b.is(Op::IsNan, &[*p]);
                    *p = b.select(nan, zero, *p);
                }
                let v = b.op(Op::CompositeConstruct, u2, &parts, &[]);
                b.op(Op::Ext, b.u32, &[v], &[glsl::PACK_HALF])
            }
            _ => {
                let n = self
                    .r
                    .pick(&[glsl::U_MIN, glsl::U_MAX, glsl::S_MIN, glsl::S_MAX]);
                b.ext(n, &[x, y])
            }
        };
        self.write(T::U, v);
    }

    fn floating(&mut self) {
        let (x, y) = (self.f(), self.f());
        let v = match self.r.below(12) {
            0..=3 => {
                let op = self.r.pick(&[Op::FAdd, Op::FSub, Op::FMul, Op::FDiv]);
                self.b.float(op, &[x, y])
            }
            4 => {
                let z = self.f();
                self.b.ext(glsl::FMA, &[x, y, z])
            }
            5..=6 => {
                let n = self.r.pick(&[glsl::N_MIN, glsl::N_MAX]);
                self.b.ext(n, &[x, y])
            }
            7 => {
                let (lo, hi) = self.r.pick(&[
                    (0.0, 1.0),
                    (-0.0, 1.0),
                    (-1.0, 1.0),
                    (0.0, 0.0),
                    (-2.0, -0.0),
                ]);
                let (lo, hi) = (self.b.kf(lo), self.b.kf(hi));
                if self.r.one_in(2) {
                    self.b.ext(glsl::N_CLAMP, &[x, lo, hi])
                } else {
                    let a = self.b.ext(glsl::N_MAX, &[x, lo]);
                    self.b.ext(glsl::N_MIN, &[a, hi])
                }
            }
            8 => {
                let n = self.r.pick(&[
                    glsl::FLOOR,
                    glsl::CEIL,
                    glsl::TRUNC,
                    glsl::ROUND_EVEN,
                    glsl::FRACT,
                    glsl::SQRT,
                    glsl::EXP2,
                    glsl::F_SIGN,
                    glsl::F_ABS,
                ]);
                self.b.ext(n, &[x])
            }
            9 => {
                let u = self.u();
                let op = self.r.pick(&[Op::ConvertUToF, Op::ConvertSToF]);
                self.b.op(op, self.b.f32, &[u], &[])
            }
            10 => {
                // the multiply where nothing times anything is nothing
                let b = &mut self.b;
                let zero = b.kf(0.0);
                let p = b.float(Op::FMul, &[x, y]);
                let (cx, cy) = (
                    b.is(Op::FOrdEqual, &[x, zero]),
                    b.is(Op::FOrdEqual, &[y, zero]),
                );
                let c = b.is(Op::LogicalOr, &[cx, cy]);
                b.select(c, zero, p)
            }
            _ if self.plain => x,
            _ => {
                let op = self.r.pick(&[Op::DPdx, Op::DPdy, Op::DPdxFine]);
                self.b.float(op, &[x])
            }
        };
        self.write(T::F, v);
    }

    fn wave(&mut self) {
        let scope = self.b.k(3);
        let (x, c) = (self.u(), self.c());
        let b = &mut self.b;
        let u4 = b.m.vector(b.u32, 4);
        match self.r.below(8) {
            0 => {
                let v = b.op(Op::WaveBroadcastFirst, b.u32, &[scope, x], &[]);
                self.write(T::U, v);
            }
            1 => {
                let p = b.op(Op::WaveBallot, u4, &[scope, c], &[]);
                let k = self.r.below(2) as u32;
                let v = b.op(Op::CompositeExtract, b.u32, &[p], &[k]);
                self.write(T::U, v);
            }
            2 => {
                let p = b.op(Op::WaveBallot, u4, &[scope, c], &[]);
                let v = b.op(Op::WaveBallotBitCount, b.u32, &[scope, p], &[0]);
                self.write(T::U, v);
            }
            3..=4 => {
                let op = self.r.pick(&[
                    Op::WaveIAdd,
                    Op::WaveUMax,
                    Op::WaveUMin,
                    Op::WaveBitwiseOr,
                    Op::WaveBitwiseAnd,
                    Op::WaveBitwiseXor,
                ]);
                let how = self.r.pick(&[0, 0, 1, 2]);
                let v = b.op(op, b.u32, &[scope, x], &[how]);
                self.write(T::U, v);
            }
            5 => {
                let v = b.op(Op::WaveAllEqual, b.bool, &[scope, x], &[]);
                self.write(T::B, v);
            }
            6 if self.wild && self.r.one_in(3) => {
                // demote, under a condition
                b.choose(
                    c,
                    |b| {
                        b.effect(Op::DemoteToHelperInvocation, &[]);
                        vec![]
                    },
                    |_| vec![],
                );
                let v = if self.r.one_in(2) {
                    b.op(Op::IsHelperInvocation, b.bool, &[], &[])
                } else {
                    let p = self.v.helper;
                    b.op(Op::Load, b.bool, &[p], &[])
                };
                let _ = v;
            }
            _ => {
                let op = self.r.pick(&[Op::WaveAll, Op::WaveAny]);
                let v = b.op(op, b.bool, &[scope, c], &[]);
                self.write(T::B, v);
            }
        }
    }

    fn vector(&mut self) {
        match self.r.below(7) {
            0 => {
                let ty = self.ty(T::V4F);
                let (a, b) = (self.reg(T::V4F), self.reg(T::V4F));
                let lits: Vec<u32> = (0..4).map(|_| self.r.below(8) as u32).collect();
                let v = self.b.op(Op::VectorShuffle, ty, &[a, b], &lits);
                self.write(T::V4F, v);
            }
            1 => {
                let ty = self.ty(T::V4F);
                let (a, x) = (self.reg(T::V4F), self.f());
                let k = self.r.below(4) as u32;
                let v = self.b.op(Op::CompositeInsert, ty, &[x, a], &[k]);
                self.write(T::V4F, v);
            }
            2 => {
                // out of a smaller one and more
                let ty = self.ty(T::V4F);
                let (a, x) = (self.reg(T::V3F), self.f());
                let args = if self.r.one_in(2) { [a, x] } else { [x, a] };
                let v = self.b.op(Op::CompositeConstruct, ty, &args, &[]);
                self.write(T::V4F, v);
            }
            3 => {
                let (tv, n) = self.r.pick(&[(T::V4F, 4), (T::V3F, 3)]);
                let ty = self.ty(tv);
                let parts: Vec<Value> = (0..n)
                    .map(|k| {
                        let from = self.reg(T::V4F);
                        let from3 = self.reg(T::V3F);
                        if self.r.one_in(4) {
                            self.f()
                        } else if k < 3 && self.r.one_in(2) {
                            self.b.op(Op::CompositeExtract, self.b.f32, &[from3], &[k])
                        } else {
                            self.b.op(Op::CompositeExtract, self.b.f32, &[from], &[k])
                        }
                    })
                    .collect();
                let v = self.b.op(Op::CompositeConstruct, ty, &parts, &[]);
                self.write(tv, v);
            }
            4 => {
                let tv = self.r.pick(&[T::V4F, T::V3F]);
                let ty = self.ty(tv);
                let (a, b) = (self.reg(tv), self.reg(tv));
                let v = match self.r.below(4) {
                    0 => self.b.op(Op::FAdd, ty, &[a, b], &[]),
                    1 => self.b.op(Op::FMul, ty, &[a, b], &[]),
                    2 => self.b.op(Op::FNegate, ty, &[a], &[]),
                    _ => self.b.op(Op::Ext, ty, &[a, b], &[glsl::N_MAX]),
                };
                self.write(tv, v);
            }
            5 => {
                let ty = self.ty(T::V2);
                let (x, y) = (self.u(), self.u());
                let v = self.b.op(Op::CompositeConstruct, ty, &[x, y], &[]);
                self.write(T::V2, v);
            }
            _ => {
                let v = self.reg(T::V4F);
                let (k, m) = (self.u(), self.b.k(3));
                let k = self.b.int(Op::BitwiseAnd, &[k, m]);
                let x = self
                    .b
                    .op(Op::VectorExtractDynamic, self.b.f32, &[v, k], &[]);
                self.write(T::F, x);
            }
        }
    }

    fn wide(&mut self) {
        let ty = self.ty(T::L);
        let (x, y) = (self.reg(T::L), self.reg(T::L));
        let u = self.u();
        let b = &mut self.b;
        let v = match self.r.below(6) {
            0..=1 => {
                let op = self.r.pick(&[
                    Op::IAdd,
                    Op::ISub,
                    Op::IMul,
                    Op::BitwiseAnd,
                    Op::BitwiseOr,
                    Op::BitwiseXor,
                ]);
                b.op(op, ty, &[x, y], &[])
            }
            2..=3 => {
                let op = self.r.pick(&[
                    Op::ShiftLeftLogical,
                    Op::ShiftRightLogical,
                    Op::ShiftRightArithmetic,
                ]);
                let k = self.r.pick(&[0, 1, 16, 31, 32, 33, 48, 63]);
                let k = if self.r.one_in(2) {
                    b.m.scalar(ty, k)
                } else {
                    b.k(k as u32)
                };
                b.op(op, ty, &[x, k], &[])
            }
            4 => {
                let op = self.r.pick(&[Op::UConvert, Op::SConvert]);
                b.op(op, ty, &[u], &[])
            }
            _ => {
                let u2 = b.m.vector(b.u32, 2);
                let p = b.op(Op::CompositeConstruct, u2, &[u, u], &[]);
                b.op(Op::Bitcast, ty, &[p], &[])
            }
        };
        self.write(T::L, v);
    }

    fn halves(&mut self) {
        match self.r.below(5) {
            0..=1 => {
                let ty = self.ty(T::H);
                let (x, y) = (self.reg(T::H), self.reg(T::H));
                let k = self.r.pick(&[0u64, 1, 0xff, 0x8000, 0xffff]);
                let y = if self.r.one_in(2) {
                    self.b.m.scalar(ty, k)
                } else {
                    y
                };
                let op = self.r.pick(&[
                    Op::IAdd,
                    Op::ISub,
                    Op::IMul,
                    Op::BitwiseAnd,
                    Op::BitwiseOr,
                    Op::BitwiseXor,
                    Op::ShiftRightArithmetic,
                    Op::ShiftLeftLogical,
                ]);
                let y = if matches!(op, Op::ShiftRightArithmetic | Op::ShiftLeftLogical) {
                    self.b.k(self.r.below(16) as u32)
                } else {
                    y
                };
                let v = self.b.op(op, ty, &[x, y], &[]);
                self.write(T::H, v);
            }
            2 => {
                let ty = self.ty(T::H);
                let u = self.u();
                let v = self.b.op(Op::UConvert, ty, &[u], &[]);
                self.write(T::H, v);
            }
            3 => {
                let ty = self.ty(T::G);
                let (x, y) = (self.reg(T::G), self.reg(T::G));
                let op = self.r.pick(&[Op::FAdd, Op::FSub, Op::FMul]);
                let v = self.b.op(op, ty, &[x, y], &[]);
                self.write(T::G, v);
            }
            _ => {
                let g = self.reg(T::G);
                let v = self.b.op(Op::FConvert, self.b.f32, &[g], &[]);
                self.write(T::F, v);
            }
        }
    }

    fn image(&mut self) {
        let f4 = self.ty(T::V4F);
        let f2 = {
            let f = self.b.f32;
            self.b.m.vector(f, 2)
        };
        let u2 = self.ty(T::V2);
        let (x, y) = (self.reg(T::F), self.reg(T::F));
        let (i, j) = (self.reg(T::U), self.b.k(1));
        let b = &mut self.b;
        let (ti, st) = (
            b.m.pointer(self.v.tex).unwrap().1,
            b.m.pointer(self.v.samp).unwrap().1,
        );
        let si = b.m.pointer(self.v.img).unwrap().1;
        match self.r.below(5) {
            0..=1 => {
                let t = b.op(Op::Load, ti, &[self.v.tex], &[]);
                let s = b.op(Op::Load, st, &[self.v.samp], &[]);
                let s = b.op(Op::SampledImage, self.v.sampled, &[t, s], &[]);
                let at = b.op(Op::CompositeConstruct, f2, &[x, y], &[]);
                let v = if self.r.one_in(2) {
                    b.op(Op::ImageSampleImplicitLod, f4, &[s, at], &[])
                } else {
                    let l = b.kf(0.0);
                    b.op(Op::ImageSampleExplicitLod, f4, &[s, at, l], &[2])
                };
                self.write(T::V4F, v);
            }
            2..=3 => {
                let t = b.op(Op::Load, si, &[self.v.img], &[]);
                let at = b.op(Op::CompositeConstruct, u2, &[j, j], &[]);
                let v = b.op(Op::ImageRead, f4, &[t, at], &[]);
                self.write(T::V4F, v);
            }
            _ => {
                let v = self.reg(T::V4F);
                let mask = self.mask;
                let img = self.v.img;
                self.b.choose(
                    mask,
                    |b| {
                        let t = b.op(Op::Load, si, &[img], &[]);
                        let at = b.op(Op::CompositeConstruct, u2, &[i, j], &[]);
                        // (a NaN's bits are open)
                        let k = b.op(Op::CompositeExtract, b.f32, &[v], &[0]);
                        let n = b.is(Op::IsNan, &[k]);
                        let z = b.kf(0.0);
                        let k = b.select(n, z, k);
                        let w = b.op(Op::CompositeConstruct, f4, &[k, k, z, z], &[]);
                        b.effect(Op::ImageWrite, &[t, at, w]);
                        vec![]
                    },
                    |_| vec![],
                );
            }
        }
    }

    fn memory(&mut self) {
        let at = if self.r.one_in(2) {
            self.b.k(self.r.below(4) as u32)
        } else {
            let (x, m) = (self.u(), self.b.k(3));
            self.b.int(Op::BitwiseAnd, &[x, m])
        };
        match self.r.below(12) {
            0 => {
                let v = self.b.read(at);
                self.write(T::U, v);
            }
            1..=2 => {
                let v = self.b.load(at);
                self.write(T::U, v);
            }
            3..=5 => {
                let var = self.r.pick(&[self.v.private, self.v.output, self.v.group]);
                let p = self.chain(var, at);
                let v = self.b.op(Op::Load, self.b.u32, &[p], &[]);
                self.write(T::U, v);
            }
            6 if self.r.one_in(2) => {
                let (scope, order) = (self.b.k(2), self.b.k(0x148));
                self.b.effect(Op::MemoryBarrier, &[scope, order]);
            }
            7 => {
                let v = self.u();
                let p = self.b.own(at);
                let (scope, order) = (self.b.k(1), self.b.k(0));
                let op = self.r.pick(&[Op::AtomicIAdd, Op::AtomicUMax]);
                let old = self.b.op(op, self.b.u32, &[p, scope, order, v], &[]);
                self.write(T::U, old);
            }
            _ => {
                let v = self.u();
                let mask = self.mask;
                let how = self.r.below(3);
                let (private, group) =
                    (self.r.pick(&[self.v.private, self.v.output]), self.v.group);
                let ptr = match how {
                    0 => None,
                    1 => Some(self.chain(private, at)),
                    _ => Some(self.chain(group, at)),
                };
                if how == 1 && self.r.one_in(2) {
                    self.b.effect(Op::Store, &[ptr.unwrap(), v]);
                    return;
                }
                self.b.choose(
                    mask,
                    |b| {
                        match ptr {
                            Some(p) => b.effect(Op::Store, &[p, v]),
                            None => b.store(at, v),
                        }
                        vec![]
                    },
                    |_| vec![],
                );
            }
        }
    }

    fn address(&mut self) {
        let (u, k, x) = (self.u(), self.b.k(0x1c), self.u());
        let u64 = self.ty(T::L);
        let mask = self.mask;
        let p = {
            let u = self.b.u32;
            self.b.m.intern(Type::Pointer(class::PHYSICAL, u))
        };
        let b = &mut self.b;
        let at = b.int(Op::BitwiseAnd, &[u, k]);
        let at = b.op(Op::UConvert, u64, &[at], &[]);
        let ptr = b.op(Op::ConvertUToPtr, p, &[at], &[]);
        if self.r.one_in(3) {
            b.choose(
                mask,
                |b| {
                    let void = b.m.void();
                    b.op(Op::Store, void, &[ptr, x], &[2, 4]);
                    vec![]
                },
                |_| vec![],
            );
        } else {
            let v = b.op(Op::Load, b.u32, &[ptr], &[2, 4]);
            self.write(T::U, v);
        }
    }

    fn ray(&mut self, how: usize) {
        let q = self.v.query;
        match how {
            0 | 1 => {
                let u = self.b.lane;
                let u64 = self.ty(T::L);
                let f3 = self.ty(T::V3F);
                let accel = self.b.m.intern(Type::Accel);
                let x = if how == 0 {
                    self.b.kf(0.5)
                } else {
                    let u = self.u();
                    self.b.op(Op::ConvertUToF, self.b.f32, &[u], &[])
                };
                let b = &mut self.b;
                let at = b.op(Op::UConvert, u64, &[u], &[]);
                let a = b.op(Op::ConvertUToAccel, accel, &[at], &[]);
                let (fl, ma, z, far) = (b.k(0), b.k(0xff), b.kf(0.0), b.kf(100.0));
                let o = b.op(Op::CompositeConstruct, f3, &[x, x, z], &[]);
                b.effect(Op::RayInitialize, &[q, a, fl, ma, o, z, o, far]);
            }
            2..=3 => {
                let v = self.b.op(Op::RayProceed, self.b.bool, &[q], &[]);
                self.write(T::B, v);
            }
            4 => {
                let k = self.b.k(self.r.below(2) as u32);
                let v = self.b.op(Op::RayIntersectionType, self.b.u32, &[q, k], &[]);
                self.write(T::U, v);
            }
            5 => {
                let k = self.b.k(self.r.below(2) as u32);
                let v = self.b.op(Op::RayIntersectionT, self.b.f32, &[q, k], &[]);
                self.write(T::F, v);
            }
            _ => {
                let m = self.mask;
                self.b.choose(
                    m,
                    |b| {
                        b.effect(Op::RayConfirmIntersection, &[q]);
                        vec![]
                    },
                    |_| vec![],
                );
            }
        }
    }

    // ---- control flow ----
    fn some(&mut self) {
        for _ in 0..1 + self.r.below(6) {
            if self.left == 0 {
                break;
            }
            self.step();
        }
    }
    fn masked(&mut self) {
        let c = self.c();
        let old = self.mask;
        self.mask = if self.b.m.bool_value(old) == Some(true) {
            c
        } else {
            self.b.is(Op::LogicalAnd, &[old, c])
        };
        self.depth += 1;
        self.some();
        // the other side of it, sometimes
        if self.r.one_in(2) {
            let n = self.b.is(Op::LogicalNot, &[c]);
            self.mask = if self.b.m.bool_value(old) == Some(true) {
                n
            } else {
                self.b.is(Op::LogicalAnd, &[old, n])
            };
            self.some();
        }
        self.depth -= 1;
        self.mask = old;
    }
    fn inside(&mut self, f: impl FnOnce(&mut G)) -> Vec<Value> {
        let (regs, mask) = (self.regs.clone(), self.mask);
        self.depth += 1;
        f(self);
        self.depth -= 1;
        self.mask = mask;
        std::mem::replace(&mut self.regs, regs)
    }
    fn any(&mut self, c: Value) -> Value {
        let scope = self.b.k(3);
        let bool = self.b.bool;
        self.b.op(Op::WaveAny, bool, &[scope, c], &[])
    }
    fn branch(&mut self) {
        let c = self.c();
        let with_mask = self.r.one_in(2);
        let c = if with_mask {
            self.b.is(Op::LogicalAnd, &[self.mask, c])
        } else {
            c
        };
        let on = if self.r.one_in(3) { self.any(c) } else { c };
        let (a, b, merge) = (self.b.block(), self.b.block(), self.b.block());
        let two = self.r.one_in(2);
        let flip = self.r.one_in(2);
        let other = if two { b } else { merge };
        let term = if flip {
            Term::CondBranch {
                cond: on,
                yes: other,
                no: a,
            }
        } else {
            Term::CondBranch {
                cond: on,
                yes: a,
                no: other,
            }
        };
        self.b.end(Merge::Selection { merge, control: 0 }, term);
        self.b.enter(a);
        let x = self.inside(|g| {
            if with_mask && !flip {
                g.mask = c;
            }
            g.some()
        });
        self.b.go(merge);
        let y = if two {
            self.b.enter(b);
            let y = self.inside(G::some);
            self.b.go(merge);
            y
        } else {
            self.regs.clone()
        };
        self.b.enter(merge);
        // (the ways here in the order they were made)
        let first_a = two || flip && false;
        for k in 0..REGS.len() {
            let args = if first_a { [x[k], y[k]] } else { [y[k], x[k]] };
            if x[k] != y[k] {
                self.regs[k] = self.b.join(&args);
            }
        }
    }

    /// Loops: left at the header, in the middle or at the end; the lanes one by one (by a mask
    /// that goes round) or each by a branch of its own.
    fn turns(&mut self) {
        let turns = 1 + self.r.below(4) as u32;
        let by_mask = self.r.one_in(2);
        let shape = self.r.below(3);
        let (header, next, merge) = (self.b.block(), self.b.block(), self.b.block());
        let zero = self.b.k(0);
        self.b.go(header);
        self.b.enter(header);
        let count = self.b.join(&[zero]);
        let outer = self.mask;
        let start = if self.r.one_in(2) {
            self.b.m.bool_const(true)
        } else {
            outer
        };
        let going = self.b.join(&[start]);
        let was = self.regs.clone();
        let joins: Vec<Value> = (0..REGS.len())
            .map(|k| {
                let v = if REGS[k] != T::B && self.r.one_in(5) {
                    self.undef(REGS[k])
                } else {
                    was[k]
                };
                self.b.join(&[v])
            })
            .collect();
        // (the first register of bools also tells the first turn, sometimes)
        self.regs = joins.clone();
        let first = self.r.one_in(3).then(|| {
            let yes = self.b.m.bool_const(true);
            let j = self.b.join(&[yes]);
            self.regs[6] = j;
            j
        });
        if by_mask {
            self.mask = going;
        }
        self.loops += 1;
        self.depth += 1;
        let one = self.b.k(1);
        let last = self.b.k(turns);
        let mut ways: Vec<Vec<Value>> = Vec::new();
        let mut merged = false;
        let mut mask = if by_mask { going } else { outer };
        let more = self.b.int(Op::IAdd, &[count, one]);
        for part in 0..3 {
            // (no constructs in the header before its merge)
            if part > 0 || self.r.one_in(2) {
                if part == 0 {
                    for _ in 0..1 + self.r.below(4) {
                        match self.r.below(4) {
                            0 => self.integer(),
                            1 => self.floating(),
                            2 => {
                                let c = self.c();
                                self.write(T::B, c)
                            }
                            _ => self.wave_plain(),
                        }
                    }
                } else {
                    self.some();
                }
            }
            if part == shape || part < 2 && self.r.one_in(5) {
                // a way out
                let c = self.c();
                let under = self
                    .b
                    .is(Op::ULessThan, &[if part == 0 { count } else { more }, last]);
                let on = self.b.is(Op::LogicalAnd, &[c, under]);
                let cond = if by_mask {
                    let left = self.b.is(Op::LogicalAnd, &[mask, on]);
                    mask = left;
                    self.mask = left;
                    // (lanes that left keep going round with the others)
                    self.any(left)
                } else if part == shape {
                    on
                } else {
                    self.c()
                };
                let go = self.b.block();
                let m = if merged {
                    Merge::None
                } else {
                    Merge::Loop {
                        merge,
                        next,
                        control: 0,
                    }
                };
                merged = true;
                self.b.end(
                    m,
                    Term::CondBranch {
                        cond,
                        yes: go,
                        no: merge,
                    },
                );
                ways.push(self.regs.clone());
                self.b.enter(go);
            } else if part == 0 {
                let go = self.b.block();
                self.b.end(
                    Merge::Loop {
                        merge,
                        next,
                        control: 0,
                    },
                    Term::Branch(go),
                );
                merged = true;
                self.b.enter(go);
            }
        }
        // (every loop ends: the count, whatever the lanes say)
        let under = self.b.is(Op::ULessThan, &[more, last]);
        self.b.end(
            Merge::None,
            Term::CondBranch {
                cond: under,
                yes: next,
                no: merge,
            },
        );
        ways.push(self.regs.clone());
        self.b.enter(next);
        self.b.go(header);
        self.b.m.inst_mut(count).args.push(more);
        self.b.m.inst_mut(going).args.push(mask);
        if let Some(j) = first {
            let no = self.b.m.bool_const(false);
            self.b.m.inst_mut(j).args.push(no);
        }
        for (&j, &v) in joins.iter().zip(&self.regs) {
            self.b.m.inst_mut(j).args.push(v);
        }
        self.b.enter(merge);
        self.depth -= 1;
        self.loops -= 1;
        self.mask = outer;
        for k in 0..REGS.len() {
            let args: Vec<Value> = ways.iter().map(|w| w[k]).collect();
            self.regs[k] = self.b.join(&args);
        }
    }
    fn wave_plain(&mut self) {
        let scope = self.b.k(3);
        let x = self.u();
        let v = self
            .b
            .op(Op::WaveBroadcastFirst, self.b.u32, &[scope, x], &[]);
        self.write(T::U, v);
    }
}

fn wrong(seed: u64, size: usize, on: Passes) -> Option<String> {
    let old = program(seed, size);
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
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            passes::run(&mut new, on, true)
        }));
        match ran {
            Err(_) => {
                return Some(format!(
                    "program {seed} of {size}: PANIC\n{}",
                    print::program(&old)
                ));
            }
            Ok(Err(e)) => return both(e, &new),
            Ok(Ok(_)) => {}
        }
        for s in 0..4 {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                same(&old, &new, &Setup::new(s, wave))
            }));
            match r {
                Err(_) => return both(format!("input {s}: interpreter PANIC"), &new),
                Ok(Err(e)) => return both(format!("input {s}: {e}"), &new),
                Ok(Ok(_)) => {}
            }
        }
    }
    None
}

/// Programs of the second kind do the same after the passes; every other one after all but one of
/// them.
#[test]
fn wider_programs_keep_their_meaning() {
    let size = size(50);
    let range = seeds(60);
    let next = std::sync::atomic::AtomicU64::new(range.start);
    let found = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= range.end {
                        break;
                    }
                    let mut on = Passes::ALL;
                    if k % 2 == 1 {
                        on = on.without(Pass::ALL[(k / 2) as usize % 7]);
                    }
                    if let Some(e) = wrong(k, size, on) {
                        found.lock().unwrap().push((k, e));
                    }
                }
            });
        }
    });
    let mut found = found.into_inner().unwrap();
    found.sort();
    for (_, e) in &found {
        eprintln!("{}", e.lines().next().unwrap_or_default());
    }
    assert!(found.is_empty(), "{}", found[0].1);
}

fn size(default: usize) -> usize {
    std::env::var("SSA_SIZE").map_or(default, |s| s.parse().unwrap())
}

/// The smallest program that goes wrong, and the passes it takes.
#[test]
#[ignore = "a tool"]
fn smallest() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut best = None;
    let range = seeds(2000);
    'all: for size in 1..40 {
        for seed in range.clone() {
            if let Some(e) = wrong(seed, size, Passes::ALL) {
                best = Some((seed, size, e));
                break 'all;
            }
        }
    }
    let Some((seed, size, mut e)) = best else {
        eprintln!("nothing");
        return;
    };
    let mut on = Passes::ALL;
    for p in Pass::ALL {
        if let Some(f) = wrong(seed, size, on.without(p)) {
            (on, e) = (on.without(p), f);
        }
    }
    let left: Vec<_> = Pass::ALL.iter().filter(|&&p| on.has(p)).collect();
    eprintln!("with {left:?}: {e}");
}

/// Takes out what the failure does not need: instructions one by one, by putting an operand of
/// the same type or a constant in their place. Then prints it.
#[test]
#[ignore = "a tool"]
fn reduce() {
    std::panic::set_hook(Box::new(|_| {}));
    for seed in seeds(1) {
        let Some(size) = (1..=size(25)).find(|&n| wrong(seed, n, Passes::ALL).is_some()) else {
            eprintln!("{seed}: right");
            continue;
        };
        let mut old = program(seed, size);
        // (the wave size and input that show it)
        let first = std::cell::Cell::new(None::<(Option<u32>, u64)>);
        let bad = |m: &Module| -> Option<String> {
            if verify::verify(m).is_err() {
                return None;
            }
            for wave in [None, Some(32), Some(64)] {
                if first.get().is_some_and(|f| f.0 != wave) {
                    continue;
                }
                let mut new = m.clone();
                new.wave_size = wave;
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    passes::run(&mut new, Passes::ALL, false)
                        .and_then(|r| verify::verify(&new).map(|()| r))
                })) {
                    Err(_) => return Some("panic".into()),
                    Ok(Err(e)) => return Some(e),
                    Ok(Ok(_)) => {}
                }
                for s in 0..8 {
                    if first.get().is_some_and(|f| f.1 != s) {
                        continue;
                    }
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        same(m, &new, &Setup::new(s, wave))
                    })) {
                        Ok(Err(e)) => {
                            first.set(Some((wave, s)));
                            return Some(format!(
                                "wave {wave:?} input {s}: {e}\n{}",
                                print::program(&new)
                            ));
                        }
                        Ok(Ok(_)) => {}
                        Err(_) => return Some("interpreter panic".into()),
                    }
                }
            }
            None
        };
        assert!(bad(&old).is_some());
        loop {
            let mut again = false;
            // stores and other effects go
            let all: Vec<Value> = old.placed().collect();
            for &v in all.iter().rev() {
                let Place::Block(b) = old.inst(v).place else {
                    continue;
                };
                if !old.block(b).insts.contains(&v) && !old.block(b).phis.contains(&v) {
                    continue;
                }
                if !old.op(v).has_result() {
                    let mut m = old.clone();
                    m.block_mut(b).insts.retain(|&x| x != v);
                    m.inst_mut(v).place = Place::Nowhere;
                    passes::run(&mut m, Passes::NONE.with(Pass::Dead), false).unwrap();
                    if bad(&m).is_some() {
                        old = m;
                        again = true;
                    }
                    continue;
                }
                let ty = old.type_of(v);
                let mut to: Vec<Value> = old
                    .inst(v)
                    .args
                    .iter()
                    .copied()
                    .filter(|&a| old.type_of(a) == ty && a != v)
                    .collect();
                if old.scalar_bits(ty).is_some() || old.is_bool(ty) {
                    to.insert(0, old.scalar(ty, 0));
                    to.insert(1, old.scalar(ty, 1));
                }
                for x in to {
                    let mut m = old.clone();
                    for u in m.placed().collect::<Vec<_>>() {
                        for a in m.inst_mut(u).args.iter_mut() {
                            if *a == v {
                                *a = x;
                            }
                        }
                    }
                    for b in m.order.clone() {
                        if let Term::CondBranch { cond, .. } = &mut m.block_mut(b).term
                            && *cond == v
                        {
                            *cond = x;
                        }
                    }
                    m.block_mut(b).insts.retain(|&x| x != v);
                    m.block_mut(b).phis.retain(|&x| x != v);
                    m.inst_mut(v).place = Place::Nowhere;
                    passes::run(&mut m, Passes::NONE.with(Pass::Dead), false).unwrap();
                    if bad(&m).is_some() {
                        old = m;
                        again = true;
                        break;
                    }
                }
            }
            // what nothing reads
            let mut m = old.clone();
            passes::run(&mut m, Passes::NONE.with(Pass::Dead).with(Pass::Flow), true).unwrap();
            if m.size() < old.size() && bad(&m).is_some() {
                old = m;
                again = true;
            }
            if !again {
                break;
            }
        }
        eprintln!(
            "seed {seed}, {} insts:\n{}\n{}",
            old.size(),
            print::program(&old),
            bad(&old).unwrap()
        );
        let mut on = Passes::ALL;
        for p in Pass::ALL {
            let try_ = on.without(p);
            let mut new = old.clone();
            new.wave_size = Some(32);
            if passes::run(&mut new, try_, true).is_err()
                || (0..8).any(|s| same(&old, &new, &Setup::new(s, Some(32))).is_err())
            {
                on = try_;
            }
        }
        eprintln!(
            "passes: {:?}",
            Pass::ALL.iter().filter(|&&p| on.has(p)).collect::<Vec<_>>()
        );
    }
}

/// The validation layer finds nothing in what the passes make of programs it finds nothing in.
#[test]
#[ignore = "a tool"]
fn vk_gpu_wider_programs_are_valid() {
    assert!(std::env::var("SSA_PLAIN").is_ok());
    let kit = victory_vk::testkit::Kit::for_test().expect("a card");
    let (mut bad, mut skipped, mut n) = (0, 0, 0);
    for seed in seeds(200) {
        let old = program(seed, size(25));
        if let Err(e) = kit.validate_spirv_module(&super::write::write(&old)) {
            skipped += 1;
            if skipped < 4 {
                eprintln!(
                    "{seed} as it was: {}",
                    e.chars().take(600).collect::<String>()
                );
            }
            continue;
        }
        for on in Pass::ALL
            .into_iter()
            .map(|p| Passes::ALL.without(p))
            .chain([Passes::ALL])
        {
            let mut new = old.clone();
            new.wave_size = Some(32);
            passes::run(&mut new, on, false).unwrap();
            n += 1;
            if let Err(e) = kit.validate_spirv_module(&super::write::write(&new)) {
                bad += 1;
                if bad < 12 {
                    eprintln!("{seed} {on:?}: {}", e.chars().take(900).collect::<String>());
                }
            }
        }
    }
    eprintln!("{n} modules, {bad} bad, {skipped} programs skipped");
}
