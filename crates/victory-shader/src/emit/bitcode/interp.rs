//! Tests: runs a finished module on one lane, for a differential check of
//! two translations of one program (`guards`: the trim off and on).
//!
//! LLVM's own instructions are computed exactly (integers, `f32`/`f64`
//! arithmetic, compares, casts, selects, phis, branches, shared memory).
//! Every `dx.op` call is a function of its arguments and the run's seed
//! (that is where the run's inputs come from); one that reads memory also of
//! the effects made so far, and one with an effect is recorded. Two
//! translations behave the same for that lane when their records are equal
//! for every seed. Wave and quad operations are functions of this lane's
//! arguments only: the check holds for them as far as no lane's argument
//! changes, which the trim never does (their operands never take a trimmed
//! value).

use std::cell::RefCell;
use std::collections::HashMap;

use super::opt::Effect;
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// One run: the effects in order (what, arguments) and how it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Run {
    pub effects: Vec<(String, Vec<u64>)>,
    pub ended: &'static str,
}

thread_local! {
    /// Seeds to run each module `clean_up` finishes on (none: not run).
    pub(crate) static SEEDS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    /// The runs of the last module finished.
    pub(crate) static LAST: RefCell<Vec<Run>> = const { RefCell::new(Vec::new()) };
    /// Floats as they are (for checks of float forms, `host_float`): FAbs,
    /// Saturate, FMax, FMin and FMad are computed (FMax/FMin order -0 below
    /// +0, as the card does, and give the other operand for one NaN), and
    /// every other call that gives an f32 gives one of [`EDGES`] for most
    /// seeds, so that zeros of both signs, infinities and NaN meet.
    pub(crate) static FLOATS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The inputs [`FLOATS`] draws from (and, for the rest, a hash's bits).
const EDGES: [f32; 12] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -3.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    1e-30,
    -1e-30,
    3e38,
];

/// [`FLOATS`]: `dx.op` float call `name` with arguments `a` (the opcode
/// first), computed where it is one of the modelled ones.
fn float_op(name: &str, a: &[u64]) -> Option<u64> {
    let f = |i: usize| f32::from_bits(a[i] as u32);
    let bits = |x: f32| Some(u64::from(x.to_bits()));
    let max_min = |x: f32, y: f32, max: bool| {
        if x.is_nan() {
            return y;
        }
        if y.is_nan() {
            return x;
        }
        if x == 0.0 && y == 0.0 {
            let (sx, sy) = (x.is_sign_negative(), y.is_sign_negative());
            return if max == (sx && !sy) { y } else { x };
        }
        if (x > y) == max { x } else { y }
    };
    match (name, a.first().copied()?) {
        (n, 6) if n.starts_with("dx.op.unary.f32") => {
            bits(f32::from_bits(a[1] as u32 & 0x7FFF_FFFF))
        }
        (n, 7) if n.starts_with("dx.op.unary.f32") => {
            let x = f(1);
            bits(if x.is_nan() {
                0.0
            } else {
                x.clamp(0.0, 1.0) + 0.0
            })
        }
        (n, 35) if n.starts_with("dx.op.binary.f32") => bits(max_min(f(1), f(2), true)),
        (n, 36) if n.starts_with("dx.op.binary.f32") => bits(max_min(f(1), f(2), false)),
        (n, 46) if n.starts_with("dx.op.tertiary.f32") => bits(f(1) * f(2) + f(3)),
        _ => None,
    }
}

/// Called by `Shader::clean_up`: runs the module on [`SEEDS`] into [`LAST`].
pub(crate) fn capture(m: &Module) {
    let seeds = SEEDS.with(|s| s.borrow().clone());
    if seeds.is_empty() {
        return;
    }
    let runs = seeds.iter().map(|&s| run(m, s, 20_000_000)).collect();
    LAST.with(|l| *l.borrow_mut() = runs);
}

fn mix(mut h: u64, x: u64) -> u64 {
    h ^= x
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

fn mix_str(h: u64, s: &str) -> u64 {
    s.bytes().fold(h, |h, b| mix(h, u64::from(b)))
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && bits > 0 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Int(u32),
    F32,
    F64,
    Other,
}

/// Runs `m` with `seed` for at most `steps` instructions.
pub(crate) fn run(m: &Module, seed: u64, steps: u64) -> Run {
    let kind = |ty: super::Ty| match m.types[ty.0 as usize] {
        TypeDef::Int(b) => Kind::Int(b),
        TypeDef::Float => Kind::F32,
        TypeDef::Double => Kind::F64,
        _ => Kind::Other,
    };
    let effects_of = m.effects();
    let mut vals: Vec<u64> = vec![0; m.insts.len()];
    let mut memory: HashMap<u64, u64> = HashMap::new();
    let mut out = Run {
        effects: Vec::new(),
        ended: "ret",
    };
    let mut epoch = mix(seed, 1);
    // An aggregate by its parts' values, not their places in the constant
    // table (which move when a translation makes other constants first).
    fn konst_of(m: &Module, kind: &dyn Fn(super::Ty) -> Kind, c: u32) -> u64 {
        let (ty, k) = &m.consts[c as usize];
        match (k, kind(*ty)) {
            (Const::Int(x), Kind::Int(b)) => *x as u64 & mask(b),
            (Const::Int(x), _) => *x as u64,
            (Const::Float(bits), Kind::F64) => f64::from(f32::from_bits(*bits)).to_bits(),
            (Const::Float(bits), _) => u64::from(*bits),
            (Const::Undef, _) => 0,
            (Const::Aggregate(parts), _) => parts
                .iter()
                .fold(mix(0, 7), |h, &p| mix(h, konst_of(m, kind, p))),
        }
    }
    let konst = |c: u32| -> u64 { konst_of(m, &kind, c) };
    let eval = |vals: &[u64], v: V| -> u64 {
        match v {
            V::Inst(i) => vals[i as usize],
            V::Const(c) => konst(c),
            V::Global(g) => mix(0x6106, u64::from(g)),
            V::Func(f) => mix(0xf0, u64::from(f)),
        }
    };
    let (mut b, mut from) = (0usize, usize::MAX);
    let mut left = steps;
    loop {
        let blk = &m.blocks[b];
        let joined: Vec<(u32, u64)> = blk
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(inc) = &m.insts[p as usize].op else {
                    unreachable!()
                };
                let v = inc
                    .iter()
                    .find(|x| x.1 == from)
                    .map_or(0, |x| eval(&vals, x.0));
                (p, v)
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = x;
        }
        for &i in &blk.body {
            if left == 0 {
                out.ended = "steps";
                return out;
            }
            left -= 1;
            let inst = &m.insts[i as usize];
            let k = kind(inst.ty);
            let r = match &inst.op {
                Op::Bin(op, x, y) => {
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    match k {
                        Kind::Int(bits) => {
                            let sh = |y: u64| (y & 63) as u32;
                            let r = match op {
                                Bin::Add => x.wrapping_add(y),
                                Bin::Sub => x.wrapping_sub(y),
                                Bin::Mul => x.wrapping_mul(y),
                                Bin::UDiv => x.checked_div(y).unwrap_or(0),
                                Bin::SDiv => {
                                    let (a, c) = (signed(bits, x), signed(bits, y));
                                    if c == 0 { 0 } else { a.wrapping_div(c) as u64 }
                                }
                                Bin::URem => x.checked_rem(y).unwrap_or(0),
                                Bin::Shl => x.wrapping_shl(sh(y)),
                                Bin::LShr => x.wrapping_shr(sh(y)),
                                Bin::AShr => signed(bits, x).wrapping_shr(sh(y)) as u64,
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                            };
                            r & mask(bits)
                        }
                        Kind::F32 => {
                            let (a, c) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                            let r = match op {
                                Bin::Add => a + c,
                                Bin::Sub => a - c,
                                Bin::Mul => a * c,
                                Bin::SDiv | Bin::UDiv => a / c,
                                _ => a % c,
                            };
                            u64::from(r.to_bits())
                        }
                        Kind::F64 => {
                            let (a, c) = (f64::from_bits(x), f64::from_bits(y));
                            let r = match op {
                                Bin::Add => a + c,
                                Bin::Sub => a - c,
                                Bin::Mul => a * c,
                                Bin::SDiv | Bin::UDiv => a / c,
                                _ => a % c,
                            };
                            r.to_bits()
                        }
                        Kind::Other => mix(mix(*op as u64, x), y),
                    }
                }
                Op::Cmp(p, x, y) => {
                    let ok = kind(m.type_of(*x));
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    let holds = match ok {
                        Kind::Int(bits) => {
                            let (sx, sy) = (signed(bits, x), signed(bits, y));
                            match *p {
                                pred::EQ => x == y,
                                pred::NE => x != y,
                                pred::IUGT => x > y,
                                pred::IUGE => x >= y,
                                pred::IULT => x < y,
                                pred::IULE => x <= y,
                                pred::SGT => sx > sy,
                                pred::SGE => sx >= sy,
                                pred::SLT => sx < sy,
                                _ => sx <= sy,
                            }
                        }
                        _ => {
                            let (a, c) = if ok == Kind::F64 {
                                (f64::from_bits(x), f64::from_bits(y))
                            } else {
                                (
                                    f64::from(f32::from_bits(x as u32)),
                                    f64::from(f32::from_bits(y as u32)),
                                )
                            };
                            if a.is_nan() || c.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && a == c)
                                    || (p & 2 != 0 && a > c)
                                    || (p & 4 != 0 && a < c)
                            }
                        }
                    };
                    u64::from(holds)
                }
                Op::Select(c, t, f) => {
                    if eval(&vals, *c) & 1 != 0 {
                        eval(&vals, *t)
                    } else {
                        eval(&vals, *f)
                    }
                }
                Op::Cast(op, x) => {
                    let fk = kind(m.type_of(*x));
                    let x = eval(&vals, *x);
                    let as_f64 = |x: u64| match fk {
                        Kind::F64 => f64::from_bits(x),
                        _ => f64::from(f32::from_bits(x as u32)),
                    };
                    let to_float = |v: f64| match k {
                        Kind::F64 => v.to_bits(),
                        _ => u64::from((v as f32).to_bits()),
                    };
                    let (fb, tb) = (
                        if let Kind::Int(b) = fk { b } else { 64 },
                        if let Kind::Int(b) = k { b } else { 64 },
                    );
                    match op {
                        Cast::Bitcast => x,
                        Cast::Trunc => x & mask(tb),
                        Cast::ZExt => x & mask(fb),
                        Cast::SExt => signed(fb, x) as u64 & mask(tb),
                        Cast::FpToUi => (as_f64(x) as u64) & mask(tb),
                        Cast::FpToSi => (as_f64(x) as i64) as u64 & mask(tb),
                        Cast::UiToFp => to_float((x & mask(fb)) as f64),
                        Cast::SiToFp => to_float(signed(fb, x) as f64),
                    }
                }
                Op::Extract(a, idx) => {
                    let a = eval(&vals, *a);
                    match memory.get(&mix(0xa66, a)) {
                        // A compare-exchange's pair: (old, equal).
                        Some(&old) if *idx == 0 => old,
                        Some(_) => memory.get(&mix(0xa67, a)).copied().unwrap_or(0),
                        // A field of a load's or sample's result: an input.
                        None if FLOATS.get() && k == Kind::F32 => {
                            let h = mix(a, u64::from(*idx));
                            if h >> 61 != 0 {
                                u64::from(EDGES[(h >> 32) as usize % EDGES.len()].to_bits())
                            } else {
                                h & 0xFFFF_FFFF
                            }
                        }
                        None => mix(a, u64::from(*idx)),
                    }
                }
                Op::Call(f, args) => {
                    let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                    let func = &m.funcs[*f as usize];
                    let mut h = mix_str(seed, &func.name);
                    for &x in &a {
                        h = mix(h, x);
                    }
                    let floats = FLOATS.get() && k == Kind::F32;
                    if floats && let Some(x) = float_op(&func.name, &a) {
                        x
                    } else if floats && effects_of[*f as usize] != Effect::Writes {
                        let h = if effects_of[*f as usize] == Effect::Reads {
                            mix(h, epoch)
                        } else {
                            h
                        };
                        if h >> 61 != 0 {
                            u64::from(EDGES[(h >> 32) as usize % EDGES.len()].to_bits())
                        } else {
                            h & 0xFFFF_FFFF
                        }
                    } else {
                        match effects_of[*f as usize] {
                            Effect::Pure | Effect::Lanes => h,
                            Effect::Reads => mix(h, epoch),
                            Effect::Writes => {
                                out.effects.push((func.name.clone(), a));
                                epoch = mix(epoch, h);
                                mix(h, epoch)
                            }
                        }
                    }
                }
                Op::Gep(_, p, idx) => {
                    let mut h = mix(0x6e9, eval(&vals, *p));
                    for &v in idx {
                        h = mix(h, eval(&vals, v));
                    }
                    h
                }
                Op::Load(p) => {
                    let p = eval(&vals, *p);
                    memory
                        .get(&p)
                        .copied()
                        .unwrap_or_else(|| mix(mix(seed, 0x10ad), p))
                }
                Op::Store(p, v) => {
                    let (p, v) = (eval(&vals, *p), eval(&vals, *v));
                    memory.insert(p, v);
                    out.effects.push(("store".into(), vec![p, v]));
                    epoch = mix(mix(epoch, p), v);
                    0
                }
                Op::AtomicRmw(op, p, v) => {
                    let (p, v) = (eval(&vals, *p), eval(&vals, *v));
                    let old = memory
                        .get(&p)
                        .copied()
                        .unwrap_or_else(|| mix(mix(seed, 0x10ad), p));
                    let new = mix(mix(*op as u64, old), v);
                    memory.insert(p, new);
                    out.effects.push(("atomic".into(), vec![*op as u64, p, v]));
                    epoch = mix(epoch, new);
                    old
                }
                Op::CmpXchg(p, e, n) => {
                    let (p, e, n) = (eval(&vals, *p), eval(&vals, *e), eval(&vals, *n));
                    let old = memory
                        .get(&p)
                        .copied()
                        .unwrap_or_else(|| mix(mix(seed, 0x10ad), p));
                    if old == e {
                        memory.insert(p, n);
                    }
                    out.effects.push(("cmpxchg".into(), vec![p, e, n]));
                    epoch = mix(epoch, old);
                    let pair = mix(mix(0xc0c0, old), epoch);
                    memory.insert(mix(0xa66, pair), old);
                    memory.insert(mix(0xa67, pair), u64::from(old == e));
                    pair
                }
                Op::Phi(_) => continue,
            };
            vals[i as usize] = r;
        }
        match blk.term {
            Some(Term::Br(t)) => {
                from = b;
                b = t;
            }
            Some(Term::CondBr(c, t, f)) => {
                from = b;
                b = if eval(&vals, c) & 1 != 0 { t } else { f };
            }
            _ => return out,
        }
    }
}
