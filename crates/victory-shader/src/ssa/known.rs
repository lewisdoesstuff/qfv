//! What is known of a value without running the program: which bits of an integer are set or
//! clear and between what it lies ([`Known`]), and the same for a float ([`Range`]).
//!
//! Both are made once per value, from those of its operands, in the order the numbering pass
//! meets the values; a loop's joins see nothing of what comes round.

use std::collections::HashMap;

use super::eval::{Kind, ones};
use super::module::*;
use super::op::{Op, class, deco, glsl};

/// An unsigned integer: bits known to be clear and set, and its bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Known {
    pub zeros: u64,
    pub ones: u64,
    pub min: u64,
    pub max: u64,
}

impl Known {
    /// Nothing known of a number of `bits` bits.
    pub fn any(bits: u32) -> Known {
        Known {
            zeros: !ones(bits),
            ones: 0,
            min: 0,
            max: ones(bits),
        }
    }

    pub fn exactly(x: u64) -> Known {
        Known {
            zeros: !x,
            ones: x,
            min: x,
            max: x,
        }
    }

    pub fn up_to(max: u64) -> Known {
        Known {
            min: 0,
            max,
            ..Known::any(64)
        }
        .settle()
    }

    /// Lets the bits and the bounds tell each other what they know.
    fn settle(mut self) -> Known {
        self.min = self.min.max(self.ones);
        self.max = self.max.min(!self.zeros);
        // (above the first bit where the bounds differ, all numbers between them agree)
        let differ = 64 - (self.min ^ self.max).leading_zeros();
        let agreed = !ones(differ);
        self.zeros |= agreed & !self.max;
        self.ones |= agreed & self.max;
        self
    }

    /// Of a value that is one of the two.
    fn or(self, o: Known) -> Known {
        Known {
            zeros: self.zeros & o.zeros,
            ones: self.ones & o.ones,
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    /// The value, if there is only one.
    pub fn value(self) -> Option<u64> {
        (self.min == self.max).then_some(self.min)
    }

    /// How many low bits are known to be clear.
    fn low_zeros(self) -> u32 {
        self.zeros.trailing_ones()
    }
}

/// A 32-bit float: its bounds (infinities included), and what else it may be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    pub lo: f32,
    pub hi: f32,
    pub nan: bool,
    /// May be `-0`.
    pub minus_zero: bool,
}

impl Range {
    pub const ANY: Range = Range {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
        nan: true,
        minus_zero: true,
    };

    fn exactly(x: f32) -> Range {
        if x.is_nan() {
            return Range::ANY;
        }
        Range {
            lo: x,
            hi: x,
            nan: false,
            minus_zero: x == 0.0 && x.is_sign_negative(),
        }
    }

    fn or(self, o: Range) -> Range {
        Range {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            nan: self.nan || o.nan,
            minus_zero: self.minus_zero || o.minus_zero,
        }
    }

    /// With zero for a bound that is a denormal: a card may take one for that.
    fn flushed(mut self) -> Range {
        let small = |x: f32| x != 0.0 && x.abs() < f32::MIN_POSITIVE;
        if small(self.lo) && self.lo > 0.0 {
            self.lo = 0.0;
        }
        if small(self.hi) && self.hi < 0.0 {
            self.hi = 0.0;
            self.minus_zero = true;
        }
        self
    }

    /// Neither a NaN nor an infinity.
    pub fn finite(self) -> bool {
        !self.nan && self.lo > f32::NEG_INFINITY && self.hi < f32::INFINITY
    }

    /// Zero is among its values.
    pub fn has_zero(self) -> bool {
        self.lo <= 0.0 && self.hi >= 0.0
    }

    fn infinite(self) -> bool {
        self.lo == f32::NEG_INFINITY || self.hi == f32::INFINITY
    }
}

/// The largest float not above `x`, one step further when `x` is not a float (the card chooses
/// how it rounds).
fn below(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) == x { f } else { f.next_down() }
}
fn above(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) == x { f } else { f.next_up() }
}

/// The bounds of a sum. (`NaN`: both infinities may meet.)
fn sum(a: Range, b: Range) -> Range {
    let (lo, hi) = (
        f64::from(a.lo) + f64::from(b.lo),
        f64::from(a.hi) + f64::from(b.hi),
    );
    Range {
        lo: if lo.is_nan() {
            f32::NEG_INFINITY
        } else {
            below(lo)
        },
        hi: if hi.is_nan() {
            f32::INFINITY
        } else {
            above(hi)
        },
        nan: a.nan
            || b.nan
            || a.lo == f32::NEG_INFINITY && b.hi == f32::INFINITY
            || a.hi == f32::INFINITY && b.lo == f32::NEG_INFINITY,
        // (`x - x` is `+0` however the card rounds, but towards minus infinity, which none does)
        minus_zero: a.minus_zero && b.minus_zero,
    }
}

fn product(a: Range, b: Range, square: bool) -> Range {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for x in [a.lo, a.hi] {
        for y in [b.lo, b.hi] {
            let p = f64::from(x) * f64::from(y);
            // (`0 * inf`: as close to either end as one likes)
            let p = if p.is_nan() { 0.0 } else { p };
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let zero_by_infinity = a.has_zero() && b.infinite() || b.has_zero() && a.infinite();
    if square {
        lo = lo.max(0.0);
    }
    Range {
        lo: below(lo),
        hi: above(hi),
        nan: a.nan || b.nan || zero_by_infinity && !square,
        // (a tiny product of opposite signs too)
        minus_zero: !square && !(a.lo >= 0.0 && b.lo >= 0.0 && !a.minus_zero && !b.minus_zero),
    }
}

/// Everything known so far.
#[derive(Default)]
pub struct Knowledge {
    ints: Vec<Option<Known>>,
    floats: Vec<Option<Range>>,
    builtins: HashMap<Value, u32>,
    size: Option<u32>,
    local: Option<u64>,
    local_size: Option<[u64; 3]>,
}

impl Knowledge {
    pub fn new(m: &Module) -> Knowledge {
        // (`LocalSize`)
        let local_size = m
            .header
            .modes
            .iter()
            .find(|w| w[0] == 17 && w.len() == 4)
            .map(|w| [u64::from(w[1]), u64::from(w[2]), u64::from(w[3])]);
        Knowledge {
            builtins: m
                .decorations
                .iter()
                .filter_map(|d| match d.target {
                    Decl::Value(v) if d.kind == deco::BUILTIN => Some((v, d.lits[0])),
                    _ => None,
                })
                .collect(),
            size: m.wave_size,
            local: local_size.map(|sz| sz.iter().copied().product()),
            local_size,
            ..Knowledge::default()
        }
    }

    /// Forgets `v`, whose operands changed.
    pub fn forget(&mut self, v: Value) {
        if let Some(x) = self.ints.get_mut(v.at()) {
            *x = None;
        }
        if let Some(x) = self.floats.get_mut(v.at()) {
            *x = None;
        }
    }

    /// Of the integer (or bool) `v`.
    pub fn int(&mut self, m: &Module, v: Value) -> Known {
        self.int_to(m, v, 24)
    }

    /// Of the 32-bit float `v`.
    pub fn float(&mut self, m: &Module, v: Value) -> Range {
        self.float_to(m, v, 24)
    }

    fn int_to(&mut self, m: &Module, v: Value, depth: u32) -> Known {
        if let Some(k) = self.ints.get(v.at()).copied().flatten() {
            return k;
        }
        let ty = m.type_of(v);
        let bits = match m.int_bits(ty) {
            Some(b) => b,
            None if m.is_bool(ty) => 1,
            None => return Known::any(64),
        };
        if let Some(x) = m.const_bits(v) {
            return Known::exactly(x);
        }
        if depth == 0 {
            return Known::any(bits);
        }
        let k = self.int_of(m, v, bits, depth - 1);
        // (whatever a rule says, the number has no more bits than its type)
        let k = Known {
            zeros: k.zeros | !ones(bits),
            max: k.max.min(ones(bits)),
            ..k
        }
        .settle();
        if self.ints.len() <= v.at() {
            self.ints.resize(m.insts.len().max(v.at() + 1), None);
        }
        self.ints[v.at()] = Some(k);
        k
    }

    fn int_of(&mut self, m: &Module, v: Value, bits: u32, depth: u32) -> Known {
        use Op::*;
        let i = m.inst(v);
        let any = Known::any(bits);
        let mask = ones(bits);
        let mut arg = |k: usize| self.int_to(m, i.args[k], depth);
        match i.op {
            CopyObject => arg(0),
            BitwiseAnd => {
                let (a, b) = (arg(0), arg(1));
                Known {
                    zeros: a.zeros | b.zeros,
                    ones: a.ones & b.ones,
                    min: 0,
                    max: a.max.min(b.max),
                }
            }
            BitwiseOr => {
                let (a, b) = (arg(0), arg(1));
                Known {
                    zeros: a.zeros & b.zeros,
                    ones: a.ones | b.ones,
                    min: a.min.max(b.min),
                    max: mask,
                }
            }
            BitwiseXor => {
                let (a, b) = (arg(0), arg(1));
                Known {
                    zeros: a.zeros & b.zeros | a.ones & b.ones,
                    ones: a.zeros & b.ones | a.ones & b.zeros,
                    ..any
                }
            }
            Not => {
                let a = arg(0);
                Known {
                    zeros: a.ones,
                    ones: a.zeros & mask,
                    ..any
                }
            }
            ShiftLeftLogical => {
                let (a, b) = (arg(0), arg(1));
                match b.value() {
                    Some(k) if k < u64::from(bits) => Known {
                        zeros: a.zeros << k | ones(k as u32),
                        ones: a.ones << k & mask,
                        min: 0,
                        max: if a.max <= mask >> k { a.max << k } else { mask },
                    },
                    _ => Known {
                        zeros: ones(a.low_zeros().min(bits)) | !mask,
                        ..any
                    },
                }
            }
            ShiftRightLogical => {
                let (a, b) = (arg(0), arg(1));
                match b.value() {
                    Some(k) if k < u64::from(bits) => Known {
                        zeros: a.zeros >> k | !(mask >> k),
                        ones: a.ones >> k,
                        min: a.min >> k,
                        max: a.max >> k,
                    },
                    _ => Known { max: a.max, ..any },
                }
            }
            ShiftRightArithmetic => {
                let (a, b) = (arg(0), arg(1));
                match b.value() {
                    // (as the logical one, for a number that is not negative)
                    Some(k) if k < u64::from(bits) && a.max <= mask >> 1 => Known {
                        zeros: a.zeros >> k | !(mask >> k),
                        ones: a.ones >> k,
                        min: a.min >> k,
                        max: a.max >> k,
                    },
                    _ => any,
                }
            }
            IAdd => {
                let (a, b) = (arg(0), arg(1));
                let low = a.low_zeros().min(b.low_zeros()).min(bits);
                let k = Known {
                    zeros: ones(low) | !mask,
                    ..any
                };
                match a.max.checked_add(b.max) {
                    Some(max) if max <= mask => Known {
                        min: a.min + b.min,
                        max,
                        ..k
                    },
                    _ => k,
                }
            }
            ISub => {
                let (a, b) = (arg(0), arg(1));
                let low = a.low_zeros().min(b.low_zeros()).min(bits);
                let k = Known {
                    zeros: ones(low) | !mask,
                    ..any
                };
                if a.min >= b.max {
                    Known {
                        min: a.min - b.max,
                        max: a.max - b.min,
                        ..k
                    }
                } else {
                    k
                }
            }
            IMul => {
                let (a, b) = (arg(0), arg(1));
                let low = (a.low_zeros() + b.low_zeros()).min(bits);
                let k = Known {
                    zeros: ones(low) | !mask,
                    ..any
                };
                match a.max.checked_mul(b.max) {
                    Some(max) if max <= mask => Known {
                        min: a.min * b.min,
                        max,
                        ..k
                    },
                    _ => k,
                }
            }
            UDiv => {
                let (a, b) = (arg(0), arg(1));
                if b.min == 0 {
                    return any;
                }
                Known {
                    min: a.min / b.max,
                    max: a.max / b.min,
                    ..any
                }
            }
            UMod => {
                let (a, b) = (arg(0), arg(1));
                if b.min == 0 {
                    return any;
                }
                Known {
                    max: a.max.min(b.max - 1),
                    ..any
                }
            }
            Select => arg(1).or(arg(2)),
            Phi => {
                let mut all: Option<Known> = None;
                for k in 0..i.args.len() {
                    if i.args[k] == v {
                        continue;
                    }
                    let a = arg(k);
                    all = Some(all.map_or(a, |x| x.or(a)));
                }
                all.unwrap_or(any)
            }
            UConvert => {
                let a = arg(0);
                if a.max <= mask {
                    a
                } else {
                    Known {
                        zeros: a.zeros,
                        ones: a.ones & mask,
                        ..any
                    }
                }
            }
            BitFieldUExtract => {
                let (a, at, n) = (arg(0), arg(1), arg(2));
                match (at.value(), n.value()) {
                    (Some(at), Some(n)) if at + n <= u64::from(bits) => Known {
                        zeros: a.zeros >> at | !ones(n as u32),
                        ones: a.ones >> at & ones(n as u32),
                        ..any
                    },
                    (_, Some(n)) => Known::up_to(ones(n.min(64) as u32)),
                    _ => any,
                }
            }
            BitFieldInsert => {
                let (a, b, at, n) = (arg(0), arg(1), arg(2), arg(3));
                match (at.value(), n.value()) {
                    (Some(at), Some(n)) if at + n <= u64::from(bits) => {
                        let part = ones(n as u32) << at;
                        Known {
                            zeros: a.zeros & !part | b.zeros << at & part,
                            ones: a.ones & !part | b.ones << at & part,
                            ..any
                        }
                    }
                    _ => any,
                }
            }
            BitCount => Known::up_to(u64::from(arg(0).zeros.count_zeros())),
            WaveBallotBitCount => Known::up_to(u64::from(self.size.unwrap_or(128))),
            WaveBroadcast | WaveBroadcastFirst | WaveQuadBroadcast | WaveQuadSwap | WaveShuffle
            | WaveShuffleXor | WaveShuffleUp | WaveShuffleDown => {
                let a = arg(1);
                // (a lane that is not there gives anything)
                if matches!(i.op, WaveBroadcastFirst) {
                    a
                } else {
                    any
                }
            }
            Ext => match i.lits[0] {
                glsl::U_MIN => {
                    let (a, b) = (arg(0), arg(1));
                    Known {
                        zeros: a.zeros & b.zeros,
                        ones: a.ones & b.ones,
                        min: a.min.min(b.min),
                        max: a.max.min(b.max),
                    }
                }
                glsl::U_MAX => {
                    let (a, b) = (arg(0), arg(1));
                    Known {
                        zeros: a.zeros & b.zeros,
                        ones: a.ones & b.ones,
                        min: a.min.max(b.min),
                        max: a.max.max(b.max),
                    }
                }
                glsl::PACK_HALF => {
                    // A half made of a constant zero is one.
                    let half = |k: u32| {
                        super::passes::parts::component(m, i.args[0], k)
                            .and_then(|c| m.f32_value(c))
                            .is_some_and(|x| x.to_bits() == 0)
                    };
                    let mut zeros = 0;
                    if half(0) {
                        zeros |= 0xffff;
                    }
                    if half(1) {
                        zeros |= 0xffff_0000;
                    }
                    Known { zeros, ..any }
                }
                glsl::FIND_I_LSB | glsl::FIND_U_MSB if arg(0).min > 0 => {
                    Known::up_to(u64::from(bits) - 1)
                }
                _ => any,
            },
            CompositeExtract => {
                let src = m.inst(i.args[0]);
                if src.op == Load
                    && i.lits.len() == 1
                    && self.builtins.get(&m.base(src.args[0])) == Some(&27)
                    && let Some(sz) = self.local_size
                    && let k = i.lits[0] as usize
                    && k < 3
                {
                    Known::up_to(sz[k].max(1) - 1)
                } else {
                    any
                }
            }
            Load => {
                let ptr = i.args[0];
                let base = m.base(ptr);
                match self.builtins.get(&base) {
                    // LocalInvocationId (uvec3), bounded by LocalSize.
                    Some(27) => match self.local_size {
                        Some(sz) => {
                            let pi = m.inst(ptr);
                            let bound = if pi.op == AccessChain && pi.args.len() == 2 {
                                match m.const_bits(pi.args[1]) {
                                    Some(k) if k < 3 => sz[k as usize],
                                    _ => sz[0].max(sz[1]).max(sz[2]),
                                }
                            } else {
                                sz[0].max(sz[1]).max(sz[2])
                            };
                            Known::up_to(bound.max(1) - 1)
                        }
                        None => any,
                    },
                    // SubgroupSize, SubgroupLocalInvocationId, LocalInvocationIndex.
                    Some(36) => self
                        .size
                        .map_or(Known::up_to(128), |n| Known::exactly(u64::from(n))),
                    Some(41) => Known::up_to(u64::from(self.size.unwrap_or(128)) - 1),
                    Some(29) => self.local.map_or(any, |n| Known::up_to(n.max(1) - 1)),
                    _ => any,
                }
            }
            _ => any,
        }
    }

    fn float_to(&mut self, m: &Module, v: Value, depth: u32) -> Range {
        if let Some(k) = self.floats.get(v.at()).copied().flatten() {
            return k;
        }
        if m.float_bits(m.type_of(v)) != Some(32) {
            return Range::ANY;
        }
        if let Some(x) = m.f32_value(v) {
            return Range::exactly(x).flushed();
        }
        if depth == 0 {
            return Range::ANY;
        }
        let r = self.float_of(m, v, depth - 1);
        // A bound that is itself a zero says nothing of its sign.
        let r = Range {
            lo: r.lo + 0.0,
            hi: r.hi + 0.0,
            ..r
        }
        .flushed();
        if self.floats.len() <= v.at() {
            self.floats.resize(m.insts.len().max(v.at() + 1), None);
        }
        self.floats[v.at()] = Some(r);
        r
    }

    fn float_of(&mut self, m: &Module, v: Value, depth: u32) -> Range {
        use Op::*;
        let i = m.inst(v);
        let any = Range::ANY;
        let mut arg = |k: usize| self.float_to(m, i.args[k], depth);
        let negate = |a: Range| Range {
            lo: -a.hi,
            hi: -a.lo,
            nan: a.nan,
            minus_zero: a.has_zero(),
        };
        match i.op {
            CopyObject => arg(0),
            FNegate => negate(arg(0)),
            FAdd => sum(arg(0), arg(1)),
            FSub => {
                let (a, b) = (arg(0), arg(1));
                sum(a, negate(b))
            }
            FMul => {
                let (a, b) = (arg(0), arg(1));
                product(a, b, i.args[0] == i.args[1])
            }
            Select => {
                let (a, b) = (arg(1), arg(2));
                a.or(b)
            }
            Phi => {
                let mut all: Option<Range> = None;
                for k in 0..i.args.len() {
                    if i.args[k] != v {
                        let a = arg(k);
                        all = Some(all.map_or(a, |x| x.or(a)));
                    }
                }
                all.unwrap_or(any)
            }
            ConvertUToF => {
                let k = self.int_to(m, i.args[0], depth);
                Range {
                    lo: below(k.min as f64),
                    hi: above(k.max as f64),
                    nan: false,
                    minus_zero: false,
                }
            }
            ConvertSToF => {
                let k = self.int_to(m, i.args[0], depth);
                let bits = m.int_bits(m.type_of(i.args[0])).unwrap_or(64);
                let top = ones(bits) >> 1;
                let (lo, hi) = if k.max <= top {
                    (k.min as f64, k.max as f64)
                } else {
                    (-(top as f64) - 1.0, top as f64)
                };
                Range {
                    lo: below(lo),
                    hi: above(hi),
                    nan: false,
                    minus_zero: false,
                }
            }
            CompositeExtract if m.as_ext(i.args[0], glsl::UNPACK_HALF).is_some() => Range {
                // (a half is a NaN only with its exponent full)
                ..any
            },
            WaveBroadcastFirst => arg(1),
            Ext => match i.lits[0] {
                glsl::F_ABS => {
                    let a = arg(0);
                    let hi = a.hi.abs().max(a.lo.abs());
                    Range {
                        lo: if a.has_zero() {
                            0.0
                        } else {
                            a.lo.abs().min(a.hi.abs())
                        },
                        hi,
                        nan: a.nan,
                        minus_zero: false,
                    }
                }
                glsl::FMA => {
                    let (a, b, c) = (arg(0), arg(1), arg(2));
                    let p = product(a, b, i.args[0] == i.args[1]);
                    let s = sum(p, c);
                    Range {
                        // A tiny product keeps its sign when the sum is nothing else.
                        minus_zero: p.minus_zero && c.minus_zero || p.lo < 0.0 && c.has_zero(),
                        ..s
                    }
                }
                glsl::N_CLAMP => {
                    let (a, lo, hi) = (arg(0), arg(1), arg(2));
                    if lo.nan || hi.nan || lo.hi > hi.lo {
                        return any;
                    }
                    let clamp = |x: f32| x.max(lo.lo).min(hi.hi);
                    let mut r = Range {
                        lo: clamp(a.lo),
                        hi: clamp(a.hi),
                        nan: false,
                        minus_zero: a.minus_zero || lo.minus_zero || hi.minus_zero,
                    };
                    if a.nan {
                        // (the lower bound, by the larger-then-smaller reading; a card may give
                        // the upper)
                        r.lo = lo.lo;
                        r.hi = r.hi.max(hi.hi);
                    }
                    r
                }
                glsl::N_MIN => {
                    let (a, b) = (arg(0), arg(1));
                    Range {
                        lo: a.lo.min(b.lo),
                        hi: match (a.nan, b.nan) {
                            (false, false) => a.hi.min(b.hi),
                            (true, false) => b.hi,
                            (false, true) => a.hi,
                            (true, true) => a.hi.max(b.hi),
                        },
                        nan: a.nan && b.nan,
                        minus_zero: a.minus_zero || b.minus_zero,
                    }
                }
                glsl::N_MAX => {
                    let (a, b) = (arg(0), arg(1));
                    Range {
                        hi: a.hi.max(b.hi),
                        lo: match (a.nan, b.nan) {
                            (false, false) => a.lo.max(b.lo),
                            (true, false) => b.lo,
                            (false, true) => a.lo,
                            (true, true) => a.lo.min(b.lo),
                        },
                        nan: a.nan && b.nan,
                        minus_zero: a.minus_zero || b.minus_zero,
                    }
                }
                glsl::FRACT => Range {
                    lo: 0.0,
                    hi: 1.0,
                    nan: arg(0).nan || arg(0).infinite(),
                    minus_zero: true,
                },
                glsl::SQRT => {
                    let a = arg(0);
                    Range {
                        lo: 0.0,
                        // (two and a half steps of error, as `1 / inversesqrt`)
                        hi: if a.hi <= 1.0 {
                            1.0 + 4.0 * f32::EPSILON
                        } else {
                            f32::INFINITY
                        },
                        nan: a.nan || a.lo < 0.0,
                        minus_zero: a.minus_zero,
                    }
                }
                glsl::EXP2 => Range {
                    lo: 0.0,
                    hi: f32::INFINITY,
                    nan: arg(0).nan,
                    minus_zero: false,
                },
                glsl::F_SIGN => Range {
                    lo: -1.0,
                    hi: 1.0,
                    nan: arg(0).nan,
                    minus_zero: true,
                },
                glsl::FLOOR | glsl::CEIL | glsl::TRUNC | glsl::ROUND_EVEN => {
                    let a = arg(0);
                    Range {
                        lo: a.lo.floor(),
                        hi: a.hi.ceil(),
                        nan: a.nan,
                        minus_zero: true,
                    }
                }
                _ => any,
            },
            Bitcast => {
                // Of an integer whose bits say it is a small enough number.
                let from = m.type_of(i.args[0]);
                if m.int_bits(from) != Some(32) {
                    return any;
                }
                let k = self.int_to(m, i.args[0], depth);
                if k.max <= 0x7f80_0000 {
                    // (floats that are not negative are in the order of their bits)
                    Range {
                        lo: f32::from_bits(k.min as u32),
                        hi: f32::from_bits(k.max as u32),
                        nan: false,
                        minus_zero: false,
                    }
                } else {
                    any
                }
            }
            _ => any,
        }
    }

    /// What `op` says of `a` and `b`, if their bounds leave no choice.
    pub fn compare(&mut self, m: &Module, op: Op, a: Value, b: Value) -> Option<bool> {
        use Op::*;
        if op.is_float_compare() {
            if m.float_bits(m.type_of(a)) != Some(32) {
                return None;
            }
            let (x, y) = (self.float(m, a), self.float(m, b));
            let nan = x.nan || y.nan;
            let same = a == b;
            let (less, not_less) = (x.hi < y.lo, x.lo >= y.hi || same);
            let (more, not_more) = (x.lo > y.hi, x.hi <= y.lo || same);
            // Each as: true for all numbers, false for all numbers; and what a NaN gives.
            let (yes, no, unordered) = match op {
                FOrdEqual | FUnordEqual => (
                    same || x.lo == x.hi && y.lo == y.hi && x.lo == y.lo,
                    less || more,
                    op == FUnordEqual,
                ),
                FOrdNotEqual | FUnordNotEqual => (
                    less || more,
                    same || x.lo == x.hi && y.lo == y.hi && x.lo == y.lo,
                    op == FUnordNotEqual,
                ),
                FOrdLessThan | FUnordLessThan => (less, not_less, op == FUnordLessThan),
                FOrdGreaterThan | FUnordGreaterThan => (more, not_more, op == FUnordGreaterThan),
                FOrdLessThanEqual | FUnordLessThanEqual => {
                    (not_more, more, op == FUnordLessThanEqual)
                }
                _ => (not_less, less, op == FUnordGreaterThanEqual),
            };
            return if yes && (!nan || unordered) {
                Some(true)
            } else if no && (!nan || !unordered) {
                Some(false)
            } else {
                None
            };
        }
        let bits = m.int_bits(m.type_of(a))?;
        let (x, y) = (self.int(m, a), self.int(m, b));
        let signed = matches!(
            op,
            SLessThan | SGreaterThan | SLessThanEqual | SGreaterThanEqual
        );
        if signed && a != b {
            // As unsigned, where neither can be negative.
            let top = ones(bits) >> 1;
            if x.max > top || y.max > top {
                return None;
            }
        }
        let (less, more) = (x.max < y.min, x.min > y.max);
        let (not_less, not_more) = (x.min >= y.max || a == b, x.max <= y.min || a == b);
        let apart = less || more || x.ones & y.zeros & ones(bits) != 0 || x.zeros & y.ones != 0;
        let pick = |yes: bool, no: bool| if yes { Some(true) } else { no.then_some(false) };
        match op {
            IEqual => pick(
                a == b || x.value().is_some() && x.value() == y.value(),
                apart,
            ),
            INotEqual => pick(
                apart,
                a == b || x.value().is_some() && x.value() == y.value(),
            ),
            ULessThan | SLessThan => pick(less, not_less),
            UGreaterThan | SGreaterThan => pick(more, not_more),
            ULessThanEqual | SLessThanEqual => pick(not_more, more),
            UGreaterThanEqual | SGreaterThanEqual => pick(not_less, less),
            _ => None,
        }
    }

    /// The one value a scalar can have, by its operands' bounds.
    pub fn constant(&mut self, m: &Module, v: Value) -> Option<u64> {
        let ty = m.type_of(v);
        match Kind::of(m, ty)? {
            Kind::Int { .. } => self.int(m, v).value(),
            _ => None,
        }
    }
}

/// Whether memory of this class holds the same all through the program.
pub fn constant_class(c: u32) -> bool {
    matches!(
        c,
        class::INPUT | class::UNIFORM | class::PUSH_CONSTANT | class::UNIFORM_CONSTANT
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_and_bounds_tell_each_other() {
        let k = Known::up_to(9);
        assert_eq!(k.zeros, !15);
        let k = Known {
            min: 0x100,
            max: 0x1ff,
            ..Known::any(32)
        }
        .settle();
        assert_eq!((k.ones, k.zeros), (0x100, !0x1ff));
    }

    /// Every rule holds for random numbers: the value is within what is known of it.
    #[test]
    fn what_is_known_is_true() {
        use crate::ssa::eval::run;
        let mut seed = 7u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let ops = [
            Op::BitwiseAnd,
            Op::BitwiseOr,
            Op::BitwiseXor,
            Op::ShiftLeftLogical,
            Op::ShiftRightLogical,
            Op::ShiftRightArithmetic,
            Op::IAdd,
            Op::ISub,
            Op::IMul,
            Op::UDiv,
            Op::UMod,
            Op::Not,
            Op::BitCount,
        ];
        let kind = Kind::Int {
            bits: 32,
            signed: false,
        };
        for _ in 0..20_000 {
            // `op(x & mask | set, y)`, with `x` unknown to the analysis.
            let mut m = Module::default();
            let t = m.u32();
            let (x, mask, set) = (
                next() as u32,
                (next() & next()) as u32,
                (next() & next() & next()) as u32,
            );
            let y = if next() & 1 == 0 {
                next() as u32 % 34
            } else {
                next() as u32 >> (next() % 32)
            };
            let unknown = m.make(Op::Load, t, &[], &[]);
            let k = m.u32_const(mask);
            let a = m.make(Op::BitwiseAnd, t, &[unknown, k], &[]);
            let s = m.u32_const(set);
            let a = m.make(Op::BitwiseOr, t, &[a, s], &[]);
            let b = m.u32_const(y);
            let op = ops[next() as usize % ops.len()];
            let swap = next() & 1 == 0;
            let one = matches!(op, Op::Not | Op::BitCount);
            let args = if one {
                vec![a]
            } else if swap {
                vec![b, a]
            } else {
                vec![a, b]
            };
            let r = m.make(op, t, &args, &[]);
            let av = u64::from(x & mask | set);
            let vals = if one {
                vec![av]
            } else if swap {
                vec![u64::from(y), av]
            } else {
                vec![av, u64::from(y)]
            };
            if matches!(
                op,
                Op::ShiftLeftLogical | Op::ShiftRightLogical | Op::ShiftRightArithmetic
            ) && vals[1] >= 32
                || matches!(op, Op::UDiv | Op::UMod) && vals[1] == 0
            {
                continue;
            }
            let v = run(op, &[], kind, kind, &vals).unwrap();
            // (a load without a pointer: nothing is asked of it)
            let mut all = Knowledge::default();
            all.ints.resize(m.insts.len(), None);
            all.ints[unknown.at()] = Some(Known::any(32));
            let k = all.int(&m, r);
            assert!(
                v & k.zeros == 0 && v & k.ones == k.ones && k.min <= v && v <= k.max,
                "{op:?} {vals:x?} = {v:#x}, known {k:x?}"
            );
        }
    }

    /// The same for floats, with the ends of ranges and what is odd about zeros.
    #[test]
    fn ranges_hold_what_the_operation_gives() {
        use crate::ssa::eval::run;
        let some = [
            -0.0f32,
            0.0,
            1.0,
            -1.0,
            0.5,
            1e-30,
            -1e-30,
            3.7,
            1e30,
            -1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-45,
            0.1,
        ];
        let f = Kind::Float(32);
        let check = |op: Op, lits: &[u32], n: usize| {
            for k in 0..some.len().pow(n as u32) {
                let pick: Vec<f32> = (0..n)
                    .map(|j| some[k / some.len().pow(j as u32) % some.len()])
                    .collect();
                // Each operand clamped to a range around it, so its value is not known.
                let mut m = Module::default();
                let t = m.f32();
                let mut all = Knowledge::default();
                let mut args = Vec::new();
                for &x in &pick {
                    let v = m.make(Op::Load, t, &[], &[]);
                    all.floats.resize(v.at() + 1, None);
                    all.floats[v.at()] = Some(Range {
                        lo: if x.is_nan() { 0.0 } else { x },
                        hi: if x.is_nan() { 0.0 } else { x + 0.0 },
                        nan: x.is_nan(),
                        minus_zero: x == 0.0 && x.is_sign_negative(),
                    });
                    args.push(v);
                }
                let v = m.make(op, t, &args, lits);
                let r = all.float(&m, v);
                let bits: Vec<u64> = pick.iter().map(|x| u64::from(x.to_bits())).collect();
                let x = f32::from_bits(run(op, lits, f, f, &bits).unwrap() as u32);
                if x.is_nan() {
                    assert!(r.nan, "{op:?} {lits:?} {pick:?}: {r:?}");
                } else {
                    let zero = x == 0.0 && x.is_sign_negative();
                    assert!(
                        r.lo <= x && x <= r.hi && (!zero || r.minus_zero),
                        "{op:?} {lits:?} {pick:?} = {x:?}: {r:?}"
                    );
                }
            }
        };
        for op in [Op::FAdd, Op::FSub, Op::FMul] {
            check(op, &[], 2);
        }
        check(Op::FNegate, &[], 1);
        check(Op::Ext, &[glsl::FMA], 3);
        for n in [glsl::N_MIN, glsl::N_MAX] {
            check(Op::Ext, &[n], 2);
        }
        for n in [
            glsl::F_ABS,
            glsl::FRACT,
            glsl::SQRT,
            glsl::EXP2,
            glsl::F_SIGN,
            glsl::FLOOR,
            glsl::CEIL,
            glsl::TRUNC,
            glsl::ROUND_EVEN,
        ] {
            check(Op::Ext, &[n], 1);
        }
    }

    #[test]
    fn local_invocation_id_bounded_by_local_size() {
        let mut m = Module::default();
        m.header.modes.push(vec![17, 64, 4, 2]);
        let u32_t = m.u32();
        let v3_t = m.vector(u32_t, 3);
        let p_v3 = m.intern(Type::Pointer(class::INPUT, v3_t));
        let p_u32 = m.intern(Type::Pointer(class::INPUT, u32_t));
        let var = m.make(Op::Variable, p_v3, &[], &[class::INPUT]);
        m.decorations.push(Decoration {
            target: Decl::Value(var),
            member: None,
            kind: deco::BUILTIN,
            lits: vec![27],
        });
        let mut know = Knowledge::new(&m);
        for (c, want_max) in [(0u64, 63u64), (1, 3), (2, 1)] {
            let idx = m.scalar(u32_t, c);
            let ptr = m.make(Op::AccessChain, p_u32, &[var, idx], &[]);
            let ld = m.make(Op::Load, u32_t, &[ptr], &[]);
            let k = know.int(&m, ld);
            assert_eq!(k.min, 0);
            assert_eq!(k.max, want_max);
        }
        let whole = m.make(Op::Load, v3_t, &[var], &[]);
        for (c, want_max) in [(0u32, 63u64), (1, 3), (2, 1)] {
            let ex = m.make(Op::CompositeExtract, u32_t, &[whole], &[c]);
            let k = know.int(&m, ex);
            assert_eq!(k.min, 0);
            assert_eq!(k.max, want_max);
        }
    }
}
