//! What each scalar operation computes, on bits.
//!
//! Used twice: by the passes to fold operations on constants ([`fold`]), and by the interpreter
//! the tests compare programs with. A fold must give the bits every card gives, so [`fold`]
//! refuses what the specification leaves open: results with a rounding the card may choose,
//! denormals, NaN payloads, out-of-range conversions and shifts.

use super::module::{Module, Type, TypeId};
use super::op::{Op, glsl};

/// A scalar type, as far as arithmetic cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bool,
    Int { bits: u32, signed: bool },
    Float(u32),
}

impl Kind {
    pub fn of(m: &Module, t: TypeId) -> Option<Kind> {
        Some(match *m.ty(t) {
            Type::Bool => Kind::Bool,
            Type::Int { bits, signed } => Kind::Int { bits, signed },
            Type::Float(bits) => Kind::Float(bits),
            _ => return None,
        })
    }

    pub fn bits(self) -> u32 {
        match self {
            Kind::Bool => 1,
            Kind::Int { bits, .. } | Kind::Float(bits) => bits,
        }
    }
}

/// The low `bits` bits set.
pub fn ones(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

/// `x`, a number of `bits` bits, with its sign carried up.
pub fn sign_extend(x: u64, bits: u32) -> i64 {
    let up = 64 - bits.clamp(1, 64);
    ((x << up) as i64) >> up
}

fn f(bits: u64) -> f32 {
    f32::from_bits(bits as u32)
}

/// The NaN every float operation gives here (which NaN a card gives is its own).
pub const NAN: u32 = 0x7fc0_0000;

fn canon(x: f32) -> u64 {
    u64::from(if x.is_nan() { NAN } else { x.to_bits() })
}

/// The smaller of two numbers; the other one of a NaN; `-0` before `+0`.
pub fn n_min(a: f32, b: f32) -> f32 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => b,
        (_, true) => a,
        _ if a.total_cmp(&b).is_le() => a,
        _ => b,
    }
}
/// The larger of two numbers; the other one of a NaN; `+0` before `-0`.
pub fn n_max(a: f32, b: f32) -> f32 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => b,
        (_, true) => a,
        _ if a.total_cmp(&b).is_ge() => a,
        _ => b,
    }
}

/// A half's value.
pub fn half_to_f32(h: u32) -> f32 {
    let (sign, exp, man) = (h >> 15 & 1, h >> 10 & 31, h & 0x3ff);
    let x = match exp {
        0 => man as f32 * f32::from_bits(0x3380_0000), // 2^-24
        31 if man != 0 => return f32::from_bits(NAN),
        31 => f32::INFINITY,
        _ => f32::from_bits((exp + 112) << 23 | man << 13),
    };
    if sign != 0 { -x } else { x }
}

/// The half nearest to `x`, ties to even.
pub fn f32_to_half(x: f32) -> u32 {
    let sign = x.to_bits() >> 16 & 0x8000;
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7e00;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103_515_6e-5 {
        // (denormal halves count in 2^-24)
        return sign | (a * 16_777_216.0).round_ties_even() as u32;
    }
    let bits = a.to_bits();
    let man = bits & 0x7f_ffff;
    let base = (bits >> 23) - 112;
    let (cut, half) = (man & 0x1fff, 0x1000);
    let mut out = base << 10 | man >> 13;
    if cut > half || cut == half && out & 1 != 0 {
        out += 1;
    }
    sign | out
}

/// The value of `op` on scalars `a` of type `from` (all operands' type but a select's
/// condition), as bits of type `to`. Total: what the specification leaves open gets one fixed
/// value. `None` for operations that are not scalar arithmetic.
pub fn run(op: Op, lits: &[u32], to: Kind, from: Kind, a: &[u64]) -> Option<u64> {
    use Op::*;
    let w = from.bits();
    let mask = ones(to.bits());
    let s = |k: usize| sign_extend(a[k], w);
    let b = |x: bool| Some(u64::from(x));
    if from == Kind::Float(16) && !matches!(op, Bitcast | Select | CopyObject | FConvert) {
        // By way of `f32`, which holds every half and rounds once more on the way back.
        let wide = Kind::Float(32);
        let a: Vec<u64> = a
            .iter()
            .map(|&h| u64::from(half_to_f32(h as u32).to_bits()))
            .collect();
        let to_half = to == Kind::Float(16);
        let x = run(op, lits, if to_half { wide } else { to }, wide, &a)?;
        return Some(if to_half {
            u64::from(f32_to_half(f(x)))
        } else {
            x
        });
    }
    let double = Kind::Float(64);
    if (from == double || to == double) && !matches!(op, Bitcast | Select | CopyObject) {
        return run_double(op, to, from, a);
    }
    let shift = |k: u64| (k < u64::from(w)).then_some(k as u32);
    Some(match op {
        CopyObject | Bitcast => a[0],
        Select => {
            if a[0] != 0 {
                a[1]
            } else {
                a[2]
            }
        }
        IAdd => a[0].wrapping_add(a[1]) & mask,
        ISub => a[0].wrapping_sub(a[1]) & mask,
        IMul => a[0].wrapping_mul(a[1]) & mask,
        SNegate => a[0].wrapping_neg() & mask,
        UDiv => a[0].checked_div(a[1]).unwrap_or(mask),
        UMod => a[0].checked_rem(a[1]).unwrap_or(a[0]),
        SDiv => (s(0).checked_div(s(1)).unwrap_or(-1)) as u64 & mask,
        SRem => (s(0).checked_rem(s(1)).unwrap_or(0)) as u64 & mask,
        BitwiseAnd => a[0] & a[1],
        BitwiseOr => a[0] | a[1],
        BitwiseXor => a[0] ^ a[1],
        Not => !a[0] & mask,
        ShiftLeftLogical => shift(a[1]).map_or(0, |k| a[0] << k & mask),
        ShiftRightLogical => shift(a[1]).map_or(0, |k| a[0] >> k),
        ShiftRightArithmetic => (s(0) >> a[1].min(u64::from(w) - 1)) as u64 & mask,
        BitFieldUExtract | BitFieldSExtract => {
            let (o, n) = (a[1].min(63) as u32, a[2].min(64) as u32);
            if n == 0 {
                return Some(0);
            }
            let x = a[0] >> o & ones(n);
            if op == BitFieldSExtract {
                sign_extend(x, n) as u64 & mask
            } else {
                x
            }
        }
        BitFieldInsert => {
            let (o, n) = (a[2].min(63) as u32, a[3].min(64) as u32);
            let m = (ones(n) << o) & mask;
            a[0] & !m | (a[1] << o) & m
        }
        BitReverse => a[0].reverse_bits() >> (64 - w),
        BitCount => u64::from(a[0].count_ones()),
        LogicalAnd => a[0] & a[1],
        LogicalOr => a[0] | a[1],
        LogicalEqual => return b(a[0] == a[1]),
        LogicalNotEqual => return b(a[0] != a[1]),
        LogicalNot => a[0] ^ 1,
        Any | All => a[0],
        IEqual => return b(a[0] == a[1]),
        INotEqual => return b(a[0] != a[1]),
        UGreaterThan => return b(a[0] > a[1]),
        UGreaterThanEqual => return b(a[0] >= a[1]),
        ULessThan => return b(a[0] < a[1]),
        ULessThanEqual => return b(a[0] <= a[1]),
        SGreaterThan => return b(s(0) > s(1)),
        SGreaterThanEqual => return b(s(0) >= s(1)),
        SLessThan => return b(s(0) < s(1)),
        SLessThanEqual => return b(s(0) <= s(1)),
        IsNan => return b(f(a[0]).is_nan()),
        IsInf => return b(f(a[0]).is_infinite()),
        op if op.is_float_compare() => return b(compare(op, f(a[0]), f(a[1]))),
        FConvert => match (from, to) {
            (Kind::Float(16), Kind::Float(32)) => canon(half_to_f32(a[0] as u32)),
            (Kind::Float(32), Kind::Float(16)) => u64::from(f32_to_half(f(a[0]))),
            _ => return None,
        },
        UConvert => a[0] & mask,
        SConvert => s(0) as u64 & mask,
        ConvertUToF if to == Kind::Float(32) => canon(a[0] as f32),
        ConvertSToF if to == Kind::Float(32) => canon(s(0) as f32),
        ConvertFToU => {
            let x = f(a[0]) as f64;
            (if to.bits() == 64 {
                x as u64
            } else {
                u64::from(x as u32)
            }) & mask
        }
        ConvertFToS => {
            let x = f(a[0]) as f64;
            (if to.bits() == 64 {
                x as i64
            } else {
                i64::from(x as i32)
            }) as u64
                & mask
        }
        FNegate => canon(-f(a[0])),
        FAdd => canon(f(a[0]) + f(a[1])),
        FSub => canon(f(a[0]) - f(a[1])),
        FMul => canon(f(a[0]) * f(a[1])),
        FDiv => canon(f(a[0]) / f(a[1])),
        FRem => canon(f(a[0]) % f(a[1])),
        Ext => return ext(lits[0], w, mask, a),
        _ => return None,
    })
}

/// [`run`] with a 64-bit float on either side.
fn run_double(op: Op, to: Kind, from: Kind, a: &[u64]) -> Option<u64> {
    use Op::*;
    let canon = |x: f64| (if x.is_nan() { f64::NAN } else { x }).to_bits();
    let x = |k: usize| f64::from_bits(a[k]);
    let mask = ones(to.bits());
    Some(match (op, from) {
        (FConvert, Kind::Float(32)) => canon(f64::from(f(a[0]))),
        (FConvert, _) if to == Kind::Float(32) => u64::from(match x(0) as f32 {
            y if y.is_nan() => NAN,
            y => y.to_bits(),
        }),
        (ConvertUToF, _) => canon(a[0] as f64),
        (ConvertSToF, _) => canon(sign_extend(a[0], from.bits()) as f64),
        (ConvertFToU, _) if to.bits() == 64 => x(0) as u64,
        (ConvertFToU, _) => u64::from(x(0) as u32) & mask,
        (ConvertFToS, _) if to.bits() == 64 => x(0) as i64 as u64,
        (ConvertFToS, _) => x(0) as i32 as u64 & mask,
        (FNegate, _) => canon(-x(0)),
        (FAdd, _) => canon(x(0) + x(1)),
        (FSub, _) => canon(x(0) - x(1)),
        (FMul, _) => canon(x(0) * x(1)),
        (FDiv, _) => canon(x(0) / x(1)),
        (IsNan, _) => u64::from(x(0).is_nan()),
        (IsInf, _) => u64::from(x(0).is_infinite()),
        (op, _) if op.is_float_compare() => u64::from(compare(op, x(0), x(1))),
        _ => return None,
    })
}

/// A float comparison.
fn compare<T: PartialOrd>(op: Op, x: T, y: T) -> bool {
    use Op::*;
    let un = x.partial_cmp(&y).is_none();
    match op {
        FOrdEqual => x == y,
        FUnordEqual => un || x == y,
        FOrdNotEqual => !un && x != y,
        FUnordNotEqual => x != y,
        FOrdLessThan => x < y,
        FUnordLessThan => un || x < y,
        FOrdGreaterThan => x > y,
        FUnordGreaterThan => un || x > y,
        FOrdLessThanEqual => x <= y,
        FUnordLessThanEqual => un || x <= y,
        FOrdGreaterThanEqual => x >= y,
        _ => un || x >= y,
    }
}

fn ext(n: u32, w: u32, mask: u64, a: &[u64]) -> Option<u64> {
    use glsl::*;
    let x = || f(a[0]);
    let y = || f(a[1]);
    let s = |k: usize| sign_extend(a[k], w);
    Some(match n {
        ROUND | ROUND_EVEN => canon(x().round_ties_even()),
        TRUNC => canon(x().trunc()),
        F_ABS => canon(x().abs()),
        F_SIGN => canon(if x() == 0.0 { x() } else { x().signum() }),
        FLOOR => canon(x().floor()),
        CEIL => canon(x().ceil()),
        FRACT => canon(x() - x().floor()),
        SIN => canon(x().sin()),
        COS => canon(x().cos()),
        TAN => canon(x().tan()),
        ASIN => canon(x().asin()),
        ACOS => canon(x().acos()),
        ATAN => canon(x().atan()),
        SINH => canon(x().sinh()),
        COSH => canon(x().cosh()),
        TANH => canon(x().tanh()),
        EXP2 => canon(x().exp2()),
        LOG2 => canon(x().log2()),
        SQRT => canon(x().sqrt()),
        INVERSE_SQRT => canon(1.0 / x().sqrt()),
        F_MIN | N_MIN => canon(n_min(x(), y())),
        F_MAX | N_MAX => canon(n_max(x(), y())),
        F_CLAMP | N_CLAMP => canon(n_min(n_max(x(), y()), f(a[2]))),
        FMA => canon(x().mul_add(y(), f(a[2]))),
        S_ABS => s(0).wrapping_abs() as u64 & mask,
        S_SIGN => s(0).signum() as u64 & mask,
        U_MIN => a[0].min(a[1]),
        U_MAX => a[0].max(a[1]),
        S_MIN => s(0).min(s(1)) as u64 & mask,
        S_MAX => s(0).max(s(1)) as u64 & mask,
        FIND_I_LSB => {
            if a[0] == 0 {
                mask
            } else {
                u64::from(a[0].trailing_zeros())
            }
        }
        FIND_U_MSB => (63 - i64::from(a[0].leading_zeros())) as u64 & mask,
        FIND_S_MSB => {
            let v = if s(0) < 0 { !s(0) } else { s(0) };
            (63 - i64::from((v as u64).leading_zeros())) as u64 & mask
        }
        _ => return None,
    })
}

/// As [`run`], for constants of a program: `None` too where cards may differ or where the result
/// is not defined.
pub fn fold(op: Op, lits: &[u32], to: Kind, from: Kind, a: &[u64]) -> Option<u64> {
    use Op::*;
    let w = u64::from(from.bits());
    // Normal numbers, zeros and infinities; a card may flush denormals.
    let plain = |x: u64| {
        let x = f(x);
        x == 0.0 || x.is_normal() || x.is_infinite()
    };
    let other = |k: Kind| matches!(k, Kind::Float(16 | 64));
    if (other(from) || other(to)) && !matches!(op, Bitcast | Select | CopyObject) {
        return None;
    }
    match op {
        ShiftLeftLogical | ShiftRightLogical | ShiftRightArithmetic if a[1] >= w => return None,
        UDiv | UMod | SDiv | SRem if a[1] == 0 => return None,
        SDiv | SRem if sign_extend(a[1], w as u32) == -1 => return None,
        BitFieldUExtract | BitFieldSExtract if a[1].saturating_add(a[2]) > w => return None,
        BitFieldInsert if a[2].saturating_add(a[3]) > w => return None,
        ConvertFToU => {
            let x = f(a[0]);
            let top = if to.bits() >= 64 {
                return None;
            } else {
                ones(to.bits()) as f64
            };
            if !(f64::from(x) > -1.0 && f64::from(x) < top + 1.0) {
                return None;
            }
        }
        ConvertFToS => {
            let x = f64::from(f(a[0]));
            if to.bits() != 32 || !(x > -2_147_483_649.0 && x < 2_147_483_648.0) {
                return None;
            }
        }
        ConvertUToF => {
            // (rounding is the card's: only what a float holds)
            if (a[0] as f32) as f64 != a[0] as f64 {
                return None;
            }
        }
        ConvertSToF => {
            let x = sign_extend(a[0], w as u32);
            if (x as f32) as f64 != x as f64 {
                return None;
            }
        }
        // Correctly rounded, but the card picks the rounding: only exact results.
        FAdd | FSub | FMul => {
            if from != Kind::Float(32) || !plain(a[0]) || !plain(a[1]) {
                return None;
            }
            let (x, y) = (f64::from(f(a[0])), f64::from(f(a[1])));
            let exact = match op {
                FAdd => x + y,
                FSub => x - y,
                _ => x * y,
            };
            // (a sum in f64 is itself rounded when the exponents are far apart)
            if op != FMul && exact.is_finite() {
                let (big, small) = if x.abs() > y.abs() { (x, y) } else { (y, x) };
                if small != 0.0 && big != 0.0 && big.abs() / small.abs() > 1e8 {
                    return None;
                }
            }
            if exact.is_nan() || f64::from(exact as f32) != exact || !plain(canon(exact as f32)) {
                return None;
            }
        }
        FNegate => {
            if from != Kind::Float(32) || !plain(a[0]) {
                return None;
            }
        }
        // Not correctly rounded on every card.
        FDiv | FRem => return None,
        op if op.is_float_compare() && !(a.iter().all(|&x| plain(x) || f(x).is_nan())) => {
            return None;
        }
        Ext => match lits[0] {
            glsl::U_MIN
            | glsl::U_MAX
            | glsl::S_MIN
            | glsl::S_MAX
            | glsl::S_ABS
            | glsl::S_SIGN
            | glsl::FIND_I_LSB..=glsl::FIND_U_MSB => {}
            glsl::F_ABS
            | glsl::F_SIGN
            | glsl::FLOOR
            | glsl::CEIL
            | glsl::TRUNC
            | glsl::ROUND_EVEN
            | glsl::F_MIN
            | glsl::F_MAX
            | glsl::N_MIN
            | glsl::N_MAX
            | glsl::F_CLAMP
            | glsl::N_CLAMP
                if a.iter().all(|&x| plain(x)) => {}
            // (every card gets the root of these right)
            glsl::SQRT if matches!(f(a[0]), 0.0 | 1.0) => {}
            glsl::FMA if a.iter().all(|&x| plain(x)) => {
                let p = fold(FMul, &[], to, from, &a[..2])?;
                return fold(FAdd, &[], to, from, &[p, a[2]]);
            }
            _ => return None,
        },
        _ => {}
    }
    run(op, lits, to, from, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    const U: Kind = Kind::Int {
        bits: 32,
        signed: false,
    };
    const F: Kind = Kind::Float(32);

    #[test]
    fn halves_go_there_and_back() {
        for h in 0..0x1_0000u32 {
            let x = half_to_f32(h);
            if x.is_nan() {
                assert_eq!(f32_to_half(x) & 0x7fff, 0x7e00);
            } else {
                assert_eq!(f32_to_half(x), h, "{h:#x} {x}");
            }
        }
        // Ties go to the even half; just above and below do not tie.
        assert_eq!(f32_to_half(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_half(f32::from_bits(0x3f80_1001)), 0x3c01);
        assert_eq!(f32_to_half(65519.9), 0x7bff);
        assert_eq!(f32_to_half(65520.0), 0x7c00);
    }

    #[test]
    fn folds_only_what_every_card_agrees_on() {
        let bits = |x: f32| u64::from(x.to_bits());
        let two = |op, x: f32, y: f32| fold(op, &[], F, F, &[bits(x), bits(y)]);
        assert_eq!(two(Op::FAdd, 1.0, 2.0), Some(bits(3.0)));
        assert_eq!(two(Op::FAdd, 1.0, 1e-9), None, "rounds");
        assert_eq!(two(Op::FMul, 0.1, 0.1), None, "rounds");
        assert_eq!(two(Op::FMul, 1e-38, 0.5), None, "a denormal");
        assert_eq!(two(Op::FMul, 0.0, f32::INFINITY), None, "a NaN");
        assert_eq!(two(Op::FSub, -0.0, 0.0), Some(bits(-0.0)));
        assert_eq!(two(Op::FDiv, 1.0, 3.0), None);
        let shl = |x, k| fold(Op::ShiftLeftLogical, &[], U, U, &[x, k]);
        assert_eq!(shl(3, 31), Some(0x8000_0000));
        assert_eq!(shl(3, 32), None);
        let to_u = |x: f32| fold(Op::ConvertFToU, &[], U, F, &[bits(x)]);
        assert_eq!(to_u(3.9), Some(3));
        assert_eq!(to_u(-0.5), Some(0));
        assert_eq!(to_u(-1.0), None);
        assert_eq!(to_u(4_294_967_296.0), None);
        assert_eq!(to_u(f32::NAN), None);
    }

    #[test]
    fn narrow_numbers_keep_to_their_width() {
        let u16_ = Kind::Int {
            bits: 16,
            signed: true,
        };
        assert_eq!(run(Op::IAdd, &[], u16_, u16_, &[0xffff, 2]), Some(1));
        assert_eq!(
            run(Op::SConvert, &[], U, u16_, &[0x8000]),
            Some(0xffff_8000)
        );
        assert_eq!(
            run(Op::SLessThan, &[], Kind::Bool, u16_, &[0xffff, 0]),
            Some(1)
        );
        assert_eq!(run(Op::BitReverse, &[], U, U, &[1]), Some(0x8000_0000));
        let msb = |x| run(Op::Ext, &[glsl::FIND_U_MSB], U, U, &[x]);
        assert_eq!(
            (msb(0), msb(1), msb(0x8000_0000)),
            (Some(0xffff_ffff), Some(0), Some(31))
        );
        let smsb = |x| run(Op::Ext, &[glsl::FIND_S_MSB], U, U, &[x]);
        assert_eq!(smsb(0xffff_ffff), Some(0xffff_ffff));
        assert_eq!(smsb(0xffff_fffe), Some(0));
    }
}
