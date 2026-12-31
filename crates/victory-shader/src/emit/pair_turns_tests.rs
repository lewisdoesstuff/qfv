//! The stretches a paired program runs one console lane at a time (`lower::turns`), against the
//! same program without them and against what the console gives.
//!
//! The programs are made up here ([`Maker`]): branches, loops of each lane's own length, masks
//! and scalars kept over them, and between them the operations that need the whole wave (lane
//! reads, bit counts of masks). [`expected`] follows them for the wave's 64 lanes as the console
//! runs them. Each is checked on the CPU ([`wave_interp`]) and, a few larger ones, on the card.

use super::TEST_LOOP_LIMIT;
use super::bitcode::wave_interp::{self, Ended};
use super::compute_pair_tests::{Asm, Form, ROW, lower_paired, native, paired_as, run, store};
use super::lower::turns::{LAST, TEST_LEAST, TEST_ON};

/// A source of numbers, the same for the same start.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// One of the integer registers v1..v4.
    fn int(&mut self) -> u8 {
        1 + self.below(4) as u8
    }
}

/// `k` compared (`op`: 0xC1 less, 0xC2 equal, 0xC4 greater, 0xC5 other) with `v<a> & 7`.
#[derive(Clone, Copy, Debug)]
struct Cond {
    op: u32,
    k: u32,
    a: u8,
}

impl Cond {
    fn holds(self, v: &[u32; 16]) -> bool {
        let x = v[usize::from(self.a)] & 7;
        match self.op {
            0xC1 => self.k < x,
            0xC2 => self.k == x,
            0xC4 => self.k > x,
            _ => self.k != x,
        }
    }
}

#[derive(Clone, Debug)]
enum Stmt {
    /// `v<d> = <op> v<a>, v<b>`, or with `k` for `v<a>`.
    Int { op: u32, d: u8, a: Src, b: u8 },
    /// The float registers v5 and v6.
    Float { op: u32, d: u8, a: Src, b: u8 },
    /// `v<d> ^= ` the lane's number.
    Lane { d: u8 },
    If {
        cond: Cond,
        then: Vec<Stmt>,
        other: Vec<Stmt>,
        /// Without the branches that skip a side no lane takes (never round a [`Stmt::Same`]:
        /// the console would not leave it).
        plain: bool,
    },
    /// `v<count> & 3` rounds, each lane its own number of them, and `first` once more than
    /// `body`: a lane leaves between the two.
    Loop {
        count: u8,
        first: Vec<Stmt>,
        body: Vec<Stmt>,
    },
    /// `k` rounds, the same for every lane that runs it, left by a test of VCC: what a lane
    /// outside EXEC never passes.
    Same { k: u32, way: Way, body: Vec<Stmt> },
    /// The lane's dword `slot` of shared memory is `v<a>`.
    Share { slot: u32, a: u8 },
    /// `v<d> ^= ` dword `slot` of the lane `v<of> & 63` names.
    Shared { d: u8, slot: u32, of: u8 },
    /// `v<d> ^= v<a>` of lane `lane`, running or not.
    ReadLane { d: u8, a: u8, lane: u32 },
    /// `v<d> += ` the running lanes `cond` holds in.
    Count { d: u8, cond: Cond },
    /// The kept mask: the running lanes `cond` holds in.
    Mask(Cond),
    /// `v<d> = mask ? v<b> : v<a>`.
    Pick { d: u8, a: u8, b: u8 },
    /// `v<d> += ` the lanes of the kept mask.
    CountMask { d: u8 },
    /// The kept scalar: a constant, or that much more than it was.
    Scalar { more: bool, k: u32 },
    /// `v<d> += ` the kept scalar.
    AddScalar { d: u8 },
}

/// How [`Stmt::Same`] is left.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// At its top, by `s_cbranch_vccnz`.
    Out,
    /// At its end: `s_cbranch_vccz` goes back.
    Back,
}

#[derive(Clone, Copy, Debug)]
enum Src {
    V(u8),
    /// An inline constant of 1..=64, or (float) 0.5 or 2.0 by its code.
    K(u32),
}

impl Src {
    fn code(self) -> u32 {
        match self {
            Src::V(r) => 256 + u32::from(r),
            Src::K(k) if k > 64 => k,
            Src::K(k) => 128 + k,
        }
    }
}

const ADD: u32 = 0x25;
const SUB: u32 = 0x26;
const AND: u32 = 0x1B;
const OR: u32 = 0x1C;
const XOR: u32 = 0x1D;
const SHL: u32 = 0x1A;
const SHR: u32 = 0x16;
const MUL24: u32 = 0x0B;
const ADD_F: u32 = 0x03;
const MUL_F: u32 = 0x08;
const HALF: u32 = 240;
const TWO: u32 = 244;

/// Dwords of shared memory each lane has.
const SLOTS: u64 = 4;

struct Maker {
    rng: Rng,
    /// Statements still to make.
    left: u32,
}

impl Maker {
    fn cond(&mut self) -> Cond {
        Cond {
            op: [0xC1, 0xC2, 0xC4, 0xC5][self.rng.below(4) as usize],
            k: self.rng.below(8) as u32,
            a: self.rng.int(),
        }
    }

    /// `mask`: whether the kept mask may be read. One written in a branch or a loop is not read
    /// after it, nor on the branch's other side (no compiler does: a lane that was elsewhere
    /// would find its bit cleared). The kept scalar is, everywhere: it holds what the wave last
    /// wrote, whoever ran.
    fn list(&mut self, depth: u32, mask: &mut bool, most: u64) -> Vec<Stmt> {
        let n = 1 + self.rng.below(most);
        let mut out = Vec::new();
        for _ in 0..n {
            if self.left == 0 {
                break;
            }
            self.left -= 1;
            out.push(self.stmt(depth, mask));
        }
        out
    }

    /// A list run in a branch or loop.
    fn inner(&mut self, depth: u32, mask: &mut bool, looped: bool) -> Vec<Stmt> {
        // (in a loop, what an earlier round wrote is not read either)
        let mut mine = *mask && !looped;
        let list = self.list(depth + 1, &mut mine, 7);
        *mask &= !any(&list, |s| matches!(s, Stmt::Mask(_)));
        list
    }

    fn stmt(&mut self, depth: u32, mask: &mut bool) -> Stmt {
        let d = self.rng.int();
        match self.rng.below(24) {
            0..=5 => {
                let op = [ADD, SUB, AND, OR, XOR, SHL, SHR, MUL24][self.rng.below(8) as usize];
                let shift = matches!(op, SHL | SHR);
                let a = if shift || self.rng.below(2) == 0 {
                    Src::K(1 + self.rng.below(if shift { 3 } else { 64 }) as u32)
                } else {
                    Src::V(self.rng.int())
                };
                let b = self.rng.int();
                Stmt::Int { op, d, a, b }
            }
            6..=8 => {
                let f = |r: &mut Rng| 5 + r.below(2) as u8;
                let (d, b) = (f(&mut self.rng), f(&mut self.rng));
                if self.rng.below(2) == 0 {
                    let a = Src::V(f(&mut self.rng));
                    Stmt::Float { op: ADD_F, d, a, b }
                } else {
                    let a = Src::K([HALF, TWO][self.rng.below(2) as usize]);
                    Stmt::Float { op: MUL_F, d, a, b }
                }
            }
            9 => Stmt::Lane { d },
            10..=12 if depth < 3 => {
                let cond = self.cond();
                let then = self.inner(depth, mask, false);
                let other = if self.rng.below(2) == 0 {
                    self.inner(depth, mask, false)
                } else {
                    Vec::new()
                };
                let same = |l: &[Stmt]| any(l, |s| matches!(s, Stmt::Same { .. }));
                let plain = self.rng.below(3) == 0 && !same(&then) && !same(&other);
                Stmt::If {
                    cond,
                    then,
                    other,
                    plain,
                }
            }
            20 if depth < 3 => Stmt::Same {
                k: 1 + self.rng.below(3) as u32,
                way: [Way::Out, Way::Back][self.rng.below(2) as usize],
                body: self.inner(depth, mask, true),
            },
            21 | 22 => Stmt::Share {
                slot: self.rng.below(SLOTS) as u32,
                a: d,
            },
            23 => Stmt::Shared {
                d,
                slot: self.rng.below(SLOTS) as u32,
                of: self.rng.int(),
            },
            13 if depth < 3 => {
                let count = self.rng.int();
                let first = if self.rng.below(2) == 0 {
                    self.inner(depth, mask, true)
                } else {
                    Vec::new()
                };
                let body = self.inner(depth, mask, true);
                Stmt::Loop { count, first, body }
            }
            // (what needs the wave: rarer inside a branch, or no stretch would be left)
            14 if depth == 0 || self.rng.below(4) == 0 => Stmt::ReadLane {
                d,
                a: self.rng.int(),
                lane: self.rng.below(64) as u32,
            },
            15 if depth == 0 || self.rng.below(4) == 0 => {
                let cond = self.cond();
                Stmt::Count { d, cond }
            }
            16 => {
                *mask = true;
                Stmt::Mask(self.cond())
            }
            17 if *mask => {
                if self.rng.below(3) == 0 {
                    Stmt::CountMask { d }
                } else {
                    let (a, b) = (self.rng.int(), self.rng.int());
                    Stmt::Pick { d, a, b }
                }
            }
            18 => Stmt::Scalar {
                more: self.rng.below(2) == 0,
                k: 1 + self.rng.below(64) as u32,
            },
            19 => Stmt::AddScalar { d },
            _ => Stmt::Int {
                op: ADD,
                d,
                a: Src::K(7),
                b: d,
            },
        }
    }
}

fn any(list: &[Stmt], f: fn(&Stmt) -> bool) -> bool {
    list.iter().any(|s| {
        f(s) || match s {
            Stmt::If { then, other, .. } => any(then, f) || any(other, f),
            Stmt::Loop { first, body, .. } => any(first, f) || any(body, f),
            Stmt::Same { body, .. } => any(body, f),
            _ => false,
        }
    })
}

/// The wave's registers.
struct Wave {
    v: Vec<[u32; 16]>,
    shared: Vec<u32>,
    mask: Vec<bool>,
    scalar: u32,
}

/// What the program stores: four dwords a thread, for one wave of 64.
fn expected(list: &[Stmt]) -> Vec<u32> {
    let mut w = Wave {
        v: (0..64u32)
            .map(|t| {
                let mut v = [0; 16];
                (v[0], v[1], v[2], v[3]) = (t, t + 3, t * 5, 60 - t.min(60));
                v[4] = 9;
                (v[5], v[6]) = ((t as f32).to_bits(), 1.0f32.to_bits());
                v
            })
            .collect(),
        shared: vec![0; 64 * SLOTS as usize],
        mask: vec![false; 64],
        scalar: 0,
    };
    follow(&mut w, list, &[true; 64]);
    w.v.iter()
        .flat_map(|v| [v[1] ^ (v[3] << 1), v[2].wrapping_add(v[4]), v[5], v[6]])
        .collect()
}

fn follow(w: &mut Wave, list: &[Stmt], on: &[bool; 64]) {
    let lanes = || (0..64).filter(|&l| on[l]);
    for s in list {
        match s {
            Stmt::Int { op, d, a, b } => {
                for l in lanes() {
                    let v = &mut w.v[l];
                    let x = match *a {
                        Src::V(r) => v[usize::from(r)],
                        Src::K(k) => k,
                    };
                    let y = v[usize::from(*b)];
                    v[usize::from(*d)] = match *op {
                        ADD => x.wrapping_add(y),
                        SUB => x.wrapping_sub(y),
                        AND => x & y,
                        OR => x | y,
                        XOR => x ^ y,
                        SHL => y << (x & 31),
                        SHR => y >> (x & 31),
                        _ => (x & 0xFF_FFFF).wrapping_mul(y & 0xFF_FFFF),
                    };
                }
            }
            Stmt::Float { op, d, a, b } => {
                for l in lanes() {
                    let v = &mut w.v[l];
                    let x = match *a {
                        Src::V(r) => f32::from_bits(v[usize::from(r)]),
                        Src::K(HALF) => 0.5,
                        Src::K(_) => 2.0,
                    };
                    let y = f32::from_bits(v[usize::from(*b)]);
                    let r = if *op == ADD_F { x + y } else { x * y };
                    v[usize::from(*d)] = r.to_bits();
                }
            }
            Stmt::Lane { d } => {
                for l in lanes() {
                    w.v[l][usize::from(*d)] ^= l as u32;
                }
            }
            Stmt::If {
                cond,
                then,
                other,
                plain,
            } => {
                let holds: Vec<bool> = w.v.iter().map(|v| cond.holds(v)).collect();
                for (list, want) in [(then, true), (other, false)] {
                    let on: [bool; 64] = std::array::from_fn(|l| on[l] && holds[l] == want);
                    // (what no branch skips the wave's scalars go through, lanes or none)
                    if on.contains(&true) || *plain {
                        follow(w, list, &on);
                    }
                }
            }
            Stmt::Same { k, body, .. } => {
                for _ in 0..*k {
                    follow(w, body, on);
                }
            }
            Stmt::Share { slot, a } => {
                for l in lanes() {
                    w.shared[*slot as usize * 64 + l] = w.v[l][usize::from(*a)];
                }
            }
            Stmt::Shared { d, slot, of } => {
                for l in lanes() {
                    let at = w.v[l][usize::from(*of)] & 63;
                    w.v[l][usize::from(*d)] ^= w.shared[(slot * 64 + at) as usize];
                }
            }
            Stmt::Loop { count, first, body } => {
                let rounds: Vec<u32> = w.v.iter().map(|v| v[usize::from(*count)] & 3).collect();
                // (the wave's scalars go through what it comes to with a lane or without one)
                let mut still: [bool; 64] = *on;
                for r in 0..4 {
                    follow(w, first, &still);
                    still = std::array::from_fn(|l| still[l] && r < rounds[l]);
                    if !still.contains(&true) {
                        break;
                    }
                    follow(w, body, &still);
                }
            }
            Stmt::ReadLane { d, a, lane } => {
                let x = w.v[*lane as usize][usize::from(*a)];
                for l in lanes() {
                    w.v[l][usize::from(*d)] ^= x;
                }
            }
            Stmt::Count { d, cond } => {
                let n = lanes().filter(|&l| cond.holds(&w.v[l])).count() as u32;
                for l in lanes() {
                    let x = &mut w.v[l][usize::from(*d)];
                    *x = x.wrapping_add(n);
                }
            }
            Stmt::Mask(cond) => {
                w.mask = (0..64).map(|l| on[l] && cond.holds(&w.v[l])).collect();
            }
            Stmt::Pick { d, a, b } => {
                for l in lanes() {
                    let from = if w.mask[l] { *b } else { *a };
                    w.v[l][usize::from(*d)] = w.v[l][usize::from(from)];
                }
            }
            Stmt::CountMask { d } => {
                let n = w.mask.iter().filter(|x| **x).count() as u32;
                for l in lanes() {
                    let x = &mut w.v[l][usize::from(*d)];
                    *x = x.wrapping_add(n);
                }
            }
            Stmt::Scalar { more, k } => {
                w.scalar = if *more { w.scalar.wrapping_add(*k) } else { *k };
            }
            Stmt::AddScalar { d } => {
                for l in lanes() {
                    let x = &mut w.v[l][usize::from(*d)];
                    *x = x.wrapping_add(w.scalar);
                }
            }
        }
    }
}

fn vop2(op: u32, d: u8, a: Src, b: u8) -> u32 {
    op << 25 | u32::from(d) << 17 | u32::from(b) << 9 | a.code()
}

const VCC: u32 = 106;
const EXEC: u32 = 126;
/// The kept mask, `s[12:13]`, and the kept scalar.
const MASK: u32 = 12;
const SCALAR: u32 = 6;

fn mov64(d: u32, a: u32) -> u32 {
    0xBE80_0400 | d << 16 | a
}

/// `cond` in VCC (v7 a scratch register).
fn compare(a: &mut Asm, c: Cond) {
    a.w(&[
        vop2(AND, 7, Src::K(7), c.a),
        0x7C00_0000 | c.op << 17 | 7 << 9 | Src::K(c.k).code(),
    ]);
}

fn assemble(a: &mut Asm, list: &[Stmt], depth: u32) {
    // (EXEC before the branch or loop, and the lanes of its first side)
    let (was, first) = (16 + 4 * depth, 18 + 4 * depth);
    for s in list {
        match s {
            Stmt::Int { op, d, a: x, b } | Stmt::Float { op, d, a: x, b } => {
                a.w(&[vop2(*op, *d, *x, *b)]);
            }
            Stmt::Lane { d } => a.w(&[
                0xD765_0007,
                0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
                0xD766_0007,
                0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
                vop2(XOR, *d, Src::V(7), *d),
            ]),
            Stmt::If {
                cond,
                then,
                other,
                plain,
            } => {
                let (no, end) = (a.label(), a.label());
                compare(a, *cond);
                a.w(&[
                    mov64(was, EXEC),
                    mov64(first, VCC),
                    0x87FE_0000 | VCC << 8 | EXEC, // s_and_b64 exec, exec, vcc
                ]);
                if !plain {
                    a.branch(0xBF88_0000, no); // s_cbranch_execz
                }
                assemble(a, then, depth + 1);
                a.here(no);
                if !other.is_empty() {
                    a.w(&[0x8AFE_0000 | first << 8 | was]); // s_andn2_b64 exec, was, first
                    if !plain {
                        a.branch(0xBF88_0000, end);
                    }
                    assemble(a, other, depth + 1);
                }
                a.here(end);
                a.w(&[mov64(EXEC, was)]);
            }
            Stmt::Loop { count, first, body } => {
                let (at, most) = (8 + depth as u8, 12 + depth as u8);
                let (top, done) = (a.label(), a.label());
                a.w(&[
                    vop2(AND, most, Src::K(3), *count),
                    0x7E00_0280 | u32::from(at) << 17, // v_mov_b32 at, 0
                    mov64(was, EXEC),
                ]);
                a.here(top);
                assemble(a, first, depth + 1);
                a.w(&[
                    // v_cmp_lt_u32 vcc, at, most
                    0x7C00_0000 | 0xC1 << 17 | u32::from(most) << 9 | Src::V(at).code(),
                    0x87FE_0000 | VCC << 8 | EXEC,
                ]);
                a.branch(0xBF88_0000, done);
                assemble(a, body, depth + 1);
                a.w(&[vop2(ADD, at, Src::K(1), at)]);
                a.branch(0xBF82_0000, top); // s_branch
                a.here(done);
                a.w(&[mov64(EXEC, was)]);
            }
            Stmt::Same { k, way, body } => {
                let at = 8 + depth as u8;
                let (top, done) = (a.label(), a.label());
                a.w(&[0x7E00_0280 | u32::from(at) << 17]); // v_mov_b32 at, 0
                a.here(top);
                // v_cmp_eq_u32 vcc, k, at
                let ended = 0x7C00_0000 | 0xC2 << 17 | u32::from(at) << 9 | Src::K(*k).code();
                if let Way::Out = way {
                    a.w(&[ended]);
                    a.branch(0xBF87_0000, done); // s_cbranch_vccnz
                }
                assemble(a, body, depth + 1);
                a.w(&[vop2(ADD, at, Src::K(1), at)]);
                match way {
                    Way::Out => a.branch(0xBF82_0000, top), // s_branch
                    Way::Back => {
                        a.w(&[ended]);
                        a.branch(0xBF86_0000, top); // s_cbranch_vccz
                    }
                }
                a.here(done);
            }
            // (v7 the byte address: v0 is the lane's number)
            Stmt::Share { slot, a: x } => a.w(&[
                vop2(SHL, 7, Src::K(2), 0),
                0xD834_0000 | slot << 8, // ds_write_b32 v7, v<a> offset:slot*256
                u32::from(*x) << 8 | 7,
            ]),
            Stmt::Shared { d, slot, of } => a.w(&[
                vop2(AND, 7, Src::K(63), *of),
                vop2(SHL, 7, Src::K(2), 7),
                0xD8D8_0000 | slot << 8, // ds_read_b32 v7, v7 offset:slot*256
                7 << 24 | 7,
                vop2(XOR, *d, Src::V(7), *d),
            ]),
            Stmt::ReadLane { d, a: x, lane } => a.w(&[
                0xD760_0007, // v_readlane_b32 s7, v<a>, lane
                Src::V(*x).code() | Src::K(*lane).code() << 9,
                XOR << 25 | u32::from(*d) << 17 | u32::from(*d) << 9 | 7,
            ]),
            Stmt::Count { d, cond } => {
                compare(a, *cond);
                a.w(&[
                    0xBE87_1000 | VCC, // s_bcnt1_i32_b64 s7, vcc
                    ADD << 25 | u32::from(*d) << 17 | u32::from(*d) << 9 | 7,
                ]);
            }
            Stmt::Mask(cond) => {
                compare(a, *cond);
                a.w(&[mov64(MASK, VCC)]);
            }
            Stmt::Pick { d, a: x, b } => a.w(&[
                0xD501_0000 | u32::from(*d), // v_cndmask_b32 v<d>, v<a>, v<b>, s[12:13]
                Src::V(*x).code() | Src::V(*b).code() << 9 | MASK << 18,
            ]),
            Stmt::CountMask { d } => a.w(&[
                0xBE87_1000 | MASK,
                ADD << 25 | u32::from(*d) << 17 | u32::from(*d) << 9 | 7,
            ]),
            Stmt::Scalar { more, k } => a.w(&[if *more {
                0x8100_0000 | SCALAR << 16 | Src::K(*k).code() << 8 | SCALAR // s_add_i32
            } else {
                0xBE80_0300 | SCALAR << 16 | Src::K(*k).code() // s_mov_b32
            }]),
            Stmt::AddScalar { d } => {
                a.w(&[ADD << 25 | u32::from(*d) << 17 | u32::from(*d) << 9 | SCALAR]);
            }
        }
    }
}

/// Bytes of shared memory `list` needs.
fn lds(list: &[Stmt]) -> u32 {
    let shares = |s: &Stmt| matches!(s, Stmt::Share { .. } | Stmt::Shared { .. });
    u32::from(any(list, shares)) * 256 * SLOTS as u32
}

/// `list` with its registers set up as [`expected`] has them, and its stores.
fn body(list: &[Stmt]) -> Vec<u32> {
    let mut a = Asm::new();
    a.w(&[
        vop2(ADD, 1, Src::K(3), 0),
        vop2(MUL24, 2, Src::K(5), 0),
        0x7E06_0280 | 60,           // v_mov_b32 v3, 60
        0x13 << 25 | 7 << 17 | 188, // v_min_u32 v7, 60, v0
        vop2(SUB, 3, Src::V(3), 7),
        0x7E08_0280 | 9,                      // v_mov_b32 v4, 9
        0x7E00_0000 | 5 << 17 | 6 << 9 | 256, // v_cvt_f32_u32 v5, v0
        0x7E00_0000 | 6 << 17 | 1 << 9 | 242, // v_mov_b32 v6, 1.0
        0xBE80_0300 | MASK << 16 | 128,       // s_mov_b32 s12, 0
        0xBE80_0300 | (MASK + 1) << 16 | 128, // s_mov_b32 s13, 0
        0xBE80_0300 | SCALAR << 16 | 128,     // s_mov_b32 s6, 0
    ]);
    if lds(list) != 0 {
        // Shared memory is nothing until it is written.
        a.w(&[0x7E00_0280 | 7 << 17]); // v_mov_b32 v7, 0
        a.w(&[vop2(SHL, 8, Src::K(2), 0)]);
        for slot in 0..SLOTS as u32 {
            a.w(&[0xD834_0000 | slot << 8, 7 << 8 | 8]);
        }
    }
    assemble(&mut a, list, 0);
    a.w(&[
        vop2(SHL, 3, Src::K(1), 3),
        vop2(XOR, 1, Src::V(1), 3),
        vop2(ADD, 2, Src::V(2), 4),
        ROW,
    ]);
    for (k, v) in [1, 2, 5, 6].into_iter().enumerate() {
        a.w(&store(v, 4 * k as u32));
    }
    a.done()
}

fn made(seed: u64, statements: u32) -> Vec<Stmt> {
    let mut m = Maker {
        rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
        left: statements,
    };
    let mut mask = true;
    let mut list = Vec::new();
    while m.left > 0 {
        list.extend(m.list(0, &mut mask, 12));
    }
    list
}

/// The card tests' programs.
const CARD: std::ops::Range<u64> = 1000..1032;

fn large(seed: u64) -> Vec<Stmt> {
    made(seed, 60 + 4 * (seed as u32 % 32))
}

/// Runs `f` with every stretch taken, however short.
fn all_stretches<R>(f: impl FnOnce() -> R) -> R {
    TEST_LEAST.set(Some(1));
    let r = f();
    TEST_LEAST.set(None);
    r
}

/// What the interpreted wave stored: the last lowering's module, one run. A run that does not end
/// is an error: every loop made here does, so a lane went round one for ever.
fn stored() -> Result<Vec<u32>, String> {
    let runs = wave_interp::LAST.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let [run] = &runs[..] else {
        panic!("{} runs", runs.len())
    };
    match &run.ended {
        Ended::Returned => {}
        Ended::Steps => return Err("a lane never leaves".into()),
        Ended::Parted(what) => return Err(what.clone()),
    }
    let mut out = vec![0; 4 * 64];
    for (what, a) in run.writes.iter().flatten() {
        assert!(what.starts_with("dx.op.rawBufferStore"), "{what}");
        out[a[2] as usize / 4] = a[4] as u32;
    }
    Ok(out)
}

/// Fails where `run`, given a program, does not store what the console does; names the smallest
/// program found that still fails.
fn check(
    list: &[Stmt],
    what: &str,
    on_card: bool,
    run: impl Fn(&[Stmt]) -> Result<Vec<u32>, String>,
) {
    let apart = |list: &[Stmt]| {
        let want = expected(list);
        let got = match run(list) {
            Ok(got) => got,
            Err(why) => return Some(why),
        };
        assert_eq!(got.len(), want.len());
        // The float registers, dwords 2 and 3, on a card: its compiler may add up a loop's sum
        // in one step, rounded once (the emitter writes no `NoContraction`).
        let near = |k: usize| {
            let [x, y] = [got[k], want[k]].map(f32::from_bits);
            on_card && k % 4 >= 2 && (x - y).abs() <= y.abs() * 1e-5
        };
        let k = (0..want.len()).find(|&k| got[k] != want[k] && !near(k))?;
        Some(format!(
            "dword {} of lane {}: {:#x}, the console {:#x}",
            k % 4,
            k / 4,
            got[k],
            want[k]
        ))
    };
    if apart(list).is_some() {
        let mut list = list.to_vec();
        while let Some(less) = smaller(&list).into_iter().find(|l| apart(l).is_some()) {
            list = less;
        }
        panic!("{what}: {}\n{list:#?}", apart(&list).unwrap());
    }
}

/// `list` with one statement less, or a branch or loop replaced by what it holds, each way.
fn smaller(list: &[Stmt]) -> Vec<Vec<Stmt>> {
    let mut out = Vec::new();
    for (k, s) in list.iter().enumerate() {
        let with = |new: Vec<Stmt>| {
            let mut l = list.to_vec();
            l.splice(k..=k, new);
            l
        };
        out.push(with(Vec::new()));
        match s {
            Stmt::If {
                cond,
                then,
                other,
                plain,
            } => {
                let plain = *plain;
                out.push(with(then.clone()));
                out.push(with(other.clone()));
                out.extend(smaller(then).into_iter().map(|then| {
                    let other = other.clone();
                    with(vec![Stmt::If {
                        cond: *cond,
                        then,
                        other,
                        plain,
                    }])
                }));
                out.extend(smaller(other).into_iter().map(|other| {
                    let then = then.clone();
                    with(vec![Stmt::If {
                        cond: *cond,
                        then,
                        other,
                        plain,
                    }])
                }));
            }
            Stmt::Same { k, way, body } => {
                out.push(with(body.clone()));
                let (k, way) = (*k, *way);
                out.extend(
                    smaller(body)
                        .into_iter()
                        .map(|body| with(vec![Stmt::Same { k, way, body }])),
                );
            }
            Stmt::Loop { count, first, body } => {
                out.push(with([first.clone(), body.clone()].concat()));
                let count = *count;
                out.extend(smaller(first).into_iter().map(|first| {
                    let body = body.clone();
                    with(vec![Stmt::Loop { count, first, body }])
                }));
                out.extend(smaller(body).into_iter().map(|body| {
                    let first = first.clone();
                    with(vec![Stmt::Loop { count, first, body }])
                }));
            }
            _ => {}
        }
    }
    out
}

/// 250 programs and the card tests' larger ones, each lowered in every [`Form`], run on the CPU:
/// all store what the console's wave stores.
#[test]
fn stretches_give_what_the_consoles_wave_gives() {
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (vec![1], 4_000_000));
    let mut with = [0; 3];
    let mut stretches = [0; 3];
    let n_seeds = if cfg!(debug_assertions) { 30 } else { 250 };
    let card_n = if cfg!(debug_assertions) {
        1
    } else {
        usize::MAX
    };
    for seed in (0..n_seeds).chain(CARD.into_iter().take(card_n)) {
        let list = if seed < n_seeds {
            made(seed, 10 + seed as u32 % 40)
        } else {
            large(seed)
        };
        for (k, form) in Form::ALL.into_iter().enumerate() {
            check(&list, &format!("program {seed}, {form:?}"), false, |list| {
                let native = native(&body(list), 64, lds(list));
                let lowered = all_stretches(|| lower_paired(&native, form));
                lowered.unwrap_or_else(|e| panic!("program {seed}, {form:?}: {e}\n{list:#?}"));
                let (paired, n) = LAST.get();
                assert!(paired && (form != Form::Both || n == 0));
                stored()
            });
            let n = LAST.get().1;
            with[k] += u32::from(n > 0);
            stretches[k] += n;
        }
    }
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (Vec::new(), 0));
    eprintln!("programs with stretches {with:?}, stretches {stretches:?}");
    let min_with = if cfg!(debug_assertions) { 12 } else { 120 };
    assert!(with[1] > min_with && stretches[2] > stretches[1]);
}

/// A limit on the rounds of a loop (`VICTORY_SHADER_LOOP_LIMIT`) leaves the stretches as they are,
/// and what programs give that stay below it.
#[test]
fn a_limit_on_rounds_keeps_the_stretches() {
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (vec![1], 4_000_000));
    let mut all = 0;
    let n_seeds = if cfg!(debug_assertions) { 20 } else { 120 };
    for seed in 0..n_seeds {
        let list = made(seed, 10 + seed as u32 % 40);
        let native = native(&body(&list), 64, lds(&list));
        for form in [Form::Turns, Form::Cut] {
            let lower = |limit| {
                TEST_LOOP_LIMIT.set(limit);
                let r = all_stretches(|| lower_paired(&native, form));
                TEST_LOOP_LIMIT.set(None);
                r.unwrap_or_else(|e| panic!("program {seed}, {form:?}: {e}\n{list:#?}"));
                (LAST.get().1, stored())
            };
            let (n, free) = lower(None);
            assert_eq!(lower(Some(64)), (n, free), "program {seed}, {form:?}");
            all += n;
        }
    }
    // A loop without an end, in a stretch: the limit ends it.
    let endless = [Stmt::Same {
        k: 0,
        way: Way::Back,
        body: vec![Stmt::Lane { d: 1 }],
    }];
    TEST_LOOP_LIMIT.set(Some(64));
    let r = all_stretches(|| lower_paired(&native(&body(&endless), 64, 0), Form::Cut));
    TEST_LOOP_LIMIT.set(None);
    r.unwrap();
    assert!(LAST.get().1 > 0);
    stored().unwrap();
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (Vec::new(), 0));
    let min_all = if cfg!(debug_assertions) { 8 } else { 50 };
    assert!(all > min_all, "{all}");
}

/// Larger ones on the card.
#[test]
fn gpu_stretches_give_what_the_consoles_wave_gives() {
    let least = paired_as(&native(&body(&[]), 64, 0), Form::Both).expect("lower");
    if run(&least, 4 * 64).is_none() {
        return;
    }
    let (mut ran, mut stretches) = (0, 0);
    for seed in CARD {
        let list = large(seed);
        for form in Form::ALL {
            let lower = |list: &[Stmt]| {
                let native = native(&body(list), 64, lds(list));
                all_stretches(|| paired_as(&native, form)).expect("lower")
            };
            check(&list, &format!("program {seed}, {form:?}"), true, |list| {
                Ok(run(&lower(list), 4 * 64).expect("the device"))
            });
            stretches += LAST.get().1;
            ran += 1;
        }
    }
    eprintln!("ran on the device: {ran} programs, {stretches} stretches, as the console");
}

/// Every program of the list in `VICTORY_TURNS_DIFF_LIST` (a console container a line) that runs
/// in pairs, with its stretches and without, on the CPU with made-up inputs: every
/// lane must write the same. `VICTORY_WAVE_PAIRS=always` takes all wave64 compute programs that
/// can. Run by hand: `<test exe> turns_run_as_without --ignored --nocapture`.
#[test]
#[ignore = "needs a list of the title's containers"]
fn turns_run_as_without() {
    let Some(list) = std::env::var_os("VICTORY_TURNS_DIFF_LIST") else {
        return;
    };
    let number = |name: &str, or: u64| {
        let v = std::env::var(name).ok();
        v.and_then(|v| v.parse().ok()).unwrap_or(or)
    };
    let seeds: Vec<u64> = (0..number("VICTORY_TURNS_DIFF_SEEDS", 8)).collect();
    super::lower::set_host_max_wave(32);
    super::shader::set_view_heap_limit(999_999);
    wave_interp::WHOLE_GROUP.set(true);
    wave_interp::SEEDS
        .with(|s| *s.borrow_mut() = (seeds.clone(), number("VICTORY_TURNS_DIFF_STEPS", 2_000_000)));
    let list = std::fs::read_to_string(list).unwrap();
    let (mut programs, mut stretches, mut alike, mut long, mut writes) = (0, 0, 0, 0, 0);
    let mut wrong: Vec<String> = Vec::new();
    for path in list.lines() {
        let name = std::path::Path::new(path).file_stem().unwrap();
        let name = name.to_string_lossy().into_owned();
        let container = std::fs::read(path).unwrap();
        let mut runs = Vec::new();
        for turns in [true, false] {
            TEST_ON.set(Some(turns));
            LAST.set((false, 0));
            let ok = super::translate(&container).is_ok();
            let (paired, n) = LAST.get();
            if !ok || !paired || turns && n == 0 {
                break;
            }
            stretches += n;
            runs.push(wave_interp::LAST.with(|l| std::mem::take(&mut *l.borrow_mut())));
        }
        TEST_ON.set(None);
        let [with, without] = &runs[..] else { continue };
        programs += 1;
        let mut bad = None;
        for (seed, (a, b)) in seeds.iter().zip(with.iter().zip(without)) {
            // (inputs both forms run long on say nothing; one that runs on where the other ends
            // would hang the card)
            if b.ended == Ended::Steps && a.ended == Ended::Steps {
                long += 1;
            } else if a == b && b.ended == Ended::Returned {
                alike += 1;
                writes += b.writes.iter().map(Vec::len).sum::<usize>();
            } else if bad.is_none() {
                let lane = (0..32).find(|&l| a.writes.get(l) != b.writes.get(l));
                let of = |r: &wave_interp::WaveRun| {
                    lane.and_then(|l| r.writes.get(l))
                        .cloned()
                        .unwrap_or_default()
                };
                let (x, y) = (of(a), of(b));
                let k = (0..x.len().max(y.len())).find(|&k| x.get(k) != y.get(k));
                bad = Some(format!(
                    "{name} seed {seed}: with turns {:?}, without {:?}, first lane apart {lane:?} \
                     ({} writes against {}), first write apart {k:?}: {:?} against {:?}",
                    a.ended,
                    b.ended,
                    x.len(),
                    y.len(),
                    k.and_then(|k| x.get(k)),
                    k.and_then(|k| y.get(k)),
                ));
            }
        }
        println!("{name}: {}", bad.as_deref().unwrap_or("alike"));
        wrong.extend(bad);
    }
    println!(
        "{programs} programs, {stretches} stretches: {alike} runs alike ({writes} writes), {long} \
         not finished, {} programs apart",
        wrong.len()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every program of the list in `VICTORY_TURNS_DIFF_LIST` that runs as two host waves per
/// console wave and can take two console lanes per host thread too, in both forms on the CPU
/// with made-up inputs: every console lane must write the same. Run by hand:
/// `<test exe> pairs_run_as_two_host_waves --ignored --nocapture`.
#[test]
#[ignore = "needs a list of the title's containers"]
fn pairs_run_as_two_host_waves() {
    let Some(list) = std::env::var_os("VICTORY_TURNS_DIFF_LIST") else {
        return;
    };
    let number = |name: &str, or: u64| {
        let v = std::env::var(name).ok();
        v.and_then(|v| v.parse().ok()).unwrap_or(or)
    };
    let seeds: Vec<u64> = (0..number("VICTORY_TURNS_DIFF_SEEDS", 4)).collect();
    super::lower::set_host_max_wave(32);
    super::shader::set_view_heap_limit(999_999);
    wave_interp::WHOLE_GROUP.set(true);
    wave_interp::SEEDS
        .with(|s| *s.borrow_mut() = (seeds.clone(), number("VICTORY_TURNS_DIFF_STEPS", 200_000)));
    let list = std::fs::read_to_string(list).unwrap();
    let (mut programs, mut empty, mut alike, mut long) = (0, 0, 0, 0);
    let mut wrong = Vec::new();
    for path in list.lines() {
        let name = std::path::Path::new(path).file_stem().unwrap();
        let name = name.to_string_lossy().into_owned();
        let container = std::fs::read(path).unwrap();
        let mut runs = Vec::new();
        for mode in [Some("always"), None] {
            super::TEST_PAIRS.set(mode);
            LAST.set((false, 0));
            let ok = super::translate(&container).is_ok();
            if !ok || LAST.get().0 != mode.is_some() {
                break;
            }
            runs.push(wave_interp::LAST.with(|l| std::mem::take(&mut *l.borrow_mut())));
        }
        super::TEST_PAIRS.set(None);
        let [pairs, split] = &runs[..] else { continue };
        programs += 1;
        let (mut bad, before) = (None, long);
        let (mut writes, mut shared) = (0, 0);
        for (seed, (a, b)) in seeds.iter().zip(pairs.iter().zip(split)) {
            // (one form that runs on where the other ends would hang the card; the paired form
            // counts two lanes' work, so it alone may run into the limit)
            let runs_on = [a, b].map(|r| r.ended == Ended::Steps);
            if runs_on[0] {
                long += 1;
                continue;
            }
            if runs_on[1] {
                bad.get_or_insert(format!("{name} seed {seed}: two waves run on"));
                continue;
            }
            match wave_interp::same_writes(a, b) {
                Ok((w, s)) => {
                    alike += 1;
                    writes += w;
                    shared += s;
                }
                Err(e) if bad.is_none() => bad = Some(format!("{name} seed {seed}: {e}")),
                Err(_) => {}
            }
        }
        // (a program that stored nothing in these runs has shown nothing)
        empty += usize::from(bad.is_none() && writes + shared == 0);
        println!(
            "{name}: {}, {writes} writes and {shared} shared dwords compared, {} of {} runs not \
             finished",
            bad.as_deref().unwrap_or("alike"),
            long - before,
            seeds.len()
        );
        wrong.extend(bad);
    }
    println!(
        "{programs} programs: {alike} runs alike, {long} not finished; {} programs apart, {empty} \
         without a store to compare",
        wrong.len()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
