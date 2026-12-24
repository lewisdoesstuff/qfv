//! Loops that a wave without a lane in EXEC may not leave.
//!
//! The console never sends such a wave into the code behind `s_cbranch_execz`, so what a loop
//! there counts to may be anything: a number loaded from a record past the end of its list, or a
//! zero that `do { ... } while (++i != n)` runs past, because the test for it was in EXEC. A form
//! of the program without that branch ([`super::without_skips`]) sends the wave in, and the loop
//! goes round up to four billion times. (One that ends by a lane mask lets the lanes outside EXEC
//! go: `structure::stragglers`.)
//!
//! So a skip stays where a loop behind it is ended by scalars alone, unless what it counts to is in
//! the code, or another skip closer to it keeps the wave out.

use std::collections::{HashMap, HashSet};

use super::{Block, EXEC, Exit, Inst, Program, Reg, VCC, Value, reverse_postorder};
use crate::gfx10::{Fields, Operand};

/// The rounds up to which a loop counted in the code is followed.
const ROUNDS: usize = 1 << 16;

/// Whether skips stay for such loops: on unless `VICTORY_WAVE_IDLE_LOOPS=0`.
fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_IDLE_LOOPS").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The loops of a program that scalars alone end.
pub(super) struct Loops {
    /// Their headers.
    headers: Vec<usize>,
    /// Immediate dominators (the entry its own; `usize::MAX`: not reached).
    idom: Vec<usize>,
}

impl Loops {
    pub(super) fn new(p: &Program) -> Loops {
        let order = reverse_postorder(&p.blocks);
        let idom = idoms(&p.blocks, &order);
        let values = Values::new(p);
        let mut headers = Vec::new();
        for &header in order.iter().filter(|_| on()) {
            let mut latches = p.blocks[header].preds.clone();
            latches.retain(|&q| idom[q] != usize::MAX && above(&idom, header, q));
            if latches.is_empty() {
                continue;
            }
            let mut body = HashSet::from([header]);
            let mut work = latches.clone();
            while let Some(b) = work.pop() {
                if body.insert(b) {
                    work.extend(&p.blocks[b].preds);
                }
            }
            let l = Loop {
                header,
                latches,
                body,
            };
            if !l.lets_an_idle_wave_go(p, &values, &idom) {
                headers.push(header);
            }
        }
        Loops { headers, idom }
    }

    /// Whether the skip that ends block `b` has to stay: it alone keeps a wave without a lane in
    /// EXEC out of such a loop in `inside`, the blocks behind it.
    pub(super) fn need(&self, p: &Program, b: usize, inside: &[bool]) -> bool {
        self.headers
            .iter()
            .any(|&h| inside[h] && !self.kept_out(p, b, h))
    }

    /// Whether another skip than `b`'s, on every way to block `at`, leads past it.
    fn kept_out(&self, p: &Program, b: usize, mut at: usize) -> bool {
        loop {
            let up = self.idom[at];
            if up == at || up == b {
                return false;
            }
            if is_skip(&p.blocks[up])
                && let Exit::Branch { taken, not_taken } = p.blocks[up].exit
                && (not_taken == at && taken != at && p.blocks[at].preds == [up])
            {
                return true;
            }
            at = up;
        }
    }
}

fn is_skip(b: &Block) -> bool {
    b.insts
        .last()
        .is_some_and(|i| i.name() == "s_cbranch_execz")
}

/// Whether every way to `b` passes `a`.
fn above(idom: &[usize], a: usize, mut b: usize) -> bool {
    while a != b {
        if idom[b] == b || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    }
    true
}

fn idoms(blocks: &[Block], order: &[usize]) -> Vec<usize> {
    let mut number = vec![usize::MAX; blocks.len()];
    for (k, &b) in order.iter().enumerate() {
        number[b] = k;
    }
    let mut idom = vec![usize::MAX; blocks.len()];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &q in blocks[b].preds.iter().filter(|&&q| idom[q] != usize::MAX) {
                if new == usize::MAX {
                    new = q;
                    continue;
                }
                let (mut x, mut y) = (q, new);
                while x != y {
                    while number[x] > number[y] {
                        x = idom[x];
                    }
                    while number[y] > number[x] {
                        y = idom[y];
                    }
                }
                new = x;
            }
            changed |= std::mem::replace(&mut idom[b], new) != new;
        }
    }
    idom
}

struct Loop {
    header: usize,
    latches: Vec<usize>,
    body: HashSet<usize>,
}

impl Loop {
    /// Whether a wave without a lane in EXEC leaves the loop: by a lane mask, or after a count that
    /// is in the code.
    fn lets_an_idle_wave_go(&self, p: &Program, values: &Values, idom: &[usize]) -> bool {
        self.body.iter().any(|&b| {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                return false;
            };
            let (stays, leaves) = (self.body.contains(&not_taken), !self.body.contains(&taken));
            if stays != leaves {
                return false;
            }
            let last = p.blocks[b].insts.last().expect("a branch");
            let (asked, set) = match last.name() {
                "s_cbranch_scc0" => (Reg::Scc, false),
                "s_cbranch_scc1" => (Reg::Scc, true),
                "s_cbranch_vccz" => (Reg::S(VCC), false),
                "s_cbranch_vccnz" => (Reg::S(VCC), true),
                // EXEC, which is empty (and a debugger's bits)
                _ => return true,
            };
            let Some(v) = last.read(asked) else {
                return false;
            };
            values.of_lanes(v)
                || asked == Reg::Scc
                    && self.latches.iter().all(|&l| above(idom, b, l))
                    && values.counted(self, v, set == leaves)
        })
    }
}

/// What makes each value.
struct Values<'a> {
    p: &'a Program,
    made: HashMap<Value, Made<'a>>,
}

#[derive(Clone, Copy)]
enum Made<'a> {
    By(&'a Inst),
    /// A block's join.
    Join(usize, usize),
}

impl<'a> Values<'a> {
    fn new(p: &'a Program) -> Values<'a> {
        let mut made = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            let joins = block.phis.iter().enumerate();
            made.extend(joins.map(|(k, f)| (f.value, Made::Join(b, k))));
            for i in &block.insts {
                made.extend(i.writes.iter().map(|w| (w.1, Made::By(i))));
            }
        }
        Values { p, made }
    }

    /// Whether `v` is a mask of lanes or made of one: of EXEC or a compare's result.
    fn of_lanes(&self, v: Value) -> bool {
        let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let (mut seen, mut work) = (HashSet::new(), vec![v]);
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            match self.made.get(&v) {
                Some(Made::By(i)) if matches!(i.fields, Fields::Valu(_)) => {
                    if i.name().starts_with("v_cmp") {
                        return true;
                    }
                }
                Some(Made::By(i)) if matches!(i.fields, Fields::Sop { .. }) => {
                    if i.reads.iter().any(|r| exec(r.0)) {
                        return true;
                    }
                    work.extend(i.reads.iter().map(|r| r.1));
                }
                Some(&Made::Join(b, k)) => {
                    let phi = &self.p.blocks[b].phis[k];
                    if exec(phi.reg) {
                        return true;
                    }
                    work.extend(&phi.args);
                }
                _ => {}
            }
        }
        false
    }

    /// `v` before the moves from register to register that brought it here.
    fn root(&self, mut v: Value) -> Value {
        while let Some(Made::By(i)) = self.made.get(&v)
            && i.name() == "s_mov_b32"
            && let [(Reg::S(_), from)] = i.reads[..]
        {
            v = from;
        }
        v
    }

    /// The number `v` is in the code.
    fn number(&self, v: Value) -> Option<u32> {
        let Some(Made::By(i)) = self.made.get(&self.root(v)) else {
            return None;
        };
        match (i.name(), &i.fields) {
            ("s_mov_b32", Fields::Sop { src, .. }) => constant(src.first()?),
            ("s_movk_i32", Fields::Sop { imm, .. }) => (*imm).map(sign_extended),
            _ => None,
        }
    }

    /// The operands of the scalar instruction `i`: the immediate of SOPK the second.
    fn operands(&self, i: &Inst) -> Option<[Result<u32, Value>; 2]> {
        let Fields::Sop { dst, src, imm } = &i.fields else {
            return None;
        };
        let of = |op: &Operand| match *op {
            Operand::Scalar { code, dwords: 1 } => {
                let v = i.read(Reg::S(code))?;
                Some(self.number(v).ok_or(self.root(v)))
            }
            ref op => constant(op).map(Ok),
        };
        match (&src[..], *imm) {
            ([a, b], None) => Some([of(a)?, of(b)?]),
            ([a], Some(k)) if i.name().ends_with("_u32") => Some([of(a)?, Ok(u32::from(k))]),
            ([a], Some(k)) => Some([of(a)?, Ok(sign_extended(k))]),
            // `s_addk_i32`: its own register is the first
            ([], Some(k)) => Some([of(dst.as_ref()?)?, Ok(sign_extended(k))]),
            _ => None,
        }
    }

    /// Whether the test that made SCC (`scc`) comes to `out` in one of the first [`ROUNDS`] rounds
    /// of `l`, counting from a number in the code by one, to one.
    fn counted(&self, l: &Loop, scc: Value, out: bool) -> bool {
        let Some(Made::By(test)) = self.made.get(&scc) else {
            return false;
        };
        let Some(holds) = compare(test.name()) else {
            return false;
        };
        let (v, turned, end) = match self.operands(test) {
            Some([Err(v), Ok(k)]) => (v, false, k),
            Some([Ok(k), Err(v)]) => (v, true, k),
            _ => return false,
        };
        let block = &self.p.blocks[l.header];
        block.phis.iter().any(|phi| {
            let brought = |back: bool| {
                let edges = block.preds.iter().zip(&phi.args);
                let mut args = edges.filter(|(q, _)| l.latches.contains(q) == back);
                let first = self.root(*args.next()?.1);
                let same = |a: Value| {
                    let a = self.root(a);
                    a == first || self.number(a).is_some() && self.number(a) == self.number(first)
                };
                args.all(|(_, &a)| same(a)).then_some(first)
            };
            let Some((from, next)) = brought(false).zip(brought(true)) else {
                return false;
            };
            let Some((from, step)) = self.number(from).zip(self.step(next, phi.value)) else {
                return false;
            };
            let mut x = if v == phi.value {
                from
            } else if v == next {
                from.wrapping_add(step)
            } else {
                return false;
            };
            (0..ROUNDS).any(|_| {
                let is = if turned { holds(end, x) } else { holds(x, end) };
                x = x.wrapping_add(step);
                is == out
            })
        })
    }

    /// What `next` is above `v`, a number in the code.
    fn step(&self, next: Value, v: Value) -> Option<u32> {
        let Some(Made::By(i)) = self.made.get(&next) else {
            return None;
        };
        let operands = self.operands(i)?;
        match (i.name(), operands) {
            ("s_add_u32" | "s_add_i32" | "s_addk_i32", [Err(x), Ok(k)] | [Ok(k), Err(x)])
                if x == v =>
            {
                Some(k)
            }
            ("s_sub_u32" | "s_sub_i32", [Err(x), Ok(k)]) if x == v => Some(k.wrapping_neg()),
            _ => None,
        }
    }
}

fn sign_extended(k: u16) -> u32 {
    i32::from(k as i16) as u32
}

/// An operand that is an integer in the code.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some(192u32.wrapping_sub(u32::from(c))),
        Operand::Literal(k) => Some(k),
        _ => None,
    }
}

/// What the 32-bit scalar compare `name` says of its operands.
fn compare(name: &str) -> Option<fn(u32, u32) -> bool> {
    let what = name
        .strip_prefix("s_cmp_")
        .or_else(|| name.strip_prefix("s_cmpk_"))?;
    Some(match what {
        "eq_i32" | "eq_u32" => |a, b| a == b,
        "lg_i32" | "lg_u32" => |a, b| a != b,
        "gt_u32" => |a, b| a > b,
        "ge_u32" => |a, b| a >= b,
        "lt_u32" => |a, b| a < b,
        "le_u32" => |a, b| a <= b,
        "gt_i32" => |a, b| a as i32 > b as i32,
        "ge_i32" => |a, b| a as i32 >= b as i32,
        "lt_i32" => |a, b| (a as i32) < b as i32,
        "le_i32" => |a, b| a as i32 <= b as i32,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::TEST_ON;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn built(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        build(&code, true, 256).unwrap()
    }

    /// `if (v0 < s0) { body }`, or `if (!(v0 < s0)) return; body`.
    fn under(body: &[u32], early_out: bool) -> Program {
        let mut w = vec![
            0x7D88_0000,                                              // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0000 | (body.len() as u32 + u32::from(early_out)), // s_cbranch_execz
        ];
        w.extend_from_slice(body);
        w.push(if early_out { 0x7E04_0203 } else { 0xBEFE_040C });
        w.push(S_ENDPGM);
        built(&w)
    }

    /// How many skips the forms without them leave: of `body` in an `if`, deep and not, and behind
    /// an early-out.
    fn left(body: &[u32]) -> [usize; 3] {
        let skips = |p: &Program| p.blocks.iter().filter(|b| super::is_skip(b)).count();
        let (inner, early) = (under(body, false), under(body, true));
        let of = |p: &Program, q: Option<Program>| q.map_or(skips(p), |q| skips(&q));
        [
            of(&inner, without_skips(&inner, true)),
            of(&inner, without_skips(&inner, false)),
            of(&early, without_early_outs(&early)),
        ]
    }

    const FROM_ZERO: u32 = 0xBE94_0380; // s_mov_b32 s20, 0
    const WORK: u32 = 0x4A04_0702; // v_add_nc_u32 v2, v2, v3
    const UP: u32 = 0x8014_8114; // s_add_u32 s20, s20, 1
    /// `s_cbranch_scc1` back over the words so far but the first `before`.
    fn back(words: &mut Vec<u32>, before: usize) {
        let up = (words.len() + 1 - before) as u32;
        words.push(0xBF85_0000 | (up.wrapping_neg() & 0xFFFF));
    }

    /// `i = 0; do { work; i += 1 } while (test(i))`.
    fn counting(test: &[u32]) -> Vec<u32> {
        let mut w = vec![FROM_ZERO, WORK, UP];
        w.extend_from_slice(test);
        back(&mut w, 1);
        w
    }

    #[test]
    fn a_skip_stays_for_a_loop_whose_end_is_a_scalar_no_lane_needed() {
        // s_cmp_lg_u32 s20, s1; s_cmp_lt_u32 s20, s1
        for test in [0xBF07_0114, 0xBF0A_0114] {
            assert_eq!(left(&counting(&[test])), [1, 1, 1], "{test:#x}");
        }
        // Without the rule it goes, as before.
        TEST_ON.set(Some(false));
        assert_eq!(left(&counting(&[0xBF07_0114])), [0, 0, 0]);
        TEST_ON.set(None);
        // A number read from the first lane's register.
        let mut first = vec![
            WORK,
            0x7E2A_0502, // v_readfirstlane_b32 s21, v2
            0xBF07_8015, // s_cmp_lg_u32 s21, 0
        ];
        back(&mut first, 0);
        assert_eq!(left(&first), [1, 1, 1]);
    }

    #[test]
    fn a_count_in_the_code_needs_no_skip() {
        for test in [
            &[0xBF07_8814][..],          // s_cmp_lg_u32 s20, 8
            &[0xBF0A_1488],              // s_cmp_lt_u32 8, s20: not below it, out at once
            &[0xBF0A_FF14, 0x0000_1000], // s_cmp_lt_u32 s20, 0x1000
            &[0xB394_0400],              // s_cmpk_lt_i32 s20, 0x400
        ] {
            assert_eq!(left(&counting(test)), [0, 0, 0], "{test:x?}");
        }
        // Up to a number it steps over, it would go round for as long as any.
        assert_eq!(left(&counting(&[0xBF07_8014])), [1, 1, 1]); // s_cmp_lg_u32 s20, 0
    }

    #[test]
    fn a_loop_a_lane_mask_ends_needs_no_skip() {
        let mut lanes = vec![
            WORK,
            0x7D8A_0480, // v_cmp_ne_u32 vcc, 0, v2
            0x87FE_6A7E, // s_and_b64 exec, exec, vcc
            0xBF89_FFFC, // s_cbranch_execnz -4
        ];
        assert_eq!(left(&lanes), [0, 0, 0]);
        // SCC of the lanes still to come.
        lanes = vec![
            0xBE94_047E, // s_mov_b64 s[20:21], exec
            WORK,
            0x7DA2_0480, // v_cmpx_lt_u32 exec, 0, v2
            0x8A94_7E14, // s_andn2_b64 s[20:21], s[20:21], exec
            0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        ];
        back(&mut lanes, 1);
        assert_eq!(left(&lanes), [0, 0, 0]);
    }

    /// `if (a) { if (b) { loop } }`: the inner skip keeps the wave out, the outer one can go.
    #[test]
    fn the_skip_closest_to_the_loop_stays_alone() {
        let body = counting(&[0xBF07_0114]);
        let mut w = vec![
            0x7D88_0002,                     // v_cmp_gt_u32 vcc, s2, v0
            0xBE8E_246A,                     // s_and_saveexec_b64 s[14:15], vcc
            0xBF88_0000 | body.len() as u32, // s_cbranch_execz
        ];
        w.extend(body);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        assert_eq!(left(&w), [1, 1, 1]);
        let p = under(&w, false);
        let regions = skip_regions(&p, true);
        assert_eq!(regions.len(), 1);
        let outer = p.blocks.iter().position(super::is_skip).unwrap();
        assert_eq!(regions[0].0, outer);
    }
}
