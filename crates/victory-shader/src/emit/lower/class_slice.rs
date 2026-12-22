//! `VICTORY_MUL_CLASS_SLICE` (on unless `=0`; in the translation settings while on): which legacy
//! multiplies of a program that classifies floats keep the exact `0 × x = 0` form.
//!
//! A program with a `v_cmp(x)_class` expects NaN and infinities somewhere, so since 3f5db696f
//! (12-18, after vodka f9586a2) every legacy multiply of such a program kept the exact form
//! ([`super::Lower::legacy_mul`]). One test of one value did that for a whole program:
//! `CS_FinalGather_0` tests a scalar constant for an infinity once and paid four instructions
//! more on each of its 282 multiplies. Half the card time of the 250 hottest programs of a city
//! drive was in programs like it, and the rule was half of what their exact multiplies cost
//! (shaderperf, 12-19).
//!
//! The rule kept is the one [`crate::emit::bitcode::Module::may_be_non_finite`] already is for
//! reciprocals and logs: a multiply is exact where the value the program expects to be an
//! infinity or a NaN is right at it.
//! - A factor that is a tested value: the program says it may be an infinity, and `0 × inf`
//!   is where the plain product differs.
//! - A product that is a tested value: the test must see the class the console's product has.
//!
//! "Is" looks through what only moves a value (`v_mov_b32`, `s_mov_b32`, `v_cndmask_b32`, a
//! first-lane read, a join), not through arithmetic: a sum of a tested value is no more
//! followed than a sum of a reciprocal is. Every other multiply of the program is taken as in a
//! program without a class test (plain unless a factor may come straight from a reciprocal,
//! log, rsqrt or exp, or the program moves halves as bits).
//!
//! shortcut: not exact, like the plain product itself. A program whose class test is a final
//! clean-up of a colour had every multiply exact before and now has a plain product wherever no
//! producer is near; a NaN one makes there is caught by that same clean-up, which a program
//! without one (always plain) does not even have. Values are followed through registers only: a
//! tested value read from LDS, or written to it, ties the whole program as before.

use std::collections::{HashMap, HashSet};

use crate::emit::bitcode::legacy;
use crate::ir::{EXEC, Inst, Program, Reg, Value};

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the slice is taken (`VICTORY_MUL_CLASS_SLICE` unset or not `0`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MUL_CLASS_SLICE").map_or(true, |v| v.trim() != "0"))
}

/// What the switch adds to [`crate::emit::translation_settings`]: on by default, so unset keys
/// apart from before; `=0` adds nothing (the translation as before, byte for byte).
pub(crate) fn settings_key() -> &'static str {
    if on() { " mul-class-slice=1" } else { "" }
}

pub(super) fn is_class_test(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "v_cmp_class_f32" | "v_cmp_class_f16" | "v_cmpx_class_f32" | "v_cmpx_class_f16"
    )
}

/// A register that holds a value (EXEC only says which lanes run).
fn data(reg: Reg) -> bool {
    !matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

/// An instruction whose result is one of the values it reads, unchanged.
fn moves(inst: &Inst) -> bool {
    matches!(
        inst.name(),
        "v_mov_b32" | "s_mov_b32" | "s_mov_b64" | "v_cndmask_b32" | "v_readfirstlane_b32"
    ) || swizzles(inst)
}

/// `ds_swizzle_b32` hands a value to another lane and touches no memory. (Before
/// `VICTORY_MUL_NARROW` it counted as LDS: one of a tested value, as a derivative takes it, tied
/// all of a pixel program's multiplies, up to 1,085 of them in the largest material programs.)
fn swizzles(inst: &Inst) -> bool {
    inst.name() == "ds_swizzle_b32" && legacy::narrow()
}

/// Whether `inst` reads or writes group memory.
fn in_lds(inst: &Inst) -> bool {
    inst.name().starts_with("ds_") && !swizzles(inst)
}

/// The values `p`'s class tests read, wherever moves and joins take them from or to.
/// `None`: the whole program (a tested value goes through LDS).
pub(super) fn tied(p: &Program) -> Option<HashSet<Value>> {
    enum Def {
        Inst(usize, usize),
        Phi(usize, usize),
    }
    let mut defs: HashMap<Value, Def> = HashMap::new();
    let mut inst_users: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut phi_users: HashMap<Value, Vec<Value>> = HashMap::new();
    let mut seeds = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, Def::Phi(b, k));
            for &a in &phi.args {
                phi_users.entry(a).or_default().push(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                defs.insert(w, Def::Inst(b, i));
            }
            for &(r, v) in &inst.reads {
                if data(r) {
                    inst_users.entry(v).or_default().push((b, i));
                    if is_class_test(inst) {
                        seeds.push(v);
                    }
                }
            }
        }
    }
    let mut tied: HashSet<Value> = seeds.iter().copied().collect();
    // where a tested value was moved from
    let mut work = seeds.clone();
    while let Some(v) = work.pop() {
        match defs.get(&v) {
            Some(&Def::Inst(b, i)) => {
                let inst = &p.blocks[b].insts[i];
                if in_lds(inst) {
                    return None;
                }
                if moves(inst) {
                    for &(r, x) in &inst.reads {
                        if data(r) && tied.insert(x) {
                            work.push(x);
                        }
                    }
                }
            }
            Some(&Def::Phi(b, k)) => {
                for &x in &p.blocks[b].phis[k].args {
                    if tied.insert(x) {
                        work.push(x);
                    }
                }
            }
            // a program input
            None => {}
        }
    }
    // where a tested value is moved to
    let mut fwd: HashSet<Value> = seeds.iter().copied().collect();
    let mut work = seeds;
    while let Some(v) = work.pop() {
        for &(b, i) in inst_users.get(&v).map_or(&[][..], |u| u) {
            let inst = &p.blocks[b].insts[i];
            if in_lds(inst) {
                return None;
            }
            if moves(inst) {
                for &(r, x) in &inst.writes {
                    if data(r) && fwd.insert(x) {
                        work.push(x);
                    }
                }
            }
        }
        for &x in phi_users.get(&v).map_or(&[][..], |u| u) {
            if fwd.insert(x) {
                work.push(x);
            }
        }
    }
    tied.extend(fwd);
    Some(tied)
}

/// Whether `inst` reads or writes one of `tied`'s values.
pub(super) fn touches(tied: &HashSet<Value>, inst: &Inst) -> bool {
    inst.reads
        .iter()
        .chain(&inst.writes)
        .any(|&(r, v)| data(r) && tied.contains(&v))
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 0xBF81_0000;

    /// `v_mul_legacy_f32 vd, va, vb`.
    fn mul(d: u32, a: u32, b: u32) -> u32 {
        0x0E00_0000 | d << 17 | b << 9 | 0x100 | a
    }

    /// `v_add_f32 vd, va, vb`.
    fn add(d: u32, a: u32, b: u32) -> u32 {
        0x0600_0000 | d << 17 | b << 9 | 0x100 | a
    }

    /// `v_mov_b32 vd, vs`.
    fn mov(d: u32, s: u32) -> u32 {
        0x7E00_0200 | d << 17 | 0x100 | s
    }

    /// `v_cmp_class_f32 s0, vn, 3`.
    fn class(n: u32) -> [u32; 2] {
        [0xD488_0000, 0x0001_0700 | n]
    }

    fn program(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 16).expect("ir::build")
    }

    /// Which of the program's legacy multiplies are tied, in code order.
    fn muls(p: &Program) -> Vec<bool> {
        let tied = tied(p).expect("no LDS");
        let names: Vec<&str> = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .map(Inst::name)
            .collect();
        assert!(names.contains(&"v_mul_legacy_f32"), "{names:?}");
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name() == "v_mul_legacy_f32")
            .map(|i| touches(&tied, i))
            .collect()
    }

    /// The product a class test reads is tied, also when a move stands between them; another
    /// product is not.
    #[test]
    fn a_product_the_test_reads_is_tied() {
        let c = class(4);
        let p = program(&[mul(4, 0, 1), mul(5, 2, 3), c[0], c[1], END]);
        assert_eq!(muls(&p), [true, false]);
        let c = class(6);
        let p = program(&[mul(4, 0, 1), mul(5, 2, 3), mov(6, 4), c[0], c[1], END]);
        assert_eq!(muls(&p), [true, false]);
    }

    /// A product that only goes into the sum a test reads is not: arithmetic is not followed.
    #[test]
    fn a_product_behind_arithmetic_is_not_tied() {
        let c = class(7);
        let p = program(&[mul(4, 0, 1), add(7, 4, 2), c[0], c[1], END]);
        assert_eq!(muls(&p), [false]);
    }

    /// A factor that is a tested value (or a copy of it) may be an infinity: tied. A factor
    /// computed from one is not followed.
    #[test]
    fn a_tested_factor_is_tied() {
        let c = class(0);
        let p = program(&[
            c[0],
            c[1],
            mul(4, 0, 1),
            mov(8, 0),
            mul(9, 8, 1),
            add(6, 0, 2),
            mul(7, 6, 3),
            mul(5, 2, 3),
            END,
        ]);
        assert_eq!(muls(&p), [true, true, false, false]);
    }

    /// A program without a class test ties nothing.
    #[test]
    fn no_test_ties_nothing() {
        let p = program(&[mul(4, 0, 1), END]);
        assert_eq!(muls(&p), [false]);
    }

    /// A lane swizzle hands the tested value on, as a move does, and ties nothing else: it
    /// touches no group memory, which a load of a tested value does.
    #[test]
    fn a_swizzle_moves_and_a_group_memory_load_ties_all() {
        let c = class(8);
        let swizzle = [0xD8D4_80B1, 0x0800_0004]; // ds_swizzle_b32 v8, v4 offset:0x80B1
        let load = [0xD8D8_0000, 0x0800_0004]; // ds_read_b32 v8, v4
        let code =
            |ds: [u32; 2]| program(&[mul(4, 0, 1), mul(5, 2, 3), ds[0], ds[1], c[0], c[1], END]);
        assert_eq!(muls(&code(swizzle)), [true, false]);
        assert!(tied(&code(load)).is_none());
    }
}
