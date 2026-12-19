//! Guard selects a later guard makes needless (`VICTORY_GUARD_TRIM`).
//!
//! The lowering writes a vector register under a guard (the lane runs the
//! instruction) as `v = select(g, x, old)` ([`Tag::Guard`]): lanes the guard
//! masks keep the old value. In the console's masked regions every write is
//! one, and a temporary made and used only inside its region carries a
//! select (and its old value) per write that no lane ever reads: in the
//! slowest compute programs (11-30, `cascadeshadows`) 42k of 214k
//! instructions were such selects, and the driver took up to 42 s on one.
//!
//! A use of `v` may read `x` instead when the user's result matters only in
//! lanes where `g` holds, since `v` is `x` there. A user's result matters
//! only there when
//! - it is a select whose condition implies `g` and `v` is only its true
//!   value (lanes where the condition fails never read it), or
//! - it computes per lane, with no effect and nothing undefined for any
//!   input (arithmetic, casts, compares, selects, extracts and the
//!   per-lane `dx.op` math), and each of its own uses is one where its
//!   result matters only in lanes where `g` holds.
//! A condition implies `g` when it is `g` or an `and` with a side that does.
//! Nothing else qualifies: phis, stores, branches, memory and texture reads,
//! handles, wave and quad operations (whose lanes read each other), and
//! integer division. Every decision is made on the module as the lowering
//! left it, then all are applied: no change makes any value matter in more
//! lanes than before, so each stays exact with the others. The selects left
//! without a use go with the dead-code pass.

use std::collections::HashMap;

use super::{Bin, Module, Op, Tag, Term, TypeDef, V};

/// Whether `VICTORY_GUARD_TRIM` is on: unset or `1` on, `0` off (part of the
/// translation, `TRANSLATION_SWITCHES`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GUARD_TRIM").map_or(DEFAULT, |v| v.trim() != "0"))
}

/// On (11-30): house run 907's captures match run 872's, all 4,338 plan
/// programs validate, and the 286 the trim changes most (every one whose
/// shape changed, and 200 more) run bit for bit as untrimmed
/// ([`tests::trim_runs_as_untrimmed`], 48 seeds each).
const DEFAULT: bool = true;

#[cfg(test)]
thread_local! {
    /// Tests: this setting whatever the switch says.
    pub(in crate::emit) static TEST_ON: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Tests: every use of every guard select reads the guarded value (wrong
    /// on purpose: the differential check must see it).
    static TEST_UNSOUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How deep [`Trim::only_under`] follows uses, and [`Trim::implies`] an
/// `and`: past it, a use counts as one that matters everywhere.
const DEPTH: u32 = 24;

/// `dx.op` calls that compute per lane with no effect and no undefined
/// input (by name, after `dx.op.`).
const LANE_MATH: [&str; 9] = [
    "unary",
    "binary",
    "tertiary",
    "quaternary",
    "dot",
    "legacy",
    "makeDouble",
    "splitDouble",
    "isSpecialFloat",
];

struct Trim<'a> {
    m: &'a Module,
    /// Users of each instruction: (user, or `None` for a branch).
    users: Vec<Vec<Option<u32>>>,
    lane_call: Vec<bool>,
    memo: HashMap<(u32, V), bool>,
}

impl Trim<'_> {
    /// Whether `c` being true means `g` is.
    fn implies(&self, c: V, g: V, depth: u32) -> bool {
        if c == g {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(i) = c else { return false };
        match self.m.insts[i as usize].op {
            Op::Bin(Bin::And, a, b)
                if self.m.types[self.m.insts[i as usize].ty.0 as usize] == TypeDef::Int(1) =>
            {
                self.implies(a, g, depth - 1) || self.implies(b, g, depth - 1)
            }
            _ => false,
        }
    }

    /// Whether instruction `i` computes per lane with no effect and nothing
    /// undefined.
    fn per_lane(&self, i: u32) -> bool {
        let inst = &self.m.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => {
                // The float forms share the codes and are defined for 0.
                matches!(
                    self.m.types[inst.ty.0 as usize],
                    TypeDef::Float | TypeDef::Double
                )
            }
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => self.lane_call[*f as usize],
            _ => false,
        }
    }

    /// Whether instruction `user`, which reads `v`, gives a result that
    /// matters only in lanes where `g` holds, as far as reading `v` goes.
    fn use_only_under(&mut self, user: u32, v: V, g: V, depth: u32) -> bool {
        #[cfg(test)]
        if TEST_UNSOUND.get() {
            return true;
        }
        if let Op::Select(c, t, f) = self.m.insts[user as usize].op
            && t == v
            && c != v
            && f != v
            && self.implies(c, g, DEPTH)
        {
            return true;
        }
        self.per_lane(user) && self.only_under(user, g, depth)
    }

    /// Whether every use of instruction `i` is one where its result matters
    /// only in lanes where `g` holds.
    fn only_under(&mut self, i: u32, g: V, depth: u32) -> bool {
        if depth == 0 {
            return false;
        }
        if let Some(&known) = self.memo.get(&(i, g)) {
            return known;
        }
        let users = self.users[i as usize].clone();
        let ok = !users.is_empty()
            && users.iter().all(|u| match u {
                Some(u) => self.use_only_under(*u, V::Inst(i), g, depth - 1),
                None => false,
            });
        self.memo.insert((i, g), ok);
        ok
    }
}

impl Module {
    /// See the module's notes: the uses of guard selects that may read the
    /// guarded value itself are made to. The number of uses changed.
    pub(crate) fn trim_guards(&mut self) -> usize {
        let n = self.insts.len();
        let mut users: Vec<Vec<Option<u32>>> = vec![Vec::new(); n];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                super::for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(d) = v
                        && users[d as usize].last() != Some(&Some(i))
                    {
                        users[d as usize].push(Some(i));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(d), ..)) = blk.term {
                users[d as usize].push(None);
            }
        }
        let lane_call = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or("");
                super::opt::effect(f) == super::opt::Effect::Pure
                    && LANE_MATH.iter().any(|p| name.starts_with(p))
            })
            .collect();
        let mut guards: Vec<u32> = self
            .tags
            .iter()
            .filter(|(_, t)| **t == Tag::Guard)
            .map(|(i, _)| *i)
            .collect();
        guards.sort_unstable();
        let mut t = Trim {
            m: self,
            users,
            lane_call,
            memo: HashMap::new(),
        };
        // (user, guard select, guarded value)
        let mut changes = Vec::new();
        for &s in &guards {
            let Op::Select(g, x, _) = t.m.insts[s as usize].op else {
                continue;
            };
            let v = V::Inst(s);
            for u in t.users[s as usize].clone().into_iter().flatten() {
                if t.use_only_under(u, v, g, DEPTH) {
                    changes.push((u, v, x));
                }
            }
        }
        for &(u, v, x) in &changes {
            super::opt::map_operands(
                &mut self.insts[u as usize].op,
                |o| if o == v { x } else { o },
            );
        }
        changes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;

    /// `x` and `old` from the arguments; `v = select(g, x, old)` tagged as a
    /// guard; then `f(v)` under the guard `h` and the given uses.
    struct T {
        m: Module,
        b: usize,
        g: V,
        x: V,
        v: V,
        f: V,
    }

    fn base() -> T {
        // Tags are kept only when the trim (or the census) is on.
        super::TEST_ON.set(Some(true));
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t]);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let store_ty = m.func_ty(void, vec![i32t]);
        let f = m.function("dx.op.storeOutput.i32", store_ty, None, false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, input, vec![k0]);
        let old = m.call(b, input, vec![k1]);
        let lane = m.call(b, input, vec![k2]);
        let g = m.cmp(b, pred::EQ, lane, k0);
        let v = m.select(b, g, x, old);
        m.tag(v, Tag::Guard);
        T { m, b, g, x, v, f }
    }

    fn store(t: &mut T, v: V) {
        t.m.call(t.b, t.f, vec![v]);
    }

    fn operands(m: &Module, v: V) -> Vec<V> {
        let V::Inst(i) = v else { panic!() };
        let mut out = Vec::new();
        for_each_operand(&m.insts[i as usize].op, |o| out.push(o));
        out
    }

    #[test]
    fn a_temporary_used_under_the_same_guard_reads_the_value() {
        let mut t = base();
        let one = t.m.i32(1);
        let y = t.m.bin(t.b, Bin::Add, t.v, one);
        let old2 = t.m.i32(7);
        let w = t.m.select(t.b, t.g, y, old2);
        t.m.tag(w, Tag::Guard);
        store(&mut t, w);
        assert_eq!(t.m.trim_guards(), 1);
        assert_eq!(operands(&t.m, y)[0], t.x);
    }

    #[test]
    fn a_narrower_guard_implies_the_first() {
        let mut t = base();
        let k = t.m.i32(3);
        let other = t.m.cmp(t.b, pred::EQ, t.x, k);
        let h = t.m.bin(t.b, Bin::And, other, t.g);
        let old2 = t.m.i32(7);
        let w = t.m.select(t.b, h, t.v, old2);
        store(&mut t, w);
        assert_eq!(t.m.trim_guards(), 1);
        assert_eq!(operands(&t.m, w)[1], t.x);
    }

    #[test]
    fn uses_that_can_see_masked_lanes_keep_the_select() {
        // Read outside any guard.
        let mut t = base();
        let v = t.v;
        store(&mut t, v);
        assert_eq!(t.m.trim_guards(), 0);
        // As the old value of a later write under the same guard: masked
        // lanes read it.
        let mut t = base();
        let k = t.m.i32(9);
        let w = t.m.select(t.b, t.g, k, t.v);
        store(&mut t, w);
        assert_eq!(t.m.trim_guards(), 0);
        // Under a guard that does not imply the first.
        let mut t = base();
        let k = t.m.i32(3);
        let h = t.m.cmp(t.b, pred::EQ, t.x, k);
        let old2 = t.m.i32(7);
        let w = t.m.select(t.b, h, t.v, old2);
        store(&mut t, w);
        assert_eq!(t.m.trim_guards(), 0);
        // Through integer division (undefined for a masked lane's 0).
        let mut t = base();
        let k = t.m.i32(100);
        let d = t.m.bin(t.b, Bin::UDiv, k, t.v);
        let old2 = t.m.i32(7);
        let w = t.m.select(t.b, t.g, d, old2);
        store(&mut t, w);
        assert_eq!(t.m.trim_guards(), 0);
    }

    #[test]
    fn off_unless_the_switch_or_a_test_says() {
        super::TEST_ON.set(Some(true));
        assert!(super::on());
        super::TEST_ON.set(Some(false));
        assert!(!super::on());
        super::TEST_ON.set(None);
    }

    /// The title's programs (`.console` containers in the folder the
    /// environment names, as `victory dxilq --dump` writes them), each
    /// translated with the trim off and on and run on one lane for many
    /// seeds (`interp`): the effects must be the same, bit for bit. Run by
    /// hand: `VICTORY_SHADER_LOOP_LIMIT=256 <test exe> trim_runs_as_untrimmed
    /// --ignored --nocapture` with the folder in `VICTORY` + `_TRIM_DIFF_DIR`.
    #[test]
    #[ignore = "needs a folder of the title's containers"]
    fn trim_runs_as_untrimmed() {
        differential(false, &|on| {
            super::TEST_ON.set(on);
            super::TEST_UNSOUND.set(
                on == Some(true)
                    && std::env::var_os(concat!("VICTORY", "_TRIM_DIFF_UNSOUND")).is_some(),
            );
        });
    }

    /// As [`trim_runs_as_untrimmed`], for `VICTORY_HOST_FLOAT`'s forms (the
    /// bits in `VICTORY` + `_TRIM_DIFF_FLOAT`, default all; 8 adds a form
    /// wrong on purpose) against the spelled-out ones, with the interpreter
    /// computing floats and feeding zeros of both signs, infinities and NaN
    /// (`interp::FLOATS`). The trim stays at its default both ways.
    #[test]
    #[ignore = "needs a folder of the title's containers"]
    fn host_float_runs_as_spelled_out() {
        let bits: u32 = std::env::var(concat!("VICTORY", "_TRIM_DIFF_FLOAT"))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(crate::emit::lower::host_float::ALL);
        differential(true, &|on| {
            crate::emit::lower::TEST_HOST_FLOAT.set(on.map(|on| if on { bits } else { 0 }));
        });
    }

    /// How many of the folder's programs (any files: containers) translate to
    /// other DXIL bytes with `VICTORY_HOST_FLOAT` at the bits in `VICTORY` +
    /// `_TRIM_DIFF_FLOAT` than with none: the pipelines a switch A/B makes
    /// again (the library keys on the code). Prints the changed hashes.
    #[test]
    #[ignore = "needs a folder of the title's containers"]
    fn host_float_changes() {
        let Some(dir) = std::env::var_os(concat!("VICTORY", "_TRIM_DIFF_DIR")) else {
            return;
        };
        let bits: u32 = std::env::var(concat!("VICTORY", "_TRIM_DIFF_FLOAT"))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(crate::emit::lower::host_float::MAX_MIN);
        crate::emit::lower::set_host_max_wave(32);
        crate::emit::shader::set_view_heap_limit(999_999);
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        files.sort();
        if let Some((i, n)) = std::env::var(concat!("VICTORY", "_TRIM_DIFF_SHARD"))
            .ok()
            .and_then(|s| {
                let (i, n) = s.split_once('/')?;
                Some((i.parse::<usize>().ok()?, n.parse::<usize>().ok()?))
            })
        {
            files = files.into_iter().skip(i).step_by(n.max(1)).collect();
        }
        let (mut same, mut changed, mut failed) = (0, 0, 0);
        for f in &files {
            let container = std::fs::read(f).unwrap();
            let mut out = Vec::new();
            for b in [0, bits] {
                crate::emit::lower::TEST_HOST_FLOAT.set(Some(b));
                out.push(crate::emit::translate(&container).ok().map(|s| s.dxil));
            }
            crate::emit::lower::TEST_HOST_FLOAT.set(None);
            match (&out[0], &out[1]) {
                (Some(a), Some(b)) if a == b => same += 1,
                (Some(_), Some(_)) => {
                    changed += 1;
                    println!("changed {}", f.file_stem().unwrap().to_string_lossy());
                }
                _ => failed += 1,
            }
        }
        println!(
            "{} programs: {same} the same, {changed} changed, {failed} not translated",
            files.len()
        );
    }

    /// Each program of the folder translated twice (`set(Some(false))`, then
    /// `set(Some(true))`; `set(None)` after) and run on [`interp`]'s seeds;
    /// `floats`: with [`interp::FLOATS`].
    fn differential(floats: bool, set: &dyn Fn(Option<bool>)) {
        use super::super::interp::{FLOATS, LAST, SEEDS};
        let Some(dir) = std::env::var_os(concat!("VICTORY", "_TRIM_DIFF_DIR")) else {
            return;
        };
        FLOATS.set(floats);
        let seeds: u64 = std::env::var(concat!("VICTORY", "_TRIM_DIFF_SEEDS"))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(48);
        crate::emit::lower::set_host_max_wave(32);
        crate::emit::shader::set_view_heap_limit(999_999);
        SEEDS.with(|s| *s.borrow_mut() = (0..seeds).collect());
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "console"))
            .collect();
        files.sort();
        // `i/n`: this process takes every n-th program from the i-th.
        if let Some((i, n)) = std::env::var(concat!("VICTORY", "_TRIM_DIFF_SHARD"))
            .ok()
            .and_then(|s| {
                let (i, n) = s.split_once('/')?;
                Some((i.parse::<usize>().ok()?, n.parse::<usize>().ok()?))
            })
        {
            files = files.into_iter().skip(i).step_by(n.max(1)).collect();
        }
        let (mut same, mut differ, mut capped, mut failed) = (0, Vec::new(), 0, 0);
        for f in &files {
            let container = std::fs::read(f).unwrap();
            let mut runs = Vec::new();
            for on in [false, true] {
                set(Some(on));
                LAST.with(|l| l.borrow_mut().clear());
                // Wave 21A, `VICTORY` + `_TRIM_DIFF_SPIRV` set: the module the direct SPIR-V
                // emitter reads (translated under its capture, as the vk game does); the
                // runs are taken before it writes, so its own failures don't count.
                let translated =
                    if std::env::var_os(concat!("VICTORY", "_TRIM_DIFF_SPIRV")).is_some() {
                        let layout = crate::emit_spirv::SpirvLayout {
                            user_data_words: 64,
                            view_heap_limit: 1_245_184,
                            ..Default::default()
                        };
                        crate::emit_spirv::translate_spirv(&container, &layout).is_ok()
                            || LAST.with(|l| !l.borrow().is_empty())
                    } else {
                        crate::emit::translate(&container).is_ok()
                    };
                if !translated {
                    failed += 1;
                }
                runs.push(LAST.with(|l| l.borrow().clone()));
            }
            set(None);
            let name = f.file_stem().unwrap().to_string_lossy().into_owned();
            let (off, on) = (&runs[0], &runs[1]);
            if off.is_empty() || off.len() != on.len() {
                println!("{name}: no runs ({} / {})", off.len(), on.len());
                differ.push(name);
                continue;
            }
            let mut bad = None;
            for (s, (a, b)) in off.iter().zip(on).enumerate() {
                if a.ended == "steps" || b.ended == "steps" {
                    capped += 1;
                    // Compare what both did before either stopped.
                    let n = a.effects.len().min(b.effects.len());
                    if a.effects[..n] != b.effects[..n] {
                        bad = Some(s);
                    }
                } else if a != b {
                    bad = Some(s);
                }
                if bad.is_some() {
                    break;
                }
            }
            match bad {
                None => same += 1,
                Some(s) => {
                    let (a, b) = (&off[s], &on[s]);
                    let at = a.effects.iter().zip(&b.effects).position(|(x, y)| x != y);
                    println!(
                        "{name}: seed {s} differs: {} vs {} effects, first difference at {at:?}: {:?} vs {:?}",
                        a.effects.len(),
                        b.effects.len(),
                        at.map(|i| &a.effects[i]),
                        at.map(|i| &b.effects[i])
                    );
                    differ.push(name);
                }
            }
        }
        SEEDS.with(|s| s.borrow_mut().clear());
        FLOATS.set(false);
        println!(
            "{} programs, {seeds} seeds each: {same} the same, {} differ, {capped} runs capped, {failed} translations failed",
            files.len(),
            differ.len()
        );
        assert!(differ.is_empty(), "differ: {differ:?}");
    }
}
