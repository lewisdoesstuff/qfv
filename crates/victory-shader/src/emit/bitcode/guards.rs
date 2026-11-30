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

/// Off until the house picture check (11-30); then on.
const DEFAULT: bool = false;

#[cfg(test)]
thread_local! {
    /// Tests: this setting whatever the switch says.
    pub(in crate::emit) static TEST_ON: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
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
}
