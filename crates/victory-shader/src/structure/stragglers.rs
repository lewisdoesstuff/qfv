//! Loops and the lanes outside EXEC.
//!
//! On the console a lane whose EXEC bit is clear goes wherever its wave goes, and a loop ends for
//! it when it ends for the wave. Here each lane takes a branch on a lane mask by its own bit, and
//! outside EXEC that bit says "not me": `s_cbranch_vccnz out` never leaves, `s_cbranch_vccz top`
//! always goes back. A lane that comes to such a loop outside EXEC would run it for ever.
//!
//! None comes there as long as the branch that skips the loop when no lane wants it is each lane's
//! own. But lanes do come where that branch was left out (`ir::without_skips`), where the whole
//! wave takes it together ([`super::structure_wide`]) and the loop's own branches are the lane's
//! again (`emit::lower::turns`), and where the console's compiler saw no need for one.
//!
//! [`Lanes::stragglers`] follows such a lane round each loop, from the header with its EXEC bit
//! clear. If it can come back to the header, the ways out of the loop that ask a lane mask let it
//! leave: what the loop does it does for others, and the lane's registers are the same after any
//! number of rounds. (Where the mask asked is one all lanes have alike, a scalar condition held in
//! VCC, the lane goes by that instead, with the rest.) That such a lane does not come back to life
//! in a later round is proved first: its bit stays clear on every way back to the header.
//!
//! Scalar tests end a loop for every lane alike, and are left as they are. But for one kind: of a
//! number read from a lane's register (`v_readfirstlane_b32`). With no lane of the wave in EXEC
//! nothing writes that register, so what the loop waits for never comes. Where a wave can come to
//! a loop so and the loop has no other test, the lanes outside leave by those.
//!
//! What cannot be helped so is named, for the forms that would send lanes there to be refused:
//! [`super::Structured::stuck`] and [`super::Structured::needs_a_lane`].

use super::*;

/// How lanes outside EXEC at the header of a loop take a branch out of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Leave {
    /// EXEC at the loop's header.
    exec: Key,
    /// Whether the branch leaves when taken.
    out: bool,
    /// The branch asks a mask all lanes have alike: they go by it.
    follow: bool,
}

/// What [`Lanes::stragglers`] found.
#[derive(Default)]
pub(super) struct Found {
    /// Branches (by block) that are to let such lanes out, not yet known.
    pub(super) leave: Vec<(usize, Leave)>,
    pub(super) stuck: Vec<usize>,
    pub(super) needs_a_lane: Vec<usize>,
}

/// A natural loop: its header's place in the order, its blocks, and the edges back (by their
/// place among the header's).
struct Loop {
    header: usize,
    body: Vec<bool>,
    back: Vec<usize>,
}

impl Lanes<'_> {
    /// The per-lane condition `when` of `inst`, which closes block `b`, with what [`Leave`]s say.
    pub(super) fn let_out(&mut self, b: usize, inst: &Inst, mut when: Bool) -> Bool {
        for l in self.leave.get(&b).cloned().unwrap_or_default() {
            if l.follow {
                when = self.asked(inst).unwrap_or(when);
                continue;
            }
            let inside = self.mask(l.exec).0;
            when = if l.out {
                let outside = self.b.not(inside);
                self.b.or(when, outside)
            } else {
                self.b.and(when, inside)
            };
        }
        when
    }

    /// When `inst` is taken by the mask in VCC alone, whatever EXEC says.
    fn asked(&mut self, inst: &Inst) -> Option<Bool> {
        let taken = match inst.name() {
            "s_cbranch_vccnz" => true,
            "s_cbranch_vccz" => false,
            _ => return None,
        };
        let vcc = self.key(|r| inst.read(r), VCC)?;
        let vcc = self.mask(vcc).0;
        Some(if taken { vcc } else { self.b.not(vcc) })
    }

    fn loops(&self) -> Vec<Loop> {
        let n = self.p.blocks.len();
        let mut out = Vec::new();
        for (place, &h) in self.order.iter().enumerate() {
            let back: Vec<usize> = (0..self.incoming[h].len())
                .filter(|&k| {
                    let at = self.index[self.incoming[h][k].0];
                    at != usize::MAX && at >= place
                })
                .collect();
            if back.is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[h] = true;
            let mut work: Vec<usize> = back.iter().map(|&k| self.incoming[h][k].0).collect();
            while let Some(b) = work.pop() {
                if self.index[b] != usize::MAX && !std::mem::replace(&mut body[b], true) {
                    work.extend(self.incoming[b].iter().map(|e| e.0));
                }
            }
            out.push(Loop {
                header: h,
                body,
                back,
            });
        }
        out
    }

    /// EXEC as it is where the loop begins a round, and what each edge into the header brings of
    /// it (nothing where the loop leaves it alone).
    fn exec_at(&self, l: &Loop) -> Option<(Key, Option<Vec<Key>>)> {
        let block = &self.p.blocks[l.header];
        let joined = |c: u8| block.phis.iter().find(|f| f.reg == Reg::S(c));
        let edges = block.preds.len();
        match (
            joined(EXEC),
            self.p.wave64.then(|| joined(EXEC + 1)).flatten(),
        ) {
            (Some(lo), hi) if hi.is_some() || !self.p.wave64 => {
                let hi = hi.unwrap_or(lo);
                let args = (0..edges).map(|n| (lo.args[n], hi.args[n])).collect();
                Some(((lo.value, hi.value), Some(args)))
            }
            (None, None) => {
                // What the loop reads of EXEC from before it.
                let outside = |v: Value| {
                    let at = self.defs.get(&v).or(self.phis.get(&v));
                    at.is_none_or(|d| !l.body[d.0])
                };
                let blocks = self.order.iter().filter(|&&b| l.body[b]);
                blocks
                    .flat_map(|&b| &self.p.blocks[b].insts)
                    .filter_map(|i| self.key(|r| i.read(r), EXEC))
                    .find(|k| outside(k.0) && outside(k.1))
                    .map(|k| (k, None))
            }
            _ => None,
        }
    }

    /// Whether a lane has its own bit of `m` in every form: made of compares and scalars, not of
    /// numbers taken for masks.
    fn own_bit(&mut self, m: Bool) -> bool {
        let (mut seen, mut work) = (HashSet::new(), vec![m]);
        while let Some(m) = work.pop() {
            for a in self.b.support(m) {
                match a {
                    Atom::Lane(_) | Atom::Uniform(_) | Atom::Quad(_) => {}
                    Atom::Opaque(..) | Atom::Constant(_) => return false,
                    Atom::Phi(id) => {
                        if !seen.insert(id) {
                            continue;
                        }
                        let Some(j) = self.phi_joins.iter().find(|j| j.id == id) else {
                            return false;
                        };
                        for k in j.args.clone() {
                            work.push(self.mask(k).0);
                        }
                    }
                }
            }
        }
        true
    }

    /// That a lane outside EXEC at the header of `l` is outside the other masks joined there too,
    /// where that holds in every round: a waterfall loop keeps the lanes still to come in a mask
    /// of its own, which is EXEC again at each header. `inside` and `joined` as [`Self::exec_at`]
    /// gives them.
    fn outside_all(
        &mut self,
        l: &Loop,
        cond: &[Bool],
        inside: Bool,
        joined: Option<&[Key]>,
    ) -> Bool {
        let h = l.header;
        let mut masks: Vec<(Bool, Vec<Key>)> = Vec::new();
        for k in 0..self.phi_joins.len() {
            if self.phi_joins[k].block == h {
                let (id, args) = (self.phi_joins[k].id, self.phi_joins[k].args.clone());
                let atom = self.b.atom(Atom::Phi(id), self.index[h]);
                if atom != inside {
                    masks.push((atom, args));
                }
            }
        }
        // Assumed of all, and each that some edge does not keep it for is let go.
        loop {
            let mut within = Bool::TRUE;
            for (m, _) in &masks {
                let not = self.b.not(*m);
                let one = self.b.or(not, inside);
                within = self.b.and(within, one);
            }
            let before = masks.len();
            masks = std::mem::take(&mut masks)
                .into_iter()
                .filter(|(_, args)| {
                    (0..args.len()).all(|n| {
                        let (q, taken) = self.incoming[h][n];
                        let mut e = self.edge(cond[q], q, taken);
                        if l.back.contains(&n) {
                            e = self.b.and(e, within);
                        }
                        let m = self.mask(args[n]).0;
                        let e = self.b.and(e, m);
                        let then = match joined {
                            Some(args) => self.mask(args[n]).0,
                            None => inside,
                        };
                        self.b.implies(e, then)
                    })
                })
                .collect();
            if masks.len() == before {
                break;
            }
        }
        let mut out = self.b.not(inside);
        for (m, _) in masks {
            let not = self.b.not(m);
            out = self.b.and(out, not);
        }
        out
    }

    /// What a lane that enters `l` with its bit clear (`first`) knows on entering each of its
    /// blocks in that round.
    fn round(&mut self, l: &Loop, first: Bool) -> Vec<Bool> {
        let mut know = vec![Bool::FALSE; l.body.len()];
        know[l.header] = first;
        let blocks: Vec<usize> = (self.index[l.header] + 1..self.order.len())
            .map(|k| self.order[k])
            .filter(|&b| l.body[b])
            .collect();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for &s in &blocks {
                let mut c = Bool::FALSE;
                for (q, taken) in self.incoming[s].clone() {
                    if !l.body[q] {
                        continue;
                    }
                    let mut e = self.edge(know[q], q, taken);
                    if self.index[s] <= self.index[q] {
                        e = self.b.forget(e, self.index[s], &mut Map::default());
                    }
                    c = self.b.or(c, e);
                }
                changed |= std::mem::replace(&mut know[s], c) != c;
            }
            if !changed {
                break;
            }
        }
        know
    }

    /// Scalars a lane's register gave (`v_readfirstlane_b32`, `v_readlane_b32`), and what is made
    /// of them: with no lane in EXEC, whatever was left in that register.
    fn lanes_numbers(&self) -> HashSet<Value> {
        let mut found = HashSet::new();
        loop {
            let before = found.len();
            for block in &self.p.blocks {
                for phi in block.phis.iter().filter(|f| !matches!(f.reg, Reg::V(_))) {
                    if phi.args.iter().any(|a| found.contains(a)) {
                        found.insert(phi.value);
                    }
                }
                for i in &block.insts {
                    let lane = matches!(i.name(), "v_readfirstlane_b32" | "v_readlane_b32");
                    let scalar = matches!(i.fields, Fields::Sop { .. } | Fields::Smem { .. });
                    if lane || scalar && i.reads.iter().any(|r| found.contains(&r.1)) {
                        found.extend(i.writes.iter().map(|w| w.1));
                    }
                }
            }
            if found.len() == before {
                return found;
            }
        }
    }

    /// The loops a lane outside EXEC may go round for ever; see the module.
    /// `empty`: see [`super::structure_wide`].
    pub(super) fn stragglers(&mut self, cond: &[Bool], empty: &dyn Fn(usize) -> bool) -> Found {
        let mut found = Found::default();
        let loops = self.loops();
        let mut from_lanes = None;
        for l in &loops {
            let h = l.header;
            let Some((exec, joined)) = self.exec_at(l) else {
                continue;
            };
            let inside = self.mask(exec).0;
            if self.b.implies(cond[h], inside) {
                continue;
            }
            let outside = self.outside_all(l, cond, inside, joined.as_deref());
            let first = self.b.and(cond[h], outside);
            let know = self.round(l, first);
            let mut again = false;
            let mut out_for_good = true;
            for &k in &l.back {
                let (q, taken) = self.incoming[h][k];
                let e = self.edge(know[q], q, taken);
                if e == Bool::FALSE {
                    continue;
                }
                again = true;
                if let Some(args) = &joined {
                    let then = self.mask(args[k]).0;
                    let still_out = self.b.not(then);
                    out_for_good &= self.b.implies(e, still_out);
                }
            }
            if !again {
                continue;
            }
            // The branches out of the loop such a lane comes to: on a mask, or on a scalar.
            let around = loops
                .iter()
                .filter(|o| o.header != h && o.body[h])
                .min_by_key(|o| o.body.iter().filter(|b| **b).count());
            let mut ways: Vec<(usize, Leave)> = Vec::new();
            let mut scalar: Vec<(usize, Leave)> = Vec::new();
            let mut tests: Vec<Value> = Vec::new();
            let mut wave = false;
            for b in (0..l.body.len()).filter(|&b| l.body[b] && know[b] != Bool::FALSE) {
                let Exit::Branch { taken, not_taken } = self.p.blocks[b].exit else {
                    continue;
                };
                if l.body[taken] == l.body[not_taken] {
                    continue;
                }
                let to = if l.body[taken] { not_taken } else { taken };
                let last = self.p.blocks[b].insts.last().expect("a branch");
                // (not out of a loop around this one, where others would stay)
                let near = around.is_none_or(|o| o.body[to]);
                let leave = Leave {
                    exec,
                    out: l.body[not_taken],
                    follow: false,
                };
                if self.wide.contains(&b) {
                    // (the wave leaves, and takes the lane along)
                    wave = true;
                } else if self.wave_any[b].is_none() {
                    tests.extend(last.read(Reg::Scc));
                    if near {
                        scalar.push((b, leave));
                    }
                } else if near {
                    let asked = self.asked(last).map(|m| self.b.support(m));
                    let alike = asked.filter(|s| s.iter().all(|a| matches!(a, Atom::Uniform(_))));
                    if let Some(s) = &alike {
                        tests.extend(s.iter().filter_map(|a| match a {
                            Atom::Uniform(v) => Some(*v),
                            _ => None,
                        }));
                    }
                    let follow = alike.is_some();
                    ways.push((b, Leave { follow, ..leave }));
                }
            }
            let from_lanes = from_lanes.get_or_insert_with(|| self.lanes_numbers());
            let ends = tests.iter().any(|v| !from_lanes.contains(v));
            let lane = !tests.is_empty() && !ends;
            if ways.is_empty() && lane && empty(h) {
                ways = scalar;
            }
            if out_for_good && self.own_bit(inside) {
                let new = |w: &(usize, Leave)| {
                    let known = self.leave.get(&w.0);
                    !known.is_some_and(|k| k.contains(&w.1))
                };
                let more: Vec<_> = ways.into_iter().filter(new).collect();
                if !more.is_empty() {
                    found.leave.extend(more);
                    continue;
                }
            }
            if ends {
                continue;
            }
            if wave || lane {
                found.needs_a_lane.push(h);
            } else {
                found.stuck.push(h);
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::super::LEFT;
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// A wave32 program of `loops` under `v1 != 0`, with the branch that skips them, and without
    /// it: how many ways out let lanes outside go, and the loops they may never leave.
    fn both(loops: &[u32]) -> [(usize, usize); 2] {
        let mut words = vec![
            0x7D8A_0280, // v_cmp_ne_u32 vcc_lo, 0, v1
            0xBE90_037E, // s_mov_b32 s16, exec_lo
            0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
            0xBF88_0000 | loops.len() as u32,
        ];
        words.extend(loops);
        words.extend([0xBEFE_0310, 0xBF8C_0000, S_ENDPGM]); // s_mov_b32 exec_lo, s16
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 256).unwrap();
        // (also the skips that stay for what scalars alone end)
        crate::ir::idle_loops::TEST_ON.set(Some(false));
        let stripped = crate::ir::without_skips(&p, true).expect("a skip");
        crate::ir::idle_loops::TEST_ON.set(None);
        let seen = |st: Result<Structured, ShaderError>| (LEFT.get(), st.unwrap().traps());
        [seen(structure(&p)), seen(structure_stripped(&stripped))]
    }

    /// `do { v2 += v3 } while !(v2 == 0)`, asked of VCC: with VCC clear outside EXEC, a lane that
    /// is not in it stays.
    #[test]
    fn a_loop_vcc_ends_lets_the_lanes_outside_go() {
        let back = [
            0x4A04_0702, // v_add_nc_u32 v2, v2, v3
            0x7D84_0480, // v_cmp_eq_u32 vcc_lo, 0, v2
            0xBF86_FFFD, // s_cbranch_vccz -3
        ];
        assert_eq!(both(&back), [(0, 0), (1, 0)]);
        let out = [
            0x7D84_0480, // v_cmp_eq_u32 vcc_lo, 0, v2
            0xBF87_0002, // s_cbranch_vccnz +2
            0x4A04_0702,
            0xBF82_FFFC, // s_branch -4
        ];
        assert_eq!(both(&out), [(0, 0), (1, 0)]);
    }

    /// EXEC empty ends a loop for a lane outside it as it is: nothing changes, whatever other
    /// masks the loop keeps.
    #[test]
    fn a_loop_exec_ends_stays_as_it_is() {
        let narrowed = [
            0x4A04_0702, // v_add_nc_u32 v2, v2, v3
            0x7D8A_0480, // v_cmp_ne_u32 vcc_lo, 0, v2
            0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
            0xBF89_FFFC, // s_cbranch_execnz -4
        ];
        assert_eq!(both(&narrowed), [(0, 0), (0, 0)]);
        // A waterfall: the lanes still to come in s20, which is EXEC again at each round.
        let waterfall = [
            0xBE94_037E, // s_mov_b32 s20, exec_lo
            0x7E2A_0502, // v_readfirstlane_b32 s21, v2
            0x7DA4_0415, // v_cmpx_eq_u32 s21, v2
            0x4A08_0B04, // v_add_nc_u32 v4, v4, v5
            0x8A14_7E14, // s_andn2_b32 s20, s20, exec_lo
            0xBEFE_0314, // s_mov_b32 exec_lo, s20
            0xBF89_FFFA, // s_cbranch_execnz -6
        ];
        assert_eq!(both(&waterfall), [(0, 0), (0, 0)]);
    }

    /// Scalars end a loop for all lanes. But one that waits for a lane's register to change waits
    /// for ever if no lane is there to change it.
    #[test]
    fn a_loop_that_waits_for_a_lanes_register_lets_the_lanes_outside_go() {
        let counted = [
            0x4A04_0702, // v_add_nc_u32 v2, v2, v3
            0x8094_C114, // s_sub_u32 s20, s20, -1
            0xBF07_8814, // s_cmp_lg_u32 s20, 8
            0xBF85_FFFC, // s_cbranch_scc1 -4
        ];
        assert_eq!(both(&counted), [(0, 0), (0, 0)]);
        let register = [
            0x4A04_0702, // v_add_nc_u32 v2, v2, v3
            0x7E2A_0502, // v_readfirstlane_b32 s21, v2
            0xBF07_8015, // s_cmp_lg_u32 s21, 0
            0xBF85_FFFC, // s_cbranch_scc1 -4
        ];
        assert_eq!(both(&register), [(0, 0), (1, 0)]);
    }

    /// A lane whose bit the loop sets again is not let out; no other way ends the loop for it.
    #[test]
    fn a_lane_that_may_come_back_is_not_let_out() {
        let revived = [
            0x4A04_0702, // v_add_nc_u32 v2, v2, v3
            0x7D84_0480, // v_cmp_eq_u32 vcc_lo, 0, v2
            0xBEFE_03C1, // s_mov_b32 exec_lo, -1
            0xBF86_FFFC, // s_cbranch_vccz -4
        ];
        let [with, without] = both(&revived);
        assert_eq!(with.0 + without.0, 0);
        assert!(without.1 > 0);
    }
}
