//! The blocks every thread of a group of several console waves runs, and as often as every
//! other thread: the only places the translation may put a group barrier of its own (a
//! console wave run as two host waves: the meetings around its LDS accesses, its exchanges).
//!
//! [`super::all_lane_blocks`] knows the per-lane branches only. A branch the wave takes as one
//! (on SCC, [`Atom::Uniform`], or taken wave-wide, [`Structured::wide`]) goes the same way in
//! every lane of one console wave, but not in every console wave of the group when its
//! condition depends on the wave: on EXEC (a per-lane loop's "lanes left" test,
//! `s_andn2_b64 s, s, exec; s_cbranch_scc1`), on a lane mask, on one lane's copy of a per-lane
//! value (`v_readfirstlane` of something made from the thread id), on LDS, on the wave's id
//! or the clock. A group barrier in such a loop runs a different number of times in the waves
//! of the group, which is undefined on the host: `CS_SortRayTiles` (a 256-thread radix sort,
//! its histogram and scatter loops `for (i = t * n; i < min(N, t * n + n); i++)`) paired the
//! barriers of different iterations, mixed its prefix sums and lost tiles.
//!
//! Values the same in every thread of the group: the user SGPRs and the group id, constants,
//! and what scalar and vector instructions make of only such values, loads from such
//! addresses included (the title does not race its own data), and the first lane's copy of
//! such a vector value. Everything else is taken to differ.
// shortcut: an LDS read is taken to differ even at an address the same in every thread (a
// count broadcast after the title's barrier is the same everywhere): such a branch only costs
// the split form (`emit` then takes two console lanes per host thread).

use std::collections::HashSet;

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::ComputeIo;
use crate::structure::{Atom, LaneExit, Structured};

/// Per IR block of a compute program run in groups of several console waves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::emit) struct GroupAll {
    /// Every thread of the group runs the block, as often as every other thread.
    pub all: Vec<bool>,
    /// The block is in a loop the threads of the group may leave at different iterations.
    pub looped: Vec<bool>,
}

/// Scalar instructions whose result is the wave's own.
const WAVE_SCALARS: &[&str] = &[
    "s_getreg_b32",
    "s_memtime",
    "s_memrealtime",
    "s_get_waveid_in_workgroup",
    "s_sendmsg_rtn_b32",
    "s_sendmsg_rtn_b64",
];

/// [`GroupAll`] of `p` (structured `st`, dispatched with `cs`). None with an indirect exit.
pub(in crate::emit) fn group_all(p: &Program, st: &Structured, cs: &ComputeIo) -> Option<GroupAll> {
    let n = st.exits.len();
    // blocks in a region of a branch that parts the group, and those branches
    let mut ctrl = vec![false; n];
    let regions = loop {
        let differ = variant(p, st, cs, &ctrl);
        let regions = super::regions_where(st, |_, when| {
            st.bools
                .support(when)
                .iter()
                .any(|a| !matches!(a, Atom::Uniform(v) if !differ.contains(v)))
        })?;
        let mut next = vec![false; n];
        for (d, region) in &regions {
            next[*d] = true;
            for (b, &r) in region.iter().enumerate() {
                next[b] |= r;
            }
        }
        // (monotone: more parting branches, more values that differ)
        if next == ctrl {
            break regions;
        }
        ctrl = next;
    };
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => preds[t].push(b),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                preds[taken].push(b);
                preds[not_taken].push(b);
            }
            LaneExit::End | LaneExit::Indirect => {}
        }
    }
    let mut all = vec![true; n];
    let mut looped = vec![false; n];
    for (d, region) in &regions {
        for (b, &r) in region.iter().enumerate() {
            if r {
                all[b] = false;
            }
        }
        // A loop the branch leaves: the blocks of its region that lead back to it, and the
        // branch's own block (which no region of its own holds).
        let mut seen = vec![false; n];
        let mut stack = vec![*d];
        let mut loops = false;
        while let Some(b) = stack.pop() {
            for &q in &preds[b] {
                if q == *d {
                    loops = true;
                } else if region[q] && !seen[q] {
                    seen[q] = true;
                    loops = true;
                    stack.push(q);
                }
            }
        }
        if loops {
            all[*d] = false;
            looped[*d] = true;
            for (b, &s) in seen.iter().enumerate() {
                looped[b] |= s;
            }
        }
    }
    Some(GroupAll { all, looped })
}

/// The values that may differ between the threads of a group, with `ctrl` the blocks a
/// branch that parts the group leads to, and those branches: a join after them is a value
/// that differs when its incoming ones are not all the same.
fn variant(p: &Program, st: &Structured, cs: &ComputeIo, ctrl: &[bool]) -> HashSet<Value> {
    let (ids, _) = cs.system_sgprs();
    let users = cs.user_sgprs();
    // the thread id, EXEC, the group's wave info, the scratch offset, SCC: not the same
    let mut out: HashSet<Value> = p
        .inputs
        .iter()
        .filter(|&&(r, _)| !matches!(r, Reg::S(c) if c < users || ids.contains(&Some(c))))
        .map(|&(_, v)| v)
        .collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = out.len();
        for &b in &order {
            let block = &p.blocks[b];
            let parted = block
                .preds
                .iter()
                .any(|&q| ctrl.get(q).copied().unwrap_or(true));
            for phi in &block.phis {
                if out.contains(&phi.value) {
                    continue;
                }
                // (a loop's own value coming round unchanged is no other value)
                let mut args = phi.args.iter().filter(|&&a| a != phi.value);
                let first = args.clone().next();
                let mixed = args.clone().any(|a| Some(a) != first);
                if args.any(|a| out.contains(a)) || mixed && parted {
                    out.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let guarded = st
                    .guards
                    .get(b)
                    .and_then(|g| g.get(i))
                    .is_some_and(|g| g.is_some());
                if differs(inst, guarded, &out) {
                    out.extend(inst.writes.iter().map(|w| w.1));
                } else if is_vector(&inst.fields) && !first_lane(inst.name()) {
                    // a lane mask or carry a vector instruction writes holds a bit per lane
                    out.extend(
                        inst.writes
                            .iter()
                            .filter(|w| matches!(w.0, Reg::S(_)))
                            .map(|w| w.1),
                    );
                }
            }
        }
        if out.len() == before {
            return out;
        }
    }
}

fn is_vector(f: &Fields) -> bool {
    !matches!(
        f,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    )
}

/// One lane's copy of a vector value, the same everywhere where that value is.
fn first_lane(name: &str) -> bool {
    matches!(name, "v_readfirstlane_b32" | "v_readlane_b32")
}

/// Whether what `inst` writes (`guarded`: only some lanes that reach it run it) may differ
/// between the threads of the group, with `out` the values that may.
fn differs(inst: &Inst, guarded: bool, out: &HashSet<Value>) -> bool {
    let name = inst.name();
    if WAVE_SCALARS.contains(&name) {
        return true;
    }
    if !is_vector(&inst.fields) {
        return inst.reads.iter().any(|r| out.contains(&r.1));
    }
    let mut srcs = Vec::new();
    if sources(&inst.fields, name, &mut srcs) {
        return true;
    }
    // A full write's old value stays only in lanes that do not run it (guarded: those differ
    // anyway); a partial one keeps part of it.
    let partial = name.contains("16")
        || matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_some() || v.opsel & 8 != 0);
    let reads = inst.reads.iter().any(|&(r, v)| {
        let exec = matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let old = matches!(r, Reg::V(_))
            && !partial
            && !srcs.contains(&r)
            && inst.writes.iter().any(|w| w.0 == r);
        !exec && !old && out.contains(&v)
    });
    reads
        || guarded && !first_lane(name)
        || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
        || name.starts_with("v_mbcnt")
        || name.starts_with("v_permlane")
        || name == "v_writelane_b32"
        || matches!(inst.fields, Fields::Ds { .. })
        || name.contains("atomic")
        || name.starts_with("scratch_")
}

/// The registers of a vector instruction's source operands into `out`; whether one is a
/// special source of the wave's own (`vccz`, `execz`, `lds_direct`).
fn sources(fields: &Fields, name: &str, out: &mut Vec<Reg>) -> bool {
    let mut odd = false;
    let mut add = |op: &Operand| match *op {
        Operand::Scalar { code, dwords } if code != NULL => {
            out.extend(
                (0..dwords.max(1))
                    .filter_map(|k| code.checked_add(k))
                    .map(Reg::S),
            );
        }
        Operand::Vector { reg, dwords } => {
            out.extend(
                (0..dwords.max(1))
                    .filter_map(|k| reg.checked_add(k))
                    .map(Reg::V),
            );
        }
        Operand::Const(251 | 252 | 254) => odd = true,
        _ => {}
    };
    let stores = name.contains("store") || name.contains("atomic");
    match fields {
        Fields::Valu(v) => v.src.iter().for_each(&mut add),
        Fields::Vintrp { src, attr, .. } => {
            add(src);
            add(attr);
        }
        Fields::Ds { addr, data, .. } => {
            addr.iter().chain(data).for_each(&mut add);
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            ..
        } => {
            [addr, rsrc, soffset].into_iter().for_each(&mut add);
            if stores {
                data.iter().for_each(&mut add);
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            addr.iter().chain([rsrc]).chain(sampler).for_each(&mut add);
            if stores {
                add(data);
            }
        }
        Fields::Flat {
            addr, data, saddr, ..
        } => {
            [addr, data, saddr].into_iter().flatten().for_each(&mut add);
        }
        _ => {}
    }
    odd
}
