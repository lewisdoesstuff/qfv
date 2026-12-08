//! T3.4 P1 (`VICTORY_WAVE_WATERFALL_LOCAL=1`, off by default; per program through the
//! overrides file): a console wave64 compute program whose only ties between the two 32-lane
//! halves of a wave are scalarisation idioms runs with each host wave as a wave of its own
//! (`with_local_waves_any`), before the forms that add group barriers (selective and deep skips,
//! wave-wide branches, two lanes per thread).
//!
//! The idioms (the console compiler's code for `WaveReadLaneFirst` / "scalarised" loops):
//! - the waterfall loop: `v_readfirstlane_b32 s, v`, a compare of `s` with `v` that narrows
//!   EXEC, the body with `s` uniform, the served lanes removed, a branch back while EXEC is not
//!   empty. Each half drains its own unique values, so the loop is exact per 32-lane half
//!   (counted only: `v_readfirstlane` does not cross halves on its own);
//! - a first live lane's value: `s_and_b64 m, x, exec`, `s_ff1_i32_b64 l, m`,
//!   `v_readlane_b32 s, v, l` (the next unique key of a scalarised loop);
//! - an agreement count: `s_bcnt1_i32_b64` of a mask compared only with another such count
//!   (`s_cmp_eq_u32` / `s_cmp_lg_u32`): "do all live lanes share the key", which picks the
//!   scalar or the vector path of the same work (the title ships both paths as twin programs,
//!   `CS_ProjDecalResolve_Scalarized` / `_Vectorized`).
//!
//! A half that takes the other path, or another first lane, computes the same values; what
//! still differs from the console is the order of the work, not its result.
//! Anything else that crosses halves (`v_mbcnt`, `v_writelane`, `ds_(b)permute`, other lane
//! reads or masks used as numbers) keeps the program on the forms before.

use super::*;

/// Whether P1 is on for the program being translated (the switch, or its override).
pub(in crate::emit) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let global = *ON.get_or_init(|| {
        std::env::var("VICTORY_WAVE_WATERFALL_LOCAL").is_ok_and(|v| v.trim() == "1")
    });
    super::super::overrides::current()
        .and_then(|o| o.waterfall_local)
        .unwrap_or(global)
}

/// The idioms found in a program whose ties between halves are all idioms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::emit) struct Found {
    pub waterfalls: usize,
    pub first_lane_reads: usize,
    pub agreement_counts: usize,
}

impl std::fmt::Display for Found {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} waterfalls, {} first-lane reads, {} agreement counts",
            self.waterfalls, self.first_lane_reads, self.agreement_counts
        )
    }
}

/// Whether every instruction of `p` that ties the halves of a console wave together is one of
/// the idioms: what was found, or the first other one (its offset and what it is).
pub(in crate::emit) fn half_local(
    p: &Program,
    st: &Structured,
) -> Result<Found, (usize, &'static str)> {
    // the instruction writing each scalar value
    let mut def: HashMap<Value, &Inst> = HashMap::new();
    // the instructions reading each value
    let mut uses: HashMap<Value, Vec<&Inst>> = HashMap::new();
    for b in &p.blocks {
        for i in &b.insts {
            for &(r, v) in &i.writes {
                if matches!(r, Reg::S(_)) {
                    def.insert(v, i);
                }
            }
            for &(_, v) in &i.reads {
                uses.entry(v).or_default().push(i);
            }
        }
    }
    let scalar_src = |i: &Inst, k: usize| match &i.fields {
        Fields::Sop { src, .. } => match src.get(k) {
            Some(&Operand::Scalar { code, .. }) if code != NULL => i.read(Reg::S(code)),
            _ => None,
        },
        Fields::Valu(v) => match v.src.get(k) {
            Some(&Operand::Scalar { code, .. }) if code != NULL => i.read(Reg::S(code)),
            _ => None,
        },
        _ => None,
    };
    let dst_value = |i: &Inst| match &i.fields {
        Fields::Sop {
            dst: Some(Operand::Scalar { code, .. }),
            ..
        } => i.write(Reg::S(*code)),
        Fields::Valu(v) => match v.dst {
            Some(Operand::Scalar { code, .. }) => i.write(Reg::S(code)),
            _ => None,
        },
        _ => None,
    };
    // a mask ANDed with EXEC: the wave's live lanes of it
    let live = |m: Option<Value>| {
        m.and_then(|m| def.get(&m))
            .is_some_and(|d| d.name() == "s_and_b64" && d.read(Reg::S(EXEC)).is_some())
    };
    // the first live lane of such a mask
    let first_live = |l: Option<Value>| {
        l.and_then(|l| def.get(&l))
            .is_some_and(|d| d.name() == "s_ff1_i32_b64" && live(scalar_src(d, 0)))
    };
    let mut found = Found::default();
    for b in &p.blocks {
        for (k, i) in b.insts.iter().enumerate() {
            let n = i.name();
            let at = i.machine.offset;
            if n == "v_readfirstlane_b32" {
                let s = dst_value(i);
                let v = i
                    .reads
                    .iter()
                    .find(|r| matches!(r.0, Reg::V(_)))
                    .map(|r| r.1);
                let compared = b.insts[k + 1..].iter().take(4).any(|c| {
                    c.name().starts_with("v_cmp")
                        && c.name().contains("_eq_")
                        && s.is_some_and(|s| c.reads.iter().any(|r| r.1 == s))
                        && v.is_some_and(|v| c.reads.iter().any(|r| r.1 == v))
                });
                found.waterfalls += usize::from(compared);
                continue;
            }
            if n.starts_with("v_mbcnt") {
                return Err((at, "a lane number (v_mbcnt)"));
            }
            if n == "v_writelane_b32" {
                return Err((at, "a lane write"));
            }
            if n.starts_with("ds_permute") || n.starts_with("ds_bpermute") {
                return Err((at, "a lane permute"));
            }
            if n == "v_readlane_b32" {
                if first_live(scalar_src(i, 1)) {
                    found.first_lane_reads += 1;
                    continue;
                }
                return Err((at, "a lane read at another lane than the first live one"));
            }
            if !super::reads_mask_as_data(st, i) {
                continue;
            }
            match n {
                "s_ff1_i32_b64" if live(scalar_src(i, 0)) => {
                    // only as the lane of first-live-lane reads
                    let ok = dst_value(i).is_some_and(|l| {
                        uses.get(&l).is_some_and(|u| {
                            u.iter().all(|r| {
                                r.name() == "v_readlane_b32" && scalar_src(r, 1) == Some(l)
                            })
                        })
                    });
                    if !ok {
                        return Err((at, "a first live lane's number used as data"));
                    }
                }
                "s_bcnt1_i32_b64" => {
                    let count = dst_value(i);
                    let is_count = |v: Option<Value>| {
                        v.and_then(|v| def.get(&v))
                            .is_some_and(|d| d.name() == "s_bcnt1_i32_b64")
                    };
                    let ok = count.is_some_and(|c| {
                        uses.get(&c).is_some_and(|u| {
                            u.iter().all(|r| {
                                matches!(r.name(), "s_cmp_eq_u32" | "s_cmp_lg_u32")
                                    && (0..2).all(|j| is_count(scalar_src(r, j)))
                            })
                        })
                    });
                    if !ok {
                        return Err((at, "a lane count used other than to compare counts"));
                    }
                    found.agreement_counts += 1;
                }
                _ => return Err((at, "a lane mask used as data")),
            }
        }
    }
    if found.first_lane_reads + found.agreement_counts + found.waterfalls == 0 {
        return Err((0, "no scalarisation idiom"));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::half_local;
    use crate::emit::wave64_tests::native;
    use crate::{ir, structure};

    /// v0 > s1 per lane; the first live lane of that mask; v1 read at that lane.
    const FIRST_LANE_READ: [u32; 5] = [
        0x7D88_0001, // v_cmp_gt_u32 vcc, s1, v0
        0x8780_7E6A, // s_and_b64 s[0:1], vcc, exec
        0xBE84_1400, // s_ff1_i32_b64 s4, s[0:1]
        0xD760_0005, // v_readlane_b32 s5, v1, s4
        0x0000_0901,
    ];

    fn check(body: &[u32]) -> Result<super::Found, (usize, &'static str)> {
        let n = native(body);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        half_local(&p, &st)
    }

    #[test]
    fn waterfall_a_first_live_lane_read_is_half_local() {
        let found = check(&FIRST_LANE_READ).expect("half-local");
        assert_eq!(found.first_lane_reads, 1, "{found}");
    }

    #[test]
    fn waterfall_other_lane_ties_are_not() {
        // v_readlane_b32 s5, v1, 3: a fixed lane may sit in the other half
        let fixed = [0xD760_0005, 0x0001_0701];
        assert!(check(&fixed).is_err());
        // v_mbcnt_lo_u32_b32 v3, -1, 0: the lane's number
        let mbcnt = [0xD765_0003, 0x0001_00C1];
        assert_eq!(check(&mbcnt).unwrap_err().1, "a lane number (v_mbcnt)");
        // nothing to tie: not this form's to take
        assert!(check(&[0x7E0A_0281]).is_err());
    }

    /// `VICTORY_HOT_CONTAINERS=<a>;<b>`: each container's native ISA, printed.
    #[test]
    #[ignore]
    fn hot_isa_dump() {
        let Ok(list) = std::env::var("VICTORY_HOT_CONTAINERS") else {
            return;
        };
        for path in list.split(';').filter(|s| !s.is_empty()) {
            let bytes = std::fs::read(path).expect("read container");
            let c = crate::dxbc::Container::parse(&bytes).expect("container");
            let part = c.part(crate::dxbc::FourCC::DXIL).expect("DXIL part");
            for n in crate::native::native_programs(part.data).expect("native") {
                eprintln!("== {path} {:?} wave64={}", n.stage, n.wave64);
                for i in crate::gfx10::decode(&n.code).expect("decode") {
                    let text = match i.name() {
                        Some(_) => i.text(n.wave64),
                        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
                    };
                    eprintln!("{:06x}: {text}", i.offset);
                }
            }
        }
    }
}
