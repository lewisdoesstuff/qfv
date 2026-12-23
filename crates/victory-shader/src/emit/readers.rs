//! Which instructions and phis of a program read each value, looked up
//! instead of searched for: the lowering asks for every descriptor and typed
//! load, and a program has tens of thousands of instructions to search.

use crate::ir::{Program, Value};

/// Places by value: those of value `v` are `at[first[v]..first[v + 1]]`.
#[derive(Debug, Default)]
struct Places {
    first: Vec<u32>,
    at: Vec<(u32, u32)>,
}

impl Places {
    /// From each reader's place and the values it reads (repeats are one).
    fn of<'a, R: AsRef<[Value]> + 'a>(readers: impl Iterator<Item = ((usize, usize), R)>) -> Self {
        let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
        for ((b, i), reads) in readers {
            let from = pairs.len();
            for v in reads.as_ref() {
                let p = (v.0, b as u32, i as u32);
                if !pairs[from..].contains(&p) {
                    pairs.push(p);
                }
            }
        }
        pairs.sort_unstable();
        let values = pairs.last().map_or(0, |p| p.0 as usize + 1);
        let mut first = vec![0; values + 1];
        for p in &pairs {
            first[p.0 as usize + 1] += 1;
        }
        for v in 0..values {
            first[v + 1] += first[v];
        }
        Places {
            first,
            at: pairs.into_iter().map(|p| (p.1, p.2)).collect(),
        }
    }

    fn get(&self, v: Value) -> impl Iterator<Item = (usize, usize)> + '_ {
        let v = v.0 as usize;
        let range = match (self.first.get(v), self.first.get(v + 1)) {
            (Some(&a), Some(&b)) => a as usize..b as usize,
            _ => 0..0,
        };
        self.at[range].iter().map(|p| (p.0 as usize, p.1 as usize))
    }
}

/// See the module.
#[derive(Debug, Default)]
pub(super) struct Readers {
    insts: Places,
    phis: Places,
}

impl Readers {
    pub(super) fn of(p: &Program) -> Self {
        let blocks = || p.blocks.iter().enumerate();
        Readers {
            insts: Places::of(blocks().flat_map(|(b, block)| {
                block.insts.iter().enumerate().map(move |(i, inst)| {
                    let reads: Vec<Value> = inst.reads.iter().map(|r| r.1).collect();
                    ((b, i), reads)
                })
            })),
            phis: Places::of(blocks().flat_map(|(b, block)| {
                let phis = block.phis.iter().enumerate();
                phis.map(move |(i, phi)| ((b, i), &phi.args))
            })),
        }
    }

    /// The instructions that read `v`: block and place in it, in code order.
    pub(super) fn insts(&self, v: Value) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.insts.get(v)
    }

    /// The phis that take `v`: block and place among its phis, in code order.
    pub(super) fn phis(&self, v: Value) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.phis.get(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readers_are_those_a_search_finds() {
        // v2 = v0 + v1; v3 = v2 + v2; a branch on s0; v4 = v2 or v3 at the join.
        let words = [
            0x0604_0300u32, // v_add_f32 v2, v0, v1
            0xBF06_8000,    // s_cmp_eq_u32 s0, 0
            0xBF85_0001,    // s_cbranch_scc1 +1
            0x0604_0502,    // v_add_f32 v2, v2, v2
            0x0606_0502,    // v_add_f32 v3, v2, v2
            0xBF81_0000,    // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 16).expect("ir::build");
        let r = Readers::of(&p);
        let mut phis = 0;
        for v in (0..200).map(Value) {
            let mut insts = Vec::new();
            let mut taken = Vec::new();
            for (b, block) in p.blocks.iter().enumerate() {
                for (i, phi) in block.phis.iter().enumerate() {
                    if phi.args.contains(&v) {
                        taken.push((b, i));
                    }
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    if inst.reads.iter().any(|r| r.1 == v) {
                        insts.push((b, i));
                    }
                }
            }
            assert_eq!(r.insts(v).collect::<Vec<_>>(), insts, "{v:?}");
            assert_eq!(r.phis(v).collect::<Vec<_>>(), taken, "{v:?}");
            phis += taken.len();
        }
        assert!(phis > 0, "a phi at the join");
    }
}
