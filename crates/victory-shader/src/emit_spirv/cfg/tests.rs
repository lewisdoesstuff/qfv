//! Random control flow graphs, run before and after: the same behaviour, and a structure SPIR-V
//! takes.

use super::*;
use crate::emit::bitcode::Bin;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }
}

struct Prog {
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    consts: Vec<(Ty, Const)>,
    types: Vec<TypeDef>,
}

/// A random CFG with phis, arithmetic and an "oracle" call in every
/// conditional block; SSA is valid by construction.
fn gen_prog(rng: &mut Rng) -> Prog {
    let n = 3 + rng.below(12);
    let mut blocks: Vec<Block> = (0..n).map(|_| Block::default()).collect();
    for b in 0..n {
        let pick = |rng: &mut Rng| -> usize {
            if rng.chance(78) {
                (b + 1 + rng.below(n - 1)).min(n - 1)
            } else {
                rng.below(n)
            }
        };
        let r = rng.below(100);
        blocks[b].term = if b == n - 1 || r < 8 {
            Some(Term::Ret)
        } else if r < 45 {
            Some(Term::Br(pick(rng)))
        } else {
            Some(Term::CondBr(V::Const(0), pick(rng), pick(rng)))
        };
    }
    decorate(rng, blocks)
}

/// A structured program (nested if / loop with breaks, continues, early
/// returns and multi-level breaks): what a compiler's output looks like.
fn gen_struct(rng: &mut Rng) -> Prog {
    struct B {
        blocks: Vec<Block>,
    }
    impl B {
        fn new_block(&mut self) -> usize {
            self.blocks.push(Block::default());
            self.blocks.len() - 1
        }
        fn br(&mut self, a: usize, t: usize) {
            self.blocks[a].term = Some(Term::Br(t));
        }
        fn cond(&mut self, a: usize, t: usize, f: usize) {
            self.blocks[a].term = Some(Term::CondBr(V::Const(0), t, f));
        }
        fn stmts(
            &mut self,
            rng: &mut Rng,
            mut cur: usize,
            depth: u32,
            loops: &mut Vec<(usize, usize)>,
        ) -> Option<usize> {
            for _ in 0..1 + rng.below(3) {
                let r = rng.below(100);
                if r < 20 && depth < 4 {
                    // if / else
                    let (t, f, j) = (self.new_block(), self.new_block(), self.new_block());
                    self.cond(cur, t, f);
                    let a = self.stmts(rng, t, depth + 1, loops);
                    let b = self.stmts(rng, f, depth + 1, loops);
                    if let Some(a) = a {
                        self.br(a, j);
                    }
                    if let Some(b) = b {
                        self.br(b, j);
                    }
                    if a.is_none() && b.is_none() {
                        return None;
                    }
                    cur = j;
                } else if r < 30 && depth < 4 {
                    // if without else
                    let (t, j) = (self.new_block(), self.new_block());
                    self.cond(cur, t, j);
                    if let Some(a) = self.stmts(rng, t, depth + 1, loops) {
                        self.br(a, j);
                    }
                    cur = j;
                } else if r < 48 && depth < 3 {
                    // loop: while-style, do-while-style or infinite
                    let h = self.new_block();
                    let brk = self.new_block();
                    self.br(cur, h);
                    let kind = rng.below(3);
                    let body = self.new_block();
                    let latch = self.new_block();
                    match kind {
                        0 => {
                            // while: H: if c body else brk
                            self.cond(h, body, brk);
                            loops.push((h, brk));
                            if let Some(e) = self.stmts(rng, body, depth + 1, loops) {
                                self.br(e, h);
                            }
                        }
                        1 => {
                            // do-while: latch: if c H else brk
                            self.br(h, body);
                            loops.push((latch, brk));
                            if let Some(e) = self.stmts(rng, body, depth + 1, loops) {
                                self.br(e, latch);
                            }
                            self.cond(latch, h, brk);
                        }
                        _ => {
                            // infinite: exits only by break
                            self.br(h, body);
                            loops.push((h, brk));
                            if let Some(e) = self.stmts(rng, body, depth + 1, loops) {
                                self.br(e, h);
                            }
                        }
                    }
                    loops.pop();
                    cur = brk;
                } else if r < 62 && !loops.is_empty() {
                    // conditional break / continue (possibly out of an outer loop)
                    let lvl = if rng.chance(70) {
                        loops.len() - 1
                    } else {
                        rng.below(loops.len())
                    };
                    let target = if rng.chance(55) {
                        loops[lvl].1
                    } else {
                        loops[lvl].0
                    };
                    let next = self.new_block();
                    if rng.chance(50) {
                        self.cond(cur, target, next);
                    } else {
                        self.cond(cur, next, target);
                    }
                    cur = next;
                } else if r < 68 && !loops.is_empty() {
                    let lvl = if rng.chance(70) {
                        loops.len() - 1
                    } else {
                        rng.below(loops.len())
                    };
                    let target = if rng.chance(55) {
                        loops[lvl].1
                    } else {
                        loops[lvl].0
                    };
                    self.br(cur, target);
                    return None;
                } else if r < 74 {
                    self.blocks[cur].term = Some(Term::Ret);
                    return None;
                } else if r < 80 {
                    // early return under a condition
                    let (t, j) = (self.new_block(), self.new_block());
                    self.cond(cur, t, j);
                    self.blocks[t].term = Some(Term::Ret);
                    cur = j;
                }
            }
            Some(cur)
        }
    }
    let mut b = B { blocks: Vec::new() };
    let e = b.new_block();
    let mut loops = Vec::new();
    if let Some(end) = b.stmts(rng, e, 0, &mut loops) {
        b.blocks[end].term = Some(Term::Ret);
    }
    // blocks that were never terminated (unreachable leftovers) return
    for blk in &mut b.blocks {
        if blk.term.is_none() {
            blk.term = Some(Term::Ret);
        }
    }
    decorate(rng, b.blocks)
}

fn decorate(rng: &mut Rng, blocks: Vec<Block>) -> Prog {
    let n = blocks.len();
    let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
    let i32t = Ty(0);
    let i1t = Ty(1);
    let consts: Vec<(Ty, Const)> = (0..4).map(|i| (i32t, Const::Int(i + 1))).collect();
    let mut w = Work::new(blocks, Vec::new(), consts, types, 0);
    let an = w.analyze();
    // values: oracle calls, adds, phis
    let mut insts: Vec<Inst> = Vec::new();
    let mut defs_in: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut phi_list: Vec<(usize, u32)> = Vec::new();
    for &b in &an.rpo {
        if an.preds[b].len() >= 2 && rng.chance(80) || an.preds[b].len() == 1 && rng.chance(10) {
            let i = insts.len() as u32;
            insts.push(Inst {
                ty: i32t,
                op: Op::Phi(Vec::new()),
            });
            w.blocks[b].phis.push(i);
            defs_in[b].push(i);
            phi_list.push((b, i));
        }
        let avail = |defs_in: &Vec<Vec<u32>>, b: usize| -> Vec<u32> {
            let mut v = Vec::new();
            for &d in &an.rpo {
                if d == b || an.dom(d, b) && d != b {
                    v.extend(defs_in[d].iter().copied());
                }
            }
            v
        };
        for _ in 0..rng.below(3) {
            let av = avail(&defs_in, b);
            let op = |rng: &mut Rng| -> V {
                if av.is_empty() || rng.chance(25) {
                    V::Const(rng.below(4) as u32)
                } else {
                    V::Inst(av[rng.below(av.len())])
                }
            };
            let (x, y) = (op(rng), op(rng));
            let i = insts.len() as u32;
            insts.push(Inst {
                ty: i32t,
                op: Op::Bin(Bin::Add, x, y),
            });
            w.blocks[b].body.push(i);
            defs_in[b].push(i);
        }
        if let Some(Term::CondBr(_, t, f)) = w.blocks[b].term {
            let i = insts.len() as u32;
            insts.push(Inst {
                ty: i1t,
                op: Op::Call(0, Vec::new()),
            });
            w.blocks[b].body.push(i);
            defs_in[b].push(i);
            w.blocks[b].term = Some(Term::CondBr(V::Inst(i), t, f));
        }
    }
    for &(b, i) in &phi_list {
        let mut ents = Vec::new();
        for &p in &an.preds[b] {
            let mut av: Vec<u32> = Vec::new();
            for &d in &an.rpo {
                if an.dom(d, p) {
                    av.extend(
                        defs_in[d]
                            .iter()
                            .copied()
                            .filter(|&x| insts[x as usize].ty == i32t),
                    );
                }
            }
            let v = if av.is_empty() || rng.chance(20) {
                V::Const(rng.below(4) as u32)
            } else {
                V::Inst(av[rng.below(av.len())])
            };
            ents.push((v, p));
        }
        insts[i as usize].op = Op::Phi(ents);
    }
    Prog {
        blocks: w.blocks,
        insts,
        consts: w.consts,
        types: w.types,
    }
}

/// Runs the CFG on an oracle bit stream; the trace holds (instruction,
/// value) for the instructions below `limit`.
fn exec(
    blocks: &[Block],
    insts: &[Inst],
    consts: &[(Ty, Const)],
    entry: usize,
    bits: u64,
    cap: usize,
    limit: usize,
    stop_after: usize,
    rename: &HashMap<u32, u32>,
) -> (Vec<(u32, i64)>, bool) {
    let mut vals: HashMap<u32, i64> = HashMap::new();
    let mut trace = Vec::new();
    let mut bit = 0u32;
    let mut prev = usize::MAX;
    let mut b = entry;
    let val = |vals: &HashMap<u32, i64>, v: V| -> i64 {
        match v {
            V::Const(i) => match consts[i as usize].1 {
                Const::Int(x) => x,
                _ => 0x5a5a,
            },
            V::Inst(i) => *vals.get(&i).unwrap_or(&0x7777),
            _ => 0,
        }
    };
    for _ in 0..cap {
        let blk = &blocks[b];
        let mut newv = Vec::new();
        for &p in &blk.phis {
            if let Op::Phi(ents) = &insts[p as usize].op {
                let v = ents
                    .iter()
                    .find(|(_, pb)| *pb == prev)
                    .map(|e| val(&vals, e.0))
                    .unwrap_or(0x6666);
                newv.push((p, v));
            }
        }
        for (p, v) in newv {
            vals.insert(p, v);
            let tp = rename.get(&p).copied().unwrap_or(p);
            if (tp as usize) < limit {
                trace.push((tp, v));
            }
        }
        for &i in &blk.body {
            let v = match &insts[i as usize].op {
                Op::Bin(_, a, c) => val(&vals, *a).wrapping_add(val(&vals, *c)),
                Op::Call(..) => {
                    let r = ((bits >> (bit % 60)) ^ (bit as u64 * 0x9e37)) & 1;
                    bit += 1;
                    r as i64
                }
                Op::Cmp(_, a, c) => i64::from(val(&vals, *a) == val(&vals, *c)),
                _ => 0,
            };
            vals.insert(i, v);
            let ti = rename.get(&i).copied().unwrap_or(i);
            if (ti as usize) < limit {
                trace.push((ti, v));
            }
        }
        if trace.len() >= stop_after {
            return (trace, false);
        }
        match blk.term {
            Some(Term::Ret) | None => return (trace, true),
            Some(Term::Br(t)) => {
                prev = b;
                b = t;
            }
            Some(Term::CondBr(c, t, f)) => {
                prev = b;
                b = if val(&vals, c) != 0 { t } else { f };
            }
        }
    }
    (trace, false)
}

/// Reachability-based structure check, independent of dominators: every
/// construct is single-entry and only leaves through its merge / break /
/// continue.
fn check_structure(sc: &StructuredCfg) -> Result<(), String> {
    let n = sc.blocks.len();
    let succ = |b: usize| succs(sc.blocks[b].term);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut reach = vec![false; n];
    let mut st = vec![sc.entry];
    reach[sc.entry] = true;
    while let Some(b) = st.pop() {
        for &z in succ(b).as_slice() {
            preds[z].push(b);
            if !reach[z] {
                reach[z] = true;
                st.push(z);
            }
        }
    }
    // innermost enclosing loop per block: the smallest loop whose
    // header-reachable set (stopping at the merge) holds it
    let mut loops: Vec<(usize, usize, usize, Vec<bool>)> = Vec::new();
    for h in 0..n {
        if let Some((m, c)) = sc.loop_merges[h] {
            let mut seen = vec![false; n];
            let mut st = vec![h];
            seen[h] = true;
            while let Some(b) = st.pop() {
                for &z in succ(b).as_slice() {
                    if z != m && !seen[z] {
                        seen[z] = true;
                        st.push(z);
                    }
                }
            }
            loops.push((h, m, c, seen));
        }
    }
    for (h, m, c, seen) in &loops {
        for b in 0..n {
            if !seen[b] {
                continue;
            }
            if b != *h {
                for &p in &preds[b] {
                    if !seen[p] && reach[p] {
                        return Err(format!("loop {h}: block {b} entered from {p}"));
                    }
                }
            }
            for &z in succ(b).as_slice() {
                if !seen[z] && z != *m {
                    return Err(format!("loop {h}: {b} exits to {z}"));
                }
            }
        }
        let _ = c;
    }
    for s in 0..n {
        let Some(t) = sc.sel_merges[s] else { continue };
        if !reach[s] {
            continue;
        }
        let encl = loops
            .iter()
            .filter(|l| l.3[s] && l.0 != s)
            .min_by_key(|l| l.3.iter().filter(|&&x| x).count());
        let mut seen = vec![false; n];
        let mut st = vec![s];
        seen[s] = true;
        while let Some(b) = st.pop() {
            for &z in succ(b).as_slice() {
                let legal = encl.is_some_and(|l| z == l.1 || z == l.2);
                if z != t && !legal && !seen[z] {
                    seen[z] = true;
                    st.push(z);
                }
            }
        }
        for b in 0..n {
            if !seen[b] {
                continue;
            }
            if b != s {
                for &p in &preds[b] {
                    if reach[p] && !seen[p] {
                        return Err(format!("selection {s}: block {b} entered from {p}"));
                    }
                }
            }
            for &z in succ(b).as_slice() {
                let legal = encl.is_some_and(|l| z == l.1 || z == l.2);
                if !seen[z] && z != t && !legal {
                    return Err(format!("selection {s}: {b} exits to {z}"));
                }
            }
        }
    }
    Ok(())
}

fn show(sc: &StructuredCfg) -> String {
    let mut out = String::new();
    for &b in &sc.rpo {
        let blk = &sc.blocks[b];
        let term = match blk.term {
            Some(Term::Br(t)) => format!("br {t}"),
            Some(Term::CondBr(_, t, f)) => format!("cond {t} {f}"),
            Some(Term::Ret) => "ret".into(),
            None => "unreachable".into(),
        };
        let merge = match (sc.loop_merges[b], sc.sel_merges[b]) {
            (Some((m, c)), _) => format!("  OpLoopMerge {m} {c}"),
            (_, Some(m)) => format!("  OpSelectionMerge {m}"),
            _ => String::new(),
        };
        let phis: Vec<String> = blk
            .phis
            .iter()
            .map(|&p| format!("{:?}", sc.insts[p as usize].op))
            .collect();
        out += &format!(
            "b{b}: {term}{merge}  phis={phis:?}
"
        );
    }
    out
}

fn plain(terms: Vec<Option<Term>>) -> Vec<Block> {
    terms
        .into_iter()
        .map(|term| Block {
            phis: vec![],
            body: vec![],
            term,
        })
        .collect()
}

/// `while (c) { if (d) break_to_B; ... }`: two exit targets that rejoin.
#[test]
fn multi_exit_loop_gets_one_merge_and_a_dispatch() {
    let c = V::Const(0);
    let blocks = plain(vec![
        Some(Term::Br(1)),
        Some(Term::CondBr(c, 2, 5)),
        Some(Term::CondBr(c, 3, 4)),
        Some(Term::Br(1)),
        Some(Term::Br(6)),
        Some(Term::Br(7)),
        Some(Term::Br(7)),
        Some(Term::Ret),
    ]);
    let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
    let consts = vec![(Ty(1), Const::Int(1))];
    let sc = structurize_parts(blocks, vec![], consts, types, 0).unwrap();
    eprintln!("{}", show(&sc));
    let (m, cont) = sc.loop_merges[1].unwrap();
    assert_eq!(cont, 3, "the lone `br H` latch is the continue block");
    // every exit goes through the single merge
    for &b in &[1usize, 2] {
        assert!(succs(sc.blocks[b].term).as_slice().contains(&m));
    }
    assert!(sc.sel_merges[m].is_some(), "the dispatch is a selection");
}

/// Number of reachable predecessors of `b` in the structured CFG.
fn pred_count(sc: &StructuredCfg, b: usize) -> usize {
    sc.rpo
        .iter()
        .filter(|&&u| {
            sc.blocks[u].term.is_some() && succs(sc.blocks[u].term).as_slice().contains(&b)
        })
        .count()
}

/// `&&` / `||` style early exits: the selection at block 1 leaves through
/// two blocks (4, 5) that the other arm of block 0 also enters, and their
/// tails are not small / acyclic (a loop), so they can't be copied. All
/// forward edges into 4 and 5 go through one funnel instead.
///
/// ```text
/// 0: c ? 1 : 2     1: c ? 3 : 5     3: c ? 4 : 5     2: c ? 4 : 5
/// 4 -> 6, 5 -> 6, 6 -> 7, 7: c ? 7 : 8 (self loop), 8: ret
/// ```
#[test]
fn multi_exit_selection_with_shared_targets_gets_a_funnel() {
    let c = V::Const(0);
    let mut blocks = plain(vec![
        Some(Term::CondBr(c, 1, 2)),
        Some(Term::CondBr(c, 3, 5)),
        Some(Term::CondBr(c, 4, 5)),
        Some(Term::CondBr(c, 4, 5)),
        Some(Term::Br(6)),
        Some(Term::Br(6)),
        Some(Term::Br(7)),
        Some(Term::CondBr(c, 7, 8)),
        Some(Term::Ret),
    ]);
    // Block 4 is entered from 3 and 2, block 5 from 1, 3 and 2.
    let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
    let consts = vec![
        (Ty(1), Const::Int(1)),
        (Ty(0), Const::Int(10)),
        (Ty(0), Const::Int(20)),
        (Ty(0), Const::Int(30)),
    ];
    let insts = vec![
        Inst {
            ty: Ty(0),
            op: Op::Phi(vec![(V::Const(1), 3), (V::Const(2), 2)]),
        },
        Inst {
            ty: Ty(0),
            op: Op::Phi(vec![(V::Const(1), 1), (V::Const(2), 3), (V::Const(3), 2)]),
        },
    ];
    blocks[4].phis.push(0);
    blocks[5].phis.push(1);
    let sc = structurize_parts(blocks, insts, consts, types, 0).unwrap();
    eprintln!("{}", show(&sc));
    check_structure(&sc).unwrap();
    // 4 and 5 are only reachable from the dispatch now.
    assert_eq!(pred_count(&sc, 4), 1, "{}", show(&sc));
    assert_eq!(pred_count(&sc, 5), 1, "{}", show(&sc));
    for h in [0usize, 1, 2, 3] {
        assert!(sc.sel_merges[h].is_some(), "block {h} has no merge");
    }
}

/// Three outside targets, all small `ret` tails: every escaping source gets
/// its own copy, no funnel is needed.
#[test]
fn multi_exit_selection_with_small_terminal_tails_is_copied() {
    let c = V::Const(0);
    let blocks = plain(vec![
        Some(Term::CondBr(c, 1, 2)), // 0
        Some(Term::CondBr(c, 3, 5)), // 1: exits to 5 and (via 3) to 4, 6
        Some(Term::CondBr(c, 4, 7)), // 2
        Some(Term::CondBr(c, 4, 6)), // 3
        Some(Term::Ret),             // 4
        Some(Term::Ret),             // 5
        Some(Term::Ret),             // 6
        Some(Term::CondBr(c, 5, 6)), // 7
    ]);
    let types = vec![TypeDef::Int(32), TypeDef::Int(1)];
    let consts = vec![(Ty(1), Const::Int(1))];
    let sc = structurize_parts(blocks, vec![], consts, types, 0).unwrap();
    eprintln!("{}", show(&sc));
    check_structure(&sc).unwrap();
    // block 1's region is closed: the copies of the tails are inside it
    assert!(sc.sel_merges[1].is_some() && sc.sel_merges[3].is_some());
}

#[test]
fn random_cfgs_keep_their_behaviour_and_become_structured() {
    let seed = std::env::var("CFG_FUZZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x9e37_79b9_7f4a_7c15u64);
    let default_iters = if cfg!(debug_assertions) {
        1500usize
    } else {
        12000usize
    };
    let iters = std::env::var("CFG_FUZZ_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_iters);
    let mut rng = Rng(seed);
    let mut ok = 0usize;
    let mut smallest: Vec<(usize, String)> = Vec::new();
    let mut errs: HashMap<String, usize> = HashMap::new();
    for it in 0..iters {
        let p = if it % 2 == 0 {
            gen_prog(&mut rng)
        } else {
            gen_struct(&mut rng)
        };
        if p.blocks
            .iter()
            .any(|b| succs(b.term).as_slice().contains(&0))
        {
            continue; // a real function's entry block has no predecessors
        }
        let n_insts = p.insts.len();
        let r = structurize_parts(
            p.blocks.clone(),
            p.insts.clone(),
            p.consts.clone(),
            p.types.clone(),
            0,
        );
        let sc = match r {
            Ok(sc) => sc,
            Err(e) => {
                if it % 2 == 1 {
                    *errs
                        .entry(format!(
                            "STRUCT {}",
                            e.chars()
                                .filter(|c| !c.is_ascii_digit())
                                .take(40)
                                .collect::<String>()
                        ))
                        .or_default() += 1;
                }
                if it % 2 == 1 && std::env::var("CFG_DEBUG").is_ok() {
                    let mut orig = String::new();
                    let an = Work::new(p.blocks.clone(), Vec::new(), Vec::new(), Vec::new(), 0)
                        .analyze();
                    let reach = an.rpo.len();
                    for (i, b) in p.blocks.iter().enumerate() {
                        if an.reached[i] {
                            orig += &format!(
                                "  b{i}: {:?}
",
                                b.term
                            );
                        }
                    }
                    smallest.push((
                        reach,
                        format!(
                            "=== {e}
--- original
{orig}"
                        ),
                    ));
                }
                if e.starts_with("phi") && std::env::var("CFG_DEBUG").is_ok() {
                    eprintln!("{e}");
                    for (i, b) in p.blocks.iter().enumerate() {
                        eprintln!("  b{i}: phis {:?} body {:?} {:?}", b.phis, b.body, b.term);
                    }
                    for (i, x) in p.insts.iter().enumerate() {
                        eprintln!("  i{i}: {:?}", x.op);
                    }
                    panic!("debug");
                }
                let key: String = e.chars().filter(|c| !c.is_ascii_digit()).take(40).collect();
                *errs.entry(key).or_default() += 1;
                continue;
            }
        };
        ok += 1;
        if let Err(e) = check_structure(&sc) {
            panic!("structure check failed: {e}");
        }
        for seed in 0..6u64 {
            let bits = rng.next() ^ seed;
            let none = HashMap::new();
            let (a, done_a) = exec(
                &p.blocks,
                &p.insts,
                &p.consts,
                0,
                bits,
                60,
                n_insts,
                usize::MAX,
                &none,
            );
            let rename: HashMap<u32, u32> = sc.clones.iter().copied().collect();
            let (b, done_b) = exec(
                &sc.blocks,
                &sc.insts,
                &sc.consts,
                sc.entry,
                bits,
                60 * 8,
                n_insts,
                if done_a { usize::MAX } else { a.len() },
                &rename,
            );
            // phis of a duplicated `ret` block are replaced by their values
            let skip: HashSet<u32> = p
                .blocks
                .iter()
                .filter(|blk| matches!(blk.term, Some(Term::Ret) | None))
                .flat_map(|blk| blk.phis.iter().copied())
                .collect();
            let a: Vec<_> = a.into_iter().filter(|e| !skip.contains(&e.0)).collect();
            let b: Vec<_> = b.into_iter().filter(|e| !skip.contains(&e.0)).collect();
            if done_a {
                assert!(done_b, "transformed program did not finish");
                assert_eq!(a, b, "trace differs");
            } else {
                assert!(b.len() >= a.len() || done_b);
                let k = a.len().min(b.len());
                assert_eq!(a[..k], b[..k], "trace prefix differs");
            }
        }
    }
    smallest.sort_by_key(|x| x.0);
    for (_, text) in smallest.iter().take(8) {
        eprintln!("{text}");
    }
    eprintln!("structurized {ok} programs; errors: {errs:?}");
    let min_ok = if cfg!(debug_assertions) { 60 } else { 500 };
    assert!(ok > min_ok, "too few programs structurized: {ok}");
}
