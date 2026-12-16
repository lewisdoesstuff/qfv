//! H19 / H17c-2 (`VICTORY_SHADER_SKIP_EDGES`): [`Module::skip_empty_edges`] (ported from ka1qux/clancy-larp 0d66ded, cool_fox
//! 1e316adbe): the shapes it leaves out, the ones it keeps, its undo, and a differential run
//! on the module interpreter (`interp`) that the module behaves the same either way.

use super::interp;
use super::*;

/// Clancy's test, with the entry named: `b0 -> {e1, b2}`, `e1` empty into `j`, `b2` (a call)
/// through empty `e2` into `j`; `j -> {e3, k}`, `e3` empty into `k`, which `j` reaches
/// directly too (so `e3` stays).
#[test]
fn skip_empty_edges_drops_empty_forward_edges_into_joins() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let f = m.function("dx.op.f", fty, None, false);
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let (b0, e1, b2, e2, j, e3, k) = (
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
    );
    let (zero, one) = (m.i32(0), m.i32(1));
    let c = m.cmp(b0, pred::EQ, zero, one);
    m.terminate(b0, Term::CondBr(c, e1, b2));
    m.terminate(e1, Term::Br(j));
    let x = m.call(b2, f, vec![zero, one]);
    m.terminate(b2, Term::Br(e2));
    m.terminate(e2, Term::Br(j));
    let p = m.phi(j, i32t);
    m.set_phi(p, vec![(zero, e1), (x, e2)]);
    m.terminate(j, Term::CondBr(c, e3, k));
    m.terminate(e3, Term::Br(k));
    let q = m.phi(k, i32t);
    m.set_phi(q, vec![(p, e3), (one, j)]);
    let _ = m.call(k, f, vec![q, p]);
    m.terminate(k, Term::Ret);
    let before: Vec<_> = m.blocks.iter().map(|b| format!("{:?}", b.term)).collect();
    let undo = m.skip_empty_edges(b0);
    assert_eq!(undo.skipped, 2, "e1 and e2");
    assert!(matches!(m.blocks[b0].term, Some(Term::CondBr(_, t, f)) if t == j && f == b2));
    assert!(matches!(m.blocks[b2].term, Some(Term::Br(t)) if t == j));
    let V::Inst(pi) = p else { unreachable!() };
    let Op::Phi(inc) = &m.insts[pi as usize].op else {
        panic!()
    };
    assert_eq!(inc.iter().map(|&(_, b)| b).collect::<Vec<_>>(), [b0, b2]);
    assert!(matches!(m.blocks[j].term, Some(Term::CondBr(_, t, f)) if t == e3 && f == k));
    assert!(matches!(m.blocks[e3].term, Some(Term::Br(t)) if t == k));
    assert!(!m.reached()[e1] && !m.reached()[e2], "left out: no way in");
    let _ = m.write();
    // The undo puts every terminator and phi back.
    m.undo_skipped_edges(undo);
    let after: Vec<_> = m.blocks.iter().map(|b| format!("{:?}", b.term)).collect();
    assert_eq!(before, after);
    let Op::Phi(inc) = &m.insts[pi as usize].op else {
        panic!()
    };
    assert_eq!(inc.iter().map(|&(_, b)| b).collect::<Vec<_>>(), [e1, e2]);
}

/// The entry, a block with a body or a phi, a block of several predecessors and a self loop
/// all stay.
#[test]
fn skip_empty_edges_keeps_the_entry_and_non_empty_blocks() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t]);
    let f = m.function("dx.op.f", fty, None, false);
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    // b0 (empty entry) -> a; a -> {s, t}; s (empty) -> t; t (empty, preds a and s) -> j.
    let (b0, a, s, t, j) = (
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
    );
    let one = m.i32(1);
    m.terminate(b0, Term::Br(a));
    let x = m.call(a, f, vec![one]);
    let c = m.cmp(a, pred::EQ, x, one);
    m.terminate(a, Term::CondBr(c, s, t));
    m.terminate(s, Term::Br(t));
    m.terminate(t, Term::Br(j));
    m.terminate(j, Term::Ret);
    let undo = m.skip_empty_edges(b0);
    // s -> t: a already reaches t: kept. t has two predecessors: kept. b0: the entry.
    assert_eq!(undo.skipped, 0);
    assert!(matches!(m.blocks[b0].term, Some(Term::Br(x)) if x == a));
}

/// Differential: a loop with three exits, each through an empty block, into one join with a
/// phi, then a diamond with empty arms. The interpreter's runs (effects and end) are the
/// same with the edges left out, for many seeds.
#[test]
fn skip_empty_edges_runs_the_same_on_the_interpreter() {
    let build = || {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        // `dx.op.input` is pure (a function of the seed and its arguments); `dx.op.out` is
        // recorded.
        let in_ty = m.func_ty(i32t, vec![i32t]);
        let input = m.function("dx.op.input", in_ty, Some(Attr::ReadNone), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t]);
        let out = m.function("dx.op.out", out_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let head = m.new_block();
        let body = m.new_block();
        let latch = m.new_block();
        let (x1, x2, x3) = (m.new_block(), m.new_block(), m.new_block());
        let join = m.new_block();
        let (t_arm, f_arm, tail) = (m.new_block(), m.new_block(), m.new_block());
        let (zero, one, three, eight) = (m.i32(0), m.i32(1), m.i32(3), m.i32(8));
        let limit = m.call(entry, input, vec![zero]);
        m.terminate(entry, Term::Br(head));
        // head: i = phi(0 entry, i+1 latch); exit 1 when i >= limit & 7.
        let i = m.phi(head, i32t);
        let seven = m.i32(7);
        let lim = m.bin(head, Bin::And, limit, seven);
        let done = m.cmp(head, pred::SGE, i, lim);
        m.terminate(head, Term::CondBr(done, x1, body));
        // body: v = input(i); exit 2 when v & 3 == 0, exit 3 when v & 3 == 1.
        let v = m.call(body, input, vec![i]);
        let low = m.bin(body, Bin::And, v, three);
        let z = m.cmp(body, pred::EQ, low, zero);
        let mid = m.new_block();
        m.terminate(body, Term::CondBr(z, x2, mid));
        let o = m.cmp(mid, pred::EQ, low, one);
        m.terminate(mid, Term::CondBr(o, x3, latch));
        let i1 = m.bin(latch, Bin::Add, i, one);
        m.call(latch, out, vec![i, v]);
        m.terminate(latch, Term::Br(head));
        m.set_phi(i, vec![(zero, entry), (i1, latch)]);
        m.terminate(x1, Term::Br(join));
        m.terminate(x2, Term::Br(join));
        m.terminate(x3, Term::Br(join));
        // join: which exit, and the last i.
        let which = m.phi(join, i32t);
        let two = m.i32(2);
        m.set_phi(which, vec![(one, x1), (two, x2), (three, x3)]);
        let at = m.phi(join, i32t);
        m.set_phi(at, vec![(i, x1), (i, x2), (i, x3)]);
        let w = m.call(join, input, vec![eight]);
        let c = m.cmp(join, pred::EQ, w, at);
        m.terminate(join, Term::CondBr(c, t_arm, f_arm));
        m.terminate(t_arm, Term::Br(tail));
        m.terminate(f_arm, Term::Br(tail));
        let r = m.phi(tail, i32t);
        m.set_phi(r, vec![(which, t_arm), (at, f_arm)]);
        m.call(tail, out, vec![which, r]);
        m.terminate(tail, Term::Ret);
        (m, entry, [x1, x2, x3])
    };
    let (plain, _, _) = build();
    let (mut skipped, entry, exits) = build();
    let undo = skipped.skip_empty_edges(entry);
    // The three loop exits go straight to the join (t_arm/f_arm: the join already reaches
    // the tail through the other: the second one stays).
    assert!(undo.skipped >= 3, "{undo:?}");
    let reached = skipped.reached();
    assert!(
        exits.iter().all(|&x| !reached[x]),
        "every exit block left out"
    );
    let _ = skipped.write();
    for seed in 0..64u64 {
        let a = interp::run(&plain, seed, 100_000);
        let b = interp::run(&skipped, seed, 100_000);
        assert_eq!(a, b, "seed {seed}");
        assert_eq!(a.ended, "ret", "seed {seed}");
    }
}
