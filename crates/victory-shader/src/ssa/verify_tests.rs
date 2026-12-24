//! The verifier refuses a program with any one rule broken: each test takes a good program, breaks
//! one thing, and reads what the verifier says.

use super::build::Build;
use super::module::*;
use super::op::{Op, class};
use super::verify::verify;

/// `x = read(lane); if x < 10 { a = x + 1 } else { b = x + 2 }; r = join; loop 4 times { r += x };
/// out(r)`, with the values and blocks the tests break.
struct Good {
    m: Module,
    x: Value,
    less: Value,
    a: Value,
    b: Value,
    join: Value,
    sum: Value,
    /// The branch's header, its two ways and where they meet.
    top: BlockId,
    yes: BlockId,
    no: BlockId,
    meet: BlockId,
    /// The loop's header, body and continue block, and where it ends.
    header: BlockId,
    body: BlockId,
    next: BlockId,
    end: BlockId,
}

fn good() -> Good {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let k = [0, 1, 2, 4, 10].map(|k| b.k(k));
    let less = b.is(Op::ULessThan, &[x, k[4]]);
    let top = b.at;
    let (mut v, mut at) = (Vec::new(), Vec::new());
    let join = b.choose(
        less,
        |b| {
            v.push(b.int(Op::IAdd, &[x, k[1]]));
            at.push(b.at);
            vec![v[0]]
        },
        |b| vec![b.int(Op::IAdd, &[x, k[2]])],
    )[0];
    let other = b.m.arg(join, 1);
    let Place::Block(no) = b.m.inst(other).place else {
        unreachable!()
    };
    let meet = b.at;
    let (mut sum, mut body) = (x, meet);
    let r = b.repeat(&[k[0], join], |b, v| {
        body = b.at;
        sum = b.int(Op::IAdd, &[v[1], x]);
        let i = b.int(Op::IAdd, &[v[0], k[1]]);
        (b.is(Op::ULessThan, &[i, k[3]]), vec![i, sum])
    });
    let end = b.at;
    b.out(0, r[1]);
    let Place::Block(header) = b.m.inst(r[0]).place else {
        unreachable!()
    };
    let Merge::Loop { next, .. } = b.m.block(header).merge else {
        unreachable!()
    };
    Good {
        m: b.finish(),
        x,
        less,
        a: v[0],
        b: other,
        join,
        sum,
        top,
        yes: at[0],
        no,
        meet,
        header,
        body,
        next,
        end,
    }
}

/// `m` is refused, for the reason `why`.
#[track_caller]
fn refused(m: &Module, why: &str) {
    match verify(m) {
        Ok(()) => panic!("accepted, though: {why}\n{}", super::print::program(m)),
        Err(e) => assert!(e.contains(why), "{e:?} does not say {why:?}"),
    }
}

#[test]
fn a_good_program_is_accepted() {
    verify(&good().m).unwrap();
}

// ---- placement ----

#[test]
fn a_value_stands_in_one_place() {
    let mut g = good();
    let at = g.meet;
    g.m.block_mut(at).insts.push(g.a);
    refused(&g.m, "says");

    let mut g = good();
    let at = g.yes;
    g.m.block_mut(at).insts.push(g.a);
    refused(&g.m, "stands in two places");
}

#[test]
fn joins_stand_first_and_have_an_argument_for_each_way() {
    let mut g = good();
    g.m.inst_mut(g.join).args.push(g.x);
    refused(&g.m, "has 3 arguments for 2 predecessors");

    let mut g = good();
    let block = g.m.block_mut(g.meet);
    let join = block.phis.pop().unwrap();
    block.insts.insert(0, join);
    refused(&g.m, "is among");
}

#[test]
fn blocks_know_who_comes_before_them() {
    let mut g = good();
    g.m.block_mut(g.yes).preds.clear();
    refused(&g.m, "as before it");

    let mut g = good();
    let lost = g.m.order.iter().position(|&b| b == g.no).unwrap();
    g.m.order.remove(lost);
    refused(&g.m, "not in the order");

    let mut g = good();
    let b = g.no;
    g.m.order.push(b);
    refused(&g.m, "in the order twice");
}

#[test]
fn blocks_come_after_what_dominates_them() {
    let mut g = good();
    let at = |g: &Good, b| g.m.order.iter().position(|&o| o == b).unwrap();
    let (header, body) = (at(&g, g.header), at(&g, g.body));
    g.m.order.swap(header, body);
    refused(&g.m, "its dominator");
}

// ---- dominance ----

#[test]
fn a_value_is_made_before_it_is_read() {
    // (in the same block, one instruction later)
    let mut g = good();
    let insts = &mut g.m.block_mut(g.top).insts;
    let less = insts.iter().position(|&v| v == g.less).unwrap();
    let v = insts.remove(less);
    insts.insert(0, v);
    refused(&g.m, "not made on every way there");
}

#[test]
fn a_value_is_made_on_every_way_to_where_it_is_read() {
    let mut g = good();
    g.m.inst_mut(g.sum).args[1] = g.a;
    refused(&g.m, "not made on every way there");

    // A join takes each argument from the end of the way it is for.
    let mut g = good();
    let args = &mut g.m.inst_mut(g.join).args;
    (args[0], args[1]) = (g.b, g.a);
    refused(&g.m, "a join");
}

#[test]
fn what_was_taken_out_is_not_read() {
    let mut g = good();
    g.m.block_mut(g.yes).insts.clear();
    g.m.inst_mut(g.a).place = Place::Nowhere;
    refused(&g.m, "which was taken out");
}

#[test]
fn a_store_gives_no_value() {
    let mut g = good();
    let store = *g.m.block(g.end).insts.last().unwrap();
    assert_eq!(g.m.op(store), Op::Store);
    let (u32, x) = (g.m.u32(), g.x);
    let v = g.m.make(Op::IAdd, u32, &[store, x], &[]);
    g.m.append(g.end, v);
    refused(&g.m, "which has no value");
}

// ---- types ----

#[test]
fn operands_fit_their_operation() {
    for (op, why) in [
        (Op::FAdd, "FAdd"),
        (Op::LogicalAnd, "LogicalAnd"),
        (Op::Select, "a wrong number of operands"),
        (Op::Store, ""),
    ] {
        let mut g = good();
        g.m.inst_mut(g.a).op = op;
        refused(&g.m, why);
    }
    let mut g = good();
    let f32 = g.m.f32();
    g.m.inst_mut(g.a).ty = f32;
    refused(&g.m, "IAdd");
    // A join of two types.
    let mut g = good();
    let half = g.m.f32_const(0.5f32.to_bits());
    g.m.inst_mut(g.join).args[0] = half;
    refused(&g.m, "Phi");
}

#[test]
fn a_branch_asks_a_bool() {
    let mut g = good();
    let x = g.x;
    let Term::CondBranch { cond, .. } = &mut g.m.block_mut(g.top).term else {
        unreachable!()
    };
    *cond = x;
    refused(&g.m, "not a bool");
}

#[test]
fn a_physical_address_says_its_alignment() {
    for (lits, why) in [
        (&[][..], "without its alignment"),
        (&[2, 12], "not a power of two"),
    ] {
        let mut b = Build::new();
        let (u32, u64) = (b.m.u32(), b.m.u64());
        let to = b.m.intern(Type::Pointer(class::PHYSICAL, u32));
        let at = b.op(Op::UConvert, u64, &[b.lane], &[]);
        let p = b.op(Op::ConvertUToPtr, to, &[at], &[]);
        let v = b.op(Op::Load, u32, &[p], &[2, 4]);
        b.out(0, v);
        let mut m = b.finish();
        m.inst_mut(v).lits = lits.into();
        refused(&m, why);
    }
}

// ---- structure ----

fn set(m: &mut Module, b: BlockId, merge: Merge, term: Term) {
    (m.block_mut(b).merge, m.block_mut(b).term) = (merge, term);
}

#[test]
fn a_choice_has_a_merge() {
    let mut g = good();
    g.m.block_mut(g.top).merge = Merge::None;
    refused(&g.m, "chooses without a merge");
}

#[test]
fn a_merge_belongs_to_one_header() {
    let mut g = good();
    let (meet, end, cond) = (g.meet, g.end, g.less);
    let _ = meet;
    // The loop's body chooses, and says it merges where the loop does.
    let Term::CondBranch { yes, no, .. } = g.m.block(g.body).term else {
        unreachable!()
    };
    let term = Term::CondBranch { cond, yes, no };
    let merge = Merge::Selection {
        merge: end,
        control: 0,
    };
    set(&mut g.m, g.body, merge, term);
    refused(&g.m, "merge");
}

#[test]
fn a_header_dominates_its_merge() {
    let mut g = good();
    // One way of the choice says the other way's end is where it merges.
    let (yes, meet, no, less) = (g.yes, g.meet, g.no, g.less);
    let merge = Merge::Selection {
        merge: no,
        control: 0,
    };
    let term = Term::CondBranch {
        cond: less,
        yes: meet,
        no: meet,
    };
    set(&mut g.m, yes, merge, term);
    refused(&g.m, "does not dominate");
}

#[test]
fn only_a_loop_goes_back() {
    let mut g = good();
    g.m.block_mut(g.header).merge = Merge::None;
    refused(&g.m, "not a loop header");
}

#[test]
fn a_loop_goes_back_from_its_continue_block() {
    let mut g = good();
    // The body goes back by itself; the continue block does as before.
    let (body, header, next, cond) = (g.body, g.header, g.next, g.less);
    let end = g.end;
    let term = Term::CondBranch {
        cond,
        yes: header,
        no: next,
    };
    set(&mut g.m, body, Merge::None, term);
    g.m.block_mut(end).preds.clear();
    g.m.block_mut(header).preds.push(body);
    for v in g.m.block(header).phis.clone() {
        let back = g.m.arg(v, 1);
        g.m.inst_mut(v).args.push(back);
    }
    refused(&g.m, "from outside its continue construct");
}

#[test]
fn nothing_leaves_a_construct_but_by_its_merge() {
    // From within the inner of two choices straight to where the outer one merges.
    let mut b = Build::new();
    let x = b.read(b.lane);
    let k = b.k(10);
    let less = b.is(Op::ULessThan, &[x, k]);
    let mut inner = BlockId(0);
    b.choose(
        less,
        |b| {
            b.choose(
                less,
                |b| {
                    inner = b.at;
                    vec![]
                },
                |_| vec![],
            );
            let one = b.k(1);
            b.out(0, one);
            vec![]
        },
        |_| vec![],
    );
    let outer = b.at;
    let mut m = b.finish();
    let Term::Branch(meet) = m.block(inner).term else {
        unreachable!()
    };
    m.block_mut(inner).term = Term::Branch(outer);
    m.block_mut(meet).preds.retain(|&p| p != inner);
    m.block_mut(outer).preds.push(inner);
    refused(&m, "leaves the construct");
}

#[test]
fn nothing_enters_a_construct_but_by_its_header() {
    let mut g = good();
    // One way of the choice goes on past the meeting block, into the loop's header.
    let (yes, header, meet) = (g.yes, g.header, g.meet);
    g.m.block_mut(yes).term = Term::Branch(header);
    g.m.block_mut(meet).preds.retain(|&p| p != yes);
    let b = g.b;
    g.m.inst_mut(g.join).args = Args::from(&[b][..]);
    g.m.block_mut(header).preds.push(yes);
    for v in g.m.block(header).phis.clone() {
        let first = g.m.u32_const(0);
        g.m.inst_mut(v).args.push(first);
    }
    // (the loop is then part of the choice, and the meeting block enters it from outside)
    refused(&g.m, "enters the construct");
}
