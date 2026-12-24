//! What each pass does and what it leaves alone, on small programs made for it. Every program is
//! verified before and after, and both do the same in the interpreter ([`after`]).

use super::build::Build;
use super::interp::{Setup, same};
use super::module::*;
use super::op::{Op, class, glsl};
use super::{Pass, Passes, passes, print};

/// The program after the passes `on`, for waves of `wave` lanes.
#[track_caller]
fn after_on(b: Build, on: Passes, wave: Option<u32>) -> Module {
    let mut old = b.finish();
    old.wave_size = wave;
    let mut new = old.clone();
    passes::run(&mut new, on, true).unwrap_or_else(|e| panic!("{e}\n{}", print::program(&new)));
    for seed in 0..8 {
        same(&old, &new, &Setup::new(seed, wave)).unwrap_or_else(|e| {
            panic!(
                "{e}\nbefore:\n{}\nafter:\n{}",
                print::program(&old),
                print::program(&new)
            )
        });
    }
    new
}

/// The program after all passes.
#[track_caller]
fn after(b: Build) -> Module {
    after_on(b, Passes::ALL, Some(32))
}

/// After some passes, and the tidying of what they leave.
#[track_caller]
fn after_only(b: Build, on: &[Pass]) -> Module {
    let on = on
        .iter()
        .fold(Passes::NONE.with(Pass::Dead), |s, &p| s.with(p));
    after_on(b, on, Some(32))
}

fn count(m: &Module, op: Op) -> usize {
    m.placed().filter(|&v| m.op(v) == op).count()
}

fn count_ext(m: &Module, n: u32) -> usize {
    m.placed().filter(|&v| m.as_ext(v, n).is_some()).count()
}

/// Loads from buffers.
fn loads(m: &Module) -> usize {
    m.placed()
        .filter(|&v| {
            m.op(v) == Op::Load
                && m.pointer(m.arg(v, 0))
                    .is_some_and(|p| p.0 == class::STORAGE_BUFFER)
        })
        .count()
}

/// The value the program's last store stores.
fn stored(m: &Module) -> Value {
    let v = m.placed().filter(|&v| m.op(v) == Op::Store).last();
    m.arg(v.expect("a store"), 1)
}

/// Asks `v < 10`.
fn small(b: &mut Build, v: Value) -> Value {
    let k = b.k(10);
    b.is(Op::ULessThan, &[v, k])
}

// ---- flow ----

#[test]
fn a_decided_branch_and_what_it_leaves_behind_go() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let yes = b.m.bool_const(true);
    let r = b.choose(
        yes,
        |b| vec![b.int(Op::IAdd, &[x, x])],
        |b| {
            let k = b.k(3);
            b.store(k, x);
            vec![b.int(Op::IMul, &[x, x])]
        },
    );
    b.out(0, r[0]);
    let m = after_only(b, &[Pass::Flow, Pass::Number]);
    // (no block nothing leads to, and no join of one way)
    assert_eq!(m.order.len(), 1);
    assert_eq!(count(&m, Op::Phi), 0);
    assert_eq!(count(&m, Op::IMul), 0);
    assert_eq!(count(&m, Op::Store), 1);
}

#[test]
fn a_small_choice_of_values_becomes_a_select() {
    let choice = |dear: bool, on: &[Pass]| {
        let mut b = Build::new();
        let x = b.read(b.lane);
        let c = small(&mut b, x);
        let r = b.choose(
            c,
            |b| {
                let f = b.op(Op::ConvertUToF, b.f32, &[x], &[]);
                let f = if dear { b.ext(glsl::SQRT, &[f]) } else { f };
                vec![b.as_int(f)]
            },
            |_| vec![x],
        );
        b.out(0, r[0]);
        after_only(b, on)
    };
    let m = choice(false, &[Pass::Flow, Pass::Choose]);
    assert_eq!((m.order.len(), count(&m, Op::Select)), (1, 1));
    // Not without the pass's own switch, nor where the lanes that do not need it pay for a root.
    let m = choice(false, &[Pass::Flow]);
    assert_eq!((m.order.len() > 1, count(&m, Op::Select)), (true, 0));
    let m = choice(true, &[Pass::Flow, Pass::Choose]);
    assert_eq!((m.order.len() > 1, count(&m, Op::Select)), (true, 0));
}

#[test]
fn a_branch_round_a_store_or_a_load_stays() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let c = small(&mut b, x);
    let k = b.k(1);
    let r = b.choose(
        c,
        |b| {
            b.store(k, x);
            vec![x]
        },
        |b| vec![b.load(k)],
    );
    b.out(0, r[0]);
    let m = after(b);
    assert!(m.order.len() > 1);
    assert_eq!(count(&m, Op::Store), 2);
}

#[test]
fn a_loop_nobody_asks_anything_of_keeps_its_end() {
    // (a loop without effects may not end: it stays, with its counter)
    let mut b = Build::new();
    let x = b.read(b.lane);
    let (zero, one, few) = (b.k(0), b.k(1), b.k(7));
    let x = b.int(Op::BitwiseAnd, &[x, few]);
    b.repeat(&[zero, x], |b, v| {
        let i = b.int(Op::IAdd, &[v[0], one]);
        let y = b.int(Op::BitwiseXor, &[v[1], v[0]]);
        (b.is(Op::ULessThan, &[i, x]), vec![i, y])
    });
    b.out(0, x);
    let m = after(b);
    // What only the loop's own turns read of `y` is gone.
    assert_eq!(count(&m, Op::BitwiseXor), 0);
    assert_eq!(count(&m, Op::Phi), 1);
}

// ---- number ----

#[test]
fn equal_values_are_made_once_where_one_stands_above_the_other() {
    let mut b = Build::new();
    let (x, y) = (b.read(b.lane), b.k(77));
    let y = b.read(y);
    let first = b.int(Op::IMul, &[x, y]);
    let c = small(&mut b, x);
    // (the other way round is the same product)
    let k = b.k(1);
    b.choose(
        c,
        |b| {
            let again = b.int(Op::IMul, &[y, x]);
            b.store(k, again);
            vec![]
        },
        |_| vec![],
    );
    b.out(0, first);
    let m = after_only(b, &[Pass::Number]);
    assert_eq!(count(&m, Op::IMul), 1);
}

#[test]
fn equal_values_of_two_sides_stay_two() {
    let mut b = Build::new();
    let (x, y) = (b.read(b.lane), b.k(77));
    let y = b.read(y);
    let c = small(&mut b, x);
    let (k, two) = (b.k(1), b.k(2));
    b.choose(
        c,
        |b| {
            let p = b.int(Op::IMul, &[x, y]);
            b.store(k, p);
            vec![]
        },
        |b| {
            let p = b.int(Op::IMul, &[x, y]);
            b.store(two, p);
            vec![]
        },
    );
    let m = after_only(b, &[Pass::Number]);
    assert_eq!(count(&m, Op::IMul), 2);
}

#[test]
fn constants_are_folded() {
    let mut b = Build::new();
    let k = [3, 5, 0x1234_5678, 8].map(|k| b.k(k));
    let p = b.int(Op::IMul, &[k[0], k[1]]);
    let e = b.op(Op::BitFieldUExtract, b.u32, &[k[2], k[3], k[3]], &[]);
    let r = b.int(Op::IAdd, &[p, e]);
    b.out(0, r);
    let m = after(b);
    assert_eq!(m.int_value(stored(&m)), Some(15 + 0x56));
}

/// A float operation of `x` (any float at all) and a constant, after the passes: whether it is
/// still there.
fn stays(op: Op, k: f32) -> bool {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let x = b.as_float(x);
    let k = b.kf(k);
    let r = b.float(op, &[x, k]);
    let r = b.as_int(r);
    b.out(0, r);
    count(&after(b), op) != 0
}

#[test]
fn float_identities_mind_zeros_infinities_and_nans() {
    assert!(!stays(Op::FMul, 1.0));
    assert!(!stays(Op::FAdd, -0.0), "x + -0 is x");
    assert!(stays(Op::FAdd, 0.0), "-0 + 0 is 0");
    assert!(stays(Op::FMul, 0.0), "infinity * 0 is no number");
    // `x - x` too is no number for some x.
    let mut b = Build::new();
    let x = b.read(b.lane);
    let x = b.as_float(x);
    let r = b.float(Op::FSub, &[x, x]);
    let r = b.as_int(r);
    b.out(0, r);
    let m = after(b);
    assert_eq!(count(&m, Op::FSub) + count(&m, Op::FAdd), 1);
}

#[test]
fn a_saturate_goes_only_where_the_sign_of_zero_is_safe() {
    let clamped = |minus: bool| {
        let mut b = Build::new();
        let x = b.read(b.lane);
        let m = b.k(1);
        let x = b.int(Op::BitwiseAnd, &[x, m]);
        let x = b.op(Op::ConvertUToF, b.f32, &[x], &[]);
        // (0 or 1; what is left of a whole number after its point is a zero, of a sign the card
        // may choose)
        let x = if minus { b.ext(glsl::FRACT, &[x]) } else { x };
        let (zero, one) = (b.kf(0.0), b.kf(1.0));
        let r = b.ext(glsl::N_CLAMP, &[x, zero, one]);
        let r = b.as_int(r);
        b.out(0, r);
        count_ext(&after(b), glsl::N_CLAMP)
    };
    assert_eq!(clamped(false), 0);
    assert_eq!(clamped(true), 1);
}

#[test]
fn bit_fields_of_bit_fields_are_one() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let k = [4, 16, 8, 0xff].map(|k| b.k(k));
    // ((x >> 4) & 0xffff) >> 8 & 0xff is x's bits 12 to 19
    let a = b.op(Op::BitFieldUExtract, b.u32, &[x, k[0], k[1]], &[]);
    let r = b.op(Op::BitFieldUExtract, b.u32, &[a, k[2], k[2]], &[]);
    let r = b.int(Op::BitwiseAnd, &[r, k[3]]);
    b.out(0, r);
    let m = after(b);
    let r = stored(&m);
    assert_eq!(m.op(r), Op::BitFieldUExtract);
    let of = [m.arg(r, 1), m.arg(r, 2)].map(|v| m.int_value(v));
    assert_eq!(of, [Some(12), Some(8)]);
    assert_eq!(m.op(m.arg(r, 0)), Op::Load);
}

/// `x * y`, narrow or exact: the high half of the wide product of two 16-bit numbers is 0, of two
/// words it is not.
#[test]
fn the_high_half_of_a_product_is_known_only_of_narrow_factors() {
    let high = |narrow: bool| {
        let mut b = Build::new();
        let (x, k, m) = (b.read(b.lane), b.k(77), b.k(0xffff));
        let y = b.read(k);
        let [x, y] = if narrow {
            [x, y].map(|v| b.int(Op::BitwiseAnd, &[v, m]))
        } else {
            [x, y]
        };
        let (u64, at) = (b.m.u64(), b.k(32));
        let [x, y] = [x, y].map(|v| b.op(Op::UConvert, u64, &[v], &[]));
        let p = b.op(Op::IMul, u64, &[x, y], &[]);
        let h = b.op(Op::ShiftRightLogical, u64, &[p, at], &[]);
        let h = b.op(Op::UConvert, b.u32, &[h], &[]);
        b.out(0, h);
        let m = after(b);
        m.int_value(stored(&m))
    };
    assert_eq!(high(true), Some(0));
    assert_eq!(high(false), None);
}

/// A product that is not to be fused (`NoContraction`) stays so, and apart from one that may be.
#[test]
fn exact_operations_stay_exact() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let x = b.as_float(x);
    let one = b.kf(1.5);
    let products = [0, 1, 2].map(|_| b.float(Op::FMul, &[x, x]));
    b.m.inst_mut(products[1]).exact = true;
    b.m.inst_mut(products[2]).exact = true;
    for (k, p) in (0..).zip(products) {
        let s = b.float(Op::FAdd, &[p, one]);
        let s = b.as_int(s);
        b.out(k, s);
    }
    let m = after(b);
    let again = super::read::read(&super::write::write(&m)).unwrap();
    for m in [m, again] {
        let exact: Vec<bool> = m
            .placed()
            .filter(|&v| m.op(v) == Op::FMul)
            .map(|v| m.inst(v).exact)
            .collect();
        assert_eq!(exact, [false, true]);
    }
}

// ---- memory (number) ----

#[test]
fn a_word_nothing_writes_is_read_once() {
    let mut b = Build::new();
    let k = b.k(1);
    let x = b.read(b.lane);
    b.store(k, x);
    let y = b.read(b.lane);
    let r = b.int(Op::IAdd, &[x, y]);
    b.out(0, r);
    assert_eq!(loads(&after(b)), 1);
}

#[test]
fn a_word_others_may_write_is_read_again_after_a_write_and_a_barrier() {
    let twice = |between: fn(&mut Build)| {
        let mut b = Build::new();
        let k = b.k(1);
        let x = b.load(k);
        between(&mut b);
        let y = b.load(k);
        let r = b.int(Op::IMul, &[x, y]);
        b.out(0, r);
        loads(&after(b))
    };
    assert_eq!(twice(|_| ()), 1);
    // (a write to another place, for all that is known the same)
    let store = |b: &mut Build| {
        let at = b.read(b.lane);
        b.store(at, at);
    };
    assert_eq!(twice(store), 3);
    let barrier = |b: &mut Build| {
        let (scope, order) = (b.k(1), b.k(0x48));
        b.effect(Op::MemoryBarrier, &[scope, order]);
    };
    assert_eq!(twice(barrier), 2);
    // An atomic of another word.
    let atomic = |b: &mut Build| {
        let k = b.k(2);
        let (p, scope, order) = (b.own(k), b.k(1), b.k(0));
        b.op(Op::AtomicIAdd, b.u32, &[p, scope, order, k], &[]);
    };
    assert_eq!(twice(atomic), 2);
}

/// No pass makes a wide load of narrow ones: where the words lie is not known to be on 8 or 16
/// bytes, and a wide load that is not faults.
#[test]
fn neighbouring_words_stay_loads_of_a_word_each() {
    let mut b = Build::new();
    let mut sum = b.k(0);
    for k in 0..4 {
        let k = b.k(k);
        let x = b.load(k);
        sum = b.int(Op::IAdd, &[sum, x]);
    }
    b.out(0, sum);
    let m = after(b);
    assert_eq!(loads(&m), 4);
    let u32 = m.clone().u32();
    assert!(
        m.placed()
            .filter(|&v| m.op(v) == Op::Load)
            .all(|v| m.type_of(v) == u32)
    );
}

#[test]
fn a_loop_that_waits_reads_again_each_turn() {
    let mut b = Build::new();
    let k = b.k(1);
    let first = b.load(k);
    b.repeat(&[first], |b, _| {
        let x = b.load(k);
        (small(b, x), vec![x])
    });
    let m = after(b);
    // (one before the loop at most, and one in it)
    let header = m.order.iter().copied().find(|&b| {
        let b = m.block(b);
        matches!(b.merge, Merge::Loop { .. })
    });
    let from = m.order.iter().position(|&b| Some(b) == header).unwrap();
    let inside = m.order[from..]
        .iter()
        .flat_map(|&b| &m.block(b).insts)
        .filter(|&&v| m.op(v) == Op::Load);
    assert_eq!(inside.count(), 1);
}

#[test]
fn a_variable_of_its_own_is_seen_through() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let u32 = b.u32;
    let l = b.local(u32);
    b.effect(Op::Store, &[l, x]);
    let y = b.op(Op::Load, u32, &[l], &[]);
    b.out(0, y);
    let m = after(b);
    // Neither the store nor the variable is left.
    assert_eq!(m.op(m.arg(stored(&m), 0)), Op::AccessChain);
    assert_eq!(count(&m, Op::Store), 1);
    assert_eq!(m.locals.len(), 0);
}

// ---- need ----

/// `mask ? f(mask ? new : old) : other`: where the mask is off nobody looks.
#[test]
fn a_masked_write_read_under_its_mask_is_the_new_value() {
    let guarded = |same: bool| {
        let mut b = Build::new();
        let (x, k) = (b.read(b.lane), b.k(99));
        let y = b.read(k);
        let mask = small(&mut b, x);
        let other = small(&mut b, y);
        let p = b.int(Op::IMul, &[x, x]);
        let r = b.select(mask, p, y);
        let q = b.int(Op::IAdd, &[r, x]);
        let out = b.select(if same { mask } else { other }, q, x);
        b.out(0, out);
        count(&after_only(b, &[Pass::Need]), Op::Select)
    };
    assert_eq!(guarded(true), 1);
    assert_eq!(guarded(false), 2);
}

#[test]
fn a_masked_write_read_inside_the_branch_is_the_new_value() {
    let mut b = Build::new();
    let (x, k) = (b.read(b.lane), b.k(99));
    let y = b.read(k);
    let mask = small(&mut b, x);
    let p = b.int(Op::IMul, &[x, x]);
    let r = b.select(mask, p, y);
    let one = b.k(1);
    b.choose(
        mask,
        |b| {
            b.store(one, r);
            vec![]
        },
        |_| vec![],
    );
    let m = after_only(b, &[Pass::Need]);
    assert_eq!(count(&m, Op::Select), 0);
    assert_eq!(m.op(stored(&m)), Op::IMul);
}

/// The same bool in the turn before is another fact.
#[test]
fn a_mask_of_the_turn_before_decides_nothing() {
    let mut b = Build::new();
    let (x, k) = (b.read(b.lane), b.k(99));
    let y = b.read(k);
    let (zero, one, four) = (b.k(0), b.k(1), b.k(4));
    let r = b.repeat(&[zero, x], |b, v| {
        let odd = b.int(Op::BitwiseAnd, &[v[0], one]);
        let odd = b.is(Op::INotEqual, &[odd, zero]);
        // What the last turn left, read where this turn is odd.
        let seen = b.int(Op::IAdd, &[v[1], x]);
        let r = b.select(odd, seen, y);
        let i = b.int(Op::IAdd, &[v[0], one]);
        (b.is(Op::ULessThan, &[i, four]), vec![i, r])
    });
    b.out(0, r[1]);
    // (that both do the same is the test)
    let m = after(b);
    assert_eq!(count(&m, Op::Select), 1);
}

// ---- retype ----

#[test]
fn registers_of_floats_are_floats() {
    let web = |float: bool| {
        let mut b = Build::new();
        let x = b.read(b.lane);
        let f = b.as_float(x);
        let half = b.kf(0.5);
        let f = b.float(Op::FMul, &[f, half]);
        let first = if float { b.as_int(f) } else { x };
        let (zero, one) = (b.k(0), b.k(1));
        let r = b.repeat(&[zero, first], |b, v| {
            let f = b.as_float(v[1]);
            let f = b.float(Op::FAdd, &[f, half]);
            let f = b.as_int(f);
            let i = b.int(Op::IAdd, &[v[0], one]);
            (small(b, i), vec![i, f])
        });
        let f = b.as_float(r[1]);
        let f = b.float(Op::FMul, &[f, half]);
        let f = b.as_int(f);
        b.out(0, f);
        let m = after_only(b, &[Pass::Retype, Pass::Number]);
        let f32 = m.clone().f32();
        m.placed()
            .filter(|&v| m.op(v) == Op::Phi && m.type_of(v) == f32)
            .count()
    };
    assert_eq!(web(true), 1);
    // An integer in it may be a denormal float: it stays an integer.
    assert_eq!(web(false), 0);
}

// ---- hoist ----

/// A loop whose turns make `f` of things from outside it; what is left in the loop of `op`.
fn left_in_loop(op: Op, f: fn(&mut Build, Value) -> Value) -> usize {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let (zero, one) = (b.k(0), b.k(1));
    let r = b.repeat(&[zero, zero], |b, v| {
        let y = f(b, x);
        let s = b.int(Op::BitwiseXor, &[v[1], y]);
        let s = b.int(Op::IAdd, &[s, v[0]]);
        let i = b.int(Op::IAdd, &[v[0], one]);
        (small(b, i), vec![i, s])
    });
    b.out(0, r[1]);
    let m = after_only(b, &[Pass::Hoist]);
    let from = m
        .order
        .iter()
        .position(|&b| matches!(m.block(b).merge, Merge::Loop { .. }))
        .unwrap();
    m.order[from..m.order.len() - 1]
        .iter()
        .flat_map(|&b| &m.block(b).insts)
        .filter(|&&v| m.op(v) == op)
        .count()
}

#[test]
fn a_dear_operation_leaves_the_loop_with_what_it_is_made_of() {
    let root = |b: &mut Build, x: Value| {
        let f = b.op(Op::ConvertUToF, b.f32, &[x], &[]);
        let f = b.ext(glsl::SQRT, &[f]);
        b.as_int(f)
    };
    assert_eq!(left_in_loop(Op::Ext, root), 0);
    assert_eq!(left_in_loop(Op::ConvertUToF, root), 0);
    // A cheap one stays: outside it would hold a register.
    let square = |b: &mut Build, x: Value| b.int(Op::IMul, &[x, x]);
    assert_eq!(left_in_loop(Op::IMul, square), 1);
}

#[test]
fn what_is_not_the_same_everywhere_stays_in_the_loop() {
    // A read of memory others write, an atomic, and what asks who is there.
    let read = |b: &mut Build, _: Value| {
        let k = b.k(1);
        let x = b.load(k);
        let f = b.op(Op::ConvertUToF, b.f32, &[x], &[]);
        let f = b.ext(glsl::SQRT, &[f]);
        b.as_int(f)
    };
    assert_eq!(left_in_loop(Op::Load, read), 1);
    assert_eq!(left_in_loop(Op::Ext, read), 1);
    let wave = |b: &mut Build, x: Value| {
        let scope = b.k(3);
        b.op(Op::WaveIAdd, b.u32, &[scope, x], &[0])
    };
    assert_eq!(left_in_loop(Op::WaveIAdd, wave), 1);
    let atomic = |b: &mut Build, x: Value| {
        let k = b.k(2);
        let (p, scope, order) = (b.own(k), b.k(1), b.k(0));
        b.op(Op::AtomicIAdd, b.u32, &[p, scope, order, x], &[])
    };
    assert_eq!(left_in_loop(Op::AtomicIAdd, atomic), 1);
}

// ---- dead ----

#[test]
fn what_nobody_reads_goes_and_what_does_something_stays() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let k = b.k(1);
    b.load(k);
    b.int(Op::BitwiseXor, &[x, k]);
    let (p, scope, order) = (b.own(k), b.k(1), b.k(0));
    b.op(Op::AtomicIAdd, b.u32, &[p, scope, order, k], &[]);
    b.out(0, x);
    let m = after_only(b, &[]);
    assert_eq!(loads(&m), 1);
    assert_eq!(count(&m, Op::BitwiseXor), 0);
    assert_eq!(count(&m, Op::AtomicIAdd), 1);
    assert_eq!(count(&m, Op::Store), 1);
}

// ---- waves ----

/// `subgroupBallot(true)`'s high half: nobody is there with 32 lanes, with 64 there may be, and
/// where the size is not said there may be too.
#[test]
fn the_high_half_of_a_lane_mask_is_empty_only_with_waves_of_32() {
    let high = |wave: Option<u32>| {
        let mut b = Build::new();
        let (u32, scope) = (b.u32, b.k(3));
        let x = b.read(b.lane);
        let c = small(&mut b, x);
        let v4 = b.m.vector(u32, 4);
        let mask = b.op(Op::WaveBallot, v4, &[scope, c], &[]);
        let h = b.op(Op::CompositeExtract, u32, &[mask], &[1]);
        b.out(0, h);
        let m = after_on(b, Passes::ALL, wave);
        m.int_value(stored(&m))
    };
    assert_eq!(high(Some(32)), Some(0));
    assert_eq!(high(Some(64)), None);
    assert_eq!(high(None), None);
}

#[test]
fn a_subgroup_is_asked_once_in_a_block_and_again_after_a_branch() {
    let mut b = Build::new();
    let (u32, scope) = (b.u32, b.k(3));
    let x = b.read(b.lane);
    let sum = |b: &mut Build| b.op(Op::WaveIAdd, u32, &[scope, x], &[0]);
    let (p, q) = (sum(&mut b), sum(&mut b));
    let r = b.int(Op::IMul, &[p, q]);
    b.out(0, r);
    let c = small(&mut b, x);
    b.choose(
        c,
        |b| {
            // (fewer lanes are here)
            let s = sum(b);
            b.out(1, s);
            vec![]
        },
        |_| vec![],
    );
    assert_eq!(count(&after(b), Op::WaveIAdd), 2);
}

#[test]
fn what_all_lanes_have_alike_is_not_asked_for() {
    let first = |alike: bool| {
        let mut b = Build::new();
        let (u32, scope) = (b.u32, b.k(3));
        let x = if alike {
            let y = b.read(b.lane);
            b.op(Op::WaveUMax, u32, &[scope, y], &[0])
        } else {
            b.read(b.lane)
        };
        let one = b.k(1);
        let y = b.int(Op::IAdd, &[x, one]);
        let r = b.op(Op::WaveBroadcastFirst, u32, &[scope, y], &[]);
        b.out(0, r);
        count(&after(b), Op::WaveBroadcastFirst)
    };
    assert_eq!(first(true), 0);
    assert_eq!(first(false), 1);
}

/// `loop { was = join(undefined, is); is = x + turn; }`: what the loop's header makes is, to the
/// joins of that very block, what it made the turn before.
#[test]
fn a_join_of_what_its_own_block_makes_is_the_turn_before() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let (zero, one, two) = (b.k(0), b.k(1), b.k(2));
    let u32 = b.u32;
    let none = b.m.undef(u32);
    let (header, start, next, merge) = (b.block(), b.block(), b.block(), b.block());
    b.go(header);
    b.enter(header);
    let turn = b.join(&[zero]);
    let was = b.join(&[none]);
    let is = b.int(Op::IAdd, &[x, turn]);
    b.end(
        Merge::Loop {
            merge,
            next,
            control: 0,
        },
        Term::Branch(start),
    );
    b.enter(start);
    let more = b.int(Op::IAdd, &[turn, one]);
    let again = b.is(Op::ULessThan, &[more, two]);
    b.end(
        Merge::None,
        Term::CondBranch {
            cond: again,
            yes: next,
            no: merge,
        },
    );
    b.enter(next);
    b.go(header);
    b.m.inst_mut(turn).args.push(more);
    b.m.inst_mut(was).args.push(is);
    b.enter(merge);
    b.out(0, was);
    b.out(1, is);
    // (that both do the same is the test)
    let m = after_only(b, &[Pass::Number]);
    assert_eq!(count(&m, Op::Phi), 2);
}

// ---- what a review of the passes found ----

/// `loop { r = mask ? word[n] : r; mask &= n < stay; if no lane's mask holds { leave }; r += mask;
/// n += 1 }`: the mask starts true, so in the first turn `r` is `word[0]` whatever it was, but a
/// lane that has left the loop keeps what it had when it did.
#[test]
fn lanes_that_left_a_loop_keep_their_register() {
    let mut b = Build::new();
    let (zero, one, seven, scope) = (b.k(0), b.k(1), b.k(7), b.k(3));
    let yes = b.m.bool_const(true);
    let stay = b.int(Op::BitwiseAnd, &[b.lane, seven]);
    let (header, rest, next, merge) = (b.block(), b.block(), b.block(), b.block());
    b.go(header);
    b.enter(header);
    let (n, mask, r) = (b.join(&[zero]), b.join(&[yes]), b.join(&[zero]));
    let word = b.read(n);
    let r1 = b.select(mask, word, r);
    let on = b.is(Op::ULessThan, &[n, stay]);
    let left = b.is(Op::LogicalAnd, &[mask, on]);
    let any = b.op(Op::WaveAny, b.bool, &[scope, left], &[]);
    b.end(
        Merge::Loop {
            merge,
            next,
            control: 0,
        },
        Term::CondBranch {
            cond: any,
            yes: rest,
            no: merge,
        },
    );
    b.enter(rest);
    let more = b.int(Op::IAdd, &[r1, one]);
    let r2 = b.select(left, more, r1);
    let n1 = b.int(Op::IAdd, &[n, one]);
    b.go(next);
    b.enter(next);
    b.go(header);
    for (j, v) in [(n, n1), (mask, left), (r, r2)] {
        b.m.inst_mut(j).args.push(v);
    }
    b.enter(merge);
    b.out(0, r1);
    // (that both do the same is the test)
    after(b);
}

/// A register written under a mask that holds in the loop's first turn, whose value from before
/// the loop nobody looks at.
#[test]
fn a_register_first_written_in_a_loop_keeps_its_turns_apart() {
    for (at_header, read_now) in [(true, false), (true, true), (false, false), (false, true)] {
        let mut b = Build::new();
        let x = b.read(b.lane);
        let (zero, one, four, k) = (b.k(0), b.k(1), b.k(4), b.k(20));
        let u32 = b.u32;
        let none = b.m.undef(u32);
        let (header, start, next, merge) = (b.block(), b.block(), b.block(), b.block());
        b.go(header);
        b.enter(header);
        let (n, r) = (b.join(&[zero]), b.join(&[none]));
        let on = b.is(Op::ULessThan, &[n, four]);
        let term = if at_header {
            Term::CondBranch {
                cond: on,
                yes: start,
                no: merge,
            }
        } else {
            Term::Branch(start)
        };
        let control = 0;
        b.end(
            Merge::Loop {
                merge,
                next,
                control,
            },
            term,
        );
        b.enter(start);
        let at = b.int(Op::IAdd, &[n, x]);
        let word = b.read(at);
        let first = b.is(Op::IEqual, &[n, zero]);
        let some = b.is(Op::ULessThan, &[word, k]);
        let write = b.is(Op::LogicalOr, &[first, some]);
        let v = b.select(write, word, r);
        if read_now {
            b.store(n, v);
        }
        let more = b.int(Op::IAdd, &[n, one]);
        if at_header {
            b.go(next);
        } else {
            let again = b.is(Op::ULessThan, &[more, four]);
            let term = Term::CondBranch {
                cond: again,
                yes: next,
                no: merge,
            };
            b.end(Merge::None, term);
        }
        b.enter(next);
        b.go(header);
        b.m.inst_mut(n).args.push(more);
        b.m.inst_mut(r).args.push(v);
        b.enter(merge);
        b.out(0, if at_header { r } else { v });
        after(b);
    }
}

/// `a and b` is `b` only where `a` holds, however deep in it that is known.
#[test]
fn a_mask_known_deep_down_is_not_its_other_half() {
    let mut b = Build::new();
    let few = |b: &mut Build, k: u32| {
        let (k, forty) = (b.k(k), b.k(40));
        let at = b.int(Op::IAdd, &[k, b.lane]);
        let x = b.read(at);
        b.is(Op::ULessThan, &[x, forty])
    };
    let c: Vec<Value> = (0..7).map(|k| few(&mut b, 10 * k)).collect();
    let mut mask = c[0];
    for &c in &c[1..6] {
        mask = b.is(Op::LogicalAnd, &[mask, c]);
    }
    let mask = b.is(Op::LogicalOr, &[mask, c[6]]);
    let (x, y, z) = (b.k(5), b.k(6), b.k(7));
    let r = b.select(mask, x, y);
    // (looked at only where c[0] does not hold)
    let r = b.select(c[0], z, r);
    b.out(0, r);
    after(b);
}

/// `asfloat(x | 1) > 0`: false where the bits are a denormal the card takes for zero.
#[test]
fn a_denormal_may_be_a_zero() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let (one, most, zero) = (b.k(1), b.k(0x7f00_0000), b.kf(0.0));
    let bits = b.int(Op::BitwiseOr, &[x, one]);
    let bits = b.ext(glsl::U_MIN, &[bits, most]);
    let f = b.as_float(bits);
    let c = b.is(Op::FOrdGreaterThan, &[f, zero]);
    let (p, q) = (b.k(5), b.k(6));
    let r = b.select(c, p, q);
    b.out(0, r);
    assert_eq!(count(&after(b), Op::FOrdGreaterThan), 1);
}

/// `max(max(x, -0), 0)` is never `-0`; `min(min(x, 0), -0)` never `0`.
#[test]
fn of_two_bounds_that_are_zeros_the_sign_counts() {
    for (n, inner, outer) in [(glsl::N_MAX, -0.0f32, 0.0f32), (glsl::N_MIN, 0.0, -0.0)] {
        let mut b = Build::new();
        let x = b.read(b.lane);
        let x = b.as_float(x);
        let (i, o) = (b.kf(inner), b.kf(outer));
        let v = b.ext(n, &[x, i]);
        let v = b.ext(n, &[v, o]);
        let v = b.as_int(v);
        b.out(0, v);
        let m = after(b);
        let bound = m.placed().find_map(|v| m.as_ext(v, n)).unwrap()[1];
        assert_eq!(m.const_bits(bound), Some(u64::from(outer.to_bits())));
    }
}

/// Doubles are not folded as floats.
#[test]
fn doubles_are_not_folded() {
    let mut b = Build::new();
    b.m.header.capabilities.push(10); // Float64
    let f64 = b.m.intern(Type::Float(64));
    let x = b.read(b.lane);
    let [one, two] = [1.0f64, 2.0].map(|k| b.m.scalar(f64, k.to_bits()));
    let less = b.is(Op::FOrdLessThan, &[one, two]);
    let k = b.k(5);
    let r = b.select(less, x, k);
    b.out(0, r);
    let u32 = b.u32;
    let t = b.op(Op::ConvertFToU, u32, &[two], &[]);
    b.out(1, t);
    let m = after(b);
    assert_eq!(count(&m, Op::FOrdLessThan) + count(&m, Op::ConvertFToU), 2);
}

/// A shift of 64 bits by a choice of 32-bit counts.
#[test]
fn a_choice_of_counts_is_not_as_wide_as_what_they_shift() {
    let mut b = Build::new();
    let u64 = b.m.u64();
    let x = b.read(b.lane);
    let c = small(&mut b, x);
    let (one, two) = (b.k(1), b.k(2));
    let by = b.select(c, one, two);
    let big = b.m.scalar(u64, 0xf000_0000_0000_0000);
    let v = b.op(Op::ShiftRightArithmetic, u64, &[big, by], &[]);
    let k = b.m.scalar(u64, 32);
    let v = b.op(Op::ShiftRightLogical, u64, &[v, k], &[]);
    let v = b.op(Op::UConvert, b.u32, &[v], &[]);
    b.out(0, v);
    after(b);
}

/// A division that may be by zero is undefined then, looked at or not: it stays behind the branch
/// that asks, and keeps the divisor it was given.
#[test]
fn a_division_keeps_its_guard() {
    let divisor = |b: &mut Build| {
        let k = b.k(1);
        let y = b.read(k);
        let (zero, four) = (b.k(0), b.k(4));
        let y = b.int(Op::BitwiseAnd, &[y, four]);
        (y, b.is(Op::INotEqual, &[y, zero]))
    };
    let mut b = Build::new();
    let x = b.read(b.lane);
    let (y, ok) = divisor(&mut b);
    let (zero, one, four) = (b.k(0), b.k(1), b.k(4));
    b.repeat(&[zero], |b, v| {
        let r = b.choose(ok, |b| vec![b.int(Op::UDiv, &[x, y])], |_| vec![zero]);
        b.store(v[0], r[0]);
        let n = b.int(Op::IAdd, &[v[0], one]);
        (b.is(Op::ULessThan, &[n, four]), vec![n])
    });
    let m = after(b);
    let d = m.placed().find(|&v| m.op(v) == Op::UDiv).unwrap();
    assert_ne!(m.inst(d).place, Place::Block(m.entry()));

    let mut b = Build::new();
    let x = b.read(b.lane);
    let (y, ok) = divisor(&mut b);
    let (zero, one) = (b.k(0), b.k(1));
    let d = b.select(ok, y, one);
    let q = b.int(Op::UDiv, &[x, d]);
    let r = b.select(ok, q, zero);
    b.out(0, r);
    let m = after(b);
    let d = m.placed().find(|&v| m.op(v) == Op::UDiv).unwrap();
    assert_eq!(m.op(m.arg(d, 1)), Op::Select);
}

/// `-(x * k)` of an exact product is one.
#[test]
fn a_negated_exact_product_is_exact() {
    let mut b = Build::new();
    let (x, one) = (b.read(b.lane), b.k(1));
    let y = b.read(one);
    let (x, y, k) = (b.as_float(x), b.as_float(y), b.kf(3.1));
    let p = b.float(Op::FMul, &[x, k]);
    b.m.inst_mut(p).exact = true;
    let n = b.float(Op::FNegate, &[p]);
    let s = b.float(Op::FAdd, &[n, y]);
    let s = b.as_int(s);
    b.out(0, s);
    let m = after(b);
    let p = m.placed().find(|&v| m.op(v) == Op::FMul).unwrap();
    assert!(m.inst(p).exact);
}

/// A loop keeps its way back even where it is decided against: without it it is no loop.
#[test]
fn a_latch_that_never_goes_back_stays() {
    let mut b = Build::new();
    let x = b.read(b.lane);
    let (header, next, merge) = (b.block(), b.block(), b.block());
    b.go(header);
    b.enter(header);
    b.end(
        Merge::Loop {
            merge,
            next,
            control: 0,
        },
        Term::Branch(next),
    );
    b.enter(next);
    b.out(0, x);
    let no = b.m.bool_const(false);
    b.end(
        Merge::None,
        Term::CondBranch {
            cond: no,
            yes: header,
            no: merge,
        },
    );
    b.enter(merge);
    b.out(1, x);
    after(b);
}

/// What a value is compared equal to stands for it only if it is of its type.
#[test]
fn a_constant_of_another_type_is_not_the_value() {
    let mut b = Build::new();
    let i32 = b.m.intern(Type::Int {
        bits: 32,
        signed: true,
    });
    let x = b.read(b.lane);
    let k = b.m.scalar(i32, 5);
    let c = b.is(Op::IEqual, &[x, k]);
    let one = b.k(1);
    b.choose(
        c,
        |b| {
            b.store(one, x);
            vec![]
        },
        |_| vec![],
    );
    after(b);
}
