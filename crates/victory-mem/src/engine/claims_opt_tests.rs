//! Wave 14A (`VICTORY_VK_MEM_CLAIMS_OPT`): the claim by page with the steady
//! re-claim ([`Engine::claim_runs_opt`]) against the claim of 7a5dcba0d
//! ([`Engine::claim_runs_old`]). Both are called directly, never through the
//! process-wide switch, so the tests do not depend on each other.

use super::*;
use crate::guard::{GuardOp, Protect};
use crate::own::Owner;
use crate::own::slots::force_dense_here;
use crate::{ArenaId, Class, Home, Kind};
use std::sync::Mutex as StdMutex;

const POOL: Range = Range::new(1 << 34, 1 << 30);
const A: u64 = 1 << 34;
const E1: GpuEpoch = GpuEpoch([1, 0, 0]);
const E5: GpuEpoch = GpuEpoch([5, 2, 0]);

fn pg(page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page,
    }
}

fn run(page: u32, offset: u32, len: u32) -> PhysRange {
    PhysRange {
        page: pg(page),
        offset,
        len,
    }
}

fn whole(page: u32) -> PhysRange {
    run(page, 0, PAGE as u32)
}

/// Records every protection change, in order.
#[derive(Default)]
struct Ops(StdMutex<Vec<GuardOp>>);
struct P(Arc<Ops>);
impl Protector for P {
    fn protect(&self, ops: &[GuardOp]) {
        self.0.0.lock().unwrap().extend_from_slice(ops);
    }
}
impl Ops {
    fn take(&self) -> Vec<GuardOp> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

/// Counts copy-backs and keeps the latest epoch each one waited for.
#[derive(Default)]
struct Fetches(StdMutex<Vec<GpuEpoch>>);
struct C(Arc<Fetches>);
impl CopyBackExec for C {
    fn copy_back(&self, plan: &CopyBackPlan) -> bool {
        self.0.0.lock().unwrap().push(plan.after);
        true
    }
}

fn engine(pool: Range) -> (Engine, Arc<Ops>, Arc<Fetches>) {
    let e = Engine::new(pool);
    e.edit_ranges(|t| {
        t.insert(
            pool,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    let ops = Arc::new(Ops::default());
    let fetches = Arc::new(Fetches::default());
    e.set_protector(Box::new(P(ops.clone())));
    e.set_copy_back(Box::new(C(fetches.clone())));
    (e, ops, fetches)
}

/// Maps pages `0..n` at `A + i * PAGE`, backs the first `backed` of them in
/// one submission and arms them (write-guarded, CPU-owned).
fn back_pages(e: &Engine, n: u32, backed: u32) {
    back_pages_where(e, n, |i| i < backed);
}

/// [`back_pages`] backing the pages `backed` picks.
fn back_pages_where(e: &Engine, n: u32, backed: impl Fn(u32) -> bool) {
    for i in 0..n {
        e.map(A + u64::from(i) * PAGE, pg(i));
    }
    let named: Vec<Range> = (0..n)
        .filter(|&i| backed(i))
        .map(|i| Range::new(A + u64::from(i) * PAGE, 4))
        .collect();
    let plan = e.begin_submission(1, &named);
    for i in (0..n).filter(|&i| backed(i)) {
        e.backed(pg(i), Backing { block: 0, page: i });
    }
    e.arm(&plan);
    e.take_binds();
}

/// The state both claims are compared on.
#[derive(Debug, PartialEq)]
struct Seen {
    owners: Vec<Owner>,
    guards: Vec<Option<(Protect, u16)>>,
    pushed: Vec<PhysRange>,
    hot: Vec<PhysRange>,
    hashes: Vec<bool>,
    log_pending: Vec<(PhysRange, bool)>,
}

fn seen(e: &Engine, n: u32) -> Seen {
    let pages: Vec<PhysPage> = (0..n).map(pg).collect();
    let mut pushed = locked(&e.pushed).clone();
    pushed.sort_unstable_by_key(|r| (r.page, r.offset, r.len));
    let mut hot = locked(&e.carry).hot.clone();
    hot.sort_unstable_by_key(|r| (r.page, r.offset, r.len));
    let hashes = {
        let m = locked(&e.block_hashes);
        pages.iter().map(|p| m.contains_key(p)).collect()
    };
    let mut log_pending = e.log.pending_on(&pages);
    log_pending.sort_unstable_by_key(|(r, x)| (r.page, r.offset, r.len, *x));
    Seen {
        owners: pages.iter().map(|p| e.owners.owner(*p)).collect(),
        guards: e.guards.tracked_units_many(&pages),
        pushed,
        hot,
        hashes,
        log_pending,
    }
}

const N: u32 = 12;

/// Every kind of page a claim meets, built the same way each time:
/// - 0, 1: claimed at E1 (card-owned, no-access): the steady case;
/// - 2: claimed, then an exact CPU write pushed onto it (Mixed, with a run
///   in `pushed`);
/// - 3: claimed, then a reader's fetch in flight (Fetching);
/// - 4: claimed, then forgotten by the guard table (card-owned, unguarded);
/// - 5, 6: backed and CPU-owned (write-guarded), with old block hashes; 6
///   is in the card base (`based`);
/// - 7: backed, CPU-owned;
/// - 8: mapped, never backed;
/// - 9: claimed but not in this claim;
/// - 10: backed, CPU-owned, not in this claim;
/// - 11: mapped, never backed, not in this claim.
///
/// Hot runs are left on 6 (claimed now) and 10 (not).
fn scene() -> (Engine, Arc<Ops>) {
    scene_4k(false)
}

/// [`scene`] with W41-2's 4 KiB claims `on` (`Engine::force_claim_4k`).
fn scene_4k(on: bool) -> (Engine, Arc<Ops>) {
    let (e, ops, _) = engine(POOL);
    e.force_claim_4k(on);
    back_pages_where(&e, N, |i| i != 8 && i != 11);
    e.claim_runs_old(
        &[whole(0), whole(1), whole(2), whole(3), whole(4), whole(9)],
        E1,
        &[],
    );
    // 2: an exact CPU write, pushed at the next submission (Mixed).
    e.record(Range::new(A + 2 * PAGE + 0x40, 8), Producer::Hle);
    let plan = e.begin_submission(2, &[]);
    assert!(plan.push.runs.iter().any(|r| r.page == pg(2)));
    e.arm(&plan);
    assert!(matches!(e.owners.owner(pg(2)), Owner::Mixed(_)));
    assert!(locked(&e.pushed).iter().any(|r| r.page == pg(2)));
    // 3: a fetch in flight.
    let f = e.owners.acquire_for_cpu(&[whole(3)], false, &e.log);
    assert_eq!(f.fetch, vec![pg(3)]);
    // 4: the guard table forgets it; the card still owns it.
    e.guards.forget(&[pg(4)]);
    assert_eq!(e.guards.tracked(pg(4)), None);
    // Old hashes on 5 and 6.
    e.set_block_hashes(pg(5), vec![1u32; 4].into());
    e.set_block_hashes(pg(6), vec![2u32; 4].into());
    // Hot runs on 6 and 10.
    {
        let mut carry = locked(&e.carry);
        carry.hot.push(run(6, 0x1000, 0x1000));
        carry.hot.push(run(10, 0x2000, 0x1000));
    }
    ops.take();
    (e, ops)
}

/// This claim's runs: unsorted, with repeats and several runs on a page.
fn claim() -> Vec<PhysRange> {
    vec![
        run(7, 0x100, 0x10),
        whole(0),
        run(1, 0x2000, 0x100),
        run(2, 0, 0x8000),
        run(1, 0x10, 0x10),
        whole(3),
        whole(4),
        run(5, 0xF000, 0x1000),
        run(6, 0, 4),
        run(8, 0, 0x100),
        whole(0),
        run(2, 0x8000, 0x8000),
    ]
}

/// The in-run A/B's setting wins over the environment (left on, the
/// default, for the other tests: both claims end in the same state anyway).
#[test]
fn the_switch_flips_at_run_time() {
    set_claims_opt(false);
    assert!(!claims_opt_on());
    set_claims_opt(true);
    assert!(claims_opt_on());
}

#[test]
fn claim_pages_are_the_distinct_written_pages_ascending() {
    assert_eq!(
        claim_pages(&claim()),
        vec![
            pg(0),
            pg(1),
            pg(2),
            pg(3),
            pg(4),
            pg(5),
            pg(6),
            pg(7),
            pg(8)
        ]
    );
    // Runs of no bytes name nothing; sorted input needs no sort.
    assert_eq!(
        claim_pages(&[run(3, 0, 0), whole(1), whole(1), whole(2)]),
        vec![pg(1), pg(2)]
    );
    assert!(claim_pages(&[]).is_empty());
}

/// Both ways of W41-2's switch: with 4 KiB claims, page 6's claim (`+0, 4`)
/// owns unit 0 only, so its hot unit 1 stays hot and unlogged.
#[test]
fn the_page_claim_ends_in_the_state_of_the_old_claim() {
    for on in [false, true] {
        page_claim_is_the_old_claim(on);
    }
}

fn page_claim_is_the_old_claim(on: bool) {
    let based = [pg(6)];
    let (old, old_ops) = scene_4k(on);
    let (opt, opt_ops) = scene_4k(on);
    assert_eq!(seen(&old, N), seen(&opt, N), "the two scenes start equal");
    let u_old = old.claim_runs_old(&claim(), E5, &based);
    let u_opt = opt.claim_runs_opt(&claim(), None, E5, &based);
    assert_eq!((u_old, u_opt), (1, 1), "page 8 is unbacked");
    let (s_old, s_opt) = (seen(&old, N), seen(&opt, N));
    assert_eq!(s_old, s_opt);
    // The same protection changes, in the same order.
    assert_eq!(old_ops.take(), opt_ops.take());
    // What the state is, spelled out.
    let gpu = |e: GpuEpoch| Owner::Gpu(e);
    assert_eq!(s_opt.owners[0], gpu(E1.max(&E5)));
    assert_eq!(s_opt.owners[2], gpu(E1.max(&E5)), "Mixed ends Gpu");
    assert_eq!(s_opt.owners[3], gpu(E1.max(&E5)), "Fetching claimed again");
    assert_eq!(s_opt.owners[5], gpu(E5));
    assert_eq!(s_opt.owners[8], Owner::Cpu, "unbacked: not claimed");
    assert_eq!(s_opt.owners[9], gpu(E1), "not in the claim");
    assert_eq!(s_opt.owners[10], Owner::Cpu);
    assert_eq!(
        s_opt.guards[4],
        Some((Protect::NoAccess, 0xFFFF)),
        "re-protected"
    );
    assert!(
        s_opt.pushed.iter().all(|r| r.page != pg(2)),
        "claim ends the pushed runs"
    );
    let hot_6 = run(6, 0x1000, 0x1000);
    let hot = if on {
        vec![hot_6, run(10, 0x2000, 0x1000)]
    } else {
        vec![run(10, 0x2000, 0x1000)]
    };
    assert_eq!(s_opt.hot, hot, "claimed hot runs logged");
    assert_eq!(
        s_opt.log_pending.iter().any(|(r, _)| *r == hot_6),
        !on,
        "page 6's hot unit is logged only when its claim owns it"
    );
    if on {
        // Page 7's claim (`+0x100, 0x10`) owns unit 0 only.
        assert_eq!(s_opt.guards[7], Some((Protect::WriteGuard, 0xFFFE)));
        assert_eq!(opt.guards.part_units(pg(7)), 1);
    }
    assert!(!s_opt.hashes[6], "a based page waits for the card's hashes");
}

/// The second claim of the same pages (the steady state of run 2044): only
/// epochs move, no protection change, every page renewed in place.
#[test]
fn a_steady_re_claim_moves_only_the_epoch() {
    let (e, ops, _) = engine(POOL);
    back_pages(&e, 8, 8);
    ops.take(); // the arm's write guards
    let runs: Vec<PhysRange> = (0..8).map(whole).collect();
    e.claim_runs_opt(&runs, None, E1, &[]);
    let first = ops.take();
    assert_eq!(first.len(), 8, "the first claim protects each page");
    assert!(first.iter().all(|o| o.to == Protect::NoAccess));
    let before = seen(&e, 8);
    let pages = claim_pages(&runs);
    e.claim_runs_opt(&runs, Some(&pages), E5, &[]);
    assert!(ops.take().is_empty(), "no protection change");
    let after = seen(&e, 8);
    assert_eq!(before.guards, after.guards);
    assert!(after.owners.iter().all(|o| *o == Owner::Gpu(E1.max(&E5))));
    // The old claim from the same state ends the same way.
    let (o, o_ops, _) = engine(POOL);
    back_pages(&o, 8, 8);
    o.claim_runs_old(&runs, E1, &[]);
    o_ops.take();
    o.claim_runs_old(&runs, E5, &[]);
    assert!(o_ops.take().is_empty());
    assert_eq!(seen(&o, 8), after);
}

/// An older epoch on some queue never moves a claim back.
#[test]
fn a_renewed_epoch_is_the_max_queue_by_queue() {
    let (e, _, _) = engine(POOL);
    back_pages(&e, 2, 2);
    let runs = [whole(0), whole(1)];
    e.claim_runs_opt(&runs, None, GpuEpoch([5, 0, 2]), &[]);
    e.claim_runs_opt(&runs, None, GpuEpoch([1, 7, 0]), &[]);
    assert_eq!(e.owners.owner(pg(0)), Owner::Gpu(GpuEpoch([5, 7, 2])));
    e.claim_runs_opt(&runs, None, GpuEpoch([0, 0, 1]), &[]);
    assert_eq!(e.owners.owner(pg(1)), Owner::Gpu(GpuEpoch([5, 7, 2])));
}

/// A page fetched back to the CPU between two claims is claimed in full
/// again: protected, its title bytes hashed (here: no page bytes, so its
/// old hashes go).
#[test]
fn a_page_fetched_between_claims_is_claimed_in_full_again() {
    let (e, ops, fetches) = engine(POOL);
    back_pages(&e, 2, 2);
    e.claim_runs_opt(&[whole(0), whole(1)], None, E1, &[]);
    ops.take();
    assert!(matches!(
        e.on_touch(pg(0), 0x10, false),
        Touch::Fetch(_) | Touch::Wait(_)
    ));
    assert_eq!(fetches.0.lock().unwrap().last(), Some(&E1));
    assert_eq!(e.owners.owner(pg(0)), Owner::Cpu);
    assert_eq!(e.guards.tracked(pg(0)), Some(Protect::WriteGuard));
    let fetch_ops = ops.take();
    assert!(fetch_ops.iter().all(|o| o.to == Protect::WriteGuard));
    e.set_block_hashes(pg(0), vec![7u32; 4].into());
    e.claim_runs_opt(&[whole(0), whole(1)], None, E5, &[]);
    // Page 1 was renewed (no op); page 0 claimed in full.
    assert_eq!(e.owners.owner(pg(1)), Owner::Gpu(E1.max(&E5)));
    assert_eq!(
        ops.take(),
        vec![GuardOp {
            page: pg(0),
            units: 0xFFFF,
            to: Protect::NoAccess
        }]
    );
    assert_eq!(e.owners.owner(pg(0)), Owner::Gpu(E5));
    assert!(
        e.block_hashes(pg(0)).is_none(),
        "re-hashed (no bytes: none)"
    );
}

/// Without a protector nothing is ever no-access: every page takes the full
/// claim and the end state is the old claim's.
#[test]
fn without_a_protector_every_page_takes_the_full_claim() {
    let mk = || {
        let e = Engine::new(POOL);
        e.edit_ranges(|t| {
            t.insert(
                POOL,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        back_pages(&e, 4, 3);
        e
    };
    let (old, opt) = (mk(), mk());
    let runs = [whole(3), whole(0), whole(1), whole(2), whole(1)];
    for ep in [E1, E5] {
        assert_eq!(old.claim_runs_old(&runs, ep, &[]), 1);
        assert_eq!(opt.claim_runs_opt(&runs, None, ep, &[]), 1);
        assert_eq!(seen(&old, 4), seen(&opt, 4));
    }
}

/// Claims on the submit thread against fetches on title threads: each fetch
/// waits for the newest claim it can see, and at rest every page's owner and
/// protection agree (card-owned: no-access; CPU-owned: write-guarded).
fn race(opt: bool) {
    race_with(opt, false);
}

/// [`race`]; `flip`: every thread flips its own view of
/// `VICTORY_VK_MEM_DENSE_OPT` as it goes (Wave 15B), so the ownership
/// table changes form under the racing claims and fetches.
fn race_with(opt: bool, flip: bool) {
    const PAGES: u32 = 16;
    let (e, _, fetches) = engine(POOL);
    let e = Arc::new(e);
    back_pages(&e, PAGES, PAGES);
    let runs: Vec<PhysRange> = (0..PAGES).map(whole).collect();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let started = Arc::new(std::sync::Barrier::new(4));
    let readers: Vec<_> = (0..3u32)
        .map(|t| {
            let (e, stop, started) = (e.clone(), stop.clone(), started.clone());
            std::thread::spawn(move || {
                started.wait();
                let mut i = t;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    if flip {
                        force_dense_here(Some(i % 5 < 2));
                    }
                    let _ = e.on_touch(pg(i % PAGES), 0x40, i % 3 == 0);
                    i = i.wrapping_add(7);
                }
            })
        })
        .collect();
    started.wait();
    let pages = claim_pages(&runs);
    const CLAIMS: u64 = 4_000;
    for k in 1..=CLAIMS {
        let ep = GpuEpoch([k, 0, 0]);
        if flip {
            force_dense_here(Some(k % 3 != 0));
        }
        if opt {
            e.claim_runs_opt(&runs, Some(&pages), ep, &[]);
        } else {
            e.claim_runs_old(&runs, ep, &[]);
        }
        if k % 256 == 0 {
            std::thread::yield_now();
        }
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while fetches.0.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for r in readers {
        r.join().unwrap();
    }
    if flip {
        e.guards.check_no_access_mirror();
        force_dense_here(None);
    }
    let last = GpuEpoch([CLAIMS, 0, 0]);
    for p in 0..PAGES {
        let o = e.owners.owner(pg(p));
        let g = e.guards.tracked(pg(p));
        match o {
            Owner::Gpu(ep) => {
                assert_eq!(g, Some(Protect::NoAccess), "page {p}: {o:?} {g:?}");
                assert_eq!(ep, last, "page {p}: the last claim's epoch");
            }
            Owner::Cpu => assert_eq!(g, Some(Protect::WriteGuard), "page {p}: {o:?} {g:?}"),
            other => panic!("page {p}: {other:?} at rest"),
        }
    }
    let f = fetches.0.lock().unwrap();
    assert!(!f.is_empty(), "the readers fetched");
    assert!(f.iter().all(|ep| ep.0[0] >= 1 && ep.0[0] <= CLAIMS));
}

#[test]
fn claims_racing_fetches_leave_owner_and_protection_agreeing() {
    race(true);
}

#[test]
fn old_claims_racing_fetches_leave_owner_and_protection_agreeing() {
    race(false);
}

/// Offline cost of a steady re-claim (`cargo test ... -- --ignored
/// bench_steady_claim --nocapture`): `BENCH_PAGES` (16,384) card-owned
/// pages, claims of 1,280 of them (run 2044's average): the old claim, the
/// page claim over the hash maps (f281021b9) and over the dense tables
/// (Wave 15B). `BENCH_THRASH=<MB>` sweeps that many MB through the caches
/// before each claim (the game's L2/L3 pressure; the sweep is not timed).
#[test]
#[ignore]
fn bench_steady_claim() {
    let env = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let pages_n = env("BENCH_PAGES", 16_384) as u32;
    let thrash_mb = env("BENCH_THRASH", 0) as usize;
    const CLAIM: u32 = 1_280;
    const CALLS: u64 = 2_000;
    let mut sweep = vec![0u64; thrash_mb * (1 << 20) / 8];
    let mut out = Vec::new();
    for (opt, dense) in [(false, false), (true, false), (true, true)] {
        force_dense_here(Some(dense));
        let (e, _, _) = engine(Range::new(A, u64::from(pages_n) * PAGE));
        back_pages(&e, pages_n, pages_n);
        let all: Vec<PhysRange> = (0..pages_n).map(whole).collect();
        e.claim_runs_old(&all, E1, &[]);
        // Claims as the resolver makes them: address order, a few pages
        // apart, one run a page.
        let runs: Vec<PhysRange> = (0..CLAIM).map(|i| whole((i * 12 + 5) % pages_n)).collect();
        let mut ns = 0u128;
        for k in 0..CALLS {
            for (j, w) in sweep.iter_mut().enumerate().step_by(8) {
                *w = w.wrapping_add(j as u64 ^ k);
            }
            let ep = GpuEpoch([2 + k, 0, 0]);
            let t = std::time::Instant::now();
            if opt {
                let pages = claim_pages(&runs);
                e.claim_runs_opt(&runs, Some(&pages), ep, &[]);
            } else {
                e.claim_runs_old(&runs, ep, &[]);
            }
            ns += t.elapsed().as_nanos();
        }
        let per = ns as f64 / CALLS as f64;
        out.push(per);
        eprintln!(
            "steady claim of {CLAIM} of {pages_n} pages (opt={opt} dense={dense} thrash={thrash_mb}MB): {:.1} us a call, {:.0} ns a page; owners {:?} mirror {:?}",
            per / 1e3,
            per / f64::from(CLAIM),
            e.owners.dense_state(),
            e.guards.nox_state()
        );
    }
    force_dense_here(None);
    std::hint::black_box(&sweep);
    eprintln!(
        "page claim / old claim: {:.2}; dense / map page claim: {:.2}",
        out[1] / out[0],
        out[2] / out[1]
    );
}

// ---- Wave 15B (`VICTORY_VK_MEM_DENSE_OPT`) ---------------------------------

/// Runs `f` with this thread's dense switch at `on`, then gives it back.
fn dense_here<R>(on: bool, f: impl FnOnce() -> R) -> R {
    force_dense_here(Some(on));
    let r = f();
    force_dense_here(None);
    r
}

/// The scene's claims, a steady re-claim, a fetch and another claim end in
/// the same state, with the same protection changes, in either form.
#[test]
fn w15b_dense_and_map_forms_claim_alike() {
    let based = [pg(6)];
    let go = |dense: bool| {
        dense_here(dense, || {
            let (e, ops) = scene();
            let u1 = e.claim_runs_opt(&claim(), None, E5, &based);
            let s1 = seen(&e, N);
            let o1 = ops.take();
            let pages = claim_pages(&claim());
            let u2 = e.claim_runs_opt(&claim(), Some(&pages), GpuEpoch([9, 3, 1]), &based);
            let s2 = seen(&e, N);
            let o2 = ops.take();
            let _ = e.on_touch(pg(1), 0x10, false);
            let _ = e.on_touch(pg(5), 0x10, true);
            let u3 = e.claim_runs_opt(&claim(), None, GpuEpoch([11, 3, 1]), &based);
            let u4 = e.claim_runs_old(&claim(), GpuEpoch([12, 3, 1]), &based);
            e.guards.check_no_access_mirror();
            (
                (u1, u2, u3, u4),
                (s1, o1, s2, o2),
                seen(&e, N),
                ops.take(),
                e.owners.counters(),
                e.guards.counters(),
                e.owners.dense_state().0,
            )
        })
    };
    let (map, dense) = (go(false), go(true));
    assert!(!map.6 && dense.6, "each ran in its own form");
    assert_eq!(map.0, dense.0);
    assert_eq!(map.1, dense.1);
    assert_eq!(map.2, dense.2);
    assert_eq!(map.3, dense.3);
    assert_eq!(map.4, dense.4);
    assert_eq!(map.5, dense.5);
}

/// The A/B flips the switch between releases: the table changes form at
/// its next lock and every later call goes on from the same state as a run
/// that never flipped.
#[test]
fn w15b_a_flip_between_calls_changes_nothing() {
    let based = [pg(6)];
    let (r, r_ops) = dense_here(false, scene);
    let (f, f_ops) = dense_here(true, scene);
    let eps = [
        E5,
        GpuEpoch([7, 2, 0]),
        GpuEpoch([8, 9, 1]),
        GpuEpoch([9, 9, 9]),
        GpuEpoch([10, 9, 9]),
    ];
    for (k, ep) in eps.iter().enumerate() {
        let touch = pg(k as u32 % 4);
        dense_here(false, || {
            r.claim_runs_opt(&claim(), None, *ep, &based);
            let _ = r.on_touch(touch, 0x20, k % 2 == 0);
        });
        dense_here(k % 2 == 1, || {
            f.claim_runs_opt(&claim(), None, *ep, &based);
        });
        dense_here(k % 2 == 0, || {
            let _ = f.on_touch(touch, 0x20, k % 2 == 0);
        });
        let sr = dense_here(false, || seen(&r, N));
        let sf = dense_here(k % 3 == 0, || seen(&f, N));
        assert_eq!(sr, sf, "step {k}");
        assert_eq!(r_ops.take(), f_ops.take(), "step {k}");
    }
    dense_here(true, || f.guards.check_no_access_mirror());
    assert_eq!(
        dense_here(false, || r.owners.counters()),
        dense_here(true, || f.owners.counters())
    );
    // A section freed in either form forgets the same pages.
    dense_here(false, || r.owners.drop_section(SectionId(1)));
    dense_here(true, || f.owners.drop_section(SectionId(1)));
    assert_eq!(
        dense_here(false, || seen(&r, N)).owners,
        dense_here(true, || seen(&f, N)).owners
    );
    assert_eq!(dense_here(true, || f.owners.counters()).gpu_owned, 0);
}

/// The card path's moves out of no-access (a fetch, a forget, a page backed
/// again) keep the dense mirror exact without a rebuild.
#[test]
fn w15b_the_no_access_mirror_follows_without_a_rebuild() {
    dense_here(true, || {
        let (e, ops, _) = engine(POOL);
        back_pages(&e, 8, 8);
        let all: Vec<PhysPage> = (0..8).map(pg).collect();
        let runs: Vec<PhysRange> = (0..8).map(whole).collect();
        e.claim_runs_opt(&runs, None, E1, &[]);
        assert!(e.guards.nox_in_sync());
        e.guards.check_no_access_mirror();
        assert_eq!(
            e.guards.no_access_many(&[pg(0), pg(7), pg(9)]),
            vec![true, true, false]
        );
        let _ = e.on_touch(pg(2), 0x10, false); // fetched: write-guarded
        e.guards.forget(&[pg(3)]);
        let _ = e.guards.after_push(&[pg(4)], &[]); // backed again
        assert!(e.guards.nox_in_sync(), "the hooked moves need no rebuild");
        e.guards.check_no_access_mirror();
        assert_eq!(
            e.guards.no_access_many(&all),
            vec![true, true, false, false, false, true, true, true]
        );
        // The next claim takes 2, 3 and 4 the full way: all no-access again.
        e.claim_runs_opt(&runs, None, E5, &[]);
        assert!(e.guards.nox_in_sync());
        assert!(e.guards.no_access_many(&all).iter().all(|b| *b));
        assert_eq!(e.owners.owner(pg(3)), Owner::Gpu(E1.max(&E5)));
        ops.take();
        let (pages, bytes) = (e.guards.nox_state().1, e.guards.nox_state().0);
        assert_eq!(pages, 8);
        assert!(bytes < 4096, "a chunk, not a page table: {bytes} B");
    });
}

#[test]
fn w15b_dense_claims_racing_fetches_with_forms_flipping() {
    race_with(true, true);
}

#[test]
fn w15b_old_claims_racing_fetches_with_forms_flipping() {
    race_with(false, true);
}
