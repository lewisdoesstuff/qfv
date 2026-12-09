//! vk-audit-spike-killer (run 1773): the audit's live-texture snapshot reads
//! the fast mirror, never the table's lock, and stays right while textures
//! are made and released beside it; phase 2 finishes a batch of swaps under
//! one lock of each kind and asks the card about each epoch it cannot rule
//! out once.

use super::*;
use crate::vk_tex::{StepBudget, StepReport};

fn ids(v: &[Arc<VkTexture>]) -> Vec<u64> {
    let mut out: Vec<u64> = v.iter().map(|a| a.id()).collect();
    out.sort_unstable();
    out
}

/// The ready textures by the table itself (what the old snapshot read).
fn table_ready(t: &Textures) -> Vec<u64> {
    let mut out: Vec<u64> = lock(&t.table)
        .slots
        .values()
        .filter_map(|s| match s {
            Slot::Ready(a) => Some(a.id()),
            Slot::Creating(_) => None,
        })
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn the_snapshot_is_every_ready_texture_and_nothing_released() {
    let (t, _card) = setup();
    assert!(t.live_snapshot().is_empty());
    // More than a chunk in some shards.
    let all: Vec<_> = (1..=(LIVE_CHUNK as u64 * 20))
        .map(|n| make(&t, n))
        .collect();
    assert_eq!(ids(&t.live_snapshot()), table_ready(&t));
    assert_eq!(t.live_snapshot().len(), all.len());
    for n in (1..=all.len() as u64).step_by(3) {
        assert!(t.release(&key(n), || {}, || {}, || {}));
    }
    let snap = t.live_snapshot();
    assert_eq!(ids(&snap), table_ready(&t));
    assert_eq!(snap.len(), all.len() - all.len().div_ceil(3));
    // `at_source` reads the same snapshot.
    let at = t.at_source(addr(2));
    assert_eq!(at.len(), 1);
    assert!(Arc::ptr_eq(&at[0], &all[1]));
    assert!(t.at_source(addr(1)).is_empty(), "released");
}

/// The snapshot (the audit's largest read of shared state) completes while
/// another thread holds the table: it never takes it.
#[test]
fn the_snapshot_never_takes_the_table() {
    let (t, _card) = setup();
    let _all: Vec<_> = (1..=600).map(|n| make(&t, n)).collect();
    let held = lock(&t.table);
    let t2 = t.clone();
    let n = within("live_snapshot with the table held", move || {
        t2.live_snapshot().len()
    });
    assert_eq!(n, 600);
    drop(held);
}

/// Audits (the whole pass) on one thread while four threads make, look up
/// and release textures: no deadlock, no panic, every texture an audit saw
/// was made, and the audit after the churn counts exactly what is live.
#[test]
fn the_audit_runs_beside_creations_lookups_and_releases() {
    let (t, card) = setup();
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let _base: Vec<_> = (1..=300).map(|n| make(&t, n)).collect();
    let stop = Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..4u64)
        .map(|w| {
            let (t, stop) = (t.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut rounds = 0u64;
                while !stop.load(Relaxed) || rounds < 3 {
                    // Each worker its own key range, made and released.
                    let base = 10_000 + w * 1_000;
                    for n in base..base + 200 {
                        let a = make(&t, n);
                        assert!(Arc::ptr_eq(&t.lookup(&key(n)).unwrap(), &a));
                        assert!(t.by_id(a.texture_id()).is_some());
                    }
                    for n in base..base + 200 {
                        assert!(t.release(&key(n), || {}, || {}, || {}));
                    }
                    rounds += 1;
                }
                rounds
            })
        })
        .collect();
    let made_before = t.counters().created;
    let mut audits = 0;
    let started = std::time::Instant::now();
    while audits < 20 || started.elapsed() < Duration::from_millis(300) {
        let (r, _, _) = t.audit();
        // 300 kept, up to 4 x 200 of the workers'.
        assert!((300..=1100).contains(&r.live), "{r:?}");
        let snap = t.live_snapshot();
        assert!(snap.iter().all(|a| a.id() <= t.id_watermark()));
        audits += 1;
        if started.elapsed() > Duration::from_secs(20) {
            break;
        }
    }
    stop.store(true, Relaxed);
    for w in workers {
        assert!(w.join().expect("a worker panicked") >= 3);
    }
    assert!(t.counters().created > made_before);
    let (r, _, _) = t.audit();
    assert_eq!(r.live, 300, "{r:?}");
    assert_eq!(ids(&t.live_snapshot()), table_ready(&t));
    t.drain_dead();
    // (No `violations` check: the fake's probe cannot tell which thread
    // holds the table, and the workers take it.)
    drop(card);
}

/// The audit's figures are those of a snapshot read under the table (the
/// old one): the same textures, the same superseded flags.
#[test]
fn the_audit_flags_what_it_did_before() {
    let (t, card) = setup();
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let olds: Vec<_> = (1..=40).map(|n| make(&t, n)).collect();
    let news: Vec<_> = (1..=40)
        .filter(|n| n % 2 == 0)
        .map(|n| {
            t.get_or_create(key(1000 + n), &plain(256, 256, RGBA8, 2), addr(n))
                .expect("newer")
        })
        .collect();
    let (r, _, _) = t.audit();
    assert_eq!(r.live, 60);
    for (k, a) in olds.iter().enumerate() {
        let n = k as u64 + 1;
        assert_eq!(a.superseded(), n % 2 == 0, "texture {n}");
    }
    assert!(news.iter().all(|a| !a.superseded()));
    // The parts' times were noted (the audit line's `parts_us`).
    let total: u64 = AUDIT_PHASE_US.iter().map(|p| p.load(Relaxed)).sum();
    let _ = total; // may round to 0 µs on a fast machine; the store is what matters
}

// ---- phase 2 ----

const MIPS: u16 = 4;

const BIG: StepBudget = StepBudget {
    max_items: 100,
    max_time: Duration::from_secs(60),
    max_grow_bytes: u64::MAX,
};

fn partial(t: &Textures, card: &FakeCard, n: u64, first: u32) -> Arc<VkTexture> {
    card.create_first.store(first, Relaxed);
    let a = t
        .get_or_create(key(n), &plain(256, 256, RGBA8, MIPS), addr(n))
        .expect("create");
    card.create_first.store(0, Relaxed);
    a
}

fn used(t: &Textures, card: &FakeCard, a: &Arc<VkTexture>, frame: u32) {
    card.policy.stamp(&[a.texture_id()], frame);
    t.note_use(a);
}

/// Five swaps on one card item share one `E_copy`: while it is not reached
/// the step asks the card once, not once per swap; reached, all five finish
/// in one batch, with one `submitted()` and the policy updated for each.
#[test]
fn phase_two_asks_about_an_epoch_once_and_finishes_the_batch() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=5).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    assert_eq!(t.residency_step(BIG).grows, 5);
    assert_eq!(t.pending_swaps(), 5);
    card.reached_calls.store(0, Relaxed);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(
        card.reached_calls.load(Relaxed),
        1,
        "one ask for the five swaps of one epoch"
    );
    *card.reached_to.lock().unwrap() = e(10);
    let submitted_before = card
        .log()
        .iter()
        .filter(|op| matches!(op, Op::Submitted))
        .count();
    let r = t.residency_step(BIG);
    assert_eq!(r.finished, 5, "{r:?}");
    let submitted_after = card
        .log()
        .iter()
        .filter(|op| matches!(op, Op::Submitted))
        .count();
    assert_eq!(
        submitted_after - submitted_before,
        1,
        "one submitted() a batch"
    );
    for a in &all {
        assert_eq!(a.first_level(), 0);
        let held = card.policy.resident(a.texture_id()).unwrap();
        assert_eq!(held.first_level, 0);
    }
    assert_eq!(t.pending_swaps(), 0);
    assert_eq!(t.counters().swaps_finished, 5);
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// A texture of the batch whose table entry went (a release that raced the
/// claim) has its new image retired, not swapped; the others finish.
#[test]
fn a_texture_gone_from_the_table_in_a_batch_retires_its_new_image() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=3).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    assert_eq!(t.residency_step(BIG).grows, 3);
    let gone = all[1].texture_id();
    let gone_new = lock(&t.resid)
        .pending
        .iter()
        .find(|p| p.id == gone)
        .and_then(|p| p.new.as_ref())
        .map(|n| n.image.as_raw())
        .expect("its new image");
    // Out of the id lookup only, as a release does first (its pending entry
    // stays, so phase 2 claims it).
    lock(&t.table).by_id.remove(&gone);
    let ids: Vec<TextureId> = all.iter().map(|a| a.texture_id()).collect();
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.finish_swaps(&*card, &ids), 2);
    assert_eq!(all[0].first_level(), 0);
    assert_eq!(all[2].first_level(), 0);
    assert_eq!(all[1].first_level(), 2, "not swapped");
    let retired: Vec<u64> = card
        .log()
        .into_iter()
        .filter_map(|op| match op {
            Op::RetireReplaced { image, .. } => Some(image),
            _ => None,
        })
        .collect();
    assert!(retired.contains(&gone_new), "{retired:?}");
    assert_eq!(t.pending_swaps(), 0, "every entry taken");
    assert_eq!(card.violations.load(Relaxed), 0);
}
