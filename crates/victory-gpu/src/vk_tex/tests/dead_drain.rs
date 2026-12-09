//! vk-wave4: the dead-queue drain on `vk-dead-drain` (`vk_tex/dead_drain.rs`),
//! through the fake card of the parent module.

use super::*;

/// Polls `f` every millisecond for up to 10 s.
fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
    let until = std::time::Instant::now() + Duration::from_secs(10);
    while !f() {
        assert!(std::time::Instant::now() < until, "waited 10 s for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A texture whose frontend entry is gone without a Release (as
/// `a_texture_dropped_without_a_release_retires_at_submitted_read_at_the_drain`):
/// its drop queues an image with no stored `last`, so the drain reads
/// `submitted()` (the submitter's `st`).
fn unreleased(t: &Textures, n: u64) -> Arc<VkTexture> {
    let a = make(t, n);
    let mut table = t.table.lock().unwrap();
    table.slots.remove(&key(n));
    table.by_id.remove(&a.texture_id());
    drop(table);
    t.fast_shard(&key(n))
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key(n));
    a
}

#[test]
fn the_switch_is_on_unless_it_is_zero() {
    assert!(crate::vk_tex::dead_drain::on_from(None));
    assert!(crate::vk_tex::dead_drain::on_from(Some("1")));
    assert!(crate::vk_tex::dead_drain::on_from(Some("")));
    assert!(!crate::vk_tex::dead_drain::on_from(Some("0")));
    assert!(!crate::vk_tex::dead_drain::on_from(Some(" 0 ")));
}

#[test]
fn a_table_without_the_drainer_drains_on_the_callers_thread() {
    let (t, card) = setup();
    assert!(!t.drainer.running());
    let a = make(&t, 1);
    drop(a);
    card.set_epoch(5);
    t.release(&key(1), || {}, || {}, || {});
    // The release's own drain retired it, on this thread.
    let c = t.counters();
    assert_eq!((c.retired, c.dead_depth), (1, 0));
    assert_eq!(
        t.dead_drain_counts(),
        crate::vk_tex::dead_drain::DrainerCounts::default()
    );
}

#[test]
fn with_the_drainer_a_released_texture_retires_at_its_last_on_the_thread() {
    let (t, card) = setup();
    assert!(t.start_dead_drain());
    assert!(!t.start_dead_drain(), "once");
    let a = make(&t, 1);
    let id = a.texture_id();
    drop(a);
    card.set_epoch(5);
    t.release(&key(1), || {}, || {}, || {});
    wait_for("the retire", || t.counters().retired == 1);
    card.set_epoch(9);
    let retires: Vec<GpuEpoch> = card
        .log()
        .iter()
        .filter_map(|op| match op {
            Op::Retire { id: i, last } if *i == id => Some(*last),
            _ => None,
        })
        .collect();
    assert_eq!(retires, vec![e(5)], "once, at the release's epoch");
    let c = t.counters();
    assert_eq!(c.dead_depth, 0);
    invariant(&c);
    let dd = t.dead_drain_counts();
    assert!(dd.drained >= 1 && dd.wakes >= 1, "{dd:?}");
    assert_eq!(t.stop_dead_drain(), 0, "nothing left");
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// The point of the drainer: a title entry's drain neither waits for the
/// submitter's `st` (held here, as `vk-pipe-submit` holds it across a
/// release) nor takes the dead queue's lock; the drainer does the waiting,
/// and retires once `st` is free.
#[test]
fn with_the_drainer_a_title_drain_never_waits_for_the_submitters_lock() {
    let (t, card) = setup();
    assert!(t.start_dead_drain());
    let a = unreleased(&t, 1);
    let b = unreleased(&t, 2);
    card.set_epoch(7);
    let st = card.st.lock().unwrap();
    drop((a, b));
    assert_eq!(t.dead_depth_now(), 2);
    let t2 = t.clone();
    assert_eq!(
        within("a title drain with st held", move || t2.drain_dead()),
        0
    );
    // The queue's lock is not taken either: a title drain returns with it
    // held elsewhere.
    {
        let _q = t.dead.q.lock().unwrap();
        let t2 = t.clone();
        within("a title drain with q held", move || t2.drain_dead());
    }
    // The drainer is the one waiting: nothing retired while `st` is held.
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(t.counters().retired, 0);
    drop(st);
    wait_for("both retires", || t.counters().retired == 2);
    let c = t.counters();
    assert_eq!((c.retired_unreleased, c.dead_depth), (2, 0));
    invariant(&c);
    // One `submitted()` for the batch (both were dead when it was taken).
    let log = card.log();
    assert_eq!(
        log.iter().filter(|op| matches!(op, Op::Submitted)).count(),
        1,
        "{log:?}"
    );
    assert!(
        log.iter()
            .filter(|op| matches!(op, Op::Retire { .. }))
            .all(|op| matches!(op, Op::Retire { last, .. } if *last == e(7)))
    );
    t.stop_dead_drain();
}

/// `retire_drops` hands its Arcs to the drainer: their drop (the push on
/// the dead queue) does not run on the title entry, which returns with the
/// queue's lock held elsewhere.
#[test]
fn with_the_drainer_retire_drops_drop_off_the_title_thread() {
    let (t, card) = setup();
    *card.named_slots.lock().unwrap() = Some(Default::default());
    let old = make(&t, 1);
    let new = over(&t, 101, 1);
    t.audit();
    assert!(old.superseded() && !new.superseded());
    let retired0 = t.counters().retired;
    assert!(t.start_dead_drain());
    t.retire_pass(&*card, vec![old.clone()]);
    t.retire_pass(&*card, Vec::new());
    assert_eq!(t.retire_counts()[6], 1, "ready");
    // The ready list's Arc is the last one.
    drop(old);
    {
        let _q = t.dead.q.lock().unwrap();
        let t2 = t.clone();
        within("retire_drops with q held", move || t2.retire_drops(8));
        assert_eq!(t.retire_counts()[3], 1, "dropped");
        assert_eq!(
            t.retire_counts()[6],
            0,
            "taken out of ready on the title entry"
        );
    }
    wait_for("the retire", || t.counters().retired == retired0 + 1);
    let dd = t.dead_drain_counts();
    assert_eq!(dd.dropped, 1, "{dd:?}");
    assert_eq!(t.counters().retired_unreleased, 1);
    t.stop_dead_drain();
    drop(new);
}

/// Shutdown: `stop_dead_drain` joins the thread (which may be in the
/// middle of a drain, here waiting for `st`) and drains what is left on the
/// caller's thread; from then on the title entries drain again.
#[test]
fn stop_dead_drain_flushes_the_queue_and_the_title_drains_again() {
    const N: u64 = 40;
    let (t, card) = setup();
    assert!(t.start_dead_drain());
    card.set_epoch(3);
    let texs: Vec<_> = (1..=N).map(|n| unreleased(&t, n)).collect();
    let st = card.st.lock().unwrap();
    drop(texs);
    t.drain_dead();
    let t2 = t.clone();
    let stopper = std::thread::spawn(move || t2.stop_dead_drain());
    std::thread::sleep(Duration::from_millis(20));
    drop(st);
    let flushed = stopper.join().unwrap();
    assert!(flushed <= N as usize);
    let c = t.counters();
    assert_eq!((c.retired, c.dead_depth), (N, 0), "all of them: {c:?}");
    invariant(&c);
    assert!(!t.drainer.running());
    // Synchronous again: the release's own drain retires it.
    let a = make(&t, 1000);
    drop(a);
    t.release(&key(1000), || {}, || {}, || {});
    assert_eq!(t.counters().retired, N + 1);
    assert_eq!(t.counters().dead_depth, 0);
}

/// Many title threads making, releasing and dropping textures with the
/// drainer on: every texture retires exactly once, the counters add up.
#[test]
fn with_the_drainer_concurrent_releases_retire_each_texture_once() {
    const THREADS: u64 = 6;
    const EACH: u64 = 60;
    let (t, card) = setup();
    assert!(t.start_dead_drain());
    card.set_epoch(4);
    let threads: Vec<_> = (0..THREADS)
        .map(|k| {
            let t = t.clone();
            std::thread::spawn(move || {
                for i in 0..EACH {
                    let n = 1 + k * 1000 + i;
                    let a = make(&t, n);
                    let held = (i % 3 == 0).then(|| a.clone());
                    drop(a);
                    t.release(&key(n), || {}, || {}, || {});
                    drop(held);
                    t.drain_dead();
                }
            })
        })
        .collect();
    for th in threads {
        th.join().unwrap();
    }
    wait_for("every retire", || t.counters().retired == THREADS * EACH);
    let c = t.counters();
    assert_eq!(c.dead_depth, 0);
    invariant(&c);
    let mut ids: Vec<TextureId> = card
        .log()
        .iter()
        .filter_map(|op| match op {
            Op::Retire { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let n = ids.len();
    ids.sort_by_key(|i| i.0);
    ids.dedup();
    assert_eq!((n, ids.len()), ((THREADS * EACH) as usize, n), "each once");
    assert_eq!(t.stop_dead_drain(), 0);
}

/// The drainer holds the table weakly: a table that goes away ends it.
#[test]
fn the_drainer_ends_with_its_table() {
    let (t, _card) = setup();
    assert!(t.start_dead_drain());
    let shared = Arc::downgrade(&t);
    drop(t);
    assert!(shared.upgrade().is_none());
}
