//! WP-20b phase 1: the step's tests, written before its body
//! (victory-notes/vk/wp20b-design-2026-12-02.md, "Tests" and calls 1-6).
//! They go through the [`TexCard`] seam against the fake card of the parent
//! module (its swap, re-point and retire-replaced are logged; its policy is
//! the real `ResidencyPolicy`), so they pin what the step asks of the card
//! and in which order, not how victory-vk or `vkdesc` do it.
//!
//! (Phase 1 wrote them ignored and failing on the `todo!`s; the body made
//! them pass.)
//!
//! Setup: a texture of four 256x256 RGBA8 levels whose *image* holds levels
//! `first..` ([`partial`]; the fake card's `create_first`), with every level
//! of the title's bytes present (so the policy wants all of them). A "use"
//! is the recorder's two calls: `policy.stamp` and `Textures::note_use`.

use super::*;
use crate::vk_tex::{EVICT_MIN_AGE, StepBudget, StepReport};

const MIPS: u16 = 4;
/// 256x256 RGBA8 level 0, in the fake card's sizes (`width * height * 4`).
const LEVEL0: u64 = 256 * 256 * 4;

/// More than any test needs.
const BIG: StepBudget = StepBudget {
    max_items: 100,
    max_time: Duration::from_secs(60),
    max_grow_bytes: u64::MAX,
};

fn items(n: usize) -> StepBudget {
    StepBudget {
        max_items: n,
        max_time: Duration::from_secs(60),
        max_grow_bytes: u64::MAX,
    }
}

/// A texture of `MIPS` levels whose image holds levels `first..`.
fn partial(t: &Textures, card: &FakeCard, n: u64, first: u32) -> Arc<VkTexture> {
    card.create_first.store(first, Relaxed);
    let a = t
        .get_or_create(key(n), &plain(256, 256, RGBA8, MIPS), addr(n))
        .expect("create");
    card.create_first.store(0, Relaxed);
    assert_eq!(a.first_level(), first);
    a
}

/// What the recorder does for a texture a list names, at `frame`.
fn used(t: &Textures, card: &FakeCard, a: &Arc<VkTexture>, frame: u32) {
    card.policy.stamp(&[a.texture_id()], frame);
    t.note_use(a);
}

fn image_of(a: &VkTexture) -> u64 {
    a.texture().image.as_raw()
}

fn begins(card: &FakeCard) -> Vec<(TextureId, u32, u32, u64)> {
    card.log()
        .into_iter()
        .filter_map(|op| match op {
            Op::Begin {
                id,
                from,
                to,
                image,
            } => Some((id, from, to, image)),
            _ => None,
        })
        .collect()
}

fn pos(log: &[Op], what: &str, f: impl Fn(&Op) -> bool) -> usize {
    log.iter()
        .position(f)
        .unwrap_or_else(|| panic!("no {what} in {log:?}"))
}

/// Subresources uploaded to `image`, in call order.
fn uploads_to(card: &FakeCard, image: u64) -> Vec<Vec<u32>> {
    card.uploads_to
        .lock()
        .unwrap()
        .iter()
        .filter(|(i, _)| *i == image)
        .map(|(_, s)| s.clone())
        .collect()
}

/// One grow, driven to the end: used at frame 100, phase 1, the copy
/// reached, phase 2. Returns (old image, new image).
fn grow_once(t: &Textures, card: &FakeCard, a: &Arc<VkTexture>) -> (u64, u64) {
    let old = image_of(a);
    used(t, card, a, 100);
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.finished), (1, 0), "{r:?}");
    let new = begins(card).last().expect("a phase 1").3;
    *card.reached_to.lock().unwrap() = e(10);
    let r = t.residency_step(BIG);
    assert_eq!(r.finished, 1, "{r:?}");
    assert_eq!(image_of(a), new);
    (old, new)
}

// ---- phase 2 and the order of things ----

#[test]
fn phase_two_waits_for_e_copy() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let old = image_of(&a);
    used(&t, &card, &a, 100);
    // Phase 1: a grow from level 2 to level 0, one swap, the old image kept.
    let r = t.residency_step(BIG);
    assert_eq!(
        r,
        StepReport {
            grows: 1,
            ..Default::default()
        }
    );
    let b = begins(&card);
    assert_eq!(b.len(), 1);
    let (id, from, to, new) = b[0];
    assert_eq!((id, from, to), (a.texture_id(), 2, 0));
    assert_ne!(new, old);
    assert_eq!(t.pending_swaps(), 1);
    assert_eq!(image_of(&a), old, "lists still name the old image");
    assert_eq!(a.first_level(), 2);
    // The copy has not been reached (E_copy is e(10)): nothing happens, however
    // often the step runs.
    *card.reached_to.lock().unwrap() = e(9);
    for _ in 0..3 {
        let r = t.residency_step(BIG);
        assert_eq!(r.finished, 0, "{r:?}");
    }
    assert!(
        !card
            .log()
            .iter()
            .any(|op| matches!(op, Op::Repoint { .. } | Op::RetireReplaced { .. })),
        "no re-point and no retire before E_copy: {:?}",
        card.log()
    );
    assert_eq!(image_of(&a), old);
    // Reached: phase 2.
    *card.reached_to.lock().unwrap() = e(10);
    let r = t.residency_step(BIG);
    assert_eq!(r.finished, 1, "{r:?}");
    assert_eq!(image_of(&a), new);
    assert_eq!(a.first_level(), 0);
    assert_eq!(t.pending_swaps(), 0);
    // The policy now says what the texture holds.
    let held = card.policy.resident(a.texture_id()).unwrap();
    assert_eq!(held.first_level, 0);
    // And nothing again.
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// vk-fix-slot-audit (runs 1846-1850, DEVICE_LOST at 94-107 s with
/// `VICTORY_VK_ARENA_KEEP_EMPTY=0`): a view made now can take a
/// texture-header index a destroyed view had, and a list submitted before the
/// view was made can still read the index's old header, naming an image in a
/// freed arena block. So the new image's views are made first, and the
/// re-point (which writes them into slots lists in flight read) waits until
/// everything submitted by then is done. Fails on the code before: it
/// re-pointed in the same step as the copy was reached, making the views
/// inside the re-point.
#[test]
fn a_swap_makes_its_views_first_and_repoints_once_lists_in_flight_are_done() {
    let (t, card) = setup();
    card.prepare_makes.store(3, Relaxed);
    // `submitted()` when the views are made: the gate.
    card.set_epoch(15);
    let a = partial(&t, &card, 1, 2);
    let old = image_of(&a);
    used(&t, &card, &a, 100);
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.finished), (1, 0), "{r:?}");
    let new = begins(&card).last().expect("a phase 1").3;
    assert!(
        card.prepares.lock().unwrap().is_empty(),
        "no view before the copy"
    );
    // The copy is reached: the views are made, the re-point waits.
    *card.reached_to.lock().unwrap() = e(10);
    let r = t.residency_step(BIG);
    assert_eq!(r.finished, 0, "{r:?}");
    assert_eq!(
        card.prepares
            .lock()
            .unwrap()
            .iter()
            .map(|p| (p.0, p.1))
            .collect::<Vec<_>>(),
        vec![(new, 3)],
        "the NEW image's views, made once"
    );
    let no_repoint = |card: &FakeCard| {
        !card
            .log()
            .iter()
            .any(|op| matches!(op, Op::Repoint { .. } | Op::RetireReplaced { .. }))
    };
    assert!(no_repoint(&card), "{:?}", card.log());
    assert_eq!(image_of(&a), old, "lists still name the old image");
    assert_eq!(t.pending_swaps(), 1);
    // A list submitted before the views (up to e(15)) is still in flight:
    // nothing, however often the step runs, and the views are not asked for
    // again.
    *card.reached_to.lock().unwrap() = e(14);
    for _ in 0..3 {
        let r = t.residency_step(BIG);
        assert_eq!(r.finished, 0, "{r:?}");
    }
    assert!(no_repoint(&card), "{:?}", card.log());
    assert_eq!(card.prepares.lock().unwrap().len(), 1);
    // Done: phase 2, the views already there (asked again, none made).
    *card.reached_to.lock().unwrap() = e(15);
    let r = t.residency_step(BIG);
    assert_eq!(r.finished, 1, "{r:?}");
    assert_eq!(image_of(&a), new);
    let log = card.log();
    let repoint = pos(&log, "Repoint", |op| matches!(op, Op::Repoint { .. }));
    let p = card.prepares.lock().unwrap().clone();
    assert_eq!(
        p.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(),
        vec![(new, 3), (new, 0)]
    );
    assert!(
        p.iter().all(|&(_, _, at)| at <= repoint),
        "views before the re-point: {p:?} {log:?}"
    );
    assert_eq!(*card.retired_images.lock().unwrap(), vec![(old, e(15))]);
    assert_eq!(t.pending_swaps(), 0);
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// vk-fix-slot-audit (run 1851: swaps gated, still a loss at 225 s): an
/// adopt (a slot showed the texture other slots of its key waited for) is
/// queued, its views made, and the re-point of the waiting slots waits until
/// everything submitted by then is done. Fails on the code before: `vkdesc`
/// re-pointed inside the slot write. (The only test that queues an adopt: the
/// queue is global.)
#[test]
fn an_adopt_repoints_once_lists_in_flight_are_done() {
    let (t, card) = setup();
    let a = make(&t, 7);
    let image = image_of(&a);
    card.set_epoch(7);
    assert!(crate::vk_tex::queue_adopt(key(7), &a));
    assert!(crate::vk_tex::queue_adopt(key(7), &a), "queued once a key");
    let repoints = |card: &FakeCard| {
        card.log()
            .into_iter()
            .filter(|op| matches!(op, Op::Repoint { .. }))
            .collect::<Vec<_>>()
    };
    t.adopt_step();
    assert_eq!(
        card.prepares
            .lock()
            .unwrap()
            .iter()
            .map(|p| p.0)
            .collect::<Vec<_>>(),
        vec![image],
        "the texture's views, made (or found) first"
    );
    assert!(repoints(&card).is_empty());
    *card.reached_to.lock().unwrap() = e(6);
    t.adopt_step();
    assert!(repoints(&card).is_empty(), "lists up to e(7) still run");
    *card.reached_to.lock().unwrap() = e(7);
    t.adopt_step();
    assert_eq!(repoints(&card), vec![Op::Repoint { key: key(7), image }]);
    t.adopt_step();
    assert_eq!(repoints(&card).len(), 1, "once");
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// A swap whose key no slot names (no view made) re-points at once, as
/// before: the gate is only for views made now.
#[test]
fn a_swap_that_makes_no_view_repoints_when_its_copy_is_reached() {
    let (t, card) = setup();
    card.set_epoch(15);
    let a = partial(&t, &card, 1, 2);
    let (_old, new) = grow_once(&t, &card, &a);
    assert_eq!(
        card.prepares
            .lock()
            .unwrap()
            .iter()
            .map(|p| (p.0, p.1))
            .collect::<Vec<_>>(),
        vec![(new, 0)]
    );
}

#[test]
fn the_repoint_comes_before_the_old_images_retire_and_retire_is_at_last() {
    let (t, card) = setup();
    card.set_epoch(5);
    // A list submitted while the re-point runs moves `submitted()` on.
    card.repoint_submits.store(true, Relaxed);
    let a = partial(&t, &card, 1, 3);
    let (old, new) = grow_once(&t, &card, &a);
    let log = card.log();
    let repoint = pos(&log, "Repoint", |op| matches!(op, Op::Repoint { .. }));
    let last_read = log[repoint..]
        .iter()
        .position(|op| *op == Op::Submitted)
        .expect("`last` is read after the re-point")
        + repoint;
    let forget = pos(&log, "ForgetViews", |op| {
        matches!(op, Op::ForgetViews { .. })
    });
    let retire = pos(&log, "RetireReplaced", |op| {
        matches!(op, Op::RetireReplaced { .. })
    });
    assert!(
        repoint < last_read && last_read < forget && forget <= retire,
        "re-point, then `last`, then the old image's retire: {log:?}"
    );
    // The re-point shows the NEW image; the key is the table's.
    assert_eq!(
        log[repoint],
        Op::Repoint {
            key: key(1),
            image: new
        }
    );
    // `last` is the epoch after the re-point's own submission (e(5) -> e(6)),
    // never one read before it.
    let last = e(6);
    assert_eq!(*card.epoch.lock().unwrap(), last);
    assert_eq!(
        log[retire],
        Op::RetireReplaced { image: old, last },
        "the OLD image, at `last` >= the re-point"
    );
    // Exactly the old image retires: the new one is the texture's.
    assert_eq!(*card.retired_images.lock().unwrap(), vec![(old, last)]);
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// vk-repoint-res-cut (`VICTORY_VK_FIN_LAST_ASYNC`, on by default): with
/// `vk-dead-drain` running, phase 2 re-points and finishes without reading
/// `submitted()` (it completes while another thread holds the submitter's
/// `st`), and the old image retires on the drainer at a `last` it read after
/// taking the image out of its queue: never earlier than the epoch phase 2
/// would have read after the re-point.
#[test]
fn with_the_drainer_phase_two_leaves_last_to_it_and_never_waits_for_st() {
    if !crate::vk_tex::fin_last_async_on() {
        return;
    }
    let (t, card) = setup();
    assert!(t.start_dead_drain());
    card.set_epoch(5);
    // A list submitted while the re-point runs moves `submitted()` on: the
    // epoch phase 2 would have read is e(6).
    card.repoint_submits.store(true, Relaxed);
    let a = partial(&t, &card, 1, 3);
    let old = image_of(&a);
    used(&t, &card, &a, 100);
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.finished), (1, 0), "{r:?}");
    let new = begins(&card).last().expect("a phase 1").3;
    *card.reached_to.lock().unwrap() = e(10);
    let retired_old = || {
        card.retired_images
            .lock()
            .unwrap()
            .iter()
            .find(|(i, _)| *i == old)
            .map(|&(_, l)| l)
    };
    std::thread::scope(|s| {
        // `vk-pipe-submit` holds `st` across a release.
        let st = card.st.lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let (t2, tx2) = (&t, tx);
        s.spawn(move || {
            let _ = tx2.send(t2.residency_step(BIG));
        });
        let r = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("phase 2 waited for the submitter's lock");
        assert_eq!(r.finished, 1, "{r:?}");
        assert_eq!(image_of(&a), new);
        // The drainer is the one waiting: nothing retired yet.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(retired_old(), None, "retired before `last` could be read");
        drop(st);
    });
    let until = std::time::Instant::now() + Duration::from_secs(10);
    let last = loop {
        if let Some(l) = retired_old() {
            break l;
        }
        assert!(
            std::time::Instant::now() < until,
            "the old image never retired"
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    // The re-point came first; `last` was read after it.
    let log = card.log();
    let repoint = pos(&log, "Repoint", |op| matches!(op, Op::Repoint { .. }));
    let retire = pos(&log, "RetireReplaced", |op| {
        matches!(op, Op::RetireReplaced { .. })
    });
    assert!(
        log[repoint..retire].contains(&Op::Submitted),
        "`last` read between the re-point and the retire: {log:?}"
    );
    assert!(
        e(6).passed(&last),
        "`last` {last:?} is at or after the epoch read after the re-point (e(6))"
    );
    assert_eq!(*card.retired_images.lock().unwrap(), vec![(old, last)]);
    assert_eq!(card.violations.load(Relaxed), 0);
    t.stop_dead_drain();
}

#[test]
fn the_old_images_views_retire_at_last_and_the_repoint_makes_fresh_views() {
    let (t, card) = setup();
    card.set_epoch(3);
    let a = partial(&t, &card, 1, 2);
    let (old, new) = grow_once(&t, &card, &a);
    let log = card.log();
    // Views taken through the cache during the re-point are the new image's,
    // and only those: the old image's cached views are not reused.
    let made: Vec<u64> = log
        .iter()
        .filter_map(|op| match op {
            Op::NewViews { image } => Some(*image),
            _ => None,
        })
        .collect();
    assert!(
        !made.is_empty() && made.iter().all(|&i| i == new),
        "{made:?}"
    );
    // The old image's views retire with it, at the one `last`, after the
    // re-point read it.
    let last_read = log
        .iter()
        .position(|op| *op == Op::Submitted)
        .expect("last was read");
    let repoint = pos(&log, "Repoint", |op| matches!(op, Op::Repoint { .. }));
    assert!(repoint < last_read);
    let forgets: Vec<(u64, GpuEpoch)> = log
        .iter()
        .filter_map(|op| match op {
            Op::ForgetViews { image, last } => Some((*image, *last)),
            _ => None,
        })
        .collect();
    assert_eq!(
        forgets,
        vec![(old, e(3))],
        "the old image's views, at `last`"
    );
    assert!(
        log.contains(&Op::RetireReplaced {
            image: old,
            last: e(3)
        }),
        "and the image itself at the same epoch"
    );
}

// ---- the dirty-set rule ----

#[test]
fn a_dirty_mark_in_the_window_reaches_the_new_image() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    // vk-residency-batch: subresources the old image holds (it holds 2..;
    // a level it does not hold is dropped by the hook, see
    // `a_dirty_mark_of_a_level_the_image_does_not_hold_is_not_uploaded`).
    let (r1, r2) = (sub_range(&a, 2), sub_range(&a, 3));
    let old = image_of(&a);
    used(&t, &card, &a, 100);
    t.residency_step(BIG); // phase 1
    // The title writes subresource 2 between phase 1 and the re-point: the
    // release hook uploads it to the image the texture names, the old one.
    t.on_release_with(&rec(), &[(id, r1)], &mut Vec::new());
    assert_eq!(uploads_to(&card, old), vec![vec![2]]);
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG); // phase 2
    let new = image_of(&a);
    assert_ne!(new, old);
    // The copy may have carried the bytes from before that upload: the next
    // release uploads subresource 2 to the new image, once.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new), vec![vec![2]], "the mark reached it");
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new).len(), 1, "and only once");
    // A mark after the swap goes to the new image the ordinary way, with
    // nothing else added.
    t.on_release_with(&rec(), &[(id, r2)], &mut Vec::new());
    assert_eq!(uploads_to(&card, new), vec![vec![2], vec![3]]);
}

#[test]
fn a_mark_made_before_phase_one_and_delivered_after_it_reaches_the_new_image() {
    // The engine hands a title write to the hook only at a release. A mark
    // made *before* phase 1 and not yet uploaded is delivered by the first
    // release after phase 1 (phase 1 ran before any release, then phase 2):
    // the copy had stale bytes for it, and the hook uploaded it to the old
    // image. It must reach the new one.
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 1);
    let id = a.texture_id();
    // A level the old image holds (1..): the copy carries it.
    let made_before = sub_range(&a, 1); // the title wrote it; no release yet
    let old = image_of(&a);
    used(&t, &card, &a, 100);
    t.residency_step(BIG); // phase 1, before any release
    t.on_release_with(&rec(), &[(id, made_before)], &mut Vec::new()); // first release
    t.on_release_with(&rec(), &[], &mut Vec::new()); // a second, nothing new
    assert_eq!(uploads_to(&card, old), vec![vec![1]]);
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG); // phase 2
    let new = image_of(&a);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new), vec![vec![1]]);
}

#[test]
fn not_done_pending_subresources_count_as_outstanding() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    let old = image_of(&a);
    // Before phase 1: a release dirties subresource 2 (a level the image
    // holds); its page is the card's, so `record_upload` returns it not
    // done. It is pending (retried at the next release) and the old image
    // does not hold its bytes.
    *card.not_done.lock().unwrap() = vec![2];
    t.on_release_with(&rec(), &[(id, sub_range(&a, 2))], &mut Vec::new());
    card.not_done.lock().unwrap().clear();
    used(&t, &card, &a, 100);
    t.residency_step(BIG); // phase 1: the copy carries stale bytes for 2
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG); // phase 2, no release in between
    let new = image_of(&a);
    // The still-outstanding subresource goes to the NEW image: retried
    // against it, not lost with the old one.
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, old), vec![vec![2]], "only the first try");
    assert_eq!(uploads_to(&card, new), vec![vec![2]]);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new).len(), 1, "done once");
}

#[test]
fn a_not_done_in_the_window_and_one_phase_one_returned_are_both_outstanding_once() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    // Phase 1's own uploads leave subresource 2 not done (a full ring).
    *card.begin_not_done.lock().unwrap() = vec![2];
    used(&t, &card, &a, 100);
    t.residency_step(BIG);
    // In the window, a release dirties 0 and 2 and gets 0 back not done.
    *card.not_done.lock().unwrap() = vec![0];
    t.on_release_with(
        &rec(),
        &[(id, sub_range(&a, 0)), (id, sub_range(&a, 2))],
        &mut Vec::new(),
    );
    card.not_done.lock().unwrap().clear();
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG);
    let new = image_of(&a);
    // One call to the new image with each subresource once: {0, 2}
    // (0 and 2 from the window, 0 pending, 2 from phase 1).
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new), vec![vec![0, 2]]);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new).len(), 1);
}

// ---- release while pending ----

#[test]
fn release_while_pending_retires_both_images() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let (id, old) = (a.texture_id(), image_of(&a));
    used(&t, &card, &a, 100);
    t.residency_step(BIG); // phase 1: the new image exists
    let new = begins(&card)[0].3;
    assert_eq!(t.pending_swaps(), 1);
    card.set_epoch(7);
    drop(a); // the table's Arc is the only one left
    assert!(t.release(&key(1), || {}, || {}, || {}));
    // The pending entry is gone and both images retire at the release's
    // `last` (e(7)): the current one through the dead queue, the pending
    // new one by the release.
    assert_eq!(t.pending_swaps(), 0);
    let mut got = card.retired_images.lock().unwrap().clone();
    got.sort_by_key(|&(image, _)| image); // the fake numbers images in order
    assert_eq!(got, vec![(old, e(7)), (new, e(7))], "{:?}", card.log());
    let c = t.counters();
    assert_eq!((c.live, c.dead_depth), (0, 0));
    // The copy finishing later changes nothing: no re-point of a released
    // texture, no second retire.
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert!(!card.log().iter().any(|op| matches!(op, Op::Repoint { .. })));
    assert_eq!(card.retired_images.lock().unwrap().len(), 2);
    assert_eq!(card.policy.resident(id), None, "the policy forgot it");
    assert_eq!(card.violations.load(Relaxed), 0);
}

// ---- the budget, the candidates, the pressure ----

#[test]
fn the_budget_is_honoured_in_items_and_in_time() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=5).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    // Two a call; phase 1s count.
    assert_eq!(t.residency_step(items(2)).grows, 2);
    assert_eq!(begins(&card).len(), 2);
    assert_eq!(t.residency_step(items(2)).grows, 2);
    assert_eq!(t.residency_step(items(2)).grows, 1);
    assert_eq!(t.residency_step(items(2)), StepReport::default());
    assert_eq!(begins(&card).len(), 5);
    // Phase 2s count too, and come before new work: three finish at two a call.
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(items(2)).finished, 2);
    assert_eq!(t.residency_step(items(2)).finished, 2);
    assert_eq!(t.residency_step(items(2)).finished, 1);
    assert_eq!(t.pending_swaps(), 0);
    // A zero time budget still makes progress: the first item of a call
    // always runs, the clock is read before each further one.
    let (t, card) = setup();
    let all: Vec<_> = (1..=4).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    let zero = StepBudget {
        max_items: 100,
        max_time: Duration::ZERO,
        max_grow_bytes: u64::MAX,
    };
    assert_eq!(t.residency_step(zero).grows, 1);
    assert_eq!(t.residency_step(zero).grows, 1);
    assert_eq!(begins(&card).len(), 2);
}

#[test]
fn candidates_are_deduped_and_a_resident_texture_is_not_one() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let b = partial(&t, &card, 2, 1);
    let full = partial(&t, &card, 3, 0);
    for _ in 0..3 {
        used(&t, &card, &a, 100);
    }
    used(&t, &card, &b, 100);
    used(&t, &card, &full, 100);
    assert_eq!(t.grow_candidates(), 2, "a once, b once, `full` never");
    let r = t.residency_step(BIG);
    assert_eq!(r.grows, 2);
    assert_eq!(begins(&card).len(), 2, "one swap each");
    assert_eq!(t.grow_candidates(), 0, "taken out of the set");
    // A texture with a swap pending is not queued again, however used.
    used(&t, &card, &a, 101);
    assert_eq!(t.grow_candidates(), 0);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    // Grown, it is resident: still not a candidate.
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 2);
    used(&t, &card, &a, 102);
    assert_eq!(t.grow_candidates(), 0);
}

#[test]
fn a_candidate_that_is_not_fresh_or_has_nothing_to_gain_is_dropped() {
    let (t, card) = setup();
    let stale = partial(&t, &card, 1, 2);
    let held = partial(&t, &card, 2, 2);
    used(&t, &card, &stale, 10);
    used(&t, &card, &held, 100);
    // The title keeps only levels 2.. of `held`: nothing more to grow into.
    card.policy.set_present(held.texture_id(), 1, false);
    card.policy.set_present(held.texture_id(), 0, false);
    assert_eq!(t.grow_candidates(), 2);
    // The clock is 100 and the window 8 frames: `stale` was last used at 10.
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.shrinks, r.finished), (0, 0, 0), "{r:?}");
    assert!(begins(&card).is_empty());
    assert_eq!(t.grow_candidates(), 0, "both left the set");
    // Used again, `stale` is a candidate again (its flag was cleared).
    used(&t, &card, &stale, 101);
    assert_eq!(t.grow_candidates(), 1);
    assert_eq!(t.residency_step(BIG).grows, 1);
}

/// The levels a pressure shrink took from a texture in a slot written once,
/// long ago, come back when there is room, however many steps had none; those
/// of a texture no slot names stay gone until it is named.
#[test]
fn a_shrunk_texture_in_a_slot_written_once_grows_back() {
    let (t, card) = setup();
    let slotted = partial(&t, &card, 1, 2);
    let loose = partial(&t, &card, 2, 2);
    card.policy
        .stamp(&[slotted.texture_id(), loose.texture_id()], 1);
    // The clock goes on by a texture used every frame.
    let busy = partial(&t, &card, 3, 0);
    let named = |n| Some([(key(n), 1)].into());
    for frame in [1000, 2000, 3000] {
        used(&t, &card, &busy, frame);
        assert_eq!(t.residency_step(BIG), StepReport::default());
    }
    // Not known which: nothing changes.
    *card.named_slots.lock().unwrap() = None;
    t.slot_named_ask(&*card, true);
    assert_eq!(t.grow_candidates(), 0);
    // Asked while the card has no room. When it has some, what the last answer
    // said is old again; the next answer says it anew.
    *card.named_slots.lock().unwrap() = named(1);
    card.room.store(0, Relaxed);
    t.slot_named_ask(&*card, true);
    assert_eq!(t.residency_step(BIG).grows, 0);
    assert_eq!(t.grow_candidates(), 1);
    used(&t, &card, &busy, 4000);
    card.room.store(u64::MAX, Relaxed);
    assert_eq!(t.residency_step(BIG).grows, 0);
    t.slot_named_ask(&*card, false);
    assert_eq!(t.residency_step(BIG).grows, 1);
    let grown: Vec<_> = begins(&card).iter().map(|b| (b.0, b.1, b.2)).collect();
    assert_eq!(grown, [(slotted.texture_id(), 2, 0)]);
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 1);
    assert_eq!((slotted.first_level(), loose.first_level()), (0, 2));
    // Whole again: no question about it, no work.
    t.slot_named_ask(&*card, false);
    assert_eq!(t.residency_step(BIG), StepReport::default());
}

/// While the streamed textures are handles, pressure takes nothing from a
/// texture a slot names, however old its stamp; once the slot is gone it does.
#[test]
fn pressure_spares_a_texture_in_a_slot_written_once() {
    let (t, card) = setup();
    let slotted = partial(&t, &card, 1, 0);
    let loose = partial(&t, &card, 2, 0);
    card.policy
        .stamp(&[slotted.texture_id(), loose.texture_id()], 1);
    let busy = partial(&t, &card, 3, 0);
    used(&t, &card, &busy, 5000);
    *card.named_slots.lock().unwrap() = Some([(key(1), 1)].into());
    t.slot_named_ask(&*card, true);
    card.pressure.store(100 * LEVEL0, Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert!(begins(&card).iter().all(|b| b.0 == loose.texture_id()));
    // A slot written over: it is as cold as its stamp says.
    *card.named_slots.lock().unwrap() = Some(Default::default());
    t.slot_named_ask(&*card, true);
    card.clock_ms.fetch_add(10_000, Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card)[1].0, slotted.texture_id());
}

#[test]
fn a_failed_phase_one_leaves_the_texture_as_it_was() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let old = image_of(&a);
    used(&t, &card, &a, 100);
    card.fail_begin.store(true, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.failed), (0, 1), "{r:?}");
    assert_eq!((t.pending_swaps(), t.grow_candidates()), (0, 0));
    assert_eq!((image_of(&a), a.first_level()), (old, 2));
    // The next use asks again.
    card.fail_begin.store(false, Relaxed);
    used(&t, &card, &a, 101);
    assert_eq!(t.residency_step(BIG).grows, 1);
}

#[test]
fn shrink_happens_only_under_pressure_and_takes_the_coldest_first() {
    let (t, card) = setup();
    let cold = partial(&t, &card, 1, 0);
    let colder = partial(&t, &card, 2, 0);
    let warm = partial(&t, &card, 3, 0);
    // Frames 10, 50 and 200: at clock 200 only the first two are past
    // EVICT_MIN_AGE; `warm` was just used.
    const {
        assert!(EVICT_MIN_AGE <= 120);
    }
    card.policy.stamp(&[colder.texture_id()], 10);
    card.policy.stamp(&[cold.texture_id()], 50);
    card.policy.stamp(&[warm.texture_id()], 200);
    // No pressure: nothing, however cold.
    assert_eq!(card.pressure.load(Relaxed), 0);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert!(begins(&card).is_empty());
    // Pressure for one level 0: one swap, of the least recently used.
    card.pressure.store(LEVEL0, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!((r.shrinks, r.grows), (1, 0), "{r:?}");
    assert_eq!(
        begins(&card)
            .iter()
            .map(|&(id, from, to, _)| (id, from, to))
            .collect::<Vec<_>>(),
        vec![(colder.texture_id(), 0, 1)],
        "the coldest texture, one level"
    );
    // That swap is pending and will free what was asked for: the same
    // pressure on the next pass starts nothing (no second swap of the same
    // texture, no over-reclaim while the first is in flight).
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(begins(&card).len(), 1);
    // More pressure than the pending swap covers: the next coldest goes, to
    // the coarsest level the policy would take it to (below the tail: level
    // 3 of 4 is the floor), the pending texture is skipped, and the warm
    // one is never touched.
    card.pressure.store(1 << 40, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!(r.shrinks, 1, "{r:?}");
    let b = begins(&card);
    assert_eq!(b.len(), 2);
    assert_eq!((b[1].0, b[1].1, b[1].2), (cold.texture_id(), 0, 3));
    assert!(b.iter().all(|x| x.0 != warm.texture_id()));
    // Pressure gone: no more.
    card.pressure.store(0, Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 0);
    assert_eq!(begins(&card).len(), 2);
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// VRAM reclaim #1: of the cold textures the policy names, a shrink whose
/// old image gives memory back to the driver (`frees_memory`) begins first,
/// though the policy put an older texture ahead of it; off
/// (`VICTORY_VK_EVICT_PREFER_FREE=0`), the policy's order.
#[test]
fn vk_cpu_reclaim_pressure_shrinks_prefer_ones_that_free_memory() {
    let (t, card) = setup();
    let oldest = partial(&t, &card, 1, 0);
    let freeing = partial(&t, &card, 2, 0);
    let other = partial(&t, &card, 3, 0);
    let warm = partial(&t, &card, 4, 0);
    card.policy.stamp(&[oldest.texture_id()], 10);
    card.policy.stamp(&[freeing.texture_id()], 50);
    card.policy.stamp(&[other.texture_id()], 60);
    card.policy.stamp(&[warm.texture_id()], 200);
    card.frees_images.lock().unwrap().insert(image_of(&freeing));
    card.pressure.store(LEVEL0, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!(r.shrinks, 1, "{r:?}");
    let first = begins(&card)[0].0;
    if crate::vk_tex::evict_prefer_free_on() {
        assert_eq!(first, freeing.texture_id(), "the shrink that frees memory");
    } else {
        assert_eq!(first, oldest.texture_id(), "the policy's order");
    }
    assert!(begins(&card).iter().all(|b| b.0 != warm.texture_id()));
    card.pressure.store(0, Relaxed);
    assert_eq!(card.violations.load(Relaxed), 0);
}

/// #1/#5's helpers: the reorder keeps each group's order; the burst's step
/// budget; the fill.
#[test]
fn vk_cpu_reclaim_prefer_order_and_burst_budget() {
    use crate::vk_tex::{
        BURST_BEGIN_CAP, BURST_MIN_AGE, BURST_STEP_ITEMS, fill_pm, prefer_freeing,
        pressure_step_budget,
    };
    assert_eq!(
        prefer_freeing(vec![1, 2, 3, 4, 5], &[false, true, false, true, false]),
        vec![2, 4, 1, 3, 5]
    );
    assert_eq!(
        prefer_freeing(vec![1, 2], &[]),
        vec![1, 2],
        "no answer: as picked"
    );
    let calm = pressure_step_budget(32, false);
    assert_eq!(
        (calm.max_items, calm.max_time),
        (32, Duration::from_millis(1))
    );
    let burst = pressure_step_budget(32, true);
    assert_eq!(burst.max_items, BURST_STEP_ITEMS);
    assert!(burst.max_time > calm.max_time);
    const {
        assert!(BURST_BEGIN_CAP > 6 && BURST_MIN_AGE < EVICT_MIN_AGE);
    }
    let b = |usage_mb: u64, budget_mb: u64| victory_mem::Budget {
        device_usage: usage_mb << 20,
        device_budget: budget_mb << 20,
        ..Default::default()
    };
    // The 12-18 playtest's peak: 15,552 of 14,883 MB.
    assert_eq!(fill_pm(&b(15_552, 14_883)), 1044);
    assert_eq!(fill_pm(&b(1, 0)), 0, "no figure");
}

#[test]
fn a_shrink_is_the_same_two_phases_and_the_policy_follows_the_repoint() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 0);
    card.policy.stamp(&[a.texture_id()], 10);
    card.policy
        .stamp(&[partial(&t, &card, 2, 0).texture_id()], 300);
    let (old, bytes) = (
        image_of(&a),
        card.policy.resident(a.texture_id()).unwrap().bytes,
    );
    card.pressure.store(LEVEL0, Relaxed);
    t.residency_step(BIG);
    // Phase 1 only: lists and the policy still say level 0.
    assert_eq!(a.first_level(), 0);
    assert_eq!(card.policy.resident(a.texture_id()).unwrap().first_level, 0);
    assert_eq!(image_of(&a), old);
    card.pressure.store(0, Relaxed);
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 1);
    // Re-pointed to the smaller image; the old one retires at `last`; the
    // policy's resident bytes drop by the level.
    assert_eq!(a.first_level(), 1);
    let held = card.policy.resident(a.texture_id()).unwrap();
    assert_eq!(held.first_level, 1);
    assert_eq!(held.bytes, bytes - LEVEL0);
    let log = card.log();
    let repoint = pos(&log, "Repoint", |op| matches!(op, Op::Repoint { .. }));
    let retire = pos(&log, "RetireReplaced", |op| {
        matches!(op, Op::RetireReplaced { .. })
    });
    assert!(repoint < retire);
    assert!(log.contains(&Op::RetireReplaced {
        image: old,
        last: e(1)
    }));
}

#[test]
fn no_lock_of_ours_is_held_over_a_card_call() {
    // Phase 1 allocates and submits (the arena's and the submitter's locks),
    // phase 2 re-points and reads `submitted()`: none of it may hold `table`,
    // `resid` or the dead queue (the fake counts every card call made while
    // one is held), and a release racing the step must not deadlock.
    let (t, card) = setup();
    let ts: Vec<_> = (1..=3).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &ts {
        used(&t, &card, a, 100);
    }
    let t1 = t.clone();
    let step = within("the step", move || {
        t1.residency_step(BIG);
        t1.residency_step(BIG)
    });
    assert_eq!(step.finished, 0);
    assert_eq!(card.violations.load(Relaxed), 0);
    *card.reached_to.lock().unwrap() = e(10);
    // Single-threaded phase 2: still no lock held across any card call.
    let t2 = t.clone();
    within("phase 2 without locks held", move || {
        t2.residency_step(BIG);
    });
    assert_eq!(card.violations.load(Relaxed), 0);
    // Start a fresh swap and race a concurrent release against `residency_step`:
    // must complete without deadlocking (do not assert `violations` across two
    // racing threads, since `try_lock()` cannot tell which thread holds a mutex).
    let ts2: Vec<_> = (4..=6).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &ts2 {
        used(&t, &card, a, 100);
    }
    t.residency_step(BIG);
    *card.reached_to.lock().unwrap() = e(20);
    let t2 = t.clone();
    within("a step and a release", move || {
        let t3 = t2.clone();
        let racer = std::thread::spawn(move || {
            t3.release(&key(5), || {}, || {}, || {});
        });
        t2.residency_step(BIG);
        racer.join().unwrap();
    });
    drop((ts, ts2));
}

/// Not ignored: the other tests lean on it. `sub_range(&a, i)` dirties only
/// subresource `i` when no two of the subject's subresources share bytes.
#[test]
fn the_residency_subject_has_disjoint_subresources() {
    let (td, why) = texture_desc(&plain(256, 256, RGBA8, MIPS), A).unwrap();
    assert_eq!(why, None);
    let subs = td.source.unwrap().subresources;
    assert_eq!(subs.len(), MIPS as usize);
    for (i, a) in subs.iter().enumerate() {
        for (j, b) in subs.iter().enumerate() {
            assert!(
                i == j || a.0 + a.1 <= b.0 || b.0 + b.1 <= a.0,
                "subresources {i} and {j} overlap: {subs:?}"
            );
        }
    }
}

// ---- the hook sequence, snapshots, counters (the body phase) ----

#[test]
fn an_upload_ordered_before_the_copy_is_not_repeated() {
    // Hook calls numbered up to the sequence read before phase 1 are releases
    // already handed: the copy waits for them, so their uploads to the old
    // image are in what it carries. Only later calls are re-marked.
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    let old = image_of(&a);
    // A level the old image holds (2..).
    t.on_release_with(&rec(), &[(id, sub_range(&a, 2))], &mut Vec::new());
    assert_eq!(uploads_to(&card, old), vec![vec![2]]);
    used(&t, &card, &a, 100);
    t.residency_step(BIG); // phase 1
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG); // phase 2
    let new = image_of(&a);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert!(
        uploads_to(&card, new).is_empty(),
        "{:?}",
        uploads_to(&card, new)
    );
}

#[test]
fn a_release_that_lands_while_phase_one_runs_is_in_the_window() {
    // The entry exists before the card call, so a hook call between the
    // sequence read and the item's return is not lost.
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    let old = image_of(&a);
    // One level the old image holds (2) and one it does not (1): the hook
    // uploads 2 to it and drops 1; the window has both.
    let (r1, r2) = (sub_range(&a, 1), sub_range(&a, 2));
    let t2 = t.clone();
    *card.during_begin.lock().unwrap() = Some(Box::new(move || {
        t2.on_release_with(&rec(), &[(id, r1), (id, r2)], &mut Vec::new());
    }));
    used(&t, &card, &a, 100);
    t.residency_step(BIG);
    assert_eq!(
        uploads_to(&card, old),
        vec![vec![2]],
        "it went to the old image"
    );
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG);
    let new = image_of(&a);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(uploads_to(&card, new), vec![vec![1, 2]]);
}

#[test]
fn a_snapshot_held_past_phase_two_delays_the_old_images_retire() {
    let (t, card) = setup();
    card.set_epoch(3);
    let a = partial(&t, &card, 1, 2);
    let old = image_of(&a);
    // A list recorded against the image, and will be submitted at e(20).
    let snap = a.texture();
    snap.used_until(e(20));
    let (_, new) = {
        used(&t, &card, &a, 100);
        t.residency_step(BIG);
        *card.reached_to.lock().unwrap() = e(10);
        assert_eq!(t.residency_step(BIG).finished, 1);
        (old, image_of(&a))
    };
    assert_ne!(new, old);
    // Re-pointed, `last` stored in the old image (e(3)), but the list still
    // holds it: nothing retires.
    assert!(
        !card
            .log()
            .iter()
            .any(|op| matches!(op, Op::RetireReplaced { .. } | Op::ForgetViews { .. })),
        "{:?}",
        card.log()
    );
    assert_eq!(snap.last(), Some(e(3)));
    // The list is done: retired at the later of `last` and what it said.
    drop(snap);
    assert_eq!(t.drain_dead(), 0, "a replaced image is not a texture");
    assert!(card.log().contains(&Op::ForgetViews {
        image: old,
        last: e(20)
    }));
    assert!(card.log().contains(&Op::RetireReplaced {
        image: old,
        last: e(20)
    }));
    let c = t.counters();
    assert_eq!(c.retired_replaced, 1);
    invariant(&c);
}

#[test]
fn a_snapshot_that_said_nothing_retires_at_the_stored_last() {
    let (t, card) = setup();
    card.set_epoch(4);
    let a = partial(&t, &card, 1, 2);
    let old = image_of(&a);
    let snap = a.texture();
    used(&t, &card, &a, 100);
    t.residency_step(BIG);
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG);
    drop(snap);
    t.drain_dead();
    assert!(card.log().contains(&Op::RetireReplaced {
        image: old,
        last: e(4)
    }));
}

#[test]
fn a_released_texture_whose_image_a_list_holds_retires_at_the_later_epoch() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 0);
    let image = image_of(&a);
    let snap = a.texture();
    snap.used_until(e(30));
    card.set_epoch(7);
    drop(a);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert!(
        card.retired_images.lock().unwrap().is_empty(),
        "the list holds it"
    );
    drop(snap);
    assert_eq!(t.drain_dead(), 1);
    assert_eq!(*card.retired_images.lock().unwrap(), vec![(image, e(30))]);
    invariant(&t.counters());
}

#[test]
fn the_counters_show_swaps_and_the_missing_pressure_feed() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    used(&t, &card, &a, 100);
    t.residency_step(BIG);
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG);
    t.residency_step(BIG);
    let c = t.counters();
    assert_eq!((c.swaps_grown, c.swaps_shrunk), (1, 0));
    assert_eq!((c.swaps_finished, c.swaps_failed), (1, 0));
    // Three steps, none with a pressure figure.
    assert_eq!(c.pressure_zero_steps, 3);
    card.pressure.store(1, Relaxed);
    t.residency_step(BIG);
    assert_eq!(t.counters().pressure_zero_steps, 3);
    invariant(&t.counters());
}

#[test]
fn a_list_that_recorded_against_the_old_image_keeps_it_alive_until_it_retires() {
    // P5's `Held`: the list holds the texture and the image snapshot it
    // recorded against. The swap re-points the texture and reads `last`, but
    // the old image stays until the list's epoch has passed and the hold
    // drops, then retires at the later of `last` and the list's epoch.
    let (t, card) = setup();
    card.set_epoch(3);
    let a = partial(&t, &card, 1, 2);
    let old = image_of(&a);
    let held = crate::vklist::Held::new(&a);
    used(&t, &card, &a, 100);
    t.residency_step(BIG);
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 1);
    assert_ne!(image_of(&a), old, "new lists name the new image");
    assert!(
        !card
            .log()
            .iter()
            .any(|op| matches!(op, Op::RetireReplaced { .. })),
        "the recorded list still reads the old one"
    );
    // The Execute: submitted at e(20); the retire queue drops the hold once
    // that has passed.
    held.used_until(e(20));
    drop(held);
    t.drain_dead();
    assert!(card.log().contains(&Op::RetireReplaced {
        image: old,
        last: e(20)
    }));
    // A list reset (never submitted) says nothing: retires at the stored last.
    let b = partial(&t, &card, 2, 2);
    let old_b = image_of(&b);
    let never_run = crate::vklist::Held::new(&b);
    used(&t, &card, &b, 101);
    t.residency_step(BIG);
    t.residency_step(BIG);
    drop(never_run);
    t.drain_dead();
    assert!(card.log().contains(&Op::RetireReplaced {
        image: old_b,
        last: e(3)
    }));
}

// ---- the real card ----

#[test]
fn gpu_vk_tex_residency_shrinks_and_grows_a_table_texture_through_the_real_card() {
    if !crate::test_card::in_vk() {
        return;
    }
    // The seam's real half: `swap_prepare` and `swaps_begin` over a `SubmitHandle` item, `reached`,
    // the swap, `retire_replaced` through the dead queue and the retire queue,
    // `policy.set_resident`; vkdesc's `repoint` of a key no slot names is a
    // no-op here (its own tests move slots). The mechanism's bytes are
    // checked by victory-vk's `vk_gpu_residency_` tests.
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    let card: Arc<dyn TexCard> = Arc::new(BackendTexCard::new(backend));
    t.attach(card.clone());
    let h = backend.submit.handle();
    let d = plain(256, 256, RGBA8, 4);
    let size = victory_decode::texture::layout(&d).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let address = mem.ptr as u64;
    // SAFETY: our own committed memory, `size` bytes.
    unsafe { std::ptr::write_bytes(mem.ptr, 0x5a, size) };
    let vt = t.get_or_create(key(1), &d, address).expect("create");
    let id = vt.texture_id();
    // Before any batch flushed the prelude the swap does not start (the
    // card is not touched, nothing is pending), and the transition stays
    // queued for the batch that owns it.
    assert!(backend.prelude.queued(vt.texture().image));
    assert!(matches!(t.start_swap(&*card, id, 2, 0), Started::Waits));
    assert_eq!(t.pending_swaps(), 0);
    assert!(backend.prelude.queued(vt.texture().image), "left alone");
    assert_eq!(t.counters().swap_waits_prelude, 1);
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
        backend.prelude.record(dev, cb)
    })
    .unwrap();
    assert!(!backend.prelude.queued(vt.texture().image));
    let dirty = [(
        id,
        Range {
            start: address,
            end: address + size as u64,
        },
    )];
    let mut tickets = Vec::new();
    let epoch = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            t.on_release_with(
                &Rec {
                    device: Some(dev),
                    cb,
                },
                &dirty,
                &mut tickets,
            )
        })
        .unwrap();
    backend.staging.commit(&tickets, epoch);
    assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
    backend.staging.recycle(epoch);

    let wait_copy = |t: &Textures| {
        let e = lock(&t.resid).pending[0].e_copy;
        assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
        assert!(card.reached(e), "the lock-free check agrees");
    };
    let first = image_of(&vt);
    // Shrink to level 2.
    assert!(matches!(t.start_swap(&*card, id, 2, 0), Started::Yes));
    assert_eq!(t.pending_swaps(), 1);
    wait_copy(&t);
    assert!(t.finish_swap(&*card, id));
    let second = image_of(&vt);
    assert_ne!(second, first);
    assert_eq!(vt.first_level(), 2);
    assert_eq!(card.policy().resident(id).unwrap().first_level, 2);
    // Grow back to level 0: levels 0 and 1 come from the title.
    assert!(matches!(t.start_swap(&*card, id, 0, 0), Started::Yes));
    wait_copy(&t);
    assert!(t.finish_swap(&*card, id));
    assert_eq!(vt.first_level(), 0);
    assert_ne!(image_of(&vt), second);
    assert_eq!(card.policy().resident(id).unwrap().first_level, 0);
    // Both replaced images are on the dead queue (the step drains it; this
    // test drove the phases by hand); each retires once its `last` passes
    // (the watcher thread runs the retire queue).
    assert_eq!(t.drain_dead(), 0);
    let t0 = std::time::Instant::now();
    while backend.submit.retire().pending() > 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let c = t.counters();
    assert_eq!((c.swaps_shrunk, c.swaps_grown, c.swaps_finished), (1, 1, 2));
    assert_eq!(c.retired_replaced, 2);
    assert_eq!(c.swaps_failed, 0);
    drop(vt);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    victory_vk::platform::host_free(mem);
    invariant(&t.counters());
    crate::test_card::vvl_clean();
}

#[test]
fn the_subresources_phase_one_left_not_done_are_counted() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    *card.begin_not_done.lock().unwrap() = vec![0, 1];
    used(&t, &card, &a, 100);
    t.residency_step(BIG);
    assert_eq!(t.counters().swap_not_done, 2);
}

#[test]
fn a_swap_waits_while_the_old_images_creation_transition_is_queued() {
    // No batch has flushed the prelude: the old image is still UNDEFINED, so
    // phase 1 does not start (the card is not called), the candidate stays,
    // and the next step after a flush starts it.
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    card.prelude_queued.store(true, Relaxed);
    used(&t, &card, &a, 100);
    for n in 1..=3u64 {
        assert_eq!(t.residency_step(BIG), StepReport::default());
        assert!(begins(&card).is_empty());
        assert_eq!((t.pending_swaps(), t.grow_candidates()), (0, 1));
        assert_eq!(t.counters().swap_waits_prelude, n);
    }
    // Used again meanwhile: still one candidate (the flag was kept).
    used(&t, &card, &a, 101);
    assert_eq!(t.grow_candidates(), 1);
    // A batch flushed it.
    card.prelude_queued.store(false, Relaxed);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(begins(&card).len(), 1);
    assert_eq!(t.grow_candidates(), 0);
    // And once grown and shrunk again it can be a candidate again (the flag
    // was cleared when the swap started).
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 1);
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn a_shrink_waits_for_the_prelude_too() {
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 0);
    card.policy.stamp(&[a.texture_id()], 10);
    card.policy
        .stamp(&[partial(&t, &card, 2, 0).texture_id()], 300);
    card.pressure.store(LEVEL0, Relaxed);
    card.prelude_queued.store(true, Relaxed);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert!(begins(&card).is_empty());
    card.prelude_queued.store(false, Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
}

// ---- WP-M16: residency only touches sampled-only textures ----

/// A texture with a source and unordered-access usage (flags bit 2), as the
/// title's UAV textures with an addressable layout are, that the policy
/// tracks anyway (the fake's `track_any_usage`): what a step must refuse.
/// The image holds levels `first..`.
fn storage(t: &Textures, card: &FakeCard, n: u64, first: u32) -> Arc<VkTexture> {
    let d = Desc {
        flags: 4,
        ..plain(256, 256, RGBA8, MIPS)
    };
    card.create_first.store(first, Relaxed);
    card.track_any_usage.store(true, Relaxed);
    let a = t.get_or_create(key(n), &d, addr(n)).expect("create");
    card.track_any_usage.store(false, Relaxed);
    card.create_first.store(0, Relaxed);
    let cur = a.texture();
    assert!(cur.desc.source.is_some());
    assert!(cur.desc.usage.contains(vk::ImageUsageFlags::STORAGE));
    assert!(
        card.policy.wanted(a.texture_id()).is_some(),
        "the policy tracks it (the case the step must still refuse)"
    );
    a
}

/// No re-point, no new views, no phase 1: nothing was done to the slots.
fn assert_no_swap_traffic(card: &FakeCard) {
    let log = card.log();
    assert!(begins(card).is_empty(), "no phase 1: {log:?}");
    assert!(
        !log.iter()
            .any(|op| matches!(op, Op::Repoint { .. } | Op::NewViews { .. })),
        "no repoint: {log:?}"
    );
}

#[test]
fn a_grow_of_a_storage_texture_is_refused_counted_and_not_retried() {
    let (t, card) = setup();
    let a = storage(&t, &card, 1, 2);
    let (img, first) = (image_of(&a), a.first_level());
    used(&t, &card, &a, 100);
    assert_eq!(t.grow_candidates(), 1);
    let r = t.residency_step(BIG);
    assert_eq!(
        (r.grows, r.shrinks, r.failed, r.refused),
        (0, 0, 0, 1),
        "{r:?}"
    );
    let c = t.counters();
    assert_eq!(
        (c.swap_refused_usage, c.swaps_failed, c.swaps_grown),
        (1, 0, 0)
    );
    assert_no_swap_traffic(&card);
    assert_eq!((image_of(&a), a.first_level()), (img, first));
    assert_eq!((t.pending_swaps(), t.grow_candidates()), (0, 0));
    // Not retried: the policy let the texture go, so the next use and the
    // next steps ask for nothing and count nothing more.
    assert_eq!(card.policy.wanted(a.texture_id()), None);
    for frame in 101..104 {
        used(&t, &card, &a, frame);
        let r = t.residency_step(BIG);
        assert_eq!(r, StepReport::default(), "frame {frame}");
    }
    assert_eq!(t.counters().swap_refused_usage, 1);
    assert_no_swap_traffic(&card);
    assert_eq!(card.violations.load(Relaxed), 0);
    invariant(&t.counters());
}

#[test]
fn a_shrink_of_a_storage_texture_is_refused_counted_and_leaves_its_slots_alone() {
    let (t, card) = setup();
    let cold = storage(&t, &card, 1, 0);
    let warm = partial(&t, &card, 2, 0);
    card.policy.stamp(&[cold.texture_id()], 10);
    card.policy.stamp(&[warm.texture_id()], 300);
    card.pressure.store(LEVEL0, Relaxed);
    let (img, first) = (image_of(&cold), cold.first_level());
    let r = t.residency_step(BIG);
    assert_eq!(
        (r.shrinks, r.grows, r.failed, r.refused),
        (0, 0, 0, 1),
        "{r:?}"
    );
    let c = t.counters();
    assert_eq!(
        (c.swap_refused_usage, c.swaps_failed, c.swaps_shrunk),
        (1, 0, 0)
    );
    // The slots were not touched: no re-point (so no new views, nothing
    // named a new image), the image and its first level are as they were,
    // and the card was never asked for a swap.
    assert_no_swap_traffic(&card);
    assert_eq!((image_of(&cold), cold.first_level()), (img, first));
    assert_eq!(t.pending_swaps(), 0);
    assert_eq!(card.policy.wanted(cold.texture_id()), None, "forgotten");
    // The pressure stays, and nothing is retried or taken instead (the
    // sampled one was just used).
    for _ in 0..3 {
        assert_eq!(t.residency_step(BIG), StepReport::default());
    }
    assert_eq!(t.counters().swap_refused_usage, 1);
    assert_no_swap_traffic(&card);
    assert_eq!(card.violations.load(Relaxed), 0);
    invariant(&t.counters());
}

#[test]
fn gpu_vk_tex_residency_refuses_a_storage_texture_through_the_real_card() {
    if !crate::test_card::in_vk() {
        return;
    }
    // The real half: `tex::create` does not track a storage texture, a swap
    // asked for anyway is refused by the step before the prelude check (and
    // counted), and the card's own `swap_prepare` refuses it too.
    let backend = real_backend();
    let t = Textures::new();
    let card: Arc<dyn TexCard> = Arc::new(BackendTexCard::new(backend));
    t.attach(card.clone());
    let d = Desc {
        flags: 4,
        ..plain(256, 256, RGBA8, 4)
    };
    let size = victory_decode::texture::layout(&d).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let address = mem.ptr as u64;
    let vt = t.get_or_create(key(1), &d, address).expect("create");
    let id = vt.texture_id();
    assert!(
        vt.texture()
            .desc
            .usage
            .contains(vk::ImageUsageFlags::STORAGE)
    );
    assert_eq!(card.policy().wanted(id), None, "not tracked");
    assert!(card.policy().resident(id).is_none());

    let first = image_of(&vt);
    assert!(backend.prelude.queued(vt.texture().image));
    assert!(matches!(t.start_swap(&*card, id, 2, 0), Started::Refused));
    assert!(matches!(t.start_swap(&*card, id, 2, 0), Started::Refused));
    let c = t.counters();
    assert_eq!(c.swap_refused_usage, 2);
    assert_eq!(
        (c.swap_waits_prelude, c.swaps_failed, c.swaps_shrunk),
        (0, 0, 0)
    );
    assert_eq!(t.pending_swaps(), 0);
    let err = card
        .swap_prepare(&vt.texture(), 2, false)
        .err()
        .expect("the card refuses it as well");
    assert!(err.contains("usage"), "{err}");
    assert_eq!((image_of(&vt), vt.first_level()), (first, 0));

    drop(vt);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    victory_vk::platform::host_free(mem);
    invariant(&t.counters());
    crate::test_card::vvl_clean();
}

// T2.1b: XLAT-2's texture entries hold for the texture they were made from
// only until it swaps images (a grow here; a shrink and the alias-private
// move are the same `swap_image`) or its key is released (the key's next
// texture is another, with a new id), and only for that texture: another
// texture's swap leaves them be.
#[test]
fn xlat2_texture_entries_drop_on_a_swap_or_a_release_of_their_own_texture() {
    use crate::vkdesc::TexXlat;
    let (t, card) = setup();
    let bytes = victory_vk::desc::DescBytes {
        bytes: [3; victory_vk::desc::DESC_BYTES_MAX],
        len: 16,
    };
    let a = partial(&t, &card, 1, 2);
    let b = partial(&t, &card, 2, 2);
    let kept_a = TexXlat::of(1, &a, false, bytes);
    let kept_b = TexXlat::of(2, &b, false, bytes);
    assert!(kept_a.holds_for(&a));
    assert!(kept_b.holds_for(&b));
    assert!(!kept_a.holds_for(&b), "another texture");
    // `a` grows: one swap, a new image; `a`'s entry goes, `b`'s stays.
    let before = a.swap_gen();
    let (old, new) = grow_once(&t, &card, &a);
    assert_ne!(old, new);
    assert_eq!(a.swap_gen(), before + 1);
    assert!(!kept_a.holds_for(&a), "swapped");
    assert!(kept_b.holds_for(&b), "another texture's swap");
    // Made again after the swap, it holds.
    let again = TexXlat::of(1, &a, false, bytes);
    assert!(again.holds_for(&a));
    // An entry from before the swap naming the image the texture has now
    // (a swap back to a reused handle) still goes: the swap count.
    assert!(!kept_a.with_image(a.current_image()).holds_for(&a));
    // `b`'s key is released: the table has no texture for it, and the
    // key's next texture is another.
    assert!(t.release(&key(2), || {}, || {}, || {}));
    assert!(t.lookup(&key(2)).is_none());
    let b2 = partial(&t, &card, 2, 2);
    assert_ne!(b2.id(), b.id());
    assert!(!kept_b.holds_for(&b2), "the key's next texture");
    assert!(again.holds_for(&a), "another key's release");
    assert_eq!(card.violations.load(Relaxed), 0);
}

// ---- vk-residency-batch: one card item a step ----

/// The jobs in each `swaps_begin` call (card item) so far.
fn items_begun(card: &FakeCard) -> Vec<usize> {
    card.begin_items.lock().unwrap().clone()
}

#[test]
fn a_step_begins_all_its_swaps_on_one_card_item() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=5).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    let olds: Vec<u64> = all.iter().map(|a| image_of(a)).collect();
    let r = t.residency_step(BIG);
    assert_eq!(r.grows, 5, "{r:?}");
    assert_eq!(items_begun(&card), vec![5], "one item for the five swaps");
    // Each its own new image, in the order the step queued them, all at the
    // item's epoch.
    let b = begins(&card);
    assert_eq!(b.len(), 5);
    let mut news: Vec<u64> = b.iter().map(|x| x.3).collect();
    news.dedup();
    assert_eq!(news.len(), 5);
    {
        let r = lock(&t.resid);
        assert_eq!(r.pending.len(), 5);
        assert!(
            r.pending
                .iter()
                .all(|p| p.new.is_some() && p.e_copy == e(10))
        );
    }
    // Not reached: nothing finishes, and no item is run for the waiting ones.
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(items_begun(&card), vec![5], "an empty batch runs no item");
    // Reached: all five finish, each on its new image.
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 5);
    for (a, old) in all.iter().zip(&olds) {
        assert_ne!(image_of(a), *old);
        assert_eq!(a.first_level(), 0);
    }
    let c = t.counters();
    assert_eq!((c.swaps_grown, c.swaps_finished, c.swaps_failed), (5, 5, 0));
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn the_items_budget_still_caps_the_swaps_a_batched_step_starts() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=5).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    assert_eq!(t.residency_step(items(2)).grows, 2);
    assert_eq!(t.residency_step(items(2)).grows, 2);
    assert_eq!(t.residency_step(items(2)).grows, 1);
    assert_eq!(items_begun(&card), vec![2, 2, 1]);
}

#[test]
fn a_single_swap_begins_on_its_own_item_as_before() {
    // `start_swap` (and `VICTORY_VK_RESID_BATCH=0`'s immediate batch) runs
    // one item a swap, with the result of that item.
    let (t, card) = setup();
    let all: Vec<_> = (1..=3).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        assert!(matches!(
            t.start_swap(&*card, a.texture_id(), 0, 0),
            Started::Yes
        ));
    }
    assert_eq!(items_begun(&card), vec![1, 1, 1]);
    // The immediate batch is what the escape hatch makes for a step.
    let b = partial(&t, &card, 4, 2);
    let mut batch = SwapBatch::new(true);
    assert!(matches!(
        t.queue_swap(&*card, b.texture_id(), 0, 0, false, &mut batch),
        Started::Yes
    ));
    assert_eq!(batch.len(), 0, "begun at once");
    assert_eq!(items_begun(&card), vec![1, 1, 1, 1]);
    // A deferred batch holds the job until its flush.
    let c = partial(&t, &card, 5, 2);
    let mut batch = SwapBatch::new(false);
    assert!(matches!(
        t.queue_swap(&*card, c.texture_id(), 0, 0, false, &mut batch),
        Started::Yes
    ));
    assert_eq!(batch.len(), 1);
    assert_eq!(t.pending_swaps(), 5);
    assert!(
        lock(&t.resid)
            .pending
            .iter()
            .any(|p| p.id == c.texture_id() && p.new.is_none()),
        "queued: the entry has no image yet"
    );
    let out = t.flush_swaps(&*card, &mut batch);
    assert!(matches!(out.as_slice(), [Started::Yes]));
    assert_eq!(items_begun(&card), vec![1, 1, 1, 1, 1]);
    assert!(lock(&t.resid).pending.iter().all(|p| p.new.is_some()));
}

#[test]
fn an_item_that_does_not_go_out_fails_every_job_of_the_batch() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=3).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    let olds: Vec<u64> = all.iter().map(|a| image_of(a)).collect();
    card.fail_item.store(true, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.failed), (3, 3), "{r:?}");
    assert_eq!(items_begun(&card), vec![3]);
    // Every new image was destroyed at once, no entry is left, nothing is
    // counted as begun, and the textures keep their images.
    assert_eq!(card.freed_now.lock().unwrap().len(), 3);
    assert_eq!(t.pending_swaps(), 0);
    let c = t.counters();
    assert_eq!((c.swaps_failed, c.swaps_grown), (3, 0));
    for (a, old) in all.iter().zip(&olds) {
        assert_eq!(image_of(a), *old);
        assert_eq!(a.first_level(), 2);
    }
    // The card works again: a later use grows them, on one item.
    card.fail_item.store(false, Relaxed);
    for a in &all {
        used(&t, &card, a, 101);
    }
    assert_eq!(t.residency_step(BIG).grows, 3);
    assert_eq!(items_begun(&card), vec![3, 3]);
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn a_job_whose_recording_failed_leaves_the_others_of_its_batch() {
    let (t, card) = setup();
    let all: Vec<_> = (1..=3).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    let bad = all[1].texture_id();
    *card.fail_job.lock().unwrap() = Some(bad);
    let r = t.residency_step(BIG);
    assert_eq!((r.grows, r.failed), (3, 1), "{r:?}");
    assert_eq!(items_begun(&card), vec![3]);
    // The failed job's image waits for the item (retired at E_copy); its
    // entry is gone; the two others are pending on the same item.
    let bad_new = begins(&card)
        .into_iter()
        .find(|b| b.0 == bad)
        .expect("begun")
        .3;
    assert!(
        card.retired_images
            .lock()
            .unwrap()
            .contains(&(bad_new, e(10)))
    );
    assert_eq!(t.pending_swaps(), 2);
    assert!(!t.has_pending(bad));
    *card.fail_job.lock().unwrap() = None;
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 2);
    assert_eq!(all[0].first_level(), 0);
    assert_eq!(all[1].first_level(), 2, "left as it was");
    assert_eq!(all[2].first_level(), 0);
    let c = t.counters();
    assert_eq!((c.swaps_failed, c.swaps_grown, c.swaps_finished), (1, 2, 2));
}

#[test]
fn a_release_while_queued_retires_the_new_image_and_keeps_the_old_until_e_copy() {
    // A texture released between its job's queueing and the batch's item:
    // its `last` was read before the item went out, so the old image must
    // still wait for E_copy (the copy reads it), and the new image retires
    // once the item is in what was submitted.
    let (t, card) = setup();
    card.set_epoch(3);
    let a = partial(&t, &card, 1, 2);
    let b = partial(&t, &card, 2, 2);
    used(&t, &card, &a, 100);
    used(&t, &card, &b, 100);
    let old_a = image_of(&a);
    let id_a = a.texture_id();
    drop(a);
    // Released while the step's batch holds its job: the fake runs this
    // inside `swaps_begin`, after the item is recorded and before the
    // results are filled in (the same window as a release just before it).
    let t2 = t.clone();
    *card.during_begin.lock().unwrap() = Some(Box::new(move || {
        assert!(t2.release(&key(1), || {}, || {}, || {}));
    }));
    let r = t.residency_step(BIG);
    assert_eq!(r.grows, 2, "{r:?}");
    assert_eq!(items_begun(&card), vec![2]);
    let new_a = begins(&card)
        .into_iter()
        .find(|x| x.0 == id_a)
        .expect("begun")
        .3;
    // The step drained the dead queue: the old image retires at E_copy (not
    // the release's e(3)), the new one at `submitted()` after the item.
    let got = card.retired_images.lock().unwrap().clone();
    assert!(got.contains(&(old_a, e(10))), "{got:?}");
    assert!(got.contains(&(new_a, e(3))), "{got:?}");
    assert_eq!(got.len(), 2, "{got:?}");
    assert_eq!(t.pending_swaps(), 1, "b's swap");
    assert_eq!(t.counters().retired_replaced, 1);
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 1);
    assert_eq!(b.first_level(), 0);
    let c = t.counters();
    assert_eq!((c.live, c.dead_depth), (1, 0));
    assert_eq!(card.violations.load(Relaxed), 0);
}

#[test]
fn the_pressure_shrinks_of_one_step_share_one_item() {
    let (t, card) = setup();
    // Five textures holding every level, unused for longer than the
    // eviction's minimum age, under pressure: their shrinks are one batch.
    let all: Vec<_> = (1..=5).map(|n| partial(&t, &card, n, 0)).collect();
    card.policy
        .stamp(&all.iter().map(|a| a.texture_id()).collect::<Vec<_>>(), 10);
    // The policy's clock: a warm texture used just now.
    let warm = partial(&t, &card, 6, 0);
    card.policy
        .stamp(&[warm.texture_id()], 10 + EVICT_MIN_AGE + 50);
    card.pressure.store(1 << 40, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!(r.shrinks, 5, "{r:?}");
    assert_eq!(items_begun(&card), vec![r.shrinks], "one item");
    *card.reached_to.lock().unwrap() = e(10);
    card.pressure.store(0, Relaxed);
    assert_eq!(t.residency_step(BIG).finished, r.shrinks);
}

// ---- vk-residency-batch: levels the image does not hold ----

#[test]
fn a_dirty_mark_of_a_level_the_image_does_not_hold_is_not_uploaded() {
    // Run 1767: a texture holding from level 4 had level 0 "uploaded" 185
    // times in 10 s (nothing was sent, but it counted as an upload and the
    // re-upload heuristics took it for a hot texture). The hook drops such
    // levels before staging.
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    let old = image_of(&a);
    let before = t.counters();
    for _ in 0..3 {
        t.on_release_with(
            &rec(),
            &[(id, sub_range(&a, 0)), (id, sub_range(&a, 1))],
            &mut Vec::new(),
        );
    }
    assert!(uploads_to(&card, old).is_empty(), "nothing staged");
    let c = t.counters();
    assert_eq!(c.hook_uploads, before.hook_uploads, "no upload counted");
    assert_eq!(c.done_subs, before.done_subs);
    let mut subs = vec![0, 1, 2, 3];
    assert!(drop_unheld(&a.texture(), &mut subs));
    assert_eq!(subs, [2, 3], "the levels the image holds");
    assert!(!drop_unheld(&a.texture(), &mut vec![0, 1]));
    assert_eq!(a.reup_count.load(Relaxed), 0, "not a hot texture");
    assert!(
        !lock(&t.table).pending.contains_key(&id),
        "nothing is left to retry"
    );
    // The source was guarded again all the same (the next store faults).
    assert!(rearms_of(&card, id) >= 3);
    // A held level in the same mark is uploaded, the unheld one dropped.
    t.on_release_with(
        &rec(),
        &[(id, sub_range(&a, 0)), (id, sub_range(&a, 3))],
        &mut Vec::new(),
    );
    assert_eq!(uploads_to(&card, old), vec![vec![3]]);
}

#[test]
fn a_dropped_level_reaches_a_grow_through_the_title_bytes_or_the_window() {
    // A level dropped before any grow is read from the title by the grow's
    // own upload (its job is recorded after the hook call); a level dropped
    // while a grow is pending is in the window and uploaded to the new
    // image after the swap.
    let (t, card) = setup();
    let a = partial(&t, &card, 1, 2);
    let id = a.texture_id();
    // Before the grow: dropped, and nothing outstanding afterwards.
    t.on_release_with(&rec(), &[(id, sub_range(&a, 0))], &mut Vec::new());
    used(&t, &card, &a, 100);
    t.residency_step(BIG); // phase 1: the grow uploads 0 and 1 itself
    let grown: Vec<u32> = begins(&card).iter().map(|b| b.2).collect();
    assert_eq!(grown, vec![0]);
    // While pending: level 1 dirtied again, dropped from the old image.
    let old = image_of(&a);
    t.on_release_with(&rec(), &[(id, sub_range(&a, 1))], &mut Vec::new());
    assert!(uploads_to(&card, old).is_empty());
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG); // phase 2
    let new = image_of(&a);
    assert_ne!(new, old);
    t.on_release_with(&rec(), &[], &mut Vec::new());
    assert_eq!(
        uploads_to(&card, new),
        vec![vec![1]],
        "the window carried it; the level dropped before the grow is not repeated"
    );
}

#[test]
fn the_phase_twos_of_a_step_read_last_once_after_every_repoint() {
    // vk-residency-batch: `submitted()` takes the submitter's lock; a step
    // re-points every reached swap first, then reads `last` once, after all
    // of them, and every old image retires at that `last` (each a list
    // submitted during any of the re-points could have read).
    let (t, card) = setup();
    card.set_epoch(5);
    card.repoint_submits.store(true, Relaxed);
    let all: Vec<_> = (1..=3).map(|n| partial(&t, &card, n, 2)).collect();
    for a in &all {
        used(&t, &card, a, 100);
    }
    let olds: Vec<u64> = all.iter().map(|a| image_of(a)).collect();
    assert_eq!(t.residency_step(BIG).grows, 3);
    let before = card.log().len();
    *card.reached_to.lock().unwrap() = e(10);
    assert_eq!(t.residency_step(BIG).finished, 3);
    let log = card.log()[before..].to_vec();
    let repoints: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op, Op::Repoint { .. }))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(repoints.len(), 3);
    let reads: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, op)| **op == Op::Submitted)
        .map(|(i, _)| i)
        .collect();
    // One read for the three phase 2s, after the last re-point (the step's
    // other reads, if any, come after it too).
    assert!(!reads.is_empty());
    assert!(reads[0] > *repoints.last().unwrap(), "{log:?}");
    // Three re-points moved the epoch 5 -> 8: every old image retires at
    // e(8), none at an epoch read before a re-point.
    let got = card.retired_images.lock().unwrap().clone();
    for old in olds {
        assert!(got.contains(&(old, e(8))), "{old}: {got:?}");
    }
    for a in &all {
        assert_eq!(a.first_level(), 0);
    }
    assert_eq!(t.counters().swaps_finished, 3);
    assert_eq!(card.violations.load(Relaxed), 0);
}
