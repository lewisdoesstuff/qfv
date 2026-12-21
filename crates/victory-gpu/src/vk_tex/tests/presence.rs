//! WP-M17: residency able to go live: the tests, written before the step's
//! presence half (victory-notes/vk/wp-m17-residency-live-2026-12-02.md and
//! vk-lead's conditions a-c). Through the [`TexCard`] seam against the fake
//! card of the parent module, whose engine queues what
//! `Engine::presence_changed` finds exactly as xmem's hooks feed the real one,
//! and whose page table is a script: [`title`] says which levels the title has
//! mapped, as the page table would.
//!
//! Textures are four 256x256 RGBA8 levels (the fake's level sizes: 262144,
//! 65536, 16384 and 4096 bytes; no mip tail, so level 3 stands in for one).
//! Presence is on in every test but the ones that say it is off.

use super::*;
use crate::vk_tex::presence::SHRINK_FRAMES;
use crate::vk_tex::{StepBudget, StepReport};

const MIPS: u16 = 4;
/// Bytes of the levels `first..` in the fake's sizes.
const BYTES: [u64; 4] = [262_144, 65_536, 16_384, 4_096];

#[allow(dead_code)]
fn bytes_from(first: usize) -> u64 {
    BYTES[first..].iter().sum()
}

const BIG: StepBudget = StepBudget {
    max_items: 1000,
    max_time: Duration::from_secs(60),
    max_grow_bytes: u64::MAX,
};

fn items(n: usize) -> StepBudget {
    StepBudget {
        max_items: n,
        ..BIG
    }
}

fn presence_setup() -> (Arc<Textures>, Arc<FakeCard>) {
    let (t, card) = setup();
    t.set_presence(true);
    (t, card)
}

/// Marks which levels the title has mapped at texture `n`'s address.
fn script(card: &FakeCard, n: u64, levels: [bool; 4]) {
    card.scripted
        .lock()
        .unwrap()
        .insert(addr(n), levels.to_vec());
}

/// A texture of `MIPS` levels made while the title has mapped `levels`.
fn made(t: &Textures, card: &FakeCard, n: u64, levels: [bool; 4]) -> Arc<VkTexture> {
    script(card, n, levels);
    t.get_or_create(key(n), &plain(256, 256, RGBA8, MIPS), addr(n))
        .expect("create")
}

/// The title maps or unmaps level `level` of texture `vk` (its address `n`):
/// the page table's answer changes, and xmem's hook tells the engine.
fn title(card: &FakeCard, vk: &VkTexture, n: u64, level: usize, mapped: bool) {
    {
        let mut s = card.scripted.lock().unwrap();
        s.entry(addr(n)).or_insert_with(|| vec![true; 4])[level] = mapped;
    }
    card.engine.presence_changed(sub_range(vk, level));
}

fn set_frame(card: &FakeCard, frame: u32) {
    card.frame.store(frame, Relaxed);
}

fn image_of(a: &VkTexture) -> u64 {
    a.texture().image.as_raw()
}

fn begins(card: &FakeCard) -> Vec<(TextureId, u32, u32)> {
    card.log()
        .into_iter()
        .filter_map(|op| match op {
            Op::Begin { id, from, to, .. } => Some((id, from, to)),
            _ => None,
        })
        .collect()
}

/// Lets every started copy be reached and runs a step: phase 2 for all.
fn finish_all(t: &Textures, card: &FakeCard) {
    *card.reached_to.lock().unwrap() = e(10);
    t.residency_step(BIG);
}

// ---- create at the present run ----

#[test]
fn a_texture_is_made_at_the_unbroken_present_run() {
    // (what the title has mapped, the level the image is made at)
    let cases: [([bool; 4], u32); 6] = [
        ([true, true, true, true], 0),
        ([false, true, true, true], 1),
        ([false, false, true, true], 2),
        ([true, false, true, true], 2), // a hole breaks the run
        ([true, true, true, false], 3), // the tail is not whole: tail only
        ([false; 4], 3),                // nothing mapped: the tail only
    ];
    for (n, (levels, first)) in cases.into_iter().enumerate() {
        let (t, card) = presence_setup();
        let a = made(&t, &card, 1, levels);
        assert_eq!(a.first_level(), first, "{levels:?}");
        assert_ne!(image_of(&a), 0);
        let held = card.policy.resident(a.texture_id()).expect("tracked");
        assert_eq!(
            held.first_level, first,
            "the policy says what it holds ({n})"
        );
        // The policy knows what the title has: the same run.
        assert_eq!(
            card.policy.target(a.texture_id()),
            Some(first),
            "{levels:?}"
        );
    }
}

#[test]
fn with_presence_off_a_texture_holds_every_level_whatever_the_title_mapped() {
    let (t, card) = setup(); // presence not switched on
    let a = made(&t, &card, 1, [false; 4]);
    assert_eq!(a.first_level(), 0);
    assert_eq!(card.presence_calls.load(Relaxed), 0, "nobody asked");
    // Maps and unmaps queue nothing and the step does nothing.
    title(&card, &a, 1, 0, false);
    assert!(card.engine.take_presence_changed().is_empty());
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(t.presence_waiting(), (0, 0));
}

#[test]
fn class_a_and_c_textures_are_never_shrunk_by_presence() {
    let (t, card) = presence_setup();
    // No script: the card reports every level present (class A and C bytes
    // are the title's own), whatever happens at their addresses.
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, MIPS), addr(1))
        .expect("create");
    assert_eq!(a.first_level(), 0);
    for level in 0..4 {
        card.engine.presence_changed(sub_range(&a, level));
    }
    for frame in [10, 100, 1000] {
        set_frame(&card, frame);
        assert_eq!(
            t.residency_step(BIG),
            StepReport::default(),
            "frame {frame}"
        );
    }
    assert_eq!(t.presence_waiting(), (0, 0));
    assert_eq!(a.first_level(), 0);
    assert_eq!(t.counters().presence_shrinks_started, 0);
    // A render target is not followed at all: `presence` says `None` (it has
    // no source to map), whatever the script.
    let mut d = plain(256, 256, RGBA8, MIPS);
    d.flags = RENDER_TARGET;
    script(&card, 2, [false; 4]);
    let rt = t.get_or_create(key(2), &d, addr(2)).expect("create");
    assert_eq!(card.presence(&rt.texture().desc), None);
    set_frame(&card, 5000);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(rt.first_level(), 0);
    assert_eq!(t.presence_waiting(), (0, 0));
}

// ---- a map of finer pages: grow, at once ----

#[test]
fn a_map_of_finer_pages_is_a_grow_on_the_next_step_with_no_stamp_gate() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [false, false, true, true]);
    assert_eq!(a.first_level(), 2);
    // The title has mapped level 1: no use, no stamp from anyone else.
    set_frame(&card, 77);
    title(&card, &a, 1, 1, true);
    let r = t.residency_step(BIG);
    assert_eq!(
        r,
        StepReport {
            grows: 1,
            ..Default::default()
        }
    );
    assert_eq!(begins(&card), vec![(a.texture_id(), 2, 1)]);
    // The map stamped it: a pressure shrink would find it young.
    assert_eq!(
        card.policy
            .resident(a.texture_id())
            .unwrap()
            .last_used_frame,
        77
    );
    // Phase 2 as any grow's; the policy follows.
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 1);
    assert_eq!(card.policy.resident(a.texture_id()).unwrap().first_level, 1);
    // More pages: level 0.
    title(&card, &a, 1, 0, true);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(begins(&card).last().copied(), Some((a.texture_id(), 1, 0)));
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 0);
    // Nothing more, however often it runs.
    assert_eq!(t.residency_step(BIG), StepReport::default());
    let c = t.counters();
    assert_eq!((c.presence_grows_queued, c.swaps_grown), (2, 2));
    invariant(&c);
}

#[test]
fn a_map_that_comes_right_after_the_create_grows_on_the_next_step() {
    // vk-lead's (c). The map is queued by the engine (it watches the texture
    // from the create on) ...
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [false, false, true, true]);
    title(&card, &a, 1, 1, true);
    title(&card, &a, 1, 0, true);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(begins(&card), vec![(a.texture_id(), 2, 0)]);

    // ... and one that landed between the page-table read at create and the
    // engine's watch has no event at all: the one check every new texture gets
    // finds it.
    let (t, card) = presence_setup();
    let b = made(&t, &card, 2, [false, false, true, true]);
    script(&card, 2, [true; 4]); // no `presence_changed`
    assert!(card.engine.take_presence_changed().is_empty());
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(begins(&card), vec![(b.texture_id(), 2, 0)]);
}

#[test]
fn a_texture_the_pressure_shrank_does_not_grow_because_its_pages_were_looked_at_again() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    // Pressure took level 0 (cold), the title still has everything mapped.
    card.policy.stamp(&[a.texture_id()], 1);
    card.policy.stamp(&[TextureId(999)], 1000);
    card.pressure.store(BYTES[0], Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 1);
    card.pressure.store(0, Relaxed);
    // An event for the texture with nothing new mapped: no grow (a use grows
    // it back, through the stamp gate).
    title(&card, &a, 1, 3, true);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(a.first_level(), 1);
    assert_eq!(t.presence_waiting(), (0, 0));
    // The title unmaps level 0 (what the image no longer holds anyway) ...
    title(&card, &a, 1, 0, false);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(
        t.presence_waiting(),
        (0, 0),
        "nothing to shrink: level 0 is not held"
    );
    // ... and maps it again: a level newly present is the title asking.
    title(&card, &a, 1, 0, true);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(begins(&card).last().copied(), Some((a.texture_id(), 1, 0)));
}

// ---- an unmap: a shrink after N frames, with no pressure ----

#[test]
fn an_unmap_shrinks_only_after_the_hysteresis_and_needs_no_pressure() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    assert_eq!(card.pressure.load(Relaxed), 0);
    set_frame(&card, 1000);
    title(&card, &a, 1, 0, false);
    // The step sees it, starts the wait, shrinks nothing.
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(t.presence_waiting(), (0, 1));
    for frame in [1001, 1000 + SHRINK_FRAMES - 1] {
        set_frame(&card, frame);
        assert_eq!(
            t.residency_step(BIG),
            StepReport::default(),
            "frame {frame}"
        );
    }
    assert!(begins(&card).is_empty());
    // N frames after it was seen: the shrink.
    set_frame(&card, 1000 + SHRINK_FRAMES);
    let r = t.residency_step(BIG);
    assert_eq!(
        r,
        StepReport {
            shrinks: 1,
            ..Default::default()
        }
    );
    assert_eq!(begins(&card), vec![(a.texture_id(), 0, 1)]);
    assert_eq!(t.presence_waiting(), (0, 0));
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 1);
    let c = t.counters();
    assert_eq!(
        (
            c.presence_shrinks_started,
            c.presence_shrinks_cancelled,
            c.swaps_shrunk
        ),
        (1, 0, 1)
    );
    // Nothing more.
    set_frame(&card, 5000);
    assert_eq!(t.residency_step(BIG), StepReport::default());
}

#[test]
fn a_remap_before_the_hysteresis_cancels_the_shrink_and_counts() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    // The streamer churns: five unmap/remap pairs a few frames apart.
    for cycle in 0..5u32 {
        let at = 100 + cycle * 10;
        set_frame(&card, at);
        title(&card, &a, 1, 0, false);
        t.residency_step(BIG);
        assert_eq!(t.presence_waiting().1, 1);
        set_frame(&card, at + 5);
        title(&card, &a, 1, 0, true);
        t.residency_step(BIG);
        assert_eq!(t.presence_waiting().1, 0, "cycle {cycle}");
    }
    assert_eq!(t.counters().presence_shrinks_cancelled, 5);
    // Long after: still nothing, the texture never left level 0.
    set_frame(&card, 10_000);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert!(begins(&card).is_empty());
    assert_eq!(a.first_level(), 0);
    assert_eq!(t.counters().presence_shrinks_started, 0);
}

#[test]
fn a_second_unmap_does_not_restart_the_wait_and_waits_its_own_time() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    set_frame(&card, 100);
    title(&card, &a, 1, 0, false);
    t.residency_step(BIG);
    // Level 1 goes 30 frames later: it has not stayed unmapped for N yet.
    set_frame(&card, 130);
    title(&card, &a, 1, 1, false);
    t.residency_step(BIG);
    // N after the first: level 0 only.
    set_frame(&card, 100 + SHRINK_FRAMES);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card), vec![(a.texture_id(), 0, 1)]);
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 1);
    // Level 1 starts its own wait once the first shrink is done.
    set_frame(&card, 100 + SHRINK_FRAMES + 1);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(t.presence_waiting().1, 1);
    set_frame(&card, 100 + 2 * SHRINK_FRAMES + 1);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card).last().copied(), Some((a.texture_id(), 1, 2)));
}

#[test]
fn some_of_the_unmapped_levels_coming_back_lowers_the_shrink() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    set_frame(&card, 100);
    title(&card, &a, 1, 0, false);
    title(&card, &a, 1, 1, false);
    t.residency_step(BIG); // target 2
    set_frame(&card, 110);
    title(&card, &a, 1, 1, true); // level 1 is back: only level 0 is gone
    t.residency_step(BIG);
    set_frame(&card, 100 + SHRINK_FRAMES);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card), vec![(a.texture_id(), 0, 1)]);
}

#[test]
fn a_released_texture_leaves_no_presence_work_behind() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    title(&card, &a, 1, 0, false);
    t.residency_step(BIG);
    assert_eq!(t.presence_waiting().1, 1);
    drop(a);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(t.presence_waiting(), (0, 0));
    set_frame(&card, 5000);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    invariant(&t.counters());
}

// ---- a burst of maps: the caps and the backlog ----

fn streaming_in(t: &Textures, card: &FakeCard, n: u64) -> Vec<Arc<VkTexture>> {
    let all: Vec<_> = (1..=n)
        .map(|i| made(t, card, i, [false, false, true, true]))
        .collect();
    for (i, a) in all.iter().enumerate() {
        title(card, a, i as u64 + 1, 1, true);
        title(card, a, i as u64 + 1, 0, true);
    }
    all
}

#[test]
fn a_burst_of_500_maps_grows_capped_per_step_and_counts_the_backlog() {
    let (t, card) = presence_setup();
    let all = streaming_in(&t, &card, 500);
    let mut steps = 0;
    let mut total = 0;
    while t.presence_waiting().0 > 0 || steps == 0 {
        let r = t.residency_step(items(4));
        assert!(r.grows <= 4, "{r:?}");
        total += r.grows;
        // The copies are reached, so phase 2s do not hold the cap.
        *card.reached_to.lock().unwrap() = e(10);
        steps += 1;
        assert!(steps < 1000, "never drains");
    }
    assert_eq!(total, 500);
    assert!(steps >= 125, "four a step: {steps}");
    t.residency_step(BIG);
    assert!(all.iter().all(|a| a.first_level() == 0));
    let c = t.counters();
    assert_eq!(c.presence_grows_queued, 500);
    assert_eq!(c.presence_backlog_max, 496, "after the first step: 500 - 4");
    assert!(c.presence_backlog_steps >= 124, "{c:?}");
    invariant(&c);
}

#[test]
fn the_byte_cap_holds_back_grows_but_the_first_always_runs() {
    let (t, card) = presence_setup();
    let _all = streaming_in(&t, &card, 5);
    // A grow from level 2 to 0 adds 327680 bytes. Two fit under 700000, a
    // third would not.
    let cap = |b: u64| StepBudget {
        max_grow_bytes: b,
        ..BIG
    };
    assert_eq!(t.residency_step(cap(700_000)).grows, 2);
    assert_eq!(t.presence_waiting().0, 3);
    // A cap under one grow still lets one through.
    assert_eq!(t.residency_step(cap(1)).grows, 1);
    assert_eq!(t.residency_step(cap(1)).grows, 1);
    assert_eq!(t.residency_step(cap(1)).grows, 1);
    assert_eq!(t.presence_waiting().0, 0);
    assert_eq!(t.residency_step(cap(1)).grows, 0);
}

#[test]
fn the_backlog_is_logged_at_most_once_a_second() {
    let (t, card) = presence_setup();
    let _all = streaming_in(&t, &card, 8);
    assert_eq!(t.backlog_logged_ms.load(Relaxed), 0);
    t.residency_step(items(1)); // 7 waiting
    let first = t.backlog_logged_ms.load(Relaxed);
    assert_eq!(
        first,
        card.clock_ms.load(Relaxed),
        "the first one is logged"
    );
    // Within a second: not again.
    card.clock_ms.fetch_add(999, Relaxed);
    t.residency_step(items(1)); // 6 waiting
    assert_eq!(t.backlog_logged_ms.load(Relaxed), first);
    // A second on: logged.
    card.clock_ms.fetch_add(1, Relaxed);
    t.residency_step(items(1)); // 5 waiting
    assert_eq!(t.backlog_logged_ms.load(Relaxed), first + 1000);
    t.residency_step(items(1)); // 4 waiting, the same instant
    assert_eq!(t.backlog_logged_ms.load(Relaxed), first + 1000);
    // Drain it; with nothing waiting nothing is logged, however late.
    t.residency_step(BIG);
    assert_eq!(t.presence_waiting().0, 0);
    card.clock_ms.fetch_add(5000, Relaxed);
    t.residency_step(BIG);
    assert_eq!(t.backlog_logged_ms.load(Relaxed), first + 1000);
    // vk-residency-opt: the two lines logged read their counters directly;
    // neither asked the card for its source counters (a walk of the whole
    // guard table on the real card, ~6 ms in WPR 1763).
    assert_eq!(card.source_counter_calls.load(Relaxed), 0);
    // `counters()` itself still does.
    t.counters();
    assert_eq!(card.source_counter_calls.load(Relaxed), 1);
}

#[test]
fn the_recompute_is_time_capped_and_the_rest_waits() {
    let (t, card) = presence_setup();
    let _all = streaming_in(&t, &card, 3);
    let zero = StepBudget {
        max_time: Duration::ZERO,
        ..BIG
    };
    // Three textures to look at (each created once and mapped, deduped). The
    // first of a call always runs; the others wait for the next call.
    assert_eq!(
        t.presence_recompute_len(),
        3,
        "each new texture's one check"
    );
    t.residency_step(zero);
    assert_eq!(t.counters().presence_recomputed, 1);
    assert_eq!(t.presence_recompute_len(), 2);
    t.residency_step(zero);
    t.residency_step(zero);
    assert_eq!(t.counters().presence_recomputed, 3);
    assert_eq!(t.presence_recompute_len(), 0);
    assert_eq!(t.counters().presence_grows_queued, 3);
}

// ---- the grow while a swap is in flight ----

#[test]
fn a_map_while_a_grow_is_in_flight_is_a_second_grow_after_the_first() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [false, false, true, true]);
    title(&card, &a, 1, 1, true);
    assert_eq!(t.residency_step(BIG).grows, 1); // 2 -> 1
    // Level 0 comes while the copy is in flight.
    title(&card, &a, 1, 0, true);
    assert_eq!(
        t.residency_step(BIG),
        StepReport::default(),
        "one swap per texture"
    );
    assert_eq!(t.presence_waiting().0, 1, "kept, not dropped");
    // The copy lands: phase 2, and the second grow in the same call.
    *card.reached_to.lock().unwrap() = e(10);
    let r = t.residency_step(BIG);
    assert_eq!((r.finished, r.grows), (1, 1), "{r:?}");
    assert_eq!(
        begins(&card),
        vec![(a.texture_id(), 2, 1), (a.texture_id(), 1, 0)]
    );
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 0);
}

#[test]
fn a_unmap_while_a_grow_is_in_flight_is_seen_once_it_lands() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [false, false, true, true]);
    set_frame(&card, 100);
    title(&card, &a, 1, 1, true);
    title(&card, &a, 1, 0, true);
    assert_eq!(t.residency_step(BIG).grows, 1); // 2 -> 0
    // Level 0 goes again before the copy lands.
    title(&card, &a, 1, 0, false);
    t.residency_step(BIG);
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 0);
    // After the swap the step compares the title with the image it has now.
    set_frame(&card, 101);
    t.residency_step(BIG);
    set_frame(&card, 101 + SHRINK_FRAMES);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card).last().copied(), Some((a.texture_id(), 0, 1)));
}

// ---- the budget feed: watermarks, hysteresis, headroom ----

const BUDGET: u64 = 10_000_000; // low line 8_500_000, high line 9_200_000

fn with_feed(card: &FakeCard, usage: u64) {
    card.budget_bytes.store(BUDGET, Relaxed);
    card.usage_bytes.store(usage, Relaxed);
    card.use_feed.store(true, Relaxed);
}

/// Time moves a read's interval on; the usage is what the driver reports then.
fn next_reading(card: &FakeCard, usage: u64) {
    card.usage_bytes.store(usage, Relaxed);
    card.clock_ms
        .fetch_add(crate::vk_tex::feed::MIN_INTERVAL_MS, Relaxed);
}

#[test]
fn the_budget_is_read_at_most_every_250_ms() {
    let (_t, card) = presence_setup();
    with_feed(&card, 1_000_000);
    let t0 = card.clock_ms.load(Relaxed);
    let reads = || card.feed_reads.load(Relaxed);
    for dt in [0, 1, 100, 249] {
        card.clock_ms.store(t0 + dt, Relaxed);
        let _ = card.pressure();
        let _ = card.grow_room();
        let _ = card.reading();
    }
    assert_eq!(reads(), 1);
    card.clock_ms.store(t0 + 250, Relaxed);
    let _ = card.pressure();
    assert_eq!(reads(), 2);
    let _ = card.grow_room();
    assert_eq!(reads(), 2);
}

#[test]
fn under_the_high_line_nothing_shrinks_and_above_it_the_coldest_goes() {
    let (t, card) = presence_setup();
    let all: Vec<_> = (1..=4).map(|n| made(&t, &card, n, [true; 4])).collect();
    // Stamps: texture 1 the oldest. A later one moves the policy's clock on.
    for (i, a) in all.iter().enumerate() {
        card.policy.stamp(&[a.texture_id()], 10 + i as u32);
    }
    card.policy.stamp(&[TextureId(999)], 10_000);
    // Between the lines: no pressure.
    with_feed(&card, 9_000_000);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    let c = t.counters();
    assert_eq!(
        (c.budget_bytes, c.usage_bytes, c.pressure_bytes),
        (BUDGET, 9_000_000, 0)
    );
    assert_eq!(c.steps_under_pressure, 0);
    // Over the high line: free down to the low line (84% of budget), the oldest first.
    next_reading(&card, 9_300_000); // 900_000 over the low line
    let r = t.residency_step(BIG);
    assert!(r.shrinks >= 1, "{r:?}");
    let c = t.counters();
    assert_eq!((c.pressure_bytes, c.steps_under_pressure), (900_000, 1));
    assert_eq!(
        begins(&card)[0].0,
        all[0].texture_id(),
        "the oldest stamp first"
    );
    // Level 0 of each is 262144 bytes: 800_000 takes four levels of whoever
    // is coldest, texture 1 first (levels 0, 1, 2 are 344064 bytes there).
    let first_texture: Vec<_> = begins(&card)
        .into_iter()
        .filter(|b| b.0 == all[0].texture_id())
        .collect();
    assert_eq!(
        first_texture.len(),
        1,
        "one swap a texture, to the coarsest level named"
    );
}

#[test]
fn a_sawtooth_between_the_lines_neither_shrinks_nor_grows() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [false, false, true, true]);
    // The title wants level 0 and 1 (presence grow waiting), usage saws between
    // the low line (8.5 M) and the high line (9.2 M).
    with_feed(&card, 8_600_000);
    title(&card, &a, 1, 1, true);
    title(&card, &a, 1, 0, true);
    for i in 0..40u64 {
        next_reading(&card, if i % 2 == 0 { 9_100_000 } else { 8_600_000 });
        let r = t.residency_step(BIG);
        assert_eq!(r, StepReport::default(), "step {i}");
    }
    assert!(begins(&card).is_empty());
    assert_eq!(a.first_level(), 2);
    let c = t.counters();
    assert!(c.grows_deferred_headroom >= 40, "{c:?}");
    assert_eq!(t.presence_waiting().0, 1, "the grow waits, it is not lost");
    // Below the low line there is room: it goes.
    next_reading(&card, 8_000_000);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(begins(&card), vec![(a.texture_id(), 2, 0)]);
}

#[test]
fn a_sawtooth_across_the_high_line_shrinks_once_and_never_grows_it_back_at_once() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [true; 4]);
    card.policy.stamp(&[a.texture_id()], 10);
    card.policy.stamp(&[TextureId(999)], 10_000); // `a` is cold
    with_feed(&card, 8_000_000);
    t.residency_step(BIG);
    // Over the high line: the texture is shrunk (one level or more).
    next_reading(&card, 9_300_000);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    let shrunk_to = begins(&card)[0].2;
    finish_all(&t, &card);
    assert_eq!(a.first_level(), shrunk_to);
    // The title uses it again, every step, while usage saws 9.3 M <-> 8.9 M
    // (the shrunk bytes are not out of the reading yet, then are back above
    // the low line): never a grow, and no second shrink of the same bytes.
    for i in 0..30u32 {
        let usage = if i % 2 == 0 { 8_900_000 } else { 9_300_000 };
        next_reading(&card, usage);
        card.policy.stamp(&[a.texture_id()], 20_000 + i);
        card.policy.stamp(&[TextureId(999)], 20_000 + i);
        t.note_use(&a);
        let r = t.residency_step(BIG);
        assert_eq!(r.grows, 0, "step {i}: no room above the low line");
    }
    assert_eq!(t.counters().swaps_grown, 0);
    assert!(t.counters().grows_deferred_headroom > 0);
    // Usage falls under the low line: it grows back, once.
    next_reading(&card, 7_000_000);
    card.policy.stamp(&[a.texture_id()], 30_000);
    t.note_use(&a);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(t.counters().swaps_grown, 1);
}

#[test]
fn a_shrink_finished_a_moment_ago_still_covers_the_pressure() {
    let (t, card) = presence_setup();
    let all: Vec<_> = (1..=3).map(|n| made(&t, &card, n, [true; 4])).collect();
    for (i, a) in all.iter().enumerate() {
        card.policy.stamp(&[a.texture_id()], 10 + i as u32);
    }
    card.policy.stamp(&[TextureId(999)], 10_000);
    // 800_000 over the low line: the coldest give 950_272 bytes (texture 1's
    // three finest levels, texture 2's, texture 3's level 0), the swaps end.
    with_feed(&card, 9_300_000);
    let r = t.residency_step(BIG);
    assert_eq!(r.shrinks, 3, "{r:?}");
    finish_all(&t, &card);
    assert_eq!(begins(&card).len(), 3);
    // The driver has not shown the freed bytes yet (the same figures; the
    // retire is after `last`): a fresh reading, a moment later, finds the
    // pressure covered and starts nothing.
    card.clock_ms.fetch_add(300, Relaxed);
    card.policy.stamp(&[TextureId(999)], 20_000);
    assert_eq!(t.residency_step(BIG).shrinks, 0);
    assert_eq!(begins(&card).len(), 3);
    assert!(card.feed_reads.load(Relaxed) >= 2, "it did read again");
    // A second after the shrinks the ledger has let go of them: the figures
    // still say 800_000 over, so what is left to give (texture 3's levels 1
    // and 2) is asked for.
    card.clock_ms.fetch_add(1_000, Relaxed);
    let r = t.residency_step(BIG);
    assert_eq!(r.shrinks, 1, "{r:?}");
    assert_eq!(begins(&card).last().map(|b| b.0), Some(all[2].texture_id()));
}

#[test]
fn the_budget_counters_follow_the_reading() {
    let (t, card) = presence_setup();
    with_feed(&card, 9_400_000);
    t.residency_step(BIG);
    let c = t.counters();
    assert_eq!(c.budget_bytes, BUDGET);
    assert_eq!(c.usage_bytes, 9_400_000);
    assert_eq!(c.pressure_bytes, 1_000_000);
    assert_eq!(c.steps_under_pressure, 1);
    next_reading(&card, 1_000_000);
    t.residency_step(BIG);
    let c = t.counters();
    assert_eq!(
        (c.usage_bytes, c.pressure_bytes, c.steps_under_pressure),
        (1_000_000, 0, 1)
    );
}

#[test]
fn a_grow_deferred_for_headroom_waits_and_goes_when_room_returns() {
    let (t, card) = presence_setup();
    let a = made(&t, &card, 1, [false, false, true, true]);
    title(&card, &a, 1, 1, true);
    title(&card, &a, 1, 0, true);
    // Level 0 and 1 add 327680 bytes: room for less.
    card.room.store(100_000, Relaxed);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(t.counters().grows_deferred_headroom, 1);
    assert_eq!(t.presence_waiting().0, 1);
    card.room.store(327_679, Relaxed);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    card.room.store(327_680, Relaxed);
    assert_eq!(t.residency_step(BIG).grows, 1);
    assert_eq!(t.presence_waiting().0, 0);
}

#[test]
fn room_is_spent_by_the_grows_of_one_call() {
    let (t, card) = presence_setup();
    let _all = streaming_in(&t, &card, 3);
    // Room for two of the three (327680 bytes each).
    card.room.store(2 * 327_680 + 10, Relaxed);
    assert_eq!(t.residency_step(BIG).grows, 2);
    assert_eq!(t.presence_waiting().0, 1);
}

#[test]
fn a_use_grow_obeys_the_room_too() {
    // The use-driven grow (the recorder's candidate) is a grow like the
    // presence one: it needs room under the low line.
    let (t, card) = presence_setup();
    card.create_first.store(2, Relaxed);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, MIPS), addr(1))
        .expect("create");
    card.create_first.store(0, Relaxed);
    card.policy.stamp(&[a.texture_id()], 100);
    t.note_use(&a);
    card.room.store(0, Relaxed);
    assert_eq!(t.residency_step(BIG), StepReport::default());
    assert_eq!(t.grow_candidates(), 1, "still a candidate");
    assert_eq!(t.counters().grows_deferred_headroom, 1);
    card.room.store(u64::MAX, Relaxed);
    assert_eq!(t.residency_step(BIG).grows, 1);
}

// ---- the use stamps ----

#[test]
fn note_use_stamps_the_policy_and_pressure_eviction_picks_the_oldest_stamp() {
    let (t, card) = presence_setup();
    let all: Vec<_> = (1..=3).map(|n| made(&t, &card, n, [true; 4])).collect();
    let (a, b, c) = (&all[0], &all[1], &all[2]);
    // The recorder's and the descriptor writer's calls: lock-free stamps.
    t.note_use_id(a.texture_id(), 10);
    t.note_use_id(b.texture_id(), 50);
    t.note_use_id(c.texture_id(), 30);
    t.note_use_id(TextureId(4242), 500); // a use that moves the clock on
    assert_eq!(
        card.policy
            .resident(a.texture_id())
            .unwrap()
            .last_used_frame,
        10
    );
    assert_eq!(
        card.policy
            .resident(b.texture_id())
            .unwrap()
            .last_used_frame,
        50
    );
    assert_eq!(card.policy.clock(), 500);
    // Pressure for one level: the oldest stamp gives it.
    card.pressure.store(BYTES[0], Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card), vec![(a.texture_id(), 0, 1)]);
    // Pressure for all of them in one call: oldest stamp first, a (10), then
    // c (30), then b (50).
    let (t, card) = presence_setup();
    let all: Vec<_> = (1..=3).map(|n| made(&t, &card, n, [true; 4])).collect();
    let (a, b, c) = (&all[0], &all[1], &all[2]);
    t.note_use_id(a.texture_id(), 10);
    t.note_use_id(b.texture_id(), 50);
    t.note_use_id(c.texture_id(), 30);
    t.note_use_id(TextureId(4242), 500);
    card.pressure.store(u64::MAX / 2, Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 3);
    let who: Vec<TextureId> = begins(&card).iter().map(|b| b.0).collect();
    assert_eq!(who, vec![a.texture_id(), c.texture_id(), b.texture_id()]);
}

#[test]
fn a_big_texture_goes_before_a_small_older_one_and_gets_one_shrink() {
    // A stamp is "last named", so a slot written once and sampled ever since
    // looks old: the shrink that frees more comes first, age breaks ties.
    let (t, card) = presence_setup();
    let big = made(&t, &card, 1, [true; 4]); // 256x256: 344064 bytes above the tail
    let small = t
        .get_or_create(key(2), &plain(64, 64, RGBA8, MIPS), addr(2))
        .expect("create"); // 64x64: 21504
    t.note_use_id(small.texture_id(), 10);
    t.note_use_id(big.texture_id(), 50);
    t.note_use_id(TextureId(4242), 500);
    card.pressure.store(BYTES[0], Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 1);
    assert_eq!(begins(&card), vec![(big.texture_id(), 0, 1)]);
    finish_all(&t, &card);
    // More pressure than the big one has to give: both, big first, one swap
    // each (to the coarsest level named).
    let (t, card) = presence_setup();
    let big = made(&t, &card, 1, [true; 4]);
    let small = t
        .get_or_create(key(2), &plain(64, 64, RGBA8, MIPS), addr(2))
        .expect("create");
    t.note_use_id(small.texture_id(), 10);
    t.note_use_id(big.texture_id(), 50);
    t.note_use_id(TextureId(4242), 500);
    card.pressure.store(u64::MAX / 2, Relaxed);
    assert_eq!(t.residency_step(BIG).shrinks, 2);
    assert_eq!(
        begins(&card),
        vec![(big.texture_id(), 0, 3), (small.texture_id(), 0, 3)]
    );
}

#[test]
fn a_use_stamped_by_note_use_makes_a_candidate_fresh() {
    let (t, card) = presence_setup();
    card.create_first.store(2, Relaxed);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, MIPS), addr(1))
        .expect("create");
    card.create_first.store(0, Relaxed);
    // A use only through the lock-free stamp (no `policy.stamp`).
    t.note_use_id(a.texture_id(), 100);
    t.note_use(&a);
    assert_eq!(t.residency_step(BIG).grows, 1);
    // Before a card is attached a stamp is dropped, never a panic.
    let bare = Textures::new();
    bare.note_use_id(TextureId(1), 5);
}

/// vk-note-use-lockfree: the descriptor sync's path stamps a texture once an
/// 8-frame epoch (the epoch's first frame) in the policy's dense table, the
/// clock follows every frame, and a shrunk texture named that way joins the
/// grow set and grows back, as through `note_use_id`.
#[test]
fn note_use_epoch_id_stamps_once_an_epoch_and_feeds_the_grow_set() {
    let (t, card) = presence_setup();
    card.create_first.store(2, Relaxed);
    let a = t
        .get_or_create(key(1), &plain(256, 256, RGBA8, MIPS), addr(1))
        .expect("create");
    card.create_first.store(0, Relaxed);
    let b = made(&t, &card, 2, [true; 4]);
    assert!(crate::vk_tex::is_maybe_shrunk(a.texture_id()));
    for f in 96..104 {
        t.note_use_epoch_id(a.texture_id(), f);
        t.note_use_epoch_id(b.texture_id(), f);
    }
    assert_eq!(
        card.policy.last_uses(&[a.texture_id(), b.texture_id()]),
        vec![Some(96), Some(96)]
    );
    assert_eq!(card.policy.clock(), 103);
    // Only the shrunk one is a candidate (the full one fails `first_level`).
    assert_eq!(t.grow_candidates(), 1);
    assert_eq!(t.residency_step(BIG).grows, 1);
    finish_all(&t, &card);
    assert_eq!(a.first_level(), 0);
    // The next epoch stamps again.
    t.note_use_epoch_id(b.texture_id(), 104);
    assert_eq!(card.policy.last_uses(&[b.texture_id()]), vec![Some(104)]);
    // Before a card is attached: dropped, never a panic.
    Textures::new().note_use_epoch_id(TextureId(1), 5);
}

/// The shrunk filter is exact per id (the old 64K-bit one aliased ids 64Ki
/// apart) and a swap back to every level clears it. Ids far above what the
/// other tests make (the filter is process-wide).
#[test]
fn the_shrunk_filter_is_exact_per_id_and_clears() {
    use crate::vk_tex::{clear_shrunk, is_maybe_shrunk, mark_shrunk};
    let a = TextureId(3_000_001);
    let alias = TextureId(a.0 + (1 << 16));
    mark_shrunk(a);
    assert!(is_maybe_shrunk(a));
    assert!(!is_maybe_shrunk(alias), "no alias 64Ki ids apart");
    assert!(!is_maybe_shrunk(TextureId(a.0 + 1)));
    clear_shrunk(a);
    assert!(!is_maybe_shrunk(a));
    clear_shrunk(alias); // never set, chunk or not: fine
    clear_shrunk(TextureId(3_900_000));
    // Past the dense table: always "maybe" (the safe side).
    assert!(is_maybe_shrunk(TextureId(u32::MAX)));
}

// ---- the real backend (gpu_: through gpu-test.sh, one test at a time) ----
//
// Written for WP-M17, NOT RUN yet (the card was held by main's rung 1 jobs).
// A class B texture over the backend's own page table: the test registers a
// section home over a private address range, maps pool pages there as xmem's
// hooks do, and tells the engine (`presence_changed`). A fake `PageBytes`
// gives every page zeros (the first registration in the process wins).
// `VICTORY_VK_VVL=1` turns the validation layer on; the tests read its errors.

mod real {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::ptr::NonNull;
    use victory_mem::engine::PageBytes;
    use victory_mem::{ArenaId, Class, Home, Kind, PAGE, PhysPage, SectionId};

    struct ZeroPages(Mutex<BTreeMap<PhysPage, Box<[u8]>>>);

    impl PageBytes for ZeroPages {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
            let mut m = self.0.lock().unwrap();
            let ptrs: Vec<Option<NonNull<u8>>> = pages
                .iter()
                .map(|p| {
                    let b = m
                        .entry(*p)
                        .or_insert_with(|| vec![0u8; PAGE as usize].into_boxed_slice());
                    NonNull::new(b.as_mut_ptr())
                })
                .collect();
            f(&ptrs);
        }
    }

    /// A class B home over `[base, base + 64 MiB)` (once per range) and the
    /// page bytes.
    fn class_b_home(backend: &victory_vk::backend::Backend, base: u64) {
        backend
            .engine
            .set_page_bytes(Box::new(ZeroPages(Mutex::new(BTreeMap::new()))));
        let _ = backend.engine.edit_ranges(|t| {
            t.insert(
                Range::new(base, 64 << 20),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(0x5eed),
                    offset: 0,
                },
            )
        });
    }

    /// Where the title keeps this test's texture: one address a test, far apart.
    fn base(n: u64) -> u64 {
        0x10_0000_0000 + n * (64 << 20)
    }

    /// The 64 KiB pages (virtual addresses) of level `l`, all layers.
    fn level_pages(src: &tex::Source, mips: u32, l: u32) -> BTreeSet<u64> {
        let mut out = BTreeSet::new();
        for (i, &(off, len)) in src.subresources.iter().enumerate() {
            if i as u32 % mips == l && len > 0 {
                let (lo, hi) = (src.address + off, src.address + off + len);
                out.extend((lo / PAGE..hi.div_ceil(PAGE)).map(|p| p * PAGE));
            }
        }
        out
    }

    /// The title maps every page of level `l` (a CopyPageMappings), and its
    /// hook tells the engine.
    fn map_level(backend: &victory_vk::backend::Backend, src: &tex::Source, mips: u32, l: u32) {
        let pages = level_pages(src, mips, l);
        for &va in &pages {
            backend.engine.map(
                va,
                PhysPage {
                    section: SectionId(0x5eed),
                    page: (va / PAGE) as u32,
                },
            );
        }
        if let (Some(&lo), Some(&hi)) = (pages.first(), pages.last()) {
            backend
                .engine
                .presence_changed(Range::new(lo, hi + PAGE - lo));
        }
    }

    /// The title unmaps the pages only level `l` has (not the coarser levels').
    fn unmap_level(backend: &victory_vk::backend::Backend, src: &tex::Source, mips: u32, l: u32) {
        let mut pages = level_pages(src, mips, l);
        for coarser in l + 1..mips {
            for p in level_pages(src, mips, coarser) {
                pages.remove(&p);
            }
        }
        assert!(!pages.is_empty(), "level {l} has pages of its own");
        for &va in &pages {
            backend.engine.unmap(va);
        }
        if let (Some(&lo), Some(&hi)) = (pages.first(), pages.last()) {
            backend
                .engine
                .presence_changed(Range::new(lo, hi + PAGE - lo));
        }
    }

    /// Phase 1, the copy, phase 2: steps until nothing is in flight or waiting.
    fn settle(t: &Textures, backend: &victory_vk::backend::Backend, card: &BackendTexCard) {
        let h = backend.submit.handle();
        for _ in 0..50 {
            t.residency_step(BIG);
            let e = lock(&t.resid).pending.first().map(|p| p.e_copy);
            match e {
                Some(e) => {
                    assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
                    assert!(card.reached(e));
                }
                None if t.presence_waiting().0 == 0 => return,
                None => {}
            }
        }
        panic!("the swaps did not settle: {:?}", t.counters());
    }

    #[test]
    fn gpu_vk_tex_a_title_style_stream_grows_then_shrinks_a_class_b_texture() {
        use victory_vk::submit::QueueKind;
        let backend = real_backend();
        // The layer's messages since the last take are earlier tests' (the
        // gpu tests share a process): drop them, so the check at the end is
        // this test's own.
        let _ = victory_vk::device::take_messages();
        let b = base(1);
        class_b_home(backend, b);
        let t = Textures::new();
        let card = Arc::new(BackendTexCard::new(backend));
        t.attach(card.clone());
        t.set_presence(true);
        t.set_shrink_frames(5);
        card.set_frame(1_000);
        // 1024x1024 RGBA8, four levels: 64, 16, 4 and 1 pages of 64 KiB, each
        // level with pages of its own.
        let d = plain(1024, 1024, RGBA8, 4);
        let (td, _) = texture_desc(&d, b).expect("a desc");
        let src = td.source.clone().expect("a class B source");
        // The title has streamed in the coarse levels only.
        map_level(backend, &src, 4, 3);
        map_level(backend, &src, 4, 2);
        let vt = t.get_or_create(key(1), &d, b).expect("create");
        let id = vt.texture_id();
        let present = tex::presence(&backend.engine, &td).expect("followed");
        assert_eq!(present[..2], [false, false], "{present:?}");
        assert_eq!(vt.first_level(), tex::first_level_for(&td, &present));
        assert!(vt.first_level() >= 1, "not made whole");
        assert_eq!(
            card.policy().resident(id).unwrap().first_level,
            vt.first_level()
        );
        // The creation transition goes with a batch before any swap.
        let h = backend.submit.handle();
        h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
        // The title maps level 1 and level 0: the image grows to level 0.
        map_level(backend, &src, 4, 1);
        map_level(backend, &src, 4, 0);
        settle(&t, backend, &card);
        assert_eq!(vt.first_level(), 0);
        assert_eq!(card.policy().resident(id).unwrap().first_level, 0);
        let c = t.counters();
        assert_eq!((c.presence_grows_queued >= 1, c.swaps_failed), (true, 0));
        // It unmaps level 0: nothing for `shrink_frames` frames, then a shrink.
        unmap_level(backend, &src, 4, 0);
        card.set_frame(1_001);
        t.residency_step(BIG);
        assert_eq!(vt.first_level(), 0);
        card.set_frame(1_004);
        t.residency_step(BIG);
        assert_eq!(t.pending_swaps(), 0, "four frames is not five");
        card.set_frame(1_006);
        settle(&t, backend, &card);
        assert_eq!(vt.first_level(), 1);
        assert_eq!(t.counters().presence_shrinks_started, 1);
        // A remap inside the wait cancels: level 1 goes and comes back.
        unmap_level(backend, &src, 4, 1);
        card.set_frame(2_000);
        t.residency_step(BIG);
        map_level(backend, &src, 4, 1);
        card.set_frame(2_001);
        t.residency_step(BIG);
        card.set_frame(3_000);
        settle(&t, backend, &card);
        assert_eq!(vt.first_level(), 1);
        assert_eq!(t.counters().presence_shrinks_cancelled, 1);
        // The replaced images retire through the dead queue and the retire
        // queue; the layer reported no validation error.
        t.drain_dead();
        let t0 = std::time::Instant::now();
        while backend.submit.retire().pending() > 0 && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
        drop(vt);
        assert!(t.release(&key(1), || {}, || {}, || {}));
        invariant(&t.counters());
    }

    #[test]
    fn gpu_vk_tex_a_texture_with_only_its_tail_mapped_is_made_at_the_tail() {
        use victory_vk::submit::QueueKind;
        let backend = real_backend();
        // As above: earlier tests' validation messages are theirs.
        let _ = victory_vk::device::take_messages();
        let b = base(2);
        class_b_home(backend, b);
        let t = Textures::new();
        let card = Arc::new(BackendTexCard::new(backend));
        t.attach(card.clone());
        t.set_presence(true);
        let d = plain(1024, 1024, RGBA8, 4);
        let (td, _) = texture_desc(&d, b).expect("a desc");
        let src = td.source.clone().expect("a class B source");
        // Nothing mapped at all: the tail only.
        let vt = t.get_or_create(key(2), &d, b).expect("create");
        let tail = tex::first_level_for(&td, &[false; 4]);
        assert!(tail >= 1);
        assert_eq!(vt.first_level(), tail);
        assert_eq!(
            vt.texture().desc.mips,
            4,
            "the description is the whole texture's"
        );
        // The tail's pages mapped, nothing else: the same, and a step does
        // nothing (presence of the tail is what the image holds).
        for l in tail..4 {
            map_level(backend, &src, 4, l);
        }
        let h = backend.submit.handle();
        h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
        assert_eq!(t.residency_step(BIG).grows, 0);
        assert_eq!(vt.first_level(), tail);
        // A texture made after the tail was mapped is made at the tail too.
        let b2 = base(3);
        class_b_home(backend, b2);
        let (td2, _) = texture_desc(&d, b2).expect("a desc");
        let src2 = td2.source.clone().expect("a source");
        for l in tail..4 {
            map_level(backend, &src2, 4, l);
        }
        let vt2 = t.get_or_create(key(3), &d, b2).expect("create");
        assert_eq!(vt2.first_level(), tail);
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
        for (k, v) in [(2, vt), (3, vt2)] {
            drop(v);
            assert!(t.release(&key(k), || {}, || {}, || {}));
        }
        invariant(&t.counters());
    }
}
