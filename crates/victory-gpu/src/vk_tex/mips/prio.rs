//! H34 (12-16, 4K `city-drive`: "low-res road textures during fast
//! movement"): which complete changes the `vk-mips` worker takes first, the
//! superseded ones it drops, and how it waits for a round worth making.
//!
//! Run evidence on `3fdae8cf1` after `vk-mips-fin` (H33, [`super::fast`]):
//! `left_max=624` handles queued behind a round (FIFO, at most 128 a
//! round), `rounds=656-1199` a 10 s of only 7-17 jobs each, and
//! `run_item_n` on the transfer queue `117 -> 1206` a 10 s (one card item a
//! round; each also a job in the submitter's FIFO that the release's bind
//! drains wait for: `drains_by=bind` 14.5 -> 46-64 ms).
//!
//! - **Order** ([`order`]): when more handles wait than a round takes, the
//!   round takes them by tier, then the newest change first: (0) handles
//!   with no texture yet (their slots are null: black until shown), (1)
//!   handles whose texture a list used in the last [`HOT_FRAMES`] frames
//!   (the residency policy's use stamps, `ResidencyPolicy::last_uses`:
//!   what the camera sees now), (2) handles that waited [`AGE`] or more
//!   (oldest first: none waits for ever), (3) the rest. The others stay
//!   queued in their order. Within a round the order changes nothing (its
//!   jobs are shown together), and a handle's own changes stay in order (a
//!   handle has one job at a time, its front `Done`): only which handles go
//!   first changes, so every show is one the FIFO would have made, later
//!   or sooner.
//! - **Prune** ([`superseded`]): a handle the title moved its texture away
//!   from ([`super::succeed`]: its successor, of the same description)
//!   whose successor is live and asks for at least the levels of every
//!   change the handle still has to show. Those shows would only improve
//!   slots that still name the old handle, which the title re-points to the
//!   successor (`set_min_mip` right after the swap) and [`super::release`]
//!   hands to it: its queued changes are dropped (their store holds given
//!   back) before any image is made or upload begun. All of them or none: a
//!   change's item copies its kept levels from the image the one before it
//!   showed.
//! - **Coalesce** ([`wait_for`]): the worker no longer begins a round of a
//!   few jobs while the finisher is busy: with fewer than [`MIN_BATCH`]
//!   waiting it waits up to [`WINDOW`] for more while one round is being
//!   finished, and while the finisher's channel is full (a send would block
//!   there anyway) until it has room (at most [`FULL_MAX`]). With the
//!   finisher idle, or enough waiting, a round goes at once, as before.
//!
//! `VICTORY_VK_MIPS_PRIO=0`: FIFO, nothing pruned, no waits (H33). Figures
//! on the `mips promotion latency` line: `pruned` (changes dropped),
//! `pruned_handles`, `prio_reordered` (jobs taken ahead of their FIFO
//! place), `coalesced_waits` and `coalesce_ms`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// `VICTORY_VK_MIPS_PRIO` (on; `=0`: H33's FIFO rounds).
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_PRIO", on)
}

/// A texture used within this many frames is on screen now (the use stamps
/// are throttled to one per 8-frame epoch: `vk_tex::USE_EPOCH_SHIFT`).
pub(super) const HOT_FRAMES: u32 = 16;
/// A change complete this long ago goes ahead of the cold ones.
pub(super) const AGE: Duration = Duration::from_millis(400);
/// A round of fewer jobs waits for more while the finisher is busy.
pub(super) const MIN_BATCH: usize = 32;
/// How long it waits for them while one round is being finished.
pub(super) const WINDOW: Duration = Duration::from_millis(4);
/// How long it waits for room while the finisher's channel is full.
pub(super) const FULL_MAX: Duration = Duration::from_millis(100);

static PRUNED: AtomicU64 = AtomicU64::new(0);
static PRUNED_HANDLES: AtomicU64 = AtomicU64::new(0);
static REORDERED: AtomicU64 = AtomicU64::new(0);
static COALESCED: AtomicU64 = AtomicU64::new(0);
static COALESCE_US: AtomicU64 = AtomicU64::new(0);
/// H35a: of the waits, those that waited (also) for the finisher's room
/// with its channel full (where a send would have blocked anyway), and
/// their time; the rest waited only the [`WINDOW`] for a fuller round.
static COALESCED_FULL: AtomicU64 = AtomicU64::new(0);
static COALESCE_FULL_US: AtomicU64 = AtomicU64::new(0);
/// H35a, why `pruned` stays 0: queued handles looked at with a successor
/// ([`superseded`] asked), and of them those whose successor asks for
/// coarser levels than a queued change (kept); queued handles the title
/// had released already (their changes went with the record, uncounted
/// before).
static SUCC_SEEN: AtomicU64 = AtomicU64::new(0);
static SUCC_COARSER: AtomicU64 = AtomicU64::new(0);
static GONE_QUEUED: AtomicU64 = AtomicU64::new(0);

/// A queued handle with a successor was looked at; `kept`: not superseded.
pub(super) fn note_successor(kept: bool) {
    SUCC_SEEN.fetch_add(1, Relaxed);
    if kept {
        SUCC_COARSER.fetch_add(1, Relaxed);
    }
}

/// A queued handle had no record any more (released by the title).
pub(super) fn note_gone_queued() {
    GONE_QUEUED.fetch_add(1, Relaxed);
}

/// `n` queued changes of one superseded handle dropped.
pub(super) fn note_pruned(n: usize) {
    PRUNED.fetch_add(n as u64, Relaxed);
    PRUNED_HANDLES.fetch_add(1, Relaxed);
}

/// A wait for a fuller round, of `waited`; `full`: (also) for the
/// finisher's room.
pub(super) fn note_coalesced(waited: Duration, full: bool) {
    COALESCED.fetch_add(1, Relaxed);
    COALESCE_US.fetch_add(waited.as_micros() as u64, Relaxed);
    if full {
        COALESCED_FULL.fetch_add(1, Relaxed);
        COALESCE_FULL_US.fetch_add(waited.as_micros() as u64, Relaxed);
    }
}

/// The figures for the latency line (they start again).
pub(super) fn line() -> String {
    format!(
        "prio={} pruned={} pruned_handles={} prio_reordered={} coalesced_waits={} coalesce_ms={:.1} \
         coalesce_full={}/{:.1} succ_seen={} succ_coarser={} gone_queued={}",
        u8::from(on()),
        PRUNED.swap(0, Relaxed),
        PRUNED_HANDLES.swap(0, Relaxed),
        REORDERED.swap(0, Relaxed),
        COALESCED.swap(0, Relaxed),
        COALESCE_US.swap(0, Relaxed) as f64 / 1000.0,
        COALESCED_FULL.swap(0, Relaxed),
        COALESCE_FULL_US.swap(0, Relaxed) as f64 / 1000.0,
        SUCC_SEEN.swap(0, Relaxed),
        SUCC_COARSER.swap(0, Relaxed),
        GONE_QUEUED.swap(0, Relaxed)
    )
}

/// A queued handle as [`order`] sees it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cand {
    /// It shows nothing yet (no texture: its slots are null).
    pub(super) unshown: bool,
    /// The frame its texture was last used in, if ever.
    pub(super) last_use: Option<u32>,
    /// When its front change became complete.
    pub(super) completed: Instant,
}

/// The tier of `c` (lower first) at frame `now` and time `at`.
pub(super) fn tier(c: &Cand, now: u32, at: Instant) -> u8 {
    if c.unshown {
        0
    } else if c
        .last_use
        .is_some_and(|f| now.wrapping_sub(f) <= HOT_FRAMES)
    {
        1
    } else if at.saturating_duration_since(c.completed) >= AGE {
        2
    } else {
        3
    }
}

/// Which of `cands` (in their FIFO order) a round of at most `cap` takes,
/// as their indices in that order, and how many of them it took ahead of
/// their FIFO place (an index at or past `cap`). Every candidate when they
/// fit.
pub(super) fn order(cands: &[Cand], cap: usize, now: u32, at: Instant) -> (Vec<usize>, usize) {
    if cands.len() <= cap {
        return ((0..cands.len()).collect(), 0);
    }
    let mut ix: Vec<(u8, usize)> = cands
        .iter()
        .enumerate()
        .map(|(i, c)| (tier(c, now, at), i))
        .collect();
    // By tier; within one the newest change first, except the aged (the
    // oldest first); FIFO place breaks ties (a stable sort).
    ix.sort_by(|&(ta, a), &(tb, b)| {
        ta.cmp(&tb).then_with(|| {
            let (ca, cb) = (cands[a].completed, cands[b].completed);
            if ta == 2 { ca.cmp(&cb) } else { cb.cmp(&ca) }
        })
    });
    let mut take: Vec<usize> = ix.into_iter().take(cap).map(|(_, i)| i).collect();
    let jumped = take.iter().filter(|&&i| i >= cap).count();
    take.sort_unstable();
    (take, jumped)
}

/// [`order`]'s jobs taken ahead of their place, counted.
pub(super) fn note_reordered(n: usize) {
    if n > 0 {
        REORDERED.fetch_add(n as u64, Relaxed);
    }
}

/// Whether a handle's queued changes (`firsts`: the first level each
/// leaves it holding) are superseded by its successor, which will hold the
/// levels from `succ_target` on: all of them, or none ([`super::prio`]'s
/// "Prune").
pub(super) fn superseded(succ_target: Option<u32>, firsts: impl Iterator<Item = u32>) -> bool {
    let Some(t) = succ_target else {
        return false;
    };
    let mut any = false;
    for f in firsts {
        if t > f {
            return false;
        }
        any = true;
    }
    any
}

/// How much longer the worker waits for a fuller round, `None` to take one
/// now: `queued` handles waiting, `flight` rounds handed to the finisher
/// and not finished (the one it runs among them), `depth` rounds its
/// channel holds beside that one, `waited` so far.
pub(super) fn wait_for(
    queued: usize,
    flight: usize,
    depth: usize,
    waited: Duration,
) -> Option<Duration> {
    if queued == 0 || queued >= MIN_BATCH || flight == 0 {
        return None;
    }
    let limit = if flight > depth { FULL_MAX } else { WINDOW };
    limit.checked_sub(waited).filter(|d| !d.is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(unshown: bool, last_use: Option<u32>, age_ms: u64, at: Instant) -> Cand {
        Cand {
            unshown,
            last_use,
            completed: at - Duration::from_millis(age_ms),
        }
    }

    #[test]
    fn tiers_put_unshown_then_on_screen_then_aged_then_the_rest() {
        let at = Instant::now() + Duration::from_secs(10);
        assert_eq!(tier(&cand(true, None, 0, at), 100, at), 0);
        assert_eq!(tier(&cand(false, Some(100), 0, at), 100, at), 1);
        assert_eq!(tier(&cand(false, Some(84), 0, at), 100, at), 1);
        assert_eq!(tier(&cand(false, Some(83), 0, at), 100, at), 3);
        assert_eq!(tier(&cand(false, Some(83), 500, at), 100, at), 2);
        assert_eq!(tier(&cand(false, None, 10, at), 100, at), 3);
        // The frame clock wraps.
        assert_eq!(tier(&cand(false, Some(u32::MAX - 2), 0, at), 5, at), 1);
    }

    #[test]
    fn a_round_that_fits_takes_every_candidate_in_order() {
        let at = Instant::now() + Duration::from_secs(10);
        let c: Vec<Cand> = (0..5).map(|i| cand(i % 2 == 0, None, i, at)).collect();
        assert_eq!(order(&c, 5, 0, at), (vec![0, 1, 2, 3, 4], 0));
        assert_eq!(order(&c, 128, 0, at), (vec![0, 1, 2, 3, 4], 0));
    }

    #[test]
    fn an_over_full_queue_takes_the_visible_and_newest_first() {
        let at = Instant::now() + Duration::from_secs(10);
        // FIFO: 0..4 cold and old-ish (100 ms), 4 on screen, 5 unshown,
        // 6 aged (900 ms), 7 cold and new (1 ms).
        let mut c: Vec<Cand> = (0..4).map(|_| cand(false, Some(1), 100, at)).collect();
        c.push(cand(false, Some(1000), 50, at));
        c.push(cand(true, None, 20, at));
        c.push(cand(false, None, 900, at));
        c.push(cand(false, None, 1, at));
        let (take, jumped) = order(&c, 4, 1000, at);
        // Unshown 5, on screen 4, aged 6, then the newest cold one (7).
        assert_eq!(take, vec![4, 5, 6, 7]);
        assert_eq!(jumped, 4);
        let (take, jumped) = order(&c, 6, 1000, at);
        // Then the cold ones newest first (7), equal ages in FIFO order
        // (0, 1); taken back in FIFO order; 6 and 7 jumped the round of 6.
        assert_eq!(take, vec![0, 1, 4, 5, 6, 7]);
        assert_eq!(jumped, 2);
    }

    #[test]
    fn aged_ones_go_oldest_first_so_none_waits_for_ever() {
        let at = Instant::now() + Duration::from_secs(10);
        let c = vec![
            cand(false, None, 500, at),
            cand(false, None, 3000, at),
            cand(false, None, 800, at),
        ];
        assert_eq!(order(&c, 1, 0, at).0, vec![1]);
        assert_eq!(order(&c, 2, 0, at).0, vec![1, 2]);
    }

    #[test]
    fn a_successor_supersedes_only_when_it_asks_for_every_queued_level() {
        assert!(!superseded(None, [3u32].into_iter()));
        assert!(superseded(Some(2), [3u32, 2].into_iter()));
        assert!(superseded(Some(0), [5u32].into_iter()));
        // One change finer than the successor asks for: none dropped.
        assert!(!superseded(Some(2), [3u32, 1].into_iter()));
        // Nothing queued: nothing to drop.
        assert!(!superseded(Some(0), std::iter::empty()));
    }

    #[test]
    fn the_worker_waits_only_for_a_busy_finisher_and_a_small_queue() {
        let z = Duration::ZERO;
        // Idle finisher, empty queue or a full round: at once.
        assert_eq!(wait_for(3, 0, 1, z), None);
        assert_eq!(wait_for(0, 1, 1, z), None);
        assert_eq!(wait_for(MIN_BATCH, 2, 1, z), None);
        // One round being finished: the window.
        assert_eq!(wait_for(3, 1, 1, z), Some(WINDOW));
        assert_eq!(
            wait_for(3, 1, 1, Duration::from_millis(1)),
            Some(WINDOW - Duration::from_millis(1))
        );
        assert_eq!(wait_for(3, 1, 1, WINDOW), None);
        // The channel full: until it has room, at most FULL_MAX.
        assert_eq!(wait_for(3, 2, 1, WINDOW), Some(FULL_MAX - WINDOW));
        assert_eq!(wait_for(3, 2, 1, FULL_MAX), None);
    }

    /// `serial_`: `take_round`'s tests count into the same figures.
    #[test]
    fn serial_the_line_counts_and_starts_again() {
        let _ = line();
        note_pruned(3);
        note_reordered(5);
        note_reordered(0);
        note_coalesced(Duration::from_micros(2500), false);
        note_coalesced(Duration::from_micros(4000), true);
        note_successor(true);
        note_successor(false);
        note_gone_queued();
        let l = line();
        assert!(
            l.contains(
                "pruned=3 pruned_handles=1 prio_reordered=5 coalesced_waits=2 coalesce_ms=6.5"
            ),
            "{l}"
        );
        assert!(
            l.contains("coalesce_full=1/4.0 succ_seen=2 succ_coarser=1 gone_queued=1"),
            "{l}"
        );
        let l = line();
        assert!(
            l.contains(
                "pruned=0 pruned_handles=0 prio_reordered=0 coalesced_waits=0 coalesce_ms=0.0"
            ),
            "{l}"
        );
        assert!(
            l.contains("coalesce_full=0/0.0 succ_seen=0 succ_coarser=0 gone_queued=0"),
            "{l}"
        );
    }
}
