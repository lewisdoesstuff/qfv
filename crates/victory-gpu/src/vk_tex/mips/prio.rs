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
//! - **Order** ([`order`]; H36 replaced H34's): when more handles wait than
//!   a round takes, the round takes them by [`Tier`], **oldest change first
//!   within each** (FIFO: the title already asks for the nearest, most
//!   urgent levels first). (0) [`Tier::Fine`]: on screen (a list used the
//!   texture in the last [`HOT_FRAMES`] frames: the residency policy's use
//!   stamps, `ResidencyPolicy::last_uses`) and the change grows it to level
//!   1 or finer, or by two or more levels: the road in front of the camera.
//!   (1) [`Tier::Unshown`]: no texture yet (its slots are null: black until
//!   shown). These two share the round: each is sure of half of it, and
//!   takes what the other leaves. (2) [`Tier::Hot`]: on screen, any other
//!   change. (3) [`Tier::Aged`]: waited [`AGE`] or more. (4) [`Tier::Cold`]:
//!   the rest. The others stay queued in their order. Within a round the
//!   order changes nothing (its jobs are shown together), and a handle's own
//!   changes stay in order (a handle has one job at a time, its front
//!   `Done`): only which handles go first changes, so every show is one the
//!   FIFO would have made, later or sooner.
//!
//!   H34 took unshown handles before all others and the newest change first
//!   within a tier: in a burst (`left_max` 191-761, `capped` 12-33 rounds a
//!   10 s), a road's mip-0 change waited behind every newer one and every
//!   distant pop-in for up to [`AGE`] (run 2420: `complete_to_shown` 27-40
//!   -> 41-58 ms mean, max 155-275 ms).
//! - **Prune** ([`superseded`]): a handle the title moved its texture away
//!   from ([`super::succeed()`]: its successor, of the same description)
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
//! place), `coalesced_waits` and `coalesce_ms`; H36: `tier[..]` (the
//! rankings' candidates by tier), `taken` (of them, taken), `uses[..]`
//! (their use stamps: on screen, older, never stamped).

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
/// H36: candidates of the rankings by [`Tier`], and of them those taken.
static TIER_CANDS: [AtomicU64; TIERS] = [const { AtomicU64::new(0) }; TIERS];
static TIER_TAKEN: [AtomicU64; TIERS] = [const { AtomicU64::new(0) }; TIERS];
/// H36: the rankings' use stamps: hot, stale, none ([`note_uses`]).
static USES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `a/b/c/d/e` of `counts` (they start again).
fn slashed(counts: &[AtomicU64]) -> String {
    counts
        .iter()
        .map(|c| c.swap(0, Relaxed).to_string())
        .collect::<Vec<_>>()
        .join("/")
}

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
         coalesce_full={}/{:.1} succ_seen={} succ_coarser={} gone_queued={} \
         tier[fine/unshown/hot/aged/cold]={} taken={} uses[hot/stale/none]={}",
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
        GONE_QUEUED.swap(0, Relaxed),
        slashed(&TIER_CANDS),
        slashed(&TIER_TAKEN),
        slashed(&USES)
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
    /// The first level the handle shows now (`None`: nothing shown).
    pub(super) cur_first: Option<u32>,
    /// The first level its front change leaves it showing.
    pub(super) target_first: u32,
}

impl Cand {
    /// The change grows the shown levels to level 1 or finer, or by two
    /// levels or more (a shrink, or a one-level step among the coarse
    /// levels, is not).
    pub(super) fn fine(&self) -> bool {
        self.cur_first.is_some_and(|cur| {
            self.target_first < cur && (self.target_first <= 1 || cur - self.target_first >= 2)
        })
    }
}

/// [`order`]'s tiers, first taken first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Tier {
    /// On screen and a [`Cand::fine`] change.
    Fine = 0,
    /// Nothing shown yet (null slots).
    Unshown = 1,
    /// On screen, any other change.
    Hot = 2,
    /// Waited [`AGE`] or more.
    Aged = 3,
    /// The rest.
    Cold = 4,
}

/// The number of [`Tier`]s.
pub(super) const TIERS: usize = 5;

/// The tier of `c` at frame `now` and time `at`.
pub(super) fn tier(c: &Cand, now: u32, at: Instant) -> Tier {
    let hot = c
        .last_use
        .is_some_and(|f| now.wrapping_sub(f) <= HOT_FRAMES);
    if c.unshown {
        Tier::Unshown
    } else if hot && c.fine() {
        Tier::Fine
    } else if hot {
        Tier::Hot
    } else if at.saturating_duration_since(c.completed) >= AGE {
        Tier::Aged
    } else {
        Tier::Cold
    }
}

/// [`order`]'s answer.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Order {
    /// The indices (in the FIFO order) a round takes, ascending.
    pub(super) take: Vec<usize>,
    /// How many it took ahead of their FIFO place (an index at or past the
    /// cap).
    pub(super) jumped: usize,
    /// The candidates of each tier, and of them those taken (zero when
    /// they all fit: nothing was ranked).
    pub(super) tiers: [usize; TIERS],
    pub(super) taken: [usize; TIERS],
}

/// Which of `cands` (in their FIFO order) a round of at most `cap` takes
/// ([`Order`]). Every candidate when they fit.
pub(super) fn order(cands: &[Cand], cap: usize, now: u32, at: Instant) -> Order {
    if cands.len() <= cap {
        return Order {
            take: (0..cands.len()).collect(),
            jumped: 0,
            tiers: [0; TIERS],
            taken: [0; TIERS],
        };
    }
    let mut by: [Vec<usize>; TIERS] = Default::default();
    for (i, c) in cands.iter().enumerate() {
        by[tier(c, now, at) as usize].push(i);
    }
    // Oldest change first within a tier; the FIFO place breaks ties (a
    // stable sort of indices already in FIFO order).
    for v in &mut by {
        v.sort_by_key(|&i| cands[i].completed);
    }
    let tiers = by.each_ref().map(Vec::len);
    // The fine changes and the unshown handles share the round: each is
    // sure of half of it and takes what the other leaves.
    let (fine, unshown) = (tiers[Tier::Fine as usize], tiers[Tier::Unshown as usize]);
    let half = cap / 2;
    let n_fine = fine.min(cap - unshown.min(half));
    let n_unshown = unshown.min(cap - n_fine);
    let mut taken = [0; TIERS];
    taken[Tier::Fine as usize] = n_fine;
    taken[Tier::Unshown as usize] = n_unshown;
    let mut left = cap - n_fine - n_unshown;
    for t in [Tier::Hot, Tier::Aged, Tier::Cold] {
        let n = tiers[t as usize].min(left);
        taken[t as usize] = n;
        left -= n;
    }
    let mut take: Vec<usize> = by
        .iter()
        .zip(taken)
        .flat_map(|(v, n)| v[..n].iter().copied())
        .collect();
    let jumped = take.iter().filter(|&&i| i >= cap).count();
    take.sort_unstable();
    Order {
        take,
        jumped,
        tiers,
        taken,
    }
}

/// [`order`]'s answer counted: the jobs taken ahead of their place, and
/// the candidates and jobs taken by tier.
pub(super) fn note_order(o: &Order) {
    if o.jumped > 0 {
        REORDERED.fetch_add(o.jumped as u64, Relaxed);
    }
    for t in 0..TIERS {
        TIER_CANDS[t].fetch_add(o.tiers[t] as u64, Relaxed);
        TIER_TAKEN[t].fetch_add(o.taken[t] as u64, Relaxed);
    }
}

/// A ranking's use stamps (`ResidencyPolicy::last_uses` of the queued
/// handles with a texture): `hot` within [`HOT_FRAMES`], `stale` older,
/// `none` never stamped (H36: whether the policy sees the streamed
/// textures' uses at all).
pub(super) fn note_uses(hot: usize, stale: usize, none: usize) {
    USES[0].fetch_add(hot as u64, Relaxed);
    USES[1].fetch_add(stale as u64, Relaxed);
    USES[2].fetch_add(none as u64, Relaxed);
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

    /// A shown handle at `cur` with a change to `target` (or unshown).
    fn cand_at(
        unshown: bool,
        last_use: Option<u32>,
        age_ms: u64,
        at: Instant,
        cur_target: (u32, u32),
    ) -> Cand {
        Cand {
            unshown,
            last_use,
            completed: at - Duration::from_millis(age_ms),
            cur_first: (!unshown).then_some(cur_target.0),
            target_first: cur_target.1,
        }
    }

    /// A one-level coarse step (never [`Cand::fine`]).
    fn cand(unshown: bool, last_use: Option<u32>, age_ms: u64, at: Instant) -> Cand {
        cand_at(unshown, last_use, age_ms, at, (5, 4))
    }

    #[test]
    fn fine_is_a_grow_to_level_one_or_finer_or_by_two_levels() {
        let at = Instant::now() + Duration::from_secs(10);
        let fine = |cur, target| cand_at(false, None, 0, at, (cur, target)).fine();
        assert!(fine(1, 0));
        assert!(fine(2, 1));
        assert!(fine(6, 4));
        assert!(fine(9, 0));
        assert!(!fine(5, 4), "a one-level coarse step");
        assert!(!fine(0, 1), "a shrink");
        assert!(!fine(1, 1), "no change of levels");
        assert!(!cand_at(true, None, 0, at, (0, 0)).fine(), "nothing shown");
    }

    #[test]
    fn tiers_put_fine_on_screen_and_unshown_then_hot_then_aged_then_the_rest() {
        let at = Instant::now() + Duration::from_secs(10);
        let fine = |last_use, age| cand_at(false, last_use, age, at, (3, 0));
        assert_eq!(tier(&cand(true, None, 0, at), 100, at), Tier::Unshown);
        assert_eq!(tier(&fine(Some(100), 0), 100, at), Tier::Fine);
        assert_eq!(tier(&fine(Some(84), 0), 100, at), Tier::Fine);
        assert_eq!(tier(&cand(false, Some(100), 0, at), 100, at), Tier::Hot);
        assert_eq!(tier(&cand(false, Some(84), 0, at), 100, at), Tier::Hot);
        // Off screen: fine or not, by age.
        assert_eq!(tier(&fine(Some(83), 0), 100, at), Tier::Cold);
        assert_eq!(tier(&cand(false, Some(83), 0, at), 100, at), Tier::Cold);
        assert_eq!(tier(&cand(false, Some(83), 500, at), 100, at), Tier::Aged);
        assert_eq!(tier(&fine(None, 500), 100, at), Tier::Aged);
        assert_eq!(tier(&cand(false, None, 10, at), 100, at), Tier::Cold);
        // The frame clock wraps.
        assert_eq!(tier(&fine(Some(u32::MAX - 2), 0), 5, at), Tier::Fine);
    }

    #[test]
    fn a_round_that_fits_takes_every_candidate_in_order() {
        let at = Instant::now() + Duration::from_secs(10);
        let c: Vec<Cand> = (0..5).map(|i| cand(i % 2 == 0, None, i, at)).collect();
        for cap in [5, 128] {
            let o = order(&c, cap, 0, at);
            assert_eq!(o.take, vec![0, 1, 2, 3, 4]);
            assert_eq!(o.jumped, 0);
            assert_eq!(o.tiers, [0; TIERS], "nothing ranked");
        }
    }

    #[test]
    fn an_over_full_queue_takes_by_tier_and_oldest_first() {
        let at = Instant::now() + Duration::from_secs(10);
        // FIFO: 0..4 cold (100 ms), 4 on screen (a coarse step), 5
        // unshown, 6 aged (900 ms), 7 cold and new (1 ms), 8 a fine change
        // on screen (the road ahead), completed last.
        let mut c: Vec<Cand> = (0..4).map(|_| cand(false, Some(1), 100, at)).collect();
        c.push(cand(false, Some(1000), 50, at));
        c.push(cand(true, None, 20, at));
        c.push(cand(false, None, 900, at));
        c.push(cand(false, None, 1, at));
        c.push(cand_at(false, Some(1000), 0, at, (4, 0)));
        let o = order(&c, 4, 1000, at);
        // Fine 8, unshown 5, hot 4, aged 6.
        assert_eq!(o.take, vec![4, 5, 6, 8]);
        assert_eq!(o.jumped, 4);
        assert_eq!(o.tiers, [1, 1, 1, 1, 5]);
        assert_eq!(o.taken, [1, 1, 1, 1, 0]);
        let o = order(&c, 6, 1000, at);
        // Then the cold ones oldest first (0, 1: equal ages in FIFO
        // order), not the newest (7).
        assert_eq!(o.take, vec![0, 1, 4, 5, 6, 8]);
        assert_eq!(o.jumped, 2);
        assert_eq!(o.taken, [1, 1, 1, 1, 2]);
    }

    #[test]
    fn within_a_tier_the_oldest_change_goes_first() {
        let at = Instant::now() + Duration::from_secs(10);
        // Fine changes on screen completed 10, 300, 50 and 5 ms ago.
        let c: Vec<Cand> = [10, 300, 50, 5]
            .iter()
            .map(|&age| cand_at(false, Some(7), age, at, (2, 0)))
            .collect();
        assert_eq!(order(&c, 1, 7, at).take, vec![1]);
        assert_eq!(order(&c, 2, 7, at).take, vec![1, 2]);
        assert_eq!(order(&c, 3, 7, at).take, vec![0, 1, 2]);
        // The aged likewise: none waits for ever.
        let c = vec![
            cand(false, None, 500, at),
            cand(false, None, 3000, at),
            cand(false, None, 800, at),
        ];
        assert_eq!(order(&c, 1, 0, at).take, vec![1]);
        assert_eq!(order(&c, 2, 0, at).take, vec![1, 2]);
    }

    #[test]
    fn fine_changes_and_unshown_handles_share_the_round() {
        let at = Instant::now() + Duration::from_secs(10);
        let fine = |n: usize| -> Vec<Cand> {
            (0..n)
                .map(|i| cand_at(false, Some(9), 100 + i as u64, at, (3, 0)))
                .collect()
        };
        let unshown = |n: usize| -> Vec<Cand> {
            (0..n)
                .map(|i| cand(true, None, 100 + i as u64, at))
                .collect()
        };
        let taken = |c: &[Cand]| {
            let o = order(c, 8, 9, at);
            (
                o.taken[Tier::Fine as usize],
                o.taken[Tier::Unshown as usize],
            )
        };
        // Both over half: half each.
        assert_eq!(taken(&[fine(10), unshown(10)].concat()), (4, 4));
        // Few unshown: the fine changes take the rest, and the other way.
        assert_eq!(taken(&[fine(10), unshown(1)].concat()), (7, 1));
        assert_eq!(taken(&[fine(2), unshown(10)].concat()), (2, 6));
        // An odd cap: the fine changes get the odd one.
        let c = [fine(10), unshown(10)].concat();
        let o = order(&c, 7, 9, at);
        assert_eq!(
            (
                o.taken[Tier::Fine as usize],
                o.taken[Tier::Unshown as usize]
            ),
            (4, 3)
        );
        // Unshown handles never take the round from on-screen fine
        // changes, nor the newer from the older.
        let mut c = fine(3);
        c.extend(unshown(100));
        let o = order(&c, 8, 9, at);
        assert!(o.take.starts_with(&[0, 1, 2]), "{:?}", o.take);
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
        let _figures = super::super::figures();
        let _ = line();
        note_pruned(3);
        let o = |jumped, tiers, taken| Order {
            take: Vec::new(),
            jumped,
            tiers,
            taken,
        };
        note_order(&o(5, [3, 2, 1, 0, 9], [3, 2, 1, 0, 1]));
        note_order(&o(0, [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]));
        note_uses(7, 2, 1);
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
        assert!(
            l.contains(
                "tier[fine/unshown/hot/aged/cold]=4/2/1/0/9 taken=4/2/1/0/1 uses[hot/stale/none]=7/2/1"
            ),
            "{l}"
        );
        let l = line();
        assert!(
            l.contains(
                "tier[fine/unshown/hot/aged/cold]=0/0/0/0/0 taken=0/0/0/0/0 uses[hot/stale/none]=0/0/0"
            ),
            "{l}"
        );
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
