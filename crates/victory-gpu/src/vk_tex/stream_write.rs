//! W39-1 (12-13): streaming-write textures skip the re-upload content hash.
//!
//! Run 2339 (m1 intro cutscene, 1440p DLAA): `vk tex_hook 10s split` spent
//! 2.6-4.9 s of `prep_cpu_ms` a 10 s split. Two kinds of texture carried it:
//!
//! - The Bink video planes (1920x1088 and 960x544 R8, class B). These are
//!   NOT streaming writes in the sense used here: 35-38% of their uploads
//!   skip by hash (a 30 fps video under a 60 fps game: `sk=146` of `386x`,
//!   841 MB skipped a 10 s), and most of the rest go in part (`pt=96/146`).
//!   Their hash pays for itself, and this module must leave them alone.
//! - Textures whose bytes change on every single upload: #127529 (2048x456
//!   m4 R9G9B9E5, class A, `mi=` 242..1071, `sk=0`, `pt=0/0`, every visit
//!   `Fused`). Each visit hashes its bytes (`class_a_digest`, a read of its
//!   own before the CPU detile) to learn nothing.
//!
//! So the streak counted here is of *wasted* hashes: a hashed re-upload
//! that skipped nothing, staged nothing in part, and found a subresource
//! whose bytes differ from the image's digest of it ([`Seen::Wasted`]). A
//! skip or a partial upload ([`Seen::Useful`]) resets it. After
//! [`WASTE_LIMIT`] wasted hashes in a row the texture's next
//! [`BYPASS_RUN`] uploads are not hashed at all (`mode = None`: the bytes
//! staged straight, as `VICTORY_VK_REUP_HASH=0` would). Then a probe: the
//! streak is set one short of the limit and hashing resumes. The probe's
//! first upload has nothing to compare with (the bypassed uploads dropped
//! the image's digests, below), so it is neutral and takes a fresh
//! baseline; the next one decides. Unchanged (a skip) or a partial upload:
//! back to normal hashing. Changed again: another [`BYPASS_RUN`].
//!
//! Exactness: a bypassed upload is a plain unhashed upload. Its done
//! subresources lose their digests and kept stripes (`settle_hashes` and
//! `settle_stripes` with nothing fresh), so a later hash can never skip
//! against bytes the image no longer holds, and narrows and partial
//! uploads (which need kept stripes) are off for them until a hashed
//! upload takes new ones.
//!
//! Only re-uploads that would be hashed `First` or `Fused` are bypassed (a
//! first upload stays `CopyOnly`), and only with `VICTORY_VK_REUP_FUSED` on
//! (the 12-07 gate has its own back-off). `VICTORY_VK_TEX_HASH_ADAPTIVE=0`
//! turns this off. The 10 s split counts `hash_bypass_n` (visits not
//! hashed for it) and `hash_bypass_mb` (bytes they staged), and each
//! texture of `top=` its bypassed visits (`bp=`).
//!
//! **High-change textures** (`VICTORY_VK_TEX_HASH_SKIP_HIGH_CHG`, on; `=0`
//! off; seg1 card-gap plan #5, run 2420): at ~26-30 game fps the video
//! planes change on nearly every upload (75% of their stripes, uploaded
//! every frame, ~1.9 GB / 10 s), yet one rare repeated frame (a skip) reset
//! the streak, so they were hashed for good (class B `h=716-819 ms` / 10 s).
//! With the switch a skip only takes [`SKIP_CREDIT`] off the streak: a
//! texture whose uploads skip less than about one time in
//! `SKIP_CREDIT + 1` reaches [`WASTE_LIMIT`] and goes unhashed for a run
//! (then probes, as above). A partial upload still resets it (its stripes
//! paid). At 60 fps a 30 fps video skips every other upload and never
//! bypasses.

use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Relaxed;

/// Wasted hashes in a row before a texture's uploads go unhashed. High
/// enough that a video plane's run of changed frames between repeats (its
/// `mi=` was at most 6 in run 2339) never reaches it.
pub(crate) const WASTE_LIMIT: u32 = 16;
/// Uploads not hashed after the streak reaches [`WASTE_LIMIT`], before the
/// probe.
pub(crate) const BYPASS_RUN: u32 = 32;
/// High-change rule: what a skip takes off the wasted streak.
pub(crate) const SKIP_CREDIT: u32 = 4;

/// `VICTORY_VK_TEX_HASH_SKIP_HIGH_CHG` (on; `=0` off; flips in-run with
/// `VICTORY_AB`).
pub(crate) fn high_chg_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_HASH_SKIP_HIGH_CHG", on)
}

/// `VICTORY_VK_TEX_HASH_ADAPTIVE` (on; `=0` off).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_HASH_ADAPTIVE").map_or(true, |v| v.trim() != "0")
    })
}

/// What a re-upload does with its hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Hash,
    /// Not hashed (staged straight).
    Bypass,
}

/// What a hashed re-upload's hash bought.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    /// A subresource staged in part.
    Useful,
    /// A subresource skipped (and none staged in part).
    Skipped,
    /// Nothing skipped or in part, and a subresource with a digest changed.
    Wasted,
    /// Nothing to compare with (no subresource staged had a digest).
    Neutral,
}

/// The state is one `u32`: below [`WASTE_LIMIT`], the wasted streak while
/// hashing; from it, a bypass run with `state - WASTE_LIMIT` uploads
/// already bypassed. Returns the step and the next state.
pub(crate) fn decide(state: u32) -> (Step, u32) {
    if state < WASTE_LIMIT {
        return (Step::Hash, state);
    }
    let bypassed = state - WASTE_LIMIT;
    if bypassed < BYPASS_RUN {
        (Step::Bypass, state + 1)
    } else {
        // The probe: hashing again, one wasted hash short of another run.
        (Step::Hash, WASTE_LIMIT - 1)
    }
}

/// The state after a hashed re-upload that saw `seen` (`high`: the
/// high-change rule, [`high_chg_on`]).
pub(crate) fn observe(state: u32, seen: Seen, high: bool) -> u32 {
    if state >= WASTE_LIMIT {
        // Not a hashed upload's state (a bypass run is under way).
        return state;
    }
    match seen {
        Seen::Useful => 0,
        Seen::Skipped if high => state.saturating_sub(SKIP_CREDIT),
        Seen::Skipped => 0,
        Seen::Wasted => state + 1,
        Seen::Neutral => state,
    }
}

/// [`Seen`] of a hashed re-upload: `skipped` subresources skipped,
/// `part_subs` staged in part, `missed` a staged one had a digest.
pub(crate) fn seen_of(skipped: usize, part_subs: u32, missed: bool) -> Seen {
    if part_subs > 0 {
        Seen::Useful
    } else if skipped > 0 {
        Seen::Skipped
    } else if missed {
        Seen::Wasted
    } else {
        Seen::Neutral
    }
}

/// [`decide`] on a texture's state (`VkTexture::stream_write`).
pub(crate) fn step(state: &AtomicU32) -> Step {
    let mut out = Step::Hash;
    // One visit of a texture at a time; the update is atomic regardless.
    let _ = state.fetch_update(Relaxed, Relaxed, |s| {
        let (st, next) = decide(s);
        out = st;
        (next != s).then_some(next)
    });
    out
}

/// [`observe`] on a texture's state.
pub(crate) fn note(state: &AtomicU32, seen: Seen) {
    let high = high_chg_on();
    let _ = state.fetch_update(Relaxed, Relaxed, |s| {
        let next = observe(s, seen, high);
        (next != s).then_some(next)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `n` hashed uploads that all saw `seen` (each first asks
    /// [`decide`], which must say `Hash`).
    fn hashed(s: u32, n: u32, seen: Seen) -> u32 {
        hashed_hc(s, n, seen, false)
    }

    fn hashed_hc(mut s: u32, n: u32, seen: Seen, high: bool) -> u32 {
        for _ in 0..n {
            let (st, next) = decide(s);
            assert_eq!(st, Step::Hash, "state {s}");
            s = observe(next, seen, high);
        }
        s
    }

    #[test]
    fn wasted_streak_enters_bypass_for_the_run_then_probes() {
        // WASTE_LIMIT - 1 wasted hashes: still hashing.
        let s = hashed(0, WASTE_LIMIT - 1, Seen::Wasted);
        assert_eq!(decide(s).0, Step::Hash);
        // The limit'th: the next BYPASS_RUN uploads are not hashed.
        let mut s = hashed(s, 1, Seen::Wasted);
        for i in 0..BYPASS_RUN {
            let (st, next) = decide(s);
            assert_eq!(st, Step::Bypass, "bypass upload {i}");
            s = next;
        }
        // The probe is hashed.
        let (st, next) = decide(s);
        assert_eq!(st, Step::Hash);
        assert_eq!(next, WASTE_LIMIT - 1);
    }

    /// The state at the probe (after a full run).
    fn at_probe() -> u32 {
        let mut s = hashed(0, WASTE_LIMIT, Seen::Wasted);
        for _ in 0..BYPASS_RUN {
            s = decide(s).1;
        }
        s
    }

    #[test]
    fn probe_unchanged_resumes_hashing() {
        let (st, s) = decide(at_probe());
        assert_eq!(st, Step::Hash);
        // The probe's own upload: no digests to compare with (neutral).
        let s = observe(s, Seen::Neutral, false);
        // The next one skips: the streak is gone and many wasted hashes
        // are needed again before another run.
        let s = hashed(s, 1, Seen::Useful);
        assert_eq!(s, 0);
        let s = hashed(s, WASTE_LIMIT - 1, Seen::Wasted);
        assert_eq!(decide(s).0, Step::Hash);
    }

    #[test]
    fn probe_changed_bypasses_another_run() {
        let (_, s) = decide(at_probe());
        let s = observe(s, Seen::Neutral, false);
        // Changed again: straight into another full run.
        let mut s = hashed(s, 1, Seen::Wasted);
        for i in 0..BYPASS_RUN {
            let (st, next) = decide(s);
            assert_eq!(st, Step::Bypass, "second run upload {i}");
            s = next;
        }
        assert_eq!(decide(s).0, Step::Hash);
    }

    #[test]
    fn useful_hashes_never_bypass() {
        // A video plane: changed, changed, repeated frame (a skip), ...
        for high in [false, true] {
            let mut s = 0;
            for _ in 0..1000 {
                s = hashed_hc(s, 2, Seen::Wasted, high);
                s = hashed_hc(s, 1, Seen::Skipped, high);
            }
            assert_eq!(s, 0, "high {high}");
        }
        // A texture that changes every time but goes in part.
        assert_eq!(hashed(0, 1000, Seen::Useful), 0);
        // Neutral uploads neither build nor break a streak.
        let s = hashed(0, 3, Seen::Wasted);
        assert_eq!(hashed(s, 100, Seen::Neutral), 3);
    }

    /// High-change rule: a texture that skips one upload in eight still
    /// reaches the limit; without the rule each skip resets it.
    #[test]
    fn rare_skips_bypass_with_the_high_change_rule() {
        let run = |high: bool| {
            let mut s = 0;
            for _ in 0..100 {
                for _ in 0..7 {
                    if decide(s).0 == Step::Bypass {
                        return true;
                    }
                    s = hashed_hc(s, 1, Seen::Wasted, high);
                }
                if decide(s).0 == Step::Bypass {
                    return true;
                }
                s = hashed_hc(s, 1, Seen::Skipped, high);
            }
            false
        };
        assert!(run(true));
        assert!(!run(false));
        // A partial upload still resets the streak under the rule.
        let s = hashed_hc(0, 10, Seen::Wasted, true);
        assert_eq!(hashed_hc(s, 1, Seen::Useful, true), 0);
        assert_eq!(hashed_hc(s, 1, Seen::Skipped, true), 10 - SKIP_CREDIT);
    }

    #[test]
    fn seen_of_ranks_skip_and_partial_over_miss() {
        assert_eq!(seen_of(1, 0, true), Seen::Skipped);
        assert_eq!(seen_of(1, 1, true), Seen::Useful);
        assert_eq!(seen_of(0, 1, true), Seen::Useful);
        assert_eq!(seen_of(0, 0, true), Seen::Wasted);
        assert_eq!(seen_of(0, 0, false), Seen::Neutral);
    }

    #[test]
    fn atomic_step_and_note_follow_the_pure_machine() {
        let a = AtomicU32::new(0);
        for _ in 0..WASTE_LIMIT {
            assert_eq!(step(&a), Step::Hash);
            note(&a, Seen::Wasted);
        }
        for _ in 0..BYPASS_RUN {
            assert_eq!(step(&a), Step::Bypass);
            // A bypassed upload is not observed; a stray note changes nothing.
            note(&a, Seen::Useful);
        }
        assert_eq!(step(&a), Step::Hash);
        assert_eq!(a.load(Relaxed), WASTE_LIMIT - 1);
    }

    /// `=0` turns the bypass off: [`hash_bypass`](super::super::hash_bypass)
    /// never asks the state when the switch is off.
    #[test]
    fn switch_off_never_bypasses() {
        let a = AtomicU32::new(0);
        for _ in 0..WASTE_LIMIT + BYPASS_RUN {
            assert!(!super::super::hash_bypass(false, &a, true));
            note(&a, Seen::Wasted);
        }
        // The state did build (observing is harmless), but nothing bypassed.
        assert!(a.load(Relaxed) >= WASTE_LIMIT);
        assert!(!super::super::hash_bypass(false, &a, true));
        // On, the same state bypasses; a first upload never does.
        assert!(!super::super::hash_bypass(true, &a, false));
        assert!(super::super::hash_bypass(true, &a, true));
    }
}
