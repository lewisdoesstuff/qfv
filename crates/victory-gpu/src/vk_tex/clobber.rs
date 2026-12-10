//! vk-tex-super-and-res-opt: re-uploads of a superseded texture's
//! subresources whose title bytes newer textures now own ("clobbered").
//!
//! Run 1963 (house-pan, `df547ffb9`): 4.7 GB of the hook's 9.0 GB a 10 s
//! went to superseded textures that a heap slot still names (`unsl=0`), so
//! WP-M28's stale rule (zero slots only, 21e31b532) never takes them. The
//! top ones (1024x1024 BC, ~8 uploads a second each) sit in the title's
//! streaming pool: newer textures are made over their pages again and again,
//! and every store the title makes for those newer textures marks the old one
//! too, which is re-detiled and re-uploaded with the newer textures' bytes.
//!
//! **The rule** (`VICTORY_VK_TEX_SKIP_CLOBBERED`): a subresource `s` of a
//! superseded, sampled-only texture `A` (never a copy source) is not
//! re-uploaded when all of these hold:
//!
//! 1. **Covered whole** by the *subresource* bytes (not the envelopes) of
//!    live textures newer than `A`: every byte of `s` in title memory is a
//!    byte the title placed a newer texture over. A store there writes that
//!    texture's texels, not `A`'s (D3D12's rule for an overlapped placed
//!    resource: its contents are undefined).
//! 2. **No alias**: none of those newer textures has a subresource over
//!    exactly the bytes of `s` (same start, same size). That is how a view of
//!    the same texels looks (a BC texture written as a UINT one, a streaming
//!    upgrade whose level sits where `A`'s did): then the stores ARE `A`'s
//!    texels, and `s` is uploaded as before.
//! 3. **Uploaded before**: `A`'s current image already holds `s` from an
//!    upload of its own (`TexImage::filled`: per image, so a residency
//!    swap's new image is filled again first) (a first upload always goes: an image never filled would show
//!    whatever the arena held, the mottled blocks of runs 1813/1816).
//! 4. **Not named since**: `A`'s last-named stamp is older than the newest
//!    covering texture (its creation frame). A slot write or list hold
//!    naming `A` after the newer texture was made says the title still uses
//!    `A` there: uploaded as before.
//!
//! Every other subresource of `A` is uploaded as before (its own streaming:
//! the levels no newer texture covers), so nothing `A` owns is ever frozen.
//! The decision is made again at every upload from the live index (a
//! covering texture retired or released stops covering at once); nothing is
//! kept on `A`. Unlike the stale rule, `A`'s guard stays armed and its
//! other subresources stay live.
//!
//! The classification also runs without the switch (`VICTORY_VK_TEX_
//! CLOBBER_DIAG=1`) for the `vk tex clobber 10s` line: the bytes
//! asked of superseded textures split by cover, first or repeat, newer count,
//! and what the rule skipped.

use super::*;

/// `VICTORY_VK_TEX_SKIP_CLOBBERED` (off by default; flippable in an in-run
/// A/B).
pub(super) fn skip_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_SKIP_CLOBBERED")
}

/// `VICTORY_VK_TEX_CLOBBER_DIAG` (off; `=1` on): classify without skipping
/// (run 1978: ~0.6 s of the walk's threads a 10 s).
pub(super) fn diag_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_CLOBBER_DIAG")
}

/// Newer textures with more subresources than this are not walked (an
/// array texture can have thousands): such a cover counts as partial.
const MAX_SUBS: usize = 512;

/// How the newer textures cover one subresource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cover {
    /// No newer subresource byte over it.
    None,
    /// Some bytes, not all (or a newer texture too large to walk).
    Partial,
    /// A newer subresource over exactly its bytes (rule 2).
    Alias,
    /// Every byte (rule 1).
    Full,
}

/// `s0..s1` against `newer`: each newer texture's subresource ranges
/// (absolute, zero-length left out; `None`: too many to walk). Returns the
/// cover and the indexes into `newer` of the textures with bytes over it.
pub(super) fn cover(s0: u64, s1: u64, newer: &[Option<Vec<(u64, u64)>>]) -> (Cover, Vec<usize>) {
    let mut parts: Vec<(u64, u64)> = Vec::new();
    let mut who = Vec::new();
    let mut alias = false;
    let mut unknown = false;
    for (i, n) in newer.iter().enumerate() {
        let Some(subs) = n else {
            unknown = true;
            who.push(i);
            continue;
        };
        let mut hit = false;
        for &(b0, b1) in subs {
            if b0 == s0 && b1 == s1 {
                alias = true;
            }
            if b0 < s1 && s0 < b1 {
                parts.push((b0.max(s0), b1.min(s1)));
                hit = true;
            }
        }
        if hit {
            who.push(i);
        }
    }
    if alias {
        return (Cover::Alias, who);
    }
    if parts.is_empty() {
        return (if unknown { Cover::Partial } else { Cover::None }, who);
    }
    parts.sort_unstable();
    let mut at = s0;
    for (a, b) in parts {
        if a > at {
            break;
        }
        at = at.max(b);
    }
    if at >= s1 && !unknown {
        (Cover::Full, who)
    } else {
        (Cover::Partial, who)
    }
}

/// The absolute subresource ranges of `t` (zero-length left out), or
/// `None` past [`MAX_SUBS`] or with no source.
fn ranges_of(t: &VkTexture) -> Option<Vec<(u64, u64)>> {
    let cur = t.texture();
    let src = cur.desc.source.as_ref()?;
    if src.subresources.len() > MAX_SUBS {
        return None;
    }
    Some(
        src.subresources
            .iter()
            .filter(|s| s.1 > 0)
            .map(|&(o, l)| (src.address + o, src.address + o + l))
            .collect(),
    )
}

/// The 10 s counters (bytes are source bytes of the subresources asked).
pub(super) struct Stats {
    /// Visits of superseded textures classified.
    pub visits: AtomicU64,
    pub none: AtomicU64,
    pub partial: AtomicU64,
    pub alias: AtomicU64,
    pub full: AtomicU64,
    /// Of `full`: never uploaded before (rule 3 keeps them).
    pub full_first: AtomicU64,
    /// Of `full`: named after the newest covering texture (rule 4 keeps).
    pub full_named: AtomicU64,
    /// Of `full`, by the number of newer textures over it: 1, 2-3, 4-15, 16+.
    pub full_newer: [AtomicU64; 4],
    /// Skipped by the rule: bytes and subresources.
    pub skipped: AtomicU64,
    pub skipped_subs: AtomicU64,
    /// Visits whose every asked subresource was skipped.
    pub skipped_whole: AtomicU64,
    /// Time spent classifying.
    pub ns: AtomicU64,
}

pub(super) static STATS: Stats = Stats {
    visits: AtomicU64::new(0),
    none: AtomicU64::new(0),
    partial: AtomicU64::new(0),
    alias: AtomicU64::new(0),
    full: AtomicU64::new(0),
    full_first: AtomicU64::new(0),
    full_named: AtomicU64::new(0),
    full_newer: [const { AtomicU64::new(0) }; 4],
    skipped: AtomicU64::new(0),
    skipped_subs: AtomicU64::new(0),
    skipped_whole: AtomicU64::new(0),
    ns: AtomicU64::new(0),
};

/// Skipped all time (the books line).
pub(super) static SKIPPED_TOTAL: AtomicU64 = AtomicU64::new(0);

fn newer_bucket(n: usize) -> usize {
    match n {
        0 | 1 => 0,
        2..=3 => 1,
        4..=15 => 2,
        _ => 3,
    }
}

/// Whether frame `a` is at or after frame `b` (wrapping).
fn at_or_after(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

impl Textures {
    /// The release hook's turn for `t` (its subresources asked, `subs`,
    /// ascending, after the unheld ones went): classified for the diagnostic
    /// line, and the clobbered ones taken out with the switch on. Returns
    /// whether any is left. No lock of ours is held by the caller; this takes
    /// the index's shard locks, `cur.filled` and the policy's, one at a time.
    pub(super) fn clobber_filter(
        &self,
        card: &dyn TexCard,
        t: &VkTexture,
        cur: &TexImage,
        subs: &mut Vec<u32>,
    ) -> bool {
        if subs.is_empty()
            || !t.superseded()
            || !t.sampled_only
            || t.copy_src.load(Relaxed)
            || !(diag_or_skip() || self.clobber_force.load(Relaxed))
        {
            return !subs.is_empty();
        }
        let Some(src) = cur.desc.source.as_ref() else {
            return true;
        };
        let t0 = std::time::Instant::now();
        let range = |s: u32| {
            src.subresources
                .get(s as usize)
                .filter(|r| r.1 > 0)
                .map(|&(o, l)| (src.address + o, src.address + o + l))
        };
        let (lo, hi) = subs
            .iter()
            .filter_map(|&s| range(s))
            .fold((u64::MAX, 0u64), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
        STATS.visits.fetch_add(1, Relaxed);
        let newer = if lo < hi {
            self.eager.newer_over(t.texture_id().0, lo, hi)
        } else {
            Vec::new()
        };
        let skip = skip_on() || self.clobber_force.load(Relaxed);
        let mut keep: Vec<u32> = Vec::with_capacity(subs.len());
        let mut skipped_any = false;
        {
            let walked: Vec<Option<Vec<(u64, u64)>>> = newer.iter().map(|n| ranges_of(n)).collect();
            let uploaded = lock(&cur.filled).clone();
            // A's last-named stamp, read once, only if a full cover needs it.
            let mut last_named: Option<Option<u32>> = None;
            for &s in subs.iter() {
                let Some((s0, s1)) = range(s) else {
                    keep.push(s);
                    continue;
                };
                let bytes = s1 - s0;
                let (c, who) = cover(s0, s1, &walked);
                match c {
                    Cover::None => {
                        STATS.none.fetch_add(bytes, Relaxed);
                        keep.push(s);
                    }
                    Cover::Partial => {
                        STATS.partial.fetch_add(bytes, Relaxed);
                        keep.push(s);
                    }
                    Cover::Alias => {
                        STATS.alias.fetch_add(bytes, Relaxed);
                        keep.push(s);
                    }
                    Cover::Full => {
                        STATS.full.fetch_add(bytes, Relaxed);
                        STATS.full_newer[newer_bucket(who.len())].fetch_add(bytes, Relaxed);
                        if !uploaded.contains(&s) {
                            STATS.full_first.fetch_add(bytes, Relaxed);
                            keep.push(s);
                            continue;
                        }
                        let born = who
                            .iter()
                            .map(|&i| newer[i].born)
                            .fold(None, |m: Option<u32>, b| match m {
                                Some(m) if at_or_after(m, b) => Some(m),
                                _ => Some(b),
                            })
                            .unwrap_or(0);
                        let named = *last_named.get_or_insert_with(|| {
                            card.policy()
                                .last_uses(&[t.texture_id()])
                                .first()
                                .copied()
                                .flatten()
                        });
                        if named.is_some_and(|l| at_or_after(l, born)) {
                            STATS.full_named.fetch_add(bytes, Relaxed);
                            keep.push(s);
                            continue;
                        }
                        if skip {
                            STATS.skipped.fetch_add(bytes, Relaxed);
                            STATS.skipped_subs.fetch_add(1, Relaxed);
                            SKIPPED_TOTAL.fetch_add(bytes, Relaxed);
                            skipped_any = true;
                        } else {
                            keep.push(s);
                        }
                    }
                }
            }
        }
        if skipped_any && keep.is_empty() {
            STATS.skipped_whole.fetch_add(1, Relaxed);
        }
        *subs = keep;
        STATS.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        // The newer textures' Arcs go here, with nothing held.
        drop(newer);
        !subs.is_empty()
    }
}

/// The classification runs (and the images note what they were given).
pub(super) fn diag_or_skip() -> bool {
    skip_on() || diag_on()
}

/// The 10 s line (from the hook's split, which owns the period).
pub(super) fn report() {
    let mb = |a: &AtomicU64| a.swap(0, Relaxed) >> 20;
    let visits = STATS.visits.swap(0, Relaxed);
    if visits == 0 && !skip_on() {
        return;
    }
    let none = mb(&STATS.none);
    let partial = mb(&STATS.partial);
    let alias = mb(&STATS.alias);
    let full = mb(&STATS.full);
    let full_first = mb(&STATS.full_first);
    let full_named = mb(&STATS.full_named);
    let nb: Vec<u64> = STATS.full_newer.iter().map(mb).collect();
    let skipped = mb(&STATS.skipped);
    let skipped_subs = STATS.skipped_subs.swap(0, Relaxed);
    let skipped_whole = STATS.skipped_whole.swap(0, Relaxed);
    let ms = STATS.ns.swap(0, Relaxed) / 1_000_000;
    tracing::info!(
        skip = skip_on(),
        visits,
        none_mb = none,
        partial_mb = partial,
        alias_mb = alias,
        full_mb = full,
        full_first_mb = full_first,
        full_named_mb = full_named,
        full_newer_mb = %format_args!("1:{} 2-3:{} 4-15:{} 16+:{}", nb[0], nb[1], nb[2], nb[3]),
        skipped_mb = skipped,
        skipped_subs,
        skipped_whole,
        skipped_total_mb = SKIPPED_TOTAL.load(Relaxed) >> 20,
        cpu_ms = ms,
        "vk tex clobber 10s"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_clobber_cover_full_partial_alias_none() {
        // One newer texture over all of it, at other offsets: full.
        let a = vec![Some(vec![(0x1000, 0x1800), (0x1800, 0x3000)])];
        assert_eq!(cover(0x1400, 0x2000, &a).0, Cover::Full);
        // A gap between two newer subresources: partial.
        let gap = vec![Some(vec![(0x1000, 0x1600), (0x1700, 0x3000)])];
        assert_eq!(cover(0x1400, 0x2000, &gap).0, Cover::Partial);
        // Two newer textures together cover it: full, both named.
        let two = vec![Some(vec![(0x1000, 0x1600)]), Some(vec![(0x1600, 0x3000)])];
        let (c, who) = cover(0x1400, 0x2000, &two);
        assert_eq!(c, Cover::Full);
        assert_eq!(who, vec![0, 1]);
        // A newer subresource over exactly its bytes: an alias, whatever
        // else covers it.
        let alias = vec![Some(vec![(0x1000, 0x3000)]), Some(vec![(0x1400, 0x2000)])];
        assert_eq!(cover(0x1400, 0x2000, &alias).0, Cover::Alias);
        // Envelope overlap only (no newer subresource byte over it): none.
        let none = vec![Some(vec![(0x0, 0x1000), (0x3000, 0x4000)])];
        assert_eq!(cover(0x1400, 0x2000, &none).0, Cover::None);
        // A newer texture too large to walk: never full.
        let big = vec![None, Some(vec![(0x1000, 0x3000)])];
        assert_eq!(cover(0x1400, 0x2000, &big).0, Cover::Partial);
        assert_eq!(cover(0x1400, 0x2000, &[]).0, Cover::None);
    }

    #[test]
    fn vk_cpu_clobber_frames_wrap() {
        assert!(at_or_after(5, 5));
        assert!(at_or_after(6, 5));
        assert!(!at_or_after(4, 5));
        assert!(at_or_after(2, u32::MAX - 1));
        assert_eq!(newer_bucket(1), 0);
        assert_eq!(newer_bucket(3), 1);
        assert_eq!(newer_bucket(15), 2);
        assert_eq!(newer_bucket(16), 3);
    }
}
