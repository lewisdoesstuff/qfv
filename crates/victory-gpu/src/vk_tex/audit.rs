//! The card-budget audit of the vk textures (WP-M23, vk-mem; note
//! `victory-notes/vk/mem-M23-card-budget.md`). Runs 1139 and 1140 took the
//! device-local heap from 5.9 to 19.5 GB (budget 15.2 GB) in ~25 s while the
//! scene loaded; this says what the live textures are made of:
//!
//! - **live by key**: `TexKey::Resource` (every production create; the title's
//!   resource object) against `TexKey::Placed` (no production caller);
//! - **overlap**: live textures whose source ranges overlap another live
//!   texture's. A cluster (overlap is transitive) is
//!   *same shape* (every member has the same description: the title made a
//!   new resource over memory an older, still-live one holds), *format
//!   duplicate* (every member has the identical range and the shapes differ:
//!   one allocation viewed in two formats, two VkImages) or *other* (partial
//!   overlap of different shapes: memory reused for something else). For each
//!   bucket: clusters, textures, the image bytes beyond the largest image of
//!   each cluster (`extra`: what one image per cluster would save) and beyond
//!   the newest texture of each (`old`: what dropping the superseded ones
//!   would save);
//! - **levels held over unmapped pages**: image bytes of levels the image
//!   holds whose source pages the title has unmapped now (what
//!   `VICTORY_VK_RESIDENCY=1`'s presence follow would let go), all textures
//!   and the ones residency may touch (sampled-only).
//!
//! The scan is `Textures::audit` (a worker thread each period, or in line at
//! an exit or a loss); the maths here is on plain numbers.

/// One live texture, as the audit sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Item {
    /// The engine id (ids count up: a larger one is a newer texture).
    pub id: u32,
    /// `TexKey::Placed` (else `Resource`).
    pub placed: bool,
    /// The texture has a source in title memory (`start..end`).
    pub source: bool,
    pub start: u64,
    pub end: u64,
    /// Hash of the description: format, extent, levels, layers, samples,
    /// usage, tiling.
    pub shape: u64,
    /// Bytes of the image (`ImagePlace::size`).
    pub image_bytes: u64,
    /// Source bytes of the levels the image holds, and of those whose pages
    /// are not all mapped.
    pub held_src_bytes: u64,
    pub unmapped_src_bytes: u64,
    /// Residency may swap this image (sampled-only usage).
    pub eligible: bool,
    /// Max resident width/height (`max(w, h) >> first_level`) for budget breakdown.
    pub res_max_dim: u32,
    /// Managed by `mips` handles (`TexKey::Handle`).
    pub is_handle: bool,
    // ---- WP-M25: superseded textures ----
    /// Set by [`analyse`]: not the newest of its overlap cluster (the cluster
    /// buckets' "old").
    pub old: bool,
    /// Set by [`analyse`]: a newer (larger id) live texture's source overlaps
    /// this one's; and the newer ones cover its whole source range.
    pub superseded: bool,
    pub covered: bool,
    /// Read for the `old` ones only, by the caller: the heap slots that name
    /// the texture (`None`: not known) and the frame it was last named in
    /// (`None`: never stamped).
    pub slots: Option<u32>,
    pub last_use: Option<u32>,
}

/// One bucket of overlap clusters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Bucket {
    pub clusters: u64,
    pub textures: u64,
    /// Image bytes beyond the largest image of each cluster.
    pub extra_bytes: u64,
    /// Image bytes beyond the newest texture's of each cluster.
    pub old_bytes: u64,
}

impl Bucket {
    fn add(&mut self, members: &[Item]) {
        let total: u64 = members.iter().map(|m| m.image_bytes).sum();
        let largest = members.iter().map(|m| m.image_bytes).max().unwrap_or(0);
        let newest = members
            .iter()
            .max_by_key(|m| m.id)
            .map_or(0, |m| m.image_bytes);
        self.clusters += 1;
        self.textures += members.len() as u64;
        self.extra_bytes += total - largest;
        self.old_bytes += total - newest;
    }
}

/// Textures and their image bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub textures: u64,
    pub bytes: u64,
}

impl Tally {
    fn add(&mut self, bytes: u64) {
        self.textures += 1;
        self.bytes += bytes;
    }
}

/// Last use younger than this many frames: "recent" (bucket 0).
pub(crate) const AGE_RECENT: u32 = 60;
/// Last use at least this many frames back: "idle" (bucket 2); between the
/// two, bucket 1; never stamped, bucket 3.
pub(crate) const AGE_IDLE: u32 = 600;
/// The age buckets: `<AGE_RECENT`, `AGE_RECENT..AGE_IDLE`, `>=AGE_IDLE`, never.
pub(crate) const AGES: usize = 4;
pub(crate) const AGE_NAMES: [&str; AGES] = ["<60", "60-600", ">=600", "never"];

/// The age bucket of a texture last named in frame `last` at clock `now`
/// (wrapping; a stamp ahead of the clock is recent).
pub(crate) fn age_bucket(now: u32, last: Option<u32>) -> usize {
    let Some(last) = last else { return 3 };
    let age = now.wrapping_sub(last);
    if age > i32::MAX as u32 || age < AGE_RECENT {
        0
    } else if age < AGE_IDLE {
        1
    } else {
        2
    }
}

/// WP-M25: what the textures a newer one has superseded are, and how many of
/// them the title could still be using.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Superseded {
    /// The cluster buckets' old members (every member but the newest of each
    /// overlap cluster): all, those named by no heap slot, and by last use.
    pub old: Tally,
    pub old_unnamed: Tally,
    pub old_by_age: [Tally; AGES],
    pub old_unnamed_by_age: [Tally; AGES],
    /// Textures a newer live texture's source overlaps directly (a subset of
    /// the old ones), and those whose whole range the newer ones cover.
    pub direct: Tally,
    pub direct_covered: Tally,
    /// The retirable candidates by last use: directly overlapped by a newer
    /// texture, sampled-only, named by no heap slot.
    pub retirable_by_age: [Tally; AGES],
    /// The heap slots were read for the old textures (else the "no slot"
    /// figures are 0 because nothing was asked).
    pub slots_known: bool,
}

/// What the audit found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Report {
    pub live: u64,
    pub resource: u64,
    pub placed: u64,
    pub no_source: u64,
    pub image_bytes: u64,
    /// Overlap clusters: same shape, format duplicates, the rest.
    pub same_shape: Bucket,
    pub format_dup: Bucket,
    pub other: Bucket,
    /// Textures holding a level over unmapped pages; the source bytes of
    /// those levels; the image bytes they stand for (the image's bytes in
    /// proportion to the unmapped share of its held source bytes); and the
    /// image bytes of the textures residency may touch.
    pub unmapped_textures: u64,
    pub unmapped_src_bytes: u64,
    pub unmapped_image_bytes: u64,
    pub unmapped_image_bytes_eligible: u64,
    /// WP-M25: set by the caller from [`tally`] once the old textures' slots
    /// and last uses are read.
    pub sup: Superseded,
    /// Bytes by category: `[non_elig, elig_2k+, elig_1k, elig_512, elig_<512, handles]`.
    pub split_bytes: [u64; 6],
}

/// WP-M25: the superseded-texture figures of `items` at clock `now`. Reads
/// the flags [`analyse`] set and the slots and last uses the caller filled
/// in for the old ones.
pub(crate) fn tally(items: &[Item], now: u32) -> Superseded {
    let mut s = Superseded::default();
    for it in items {
        let age = age_bucket(now, it.last_use);
        let unnamed = it.slots == Some(0);
        if it.old {
            s.old.add(it.image_bytes);
            s.old_by_age[age].add(it.image_bytes);
            if unnamed {
                s.old_unnamed.add(it.image_bytes);
                s.old_unnamed_by_age[age].add(it.image_bytes);
            }
        }
        if it.superseded {
            s.direct.add(it.image_bytes);
            if it.covered {
                s.direct_covered.add(it.image_bytes);
            }
            if it.eligible && unnamed {
                s.retirable_by_age[age].add(it.image_bytes);
            }
        }
    }
    s.slots_known = s.old.textures == 0 || items.iter().any(|i| i.old && i.slots.is_some());
    s
}

/// Sets `superseded` and `covered` on every item with a source: a newer (larger
/// id) item's source range overlaps it, and the newer ones' ranges together
/// cover all of it. Items are taken newest first; `union` is the merged
/// ranges of the ones taken so far, so one lookup says what overlaps.
fn mark_superseded(items: &mut [Item]) {
    use std::collections::BTreeMap;
    use std::ops::Bound::Excluded;
    let mut order: Vec<usize> = (0..items.len())
        .filter(|&k| items[k].source && items[k].end > items[k].start)
        .collect();
    order.sort_unstable_by_key(|&k| std::cmp::Reverse(items[k].id));
    let mut union: BTreeMap<u64, u64> = BTreeMap::new();
    for k in order {
        let (s, e) = (items[k].start, items[k].end);
        // Bytes of [s, e) inside the union: the range that starts at or
        // before `s` (it may reach in), then those that start inside.
        let mut covered = 0;
        if let Some((_, &b)) = union.range(..=s).next_back()
            && b > s
        {
            covered += b.min(e) - s;
        }
        for (&a, &b) in union.range((Excluded(s), Excluded(e))) {
            covered += b.min(e) - a;
        }
        if covered > 0 {
            items[k].superseded = true;
            items[k].covered = covered >= e - s;
        }
        // Into the union, merged with whatever it overlaps or touches.
        let (mut ms, mut me) = (s, e);
        if let Some((&a, &b)) = union.range(..=s).next_back()
            && b >= s
        {
            ms = a;
            me = me.max(b);
            union.remove(&a);
        }
        while let Some((&a, &b)) = union.range(ms..=me).next() {
            me = me.max(b);
            union.remove(&a);
        }
        union.insert(ms, me);
    }
}

/// Image bytes that stand for `unmapped` of `held` source bytes of an image
/// of `image` bytes (0 when it holds none).
pub(crate) fn share(image: u64, unmapped: u64, held: u64) -> u64 {
    if held == 0 {
        return 0;
    }
    let part = u128::from(image) * u128::from(unmapped.min(held)) / u128::from(held);
    part as u64
}

/// The audit of `items` (reordered).
pub(crate) fn analyse(items: &mut [Item]) -> Report {
    let mut r = Report::default();
    for it in items.iter() {
        r.live += 1;
        if it.placed {
            r.placed += 1;
        } else {
            r.resource += 1;
        }
        if !it.source {
            r.no_source += 1;
        }
        r.image_bytes += it.image_bytes;
        add_split(&mut r.split_bytes, it);
        if it.unmapped_src_bytes > 0 {
            r.unmapped_textures += 1;
            r.unmapped_src_bytes += it.unmapped_src_bytes;
            let img = share(it.image_bytes, it.unmapped_src_bytes, it.held_src_bytes);
            r.unmapped_image_bytes += img;
            if it.eligible {
                r.unmapped_image_bytes_eligible += img;
            }
        }
    }
    // Overlap: sorted by start, a texture joins the cluster while it starts
    // before the cluster's end (touching ranges do not overlap).
    let mut ranged: Vec<usize> = (0..items.len())
        .filter(|&k| items[k].source && items[k].end > items[k].start)
        .collect();
    ranged.sort_unstable_by_key(|&k| (items[k].start, items[k].id));
    let mut i = 0;
    while i < ranged.len() {
        let mut end = items[ranged[i]].end;
        let mut j = i + 1;
        while j < ranged.len() && items[ranged[j]].start < end {
            end = end.max(items[ranged[j]].end);
            j += 1;
        }
        if j - i > 1 {
            let members: Vec<Item> = ranged[i..j].iter().map(|&k| items[k]).collect();
            let newest = members.iter().map(|m| m.id).max().unwrap_or(0);
            for &k in &ranged[i..j] {
                items[k].old = items[k].id != newest;
            }
            let members = &members[..];
            let first = members[0];
            let same_shape = members.iter().all(|m| m.shape == first.shape);
            let same_range = members
                .iter()
                .all(|m| m.start == first.start && m.end == first.end);
            if same_shape {
                r.same_shape.add(members);
            } else if same_range {
                r.format_dup.add(members);
            } else {
                r.other.add(members);
            }
        }
        i = j;
    }
    mark_superseded(items);
    r
}

/// The audit without its diagnostic parts (the default since run 1624, where
/// the full pass took ~1 s every 5 s over ~227k textures): the live counts and
/// the superseded flags the stale and shrink decisions read; no overlap
/// clusters (so no `old`), and the unmapped figures stay 0 (the caller does
/// not read the page tables). `VICTORY_VK_TEX_BUDGET_VERBOSE=1` runs
/// [`analyse`].
pub(crate) fn analyse_lean(items: &mut [Item]) -> Report {
    let mut r = Report::default();
    for it in items.iter() {
        r.live += 1;
        if it.placed {
            r.placed += 1;
        } else {
            r.resource += 1;
        }
        if !it.source {
            r.no_source += 1;
        }
        r.image_bytes += it.image_bytes;
        add_split(&mut r.split_bytes, it);
    }
    mark_superseded(items);
    r
}

fn add_split(split: &mut [u64; 6], it: &Item) {
    if it.is_handle {
        split[5] += it.image_bytes;
    }
    if !it.eligible {
        split[0] += it.image_bytes;
    } else if it.res_max_dim >= 2048 {
        split[1] += it.image_bytes;
    } else if it.res_max_dim >= 1024 {
        split[2] += it.image_bytes;
    } else if it.res_max_dim >= 512 {
        split[3] += it.image_bytes;
    } else {
        split[4] += it.image_bytes;
    }
}

const MB: u64 = 1 << 20;

/// The table's all-time counts: textures made, released by the title, and
/// retired (their images given back).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Life {
    pub created: u64,
    /// `Counters::src_unguarded`: bumped by `Textures::release` when the title
    /// drops a resource that had a live texture, whatever the texture's kind
    /// (one with a source or without). Textures dropped without a Release (a
    /// list's last Arc, retired unreleased) are not counted: that is
    /// `retired_unreleased`, inside `retired`.
    pub released: u64,
    pub retired: u64,
}

/// What the card holds besides the textures' own bytes: the image arena's
/// blocks (from the driver, and the part in use) and the sparse pool's blocks
/// (and the free backings in them). `None`: not read (a lock was busy).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Arenas {
    pub image_driver: Option<u64>,
    pub image_used: Option<u64>,
    pub pool_blocks: Option<u64>,
    pub pool_free: Option<u64>,
}

fn mb(x: Option<u64>) -> String {
    x.map_or_else(|| "?".into(), |b| (b / MB).to_string())
}

/// The log line.
pub(crate) fn format_line(
    r: &Report,
    pending_textures: u64,
    pending_subs: u64,
    life: Life,
    card: Arenas,
    audit_ms: u64,
) -> String {
    let b = |x: &Bucket| {
        format!(
            "{} clusters, {} textures, extra {} MB, old {} MB",
            x.clusters,
            x.textures,
            x.extra_bytes / MB,
            x.old_bytes / MB
        )
    };
    let tally = |x: &Tally| format!("{} textures, {} MB", x.textures, x.bytes / MB);
    let ages = |a: &[Tally; AGES]| {
        AGE_NAMES
            .iter()
            .zip(a)
            .map(|(n, t)| format!("{n} frames [{}]", tally(t)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let s = &r.sup;
    let superseded = format!(
        "old in clusters [{}]; of them named by no heap slot [{}] (slots {}); old by last named: {}; no slot and last named: {}; \
         directly overlapped by a newer texture [{}], covered whole [{}]; retirable (directly overlapped, sampled-only, no slot) by last named: {}",
        tally(&s.old),
        tally(&s.old_unnamed),
        if s.slots_known { "read" } else { "not read" },
        ages(&s.old_by_age),
        ages(&s.old_unnamed_by_age),
        tally(&s.direct),
        tally(&s.direct_covered),
        ages(&s.retirable_by_age),
    );
    format!(
        "vk texture budget: made {} so far, released by the title {}, retired {}; live {} (resource keys {}, placed keys {}, no source {}), images {} MB (split: non_elig={}MB 2k+={}MB 1k={}MB 512={}MB <512={}MB handles={}MB) | \
         overlapping live sources: same shape [{}]; same range in two formats [{}]; other [{}] | \
         superseded: {} | \
         levels held over unmapped pages: {} textures, {} MB of source, ~{} MB of image (~{} MB in textures residency may swap) | \
         upload backlog: {} textures, {} subresources | \
         card: image arena {} MB from the driver, {} MB in use; sparse pool {} MB in blocks, {} MB free backings | \
         this pass took {} ms",
        life.created,
        life.released,
        life.retired,
        r.live,
        r.resource,
        r.placed,
        r.no_source,
        r.image_bytes / MB,
        r.split_bytes[0] / MB,
        r.split_bytes[1] / MB,
        r.split_bytes[2] / MB,
        r.split_bytes[3] / MB,
        r.split_bytes[4] / MB,
        r.split_bytes[5] / MB,
        b(&r.same_shape),
        b(&r.format_dup),
        b(&r.other),
        superseded,
        r.unmapped_textures,
        r.unmapped_src_bytes / MB,
        r.unmapped_image_bytes / MB,
        r.unmapped_image_bytes_eligible / MB,
        pending_textures,
        pending_subs,
        mb(card.image_driver),
        mb(card.image_used),
        mb(card.pool_blocks),
        mb(card.pool_free),
        audit_ms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(id: u32, start: u64, end: u64, shape: u64, image: u64) -> Item {
        Item {
            id,
            source: true,
            start,
            end,
            shape,
            image_bytes: image,
            ..Item::default()
        }
    }

    #[test]
    fn disjoint_and_touching_sources_form_no_cluster() {
        let mut v = [
            tex(1, 0x1000, 0x2000, 7, 100),
            tex(2, 0x2000, 0x3000, 7, 100),
            tex(3, 0x9000, 0xa000, 8, 100),
        ];
        let r = analyse(&mut v);
        assert_eq!(r.live, 3);
        assert_eq!(r.same_shape, Bucket::default());
        assert_eq!(r.format_dup, Bucket::default());
        assert_eq!(r.other, Bucket::default());
    }

    #[test]
    fn a_new_texture_of_the_same_shape_over_a_live_one_is_a_same_shape_cluster() {
        let mut v = [
            tex(5, 0x10000, 0x30000, 7, 4 << 20),
            tex(9, 0x10000, 0x30000, 7, 4 << 20),
            tex(12, 0x10000, 0x30000, 7, 4 << 20),
        ];
        let r = analyse(&mut v);
        assert_eq!(r.same_shape.clusters, 1);
        assert_eq!(r.same_shape.textures, 3);
        assert_eq!(r.same_shape.extra_bytes, 8 << 20);
        assert_eq!(r.same_shape.old_bytes, 8 << 20);
        assert_eq!(r.format_dup, Bucket::default());
    }

    #[test]
    fn one_range_in_two_formats_is_a_format_duplicate() {
        // 1125's R32_UINT / R9G9B9E5 pair: the same bytes, two images.
        let mut v = [
            tex(1, 0x40000, 0x80000, 1, 6 << 20),
            tex(2, 0x40000, 0x80000, 2, 6 << 20),
        ];
        let r = analyse(&mut v);
        assert_eq!(r.format_dup.clusters, 1);
        assert_eq!(r.format_dup.textures, 2);
        assert_eq!(r.format_dup.extra_bytes, 6 << 20);
        assert_eq!(r.same_shape, Bucket::default());
        assert_eq!(r.other, Bucket::default());
    }

    #[test]
    fn partial_overlap_of_different_shapes_is_other_and_chains_are_one_cluster() {
        // A overlaps B, B overlaps C, A and C do not touch: one cluster of 3.
        let mut v = [
            tex(1, 0, 0x4000, 1, 10),
            tex(2, 0x3000, 0x8000, 2, 30),
            tex(3, 0x7000, 0xa000, 3, 20),
            tex(4, 0x20000, 0x21000, 1, 5),
        ];
        let r = analyse(&mut v);
        assert_eq!(r.other.clusters, 1);
        assert_eq!(r.other.textures, 3);
        assert_eq!(r.other.extra_bytes, 10 + 20);
        // The newest (id 3) is 20: the older ones are 10 + 30.
        assert_eq!(r.other.old_bytes, 10 + 30);
        assert_eq!(r.same_shape.clusters + r.format_dup.clusters, 0);
    }

    #[test]
    fn a_range_inside_a_long_one_stays_in_its_cluster() {
        let mut v = [
            tex(1, 0, 0x10000, 1, 100),
            tex(2, 0x1000, 0x2000, 2, 10),
            tex(3, 0x8000, 0x9000, 3, 10),
            tex(4, 0x11000, 0x12000, 4, 10),
        ];
        let r = analyse(&mut v);
        assert_eq!(r.other.clusters, 1);
        assert_eq!(r.other.textures, 3);
    }

    #[test]
    fn two_clusters_are_counted_apart() {
        let mut v = [
            tex(1, 0, 0x1000, 1, 10),
            tex(2, 0, 0x1000, 1, 10),
            tex(3, 0x5000, 0x6000, 2, 20),
            tex(4, 0x5000, 0x6000, 3, 20),
        ];
        let r = analyse(&mut v);
        assert_eq!(r.same_shape.clusters, 1);
        assert_eq!(r.format_dup.clusters, 1);
    }

    #[test]
    fn live_counts_split_by_key_and_by_source() {
        let mut v = [
            tex(1, 0, 0x1000, 1, 100),
            Item {
                id: 2,
                placed: true,
                source: true,
                start: 0x9000,
                end: 0xa000,
                image_bytes: 50,
                ..Item::default()
            },
            Item {
                id: 3,
                image_bytes: 7,
                ..Item::default()
            },
        ];
        let r = analyse(&mut v);
        assert_eq!(
            (r.live, r.resource, r.placed, r.no_source, r.image_bytes),
            (3, 2, 1, 1, 157)
        );
        // No source: never in a cluster.
        assert_eq!(r.other, Bucket::default());
    }

    #[test]
    fn unmapped_levels_count_their_share_of_the_image() {
        assert_eq!(share(100, 50, 200), 25);
        assert_eq!(share(100, 300, 200), 100, "never more than the image");
        assert_eq!(share(100, 10, 0), 0);
        assert_eq!(share(u64::MAX, 1, 2), u64::MAX / 2);
        let mut v = [
            Item {
                id: 1,
                source: true,
                end: 1,
                image_bytes: 1000,
                held_src_bytes: 400,
                unmapped_src_bytes: 100,
                eligible: true,
                ..Item::default()
            },
            Item {
                id: 2,
                source: true,
                start: 5,
                end: 9,
                image_bytes: 1000,
                held_src_bytes: 400,
                unmapped_src_bytes: 200,
                eligible: false,
                ..Item::default()
            },
            Item {
                id: 3,
                image_bytes: 1000,
                held_src_bytes: 400,
                ..Item::default()
            },
        ];
        let r = analyse(&mut v);
        assert_eq!(r.unmapped_textures, 2);
        assert_eq!(r.unmapped_src_bytes, 300);
        assert_eq!(r.unmapped_image_bytes, 250 + 500);
        assert_eq!(r.unmapped_image_bytes_eligible, 250);
    }

    fn flags(items: &[Item]) -> Vec<(u32, bool, bool, bool)> {
        let mut v: Vec<_> = items
            .iter()
            .map(|i| (i.id, i.old, i.superseded, i.covered))
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn a_texture_is_superseded_only_by_a_newer_one_that_overlaps_it() {
        // The chain of a test above: A (id 3) over B (id 1) over-by C (id 2).
        // The cluster's old members are everything but A (ids 1 and 2), but C
        // overlaps only B, which is older: only B has a newer texture over it.
        let mut v = [
            tex(3, 0, 0x4000, 1, 10),
            tex(1, 0x3000, 0x8000, 2, 30),
            tex(2, 0x7000, 0xa000, 3, 20),
        ];
        analyse(&mut v);
        assert_eq!(
            flags(&v),
            vec![
                (1, true, true, false), // overlapped at both ends, the middle is free
                (2, true, false, false),
                (3, false, false, false)
            ]
        );
    }

    /// The lean pass sets the same superseded and covered flags and the same
    /// live counts as the full one; only the clusters (`old`) and the unmapped
    /// figures are left out.
    #[test]
    fn the_lean_pass_marks_the_same_superseded_textures() {
        let mk = || {
            let mut v = vec![
                tex(1, 0x1000, 0x2000, 1, 10),
                tex(2, 0x0, 0x3000, 2, 10),
                tex(5, 0x10000, 0x13000, 3, 10),
                tex(3, 0x10000, 0x11800, 4, 10),
                tex(4, 0x11800, 0x13000, 4, 10),
                tex(6, 0x20000, 0x22000, 5, 10),
                tex(9, 0x21000, 0x23000, 6, 10),
                tex(7, 0x40000, 0x41000, 7, 10),
            ];
            v.push(Item {
                id: 8,
                placed: true,
                image_bytes: 3,
                ..Item::default()
            });
            v
        };
        let (mut full, mut lean) = (mk(), mk());
        let rf = analyse(&mut full);
        let rl = analyse_lean(&mut lean);
        let sc = |v: &[Item]| {
            let mut s: Vec<_> = v.iter().map(|i| (i.id, i.superseded, i.covered)).collect();
            s.sort_unstable();
            s
        };
        assert_eq!(sc(&full), sc(&lean));
        assert!(lean.iter().all(|i| !i.old));
        assert_eq!(
            (
                rl.live,
                rl.resource,
                rl.placed,
                rl.no_source,
                rl.image_bytes
            ),
            (
                rf.live,
                rf.resource,
                rf.placed,
                rf.no_source,
                rf.image_bytes
            )
        );
        assert_eq!(rl.same_shape, Bucket::default());
    }

    #[test]
    fn a_range_the_newer_textures_cover_whole_is_covered() {
        // id 1 sits inside id 2; ids 3 and 4 sit inside id 5; id 6 is only
        // half covered (by id 9); id 7 is alone.
        let mut v = [
            tex(1, 0x1000, 0x2000, 1, 10),
            tex(2, 0x0, 0x3000, 2, 10),
            tex(5, 0x10000, 0x13000, 3, 10),
            tex(3, 0x10000, 0x11800, 4, 10),
            tex(4, 0x11800, 0x13000, 4, 10),
            tex(6, 0x20000, 0x22000, 5, 10),
            tex(9, 0x21000, 0x23000, 6, 10),
            tex(7, 0x40000, 0x41000, 7, 10),
        ];
        analyse(&mut v);
        let f = |id: u32| {
            *flags(&v)
                .iter()
                .find(|t| t.0 == id)
                .expect("the id is there")
        };
        assert_eq!(f(1), (1, true, true, true), "inside a newer one");
        assert_eq!(f(2), (2, false, false, false), "the newest of its cluster");
        // id 5 is the newest of its three: nothing is over it; 3 and 4 are older.
        assert_eq!(f(5), (5, false, false, false));
        assert_eq!(f(3), (3, true, true, true), "covered by id 5 whole");
        assert_eq!(f(4), (4, true, true, true));
        assert_eq!(f(6), (6, true, true, false), "half covered");
        assert_eq!(f(9), (9, false, false, false));
        assert_eq!(f(7), (7, false, false, false), "no neighbour");
    }

    #[test]
    fn newer_ranges_that_touch_cover_what_they_span_and_a_gap_does_not() {
        let mut v = [
            tex(1, 0, 0x3000, 1, 10),
            tex(5, 0, 0x1000, 2, 10),
            tex(6, 0x1000, 0x2000, 3, 10),
            tex(7, 0x2000, 0x3000, 4, 10),
            tex(2, 0x10000, 0x13000, 1, 10),
            tex(8, 0x10000, 0x11000, 2, 10),
            tex(9, 0x12000, 0x13000, 3, 10),
        ];
        analyse(&mut v);
        let f = |id: u32| *flags(&v).iter().find(|t| t.0 == id).unwrap();
        assert_eq!(f(1), (1, true, true, true), "three pieces meet over it");
        assert_eq!(f(2), (2, true, true, false), "a gap between the two");
    }

    #[test]
    fn the_same_range_in_two_formats_supersedes_the_older() {
        let mut v = [
            tex(1, 0x40000, 0x80000, 1, 6),
            tex(2, 0x40000, 0x80000, 2, 6),
        ];
        analyse(&mut v);
        assert_eq!(
            flags(&v),
            vec![(1, true, true, true), (2, false, false, false)]
        );
    }

    #[test]
    fn age_buckets_use_the_wrapping_clock() {
        assert_eq!(age_bucket(1000, Some(1000)), 0);
        assert_eq!(age_bucket(1000, Some(941)), 0);
        assert_eq!(age_bucket(1000, Some(940)), 1, "60 frames back");
        assert_eq!(age_bucket(1000, Some(401)), 1);
        assert_eq!(age_bucket(1000, Some(400)), 2, "600 frames back");
        assert_eq!(age_bucket(1000, Some(0)), 2);
        assert_eq!(age_bucket(1000, None), 3);
        // Stamped ahead of the clock: recent. Across the wrap: 20 frames.
        assert_eq!(age_bucket(1000, Some(1005)), 0);
        assert_eq!(age_bucket(10, Some(u32::MAX - 9)), 0);
        assert_eq!(age_bucket(400, Some(u32::MAX - 100)), 1, "501 frames");
    }

    #[test]
    fn the_tally_splits_the_old_by_slot_and_by_last_use() {
        let named = |n| Some(n);
        let mut v = [
            // The newest of the cluster: counted nowhere.
            tex(9, 0, 0x1000, 1, 1000),
            // Old, named by 2 slots, used 10 frames ago.
            Item {
                slots: named(2),
                last_use: Some(990),
                eligible: true,
                ..tex(8, 0, 0x1000, 2, 500)
            },
            // Old, no slot, 300 frames ago: direct, sampled-only.
            Item {
                slots: named(0),
                last_use: Some(700),
                eligible: true,
                ..tex(7, 0, 0x1000, 3, 400)
            },
            // Old, no slot, 900 frames ago, a render target (not eligible).
            Item {
                slots: named(0),
                last_use: Some(100),
                eligible: false,
                ..tex(6, 0, 0x1000, 4, 300)
            },
            // Old, no slot, never stamped.
            Item {
                slots: named(0),
                last_use: None,
                eligible: true,
                ..tex(5, 0, 0x1000, 5, 200)
            },
        ];
        // The flags come from analyse (all five overlap, 9 is newest); the
        // slots and uses were filled in above (analyse leaves them alone).
        analyse(&mut v);
        assert!(v.iter().filter(|i| i.old).count() == 4);
        let s = tally(&v, 1000);
        let t = |n, b| Tally {
            textures: n,
            bytes: b,
        };
        assert_eq!(s.old, t(4, 1400));
        assert_eq!(s.old_unnamed, t(3, 900));
        assert_eq!(s.old_by_age, [t(1, 500), t(1, 400), t(1, 300), t(1, 200)]);
        assert_eq!(
            s.old_unnamed_by_age,
            [t(0, 0), t(1, 400), t(1, 300), t(1, 200)]
        );
        // Every old one is directly under id 9 (and the others newer than it).
        assert_eq!(s.direct, t(4, 1400));
        assert_eq!(s.direct_covered, t(4, 1400));
        // Retirable: direct, sampled-only, no slot: ids 7 and 5.
        assert_eq!(s.retirable_by_age, [t(0, 0), t(1, 400), t(0, 0), t(1, 200)]);
        assert!(s.slots_known);
        // Nothing read for the slots: the "no slot" figures stay 0 and say so.
        let mut w = v;
        for i in &mut w {
            i.slots = None;
        }
        let s = tally(&w, 1000);
        assert!(!s.slots_known);
        assert_eq!(s.old_unnamed, Tally::default());
        assert_eq!(s.retirable_by_age, [Tally::default(); AGES]);
        assert_eq!(s.old, t(4, 1400));
    }

    /// The pass runs on a worker thread beside the title (run 1150: 51k
    /// textures, 32 ms before the superseded maths; the pass may take ~100 ms).
    #[test]
    fn the_maths_on_51k_textures_with_long_chains_is_fast() {
        let mut v: Vec<Item> = (0..51_000u32)
            .map(|i| {
                // Chains of ~30 textures that each reach into the next one,
                // ids interleaved so no chain is in id order.
                let chain = u64::from(i / 30);
                let at = u64::from(i % 30);
                let start = chain * 0x40_0000 + at * 0x8000;
                Item {
                    slots: Some(i % 3),
                    last_use: Some(i % 2000),
                    eligible: true,
                    ..tex(
                        i.wrapping_mul(2_654_435_761),
                        start,
                        start + 0x10000,
                        u64::from(i % 7),
                        4096,
                    )
                }
            })
            .collect();
        let t0 = std::time::Instant::now();
        let r = analyse(&mut v);
        let s = tally(&v, 2000);
        let took = t0.elapsed();
        assert!(r.other.clusters > 1_000 && s.direct.textures > 30_000);
        // An unoptimised test build on a shared machine took ~230 ms here; the
        // optimised build is an order of magnitude less (the line's "this pass
        // took" says). The bound only catches a quadratic step.
        eprintln!("analyse + tally of 51k textures: {took:?}");
        assert!(took.as_millis() < 2000, "{took:?}");
    }

    #[test]
    fn the_superseded_figures_are_in_the_line() {
        let mut v = [
            Item {
                slots: Some(0),
                last_use: Some(0),
                eligible: true,
                ..tex(1, 0x10000, 0x20000, 1, 8 * MB)
            },
            tex(2, 0x10000, 0x20000, 1, 8 * MB),
        ];
        let mut r = analyse(&mut v);
        r.sup = tally(&v, 5000);
        let line = format_line(&r, 0, 0, Life::default(), Arenas::default(), 1);
        for want in [
            "superseded: old in clusters [1 textures, 8 MB]; of them named by no heap slot [1 textures, 8 MB] (slots read); ",
            ">=600 frames [1 textures, 8 MB]",
            "directly overlapped by a newer texture [1 textures, 8 MB], covered whole [1 textures, 8 MB]; retirable (directly overlapped, sampled-only, no slot) by last named: <60 frames [0 textures, 0 MB], 60-600 frames [0 textures, 0 MB], >=600 frames [1 textures, 8 MB]",
        ] {
            assert!(line.contains(want), "missing {want:?} in {line}");
        }
    }

    #[test]
    fn the_line_names_every_figure() {
        let mut v = [
            tex(1, 0x10000, 0x20000, 1, 8 * MB),
            tex(2, 0x10000, 0x20000, 2, 8 * MB),
        ];
        let life = Life {
            created: 48073,
            released: 19,
            retired: 4,
        };
        let card = Arenas {
            image_driver: Some(14_000 * MB),
            image_used: Some(13_000 * MB),
            pool_blocks: Some(2_048 * MB),
            pool_free: None,
        };
        let line = format_line(&analyse(&mut v), 12, 345, life, card, 37);
        for want in [
            "made 48073 so far, released by the title 19, retired 4; live 2 (resource keys 2, placed keys 0, no source 0), images 16 MB",
            "same shape [0 clusters, 0 textures, extra 0 MB, old 0 MB]",
            "same range in two formats [1 clusters, 2 textures, extra 8 MB, old 8 MB]",
            "levels held over unmapped pages: 0 textures",
            "upload backlog: 12 textures, 345 subresources",
            "card: image arena 14000 MB from the driver, 13000 MB in use; sparse pool 2048 MB in blocks, ? MB free backings",
            "this pass took 37 ms",
        ] {
            assert!(line.contains(want), "missing {want:?} in {line}");
        }
    }
}
