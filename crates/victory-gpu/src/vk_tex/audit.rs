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
    let mut ranged: Vec<Item> = items
        .iter()
        .copied()
        .filter(|i| i.source && i.end > i.start)
        .collect();
    ranged.sort_unstable_by_key(|i| (i.start, i.id));
    let mut i = 0;
    while i < ranged.len() {
        let mut end = ranged[i].end;
        let mut j = i + 1;
        while j < ranged.len() && ranged[j].start < end {
            end = end.max(ranged[j].end);
            j += 1;
        }
        let members = &ranged[i..j];
        if members.len() > 1 {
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
    r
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
    format!(
        "vk texture budget: made {} so far, released by the title {}, retired {}; live {} (resource keys {}, placed keys {}, no source {}), images {} MB | \
         overlapping live sources: same shape [{}]; same range in two formats [{}]; other [{}] | \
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
        b(&r.same_shape),
        b(&r.format_dup),
        b(&r.other),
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
