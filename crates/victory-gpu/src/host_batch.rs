// Batch::texture_due lives here; `mod tests` is already taken at the top of this file
use super::{Batch, COALESCE, bulk_ask, bulk_written, covered, cut_range, push_range};
use std::sync::Arc;

/// A big copy ([`super::a_bulk`]) is asked whole once a submission: the
/// first ask is all of it, later ones are done; a title write into it
/// (and only into it) makes the next ask whole again.
#[test]
fn a_big_copy_is_refreshed_whole_once_until_written() {
    let mut bulk = crate::heap_spans::Map::default();
    let (a, b) = (1usize, 2usize);
    let (span_a, span_b) = ((0x1000_0000, 0x1ae0_0000), (0x4000_0000, 0x4800_0000));
    assert_eq!(
        bulk_ask(&mut bulk, a, span_a),
        Some((0x1000_0000, 0xae0_0000))
    );
    assert_eq!(
        bulk_ask(&mut bulk, a, span_a),
        None,
        "done in this submission"
    );
    assert_eq!(
        bulk_ask(&mut bulk, b, span_b),
        Some((0x4000_0000, 0x800_0000))
    );
    // A title copy into neither, then into the first only.
    assert_eq!(bulk_written(&mut bulk, 0x2000_0000, 0x2000_1000), 0);
    assert_eq!(bulk_ask(&mut bulk, a, span_a), None);
    assert_eq!(bulk_written(&mut bulk, 0x1ad0_0000, 0x1ae0_0010), 1);
    assert_eq!(
        bulk_ask(&mut bulk, a, span_a),
        Some((0x1000_0000, 0xae0_0000)),
        "whole again"
    );
    assert_eq!(bulk_ask(&mut bulk, b, span_b), None);
    // Touching its end only: not written.
    assert_eq!(bulk_written(&mut bulk, 0x1ae0_0000, 0x1ae0_1000), 0);
}

/// The ranges' bytes, one by one (the model).
fn bytes(ranges: &[(usize, usize)]) -> std::collections::BTreeSet<usize> {
    ranges.iter().flat_map(|&(a, b)| a..b).collect()
}

/// Distant ranges of a copy stay apart; within a page's gap they join,
/// and a range that bridges several joins them all (after upstream
/// #2428's test, with the 64 KiB page).
#[test]
fn ranges_of_a_copy_stay_disjoint() {
    const P: usize = crate::watch::PAGE;
    let mut rs = vec![];
    push_range(&mut rs, COALESCE, 0x10_0000, 0x10_1000);
    push_range(&mut rs, COALESCE, 0x400_0000, 0x400_1000);
    assert_eq!(rs, [(0x10_0000, 0x10_1000), (0x400_0000, 0x400_1000)]);
    assert!(covered(&rs, 0x10_0000, 0x10_1000));
    assert!(!covered(&rs, 0x10_0000, 0x20_0000));
    // A page's gap joins ...
    push_range(&mut rs, COALESCE, 0x10_1000 + P, 0x10_2000 + P);
    assert_eq!(rs, [(0x10_0000, 0x10_2000 + P), (0x400_0000, 0x400_1000)]);
    // ... a page and a byte more does not.
    push_range(
        &mut rs,
        COALESCE,
        0x10_2000 + 2 * P + 1,
        0x10_2900 + 2 * P + 1,
    );
    assert_eq!(rs.len(), 3);
    // One range over all of them joins them.
    push_range(&mut rs, COALESCE, 0x10_3000 + P, 0x500_0000);
    assert_eq!(rs, [(0x10_0000, 0x500_0000)]);
    assert!(covered(&rs, 0x20_0000, 0x4f0_0000));
}

/// Against a byte-set model, over random sequences: with no gap, the
/// ranges hold exactly the bytes pushed and not cut, sorted and apart;
/// `covered` answers as the model. With a gap, every pushed byte is
/// held and the ranges stay sorted and more than the gap apart.
#[test]
fn ranges_match_a_model() {
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    for gap in [0, 64] {
        for _ in 0..200 {
            let (mut rs, mut model) = (Vec::new(), std::collections::BTreeSet::new());
            for _ in 0..40 {
                let a = next() % 4096;
                let b = a + 1 + next() % 200;
                if gap == 0 && next() % 4 == 0 {
                    cut_range(&mut rs, a, b);
                    for x in a..b {
                        model.remove(&x);
                    }
                } else {
                    push_range(&mut rs, gap, a, b);
                    model.extend(a..b);
                }
                assert!(rs.windows(2).all(|w| w[0].1 + gap < w[1].0), "{rs:?}");
                assert!(rs.iter().all(|r| r.0 < r.1));
                let held = bytes(&rs);
                if gap == 0 {
                    assert_eq!(held, model);
                } else {
                    assert!(model.is_subset(&held));
                }
                let (a, b) = (next() % 4096, 0);
                let b = a + 1 + b + next() % 300;
                assert_eq!(
                    covered(&rs, a, b),
                    (a..b).all(|x| held.contains(&x)) && rs.iter().any(|r| r.0 <= a && b <= r.1)
                );
            }
        }
    }
}

/// A title buffer copy of ours takes exactly its bytes out of the
/// ranges copied: the parts beside it stay up to date.
#[test]
fn a_cut_keeps_both_sides() {
    let mut rs = vec![(0, 100), (200, 300)];
    cut_range(&mut rs, 50, 250);
    assert_eq!(rs, [(0, 50), (250, 300)]);
    cut_range(&mut rs, 0, 50);
    assert_eq!(rs, [(250, 300)]);
    cut_range(&mut rs, 260, 270);
    assert_eq!(rs, [(250, 260), (270, 300)]);
}

#[test]
fn a_texture_is_checked_once_per_submission() {
    let mut batch = Batch::default();
    let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
    // The first list sampling each texture checks it ...
    assert!(batch.texture_due(&a));
    assert!(batch.texture_due(&b));
    // ... later lists of the same submission do not.
    assert!(!batch.texture_due(&a));
    assert!(!batch.texture_due(&a.clone()));
    assert!(!batch.texture_due(&b));
}

#[test]
fn title_writes_make_textures_due_again() {
    let mut batch = Batch::default();
    let a = Arc::new(1u32);
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A copy into title memory or work that may write it may have
    // changed the texture's memory.
    batch.title_written();
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A fresh submission starts over.
    let mut next = Batch::default();
    assert!(next.texture_due(&a));
}

/// The hashing a submission does for textures in physical-page memory,
/// with every list checking the textures it samples (before) and with
/// each checked once (after). Run with
/// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
#[test]
#[ignore = "benchmark"]
fn texture_checks_per_submission() {
    const TEXTURES: usize = 48;
    const SIZE: usize = 4 << 20;
    const LISTS: usize = 12;
    let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
        .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
        .collect();
    let submit = |dedupe: bool| {
        let mut batch = Batch::default();
        let mut hashed = 0usize;
        let started = std::time::Instant::now();
        for _ in 0..LISTS {
            for t in &textures {
                if !dedupe || batch.texture_due(t) {
                    std::hint::black_box(blake3::hash(t));
                    hashed += 1;
                }
            }
        }
        (started.elapsed(), hashed)
    };
    submit(false); // warm up
    let (before, n_before) = submit(false);
    let (after, n_after) = submit(true);
    assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
    println!(
        "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
         before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
        SIZE >> 20,
        before.as_secs_f64() / after.as_secs_f64()
    );
}

#[test]
fn vram_idle_ms_scales_with_pressure() {
    use super::vram_idle_ms;
    let gib = 1024 * 1024 * 1024;
    // Normal (< 75%)
    assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
    // Moderate (75%..85%)
    assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
    // High (>= 85%, including over-budget)
    assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
    // Missing or zero budget falls back to normal
    assert_eq!(vram_idle_ms(None), 5_000);
    assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
}

#[test]
fn ram_idle_ms_scales_with_pressure() {
    use super::ram_idle_ms;
    let gib = 1024 * 1024 * 1024;
    // Normal (>= 4 GiB)
    assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
    assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
    // Moderate (2 GiB..4 GiB)
    assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
    assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
    // High (< 2 GiB)
    assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
    assert_eq!(ram_idle_ms(Some(0)), 2_000);
    // Missing falls back to normal
    assert_eq!(ram_idle_ms(None), 10_000);
}
