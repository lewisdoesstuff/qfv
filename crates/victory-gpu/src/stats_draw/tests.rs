use super::*;
use crate::stats::{F, FIELDS};

fn cfg(scale: Option<u32>) -> Config {
    Config {
        scale,
        corner: Corner::TopLeft,
        ab: false,
    }
}

/// The numbers the card shows in these tests: a game at 35 fps with a
/// few long frames.
fn snap() -> Snap {
    let mut s = [0.0; FIELDS];
    s[F::Fps as usize] = 35.1;
    s[F::Ms as usize] = 28.5;
    s[F::P99Ms as usize] = 61.8;
    s[F::MaxMs as usize] = 112.3;
    s[F::UsualUs as usize] = 28_300.0;
    s[F::GraphMaxUs as usize] = 100_000.0;
    s[F::Cores as usize] = 3.44;
    s[F::PrepMs as usize] = 6.1;
    s[F::GpuBusy as usize] = 94.4;
    s[F::WaitMs as usize] = 3.2;
    s[F::RamMb as usize] = 14.2 * 1024.0;
    s[F::CommitMb as usize] = 18.6 * 1024.0;
    s[F::VramUsedMb as usize] = 9.8 * 1024.0;
    s[F::VramBudgetMb as usize] = 11.0 * 1024.0;
    s[F::SharedMb as usize] = 1.2 * 1024.0;
    s[F::FreeMb as usize] = 3.1 * 1024.0;
    s[F::Draws as usize] = 4200.4;
    s[F::ResIn as usize] = f64::from(2560u32 << 16 | 1440);
    s[F::ResOut as usize] = f64::from(3840u32 << 16 | 2160);
    // A Series X run with ray tracing: a few
    // hitches in the last 10 s, two pipelines compiling, the title
    // streaming.
    s[F::Hitch50 as usize] = 7.0;
    s[F::Hitch100 as usize] = 3.0;
    s[F::Dispatches as usize] = 312.4;
    s[F::PipesBusy as usize] = 2.0;
    s[F::PipesBuilt as usize] = 1843.0;
    s[F::IoMbs as usize] = 186.4;
    s[F::TexMbs as usize] = 24.7;
    s[F::SeriesS as usize] = 0.0;
    s[F::RtOn as usize] = 1.0;
    s
}

/// A source with `frames` in its ring and `snap` published.
fn source_with(frames: &[u32], snap: &Snap) -> Source {
    let source = Source::new();
    for &us in frames {
        source.ring.push(us);
    }
    source.snap.publish(snap);
    source
}

/// 35 fps with jitter and a few long frames, oldest first.
fn game_frames(n: usize) -> Vec<u32> {
    let mut seed = 0x2545_F491u32;
    (0..n)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let jitter = (seed >> 24) % 9; // 0..8 ms
            match i {
                i if i % 61 == 17 => 62_000 + jitter * 400,
                i if i % 97 == 40 => 112_000,
                i if i % 29 == 5 => 41_000,
                _ => 24_500 + jitter * 1_000,
            }
        })
        .collect()
}

/// A card placed and filled whole into a new buffer.
fn render(level: u8, scale: u32, source: &Source) -> (Placed, Vec<u8>, Overlay) {
    let mut overlay = Overlay::default();
    let frame = overlay
        .place(source, &cfg(Some(scale)), level, (1920, 1080))
        .expect("fits 1920 by 1080");
    let mut out = vec![0u8; frame.placed.size];
    overlay.fill(source, &mut out, None);
    (frame.placed, out, overlay)
}

fn pixel(p: &Placed, data: &[u8], x: u32, y: u32) -> Px {
    data[y as usize * p.pitch + x as usize * 4..][..4]
        .try_into()
        .unwrap()
}

// ---- layout

#[test]
fn the_card_is_its_items_top_to_bottom_inside_its_border() {
    for level in 1..=3u8 {
        for ab in [false, true] {
            for scale in 1..=8 {
                let l = Layout::with_ab(level, scale, ab);
                let (w, h) = (l.width(), l.height());
                if l.pill() {
                    assert_eq!(w, 2 + (PILL_INNER_D + 8) * scale);
                    assert_eq!(h, 2 + 13 * scale);
                    assert!(l.graph().is_none());
                    continue;
                }
                assert_eq!(w, 2 + (INNER_D + 8) * scale);
                // Items go one under another, never over the border, and
                // the content ends a padding and the border short of the edge.
                let mut end = l.top();
                for (item, y) in l.rows() {
                    assert!(y >= end, "{item:?} at {y} over what is above (to {end})");
                    end = y + item_h(item, scale);
                    assert!(end < h, "{item:?}");
                    assert!(end + PAD_Y_D * scale < h);
                    end += item_after(item, scale);
                }
                assert_eq!(l.rows().last().map(|(i, _)| i), l.items().last().copied());
                let (last, y) = l.rows().last().unwrap();
                assert_eq!(h, y + item_h(last, scale) + PAD_Y_D * scale + 1);
                // The graph is inside, as wide as the text.
                let g = l.graph().unwrap();
                assert_eq!(
                    (g.x, g.w, g.h),
                    (l.left(), INNER_D * scale, GRAPH_D * scale)
                );
                assert!(g.x + g.w + PAD_X_D * scale + 1 == w);
                assert!(g.y + g.h < h);
            }
        }
    }
    // More at each level, and two lines for an A/B run.
    for scale in [2, 3] {
        let h = |level, ab| Layout::with_ab(level, scale, ab).height();
        assert!(h(1, false) < h(2, false) && h(2, false) < h(3, false));
        assert!(h(2, true) > h(2, false) && h(3, true) > h(3, false));
    }
    // A level out of range is the nearest.
    assert_eq!(Layout::with_ab(0, 2, false).level, 1);
    assert_eq!(Layout::with_ab(9, 2, false).level, 3);
    // A bar a frame, a bar a dot wide: the bars fill the graph.
    assert_eq!(SAMPLES as u32, INNER_D);
    const {
        assert!(SAMPLES <= stats::RING - 16);
    }
}

#[test]
fn the_dot_follows_the_frame_s_height_unless_told() {
    let c = cfg(None);
    assert_eq!(Layout::scale_for(&c, 240), 2, "at least 2");
    assert_eq!(Layout::scale_for(&c, 720), 2);
    assert_eq!(Layout::scale_for(&c, 1080), 2);
    assert_eq!(Layout::scale_for(&c, 1440), 3);
    assert_eq!(Layout::scale_for(&c, 2160), 4);
    assert_eq!(Layout::scale_for(&c, 4320), 5, "at most 5");
    assert_eq!(Layout::scale_for(&cfg(Some(7)), 1080), 7);
    assert_eq!(Layout::new(1, 99).scale, 8);
    assert_eq!(Layout::new(1, 0).scale, 1);
}

#[test]
fn the_card_goes_in_its_corner_inside_the_margin_or_not_at_all() {
    let l = Layout::new(2, 3);
    let (w, h, m) = (l.width(), l.height(), l.margin());
    assert_eq!(m, 12);
    let (fw, fh) = (1920, 1080);
    assert_eq!(l.origin(Corner::TopLeft, fw, fh), Some((m, m)));
    assert_eq!(l.origin(Corner::TopRight, fw, fh), Some((fw - w - m, m)));
    assert_eq!(l.origin(Corner::BottomLeft, fw, fh), Some((m, fh - h - m)));
    assert_eq!(
        l.origin(Corner::BottomRight, fw, fh),
        Some((fw - w - m, fh - h - m))
    );
    for corner in [
        Corner::TopLeft,
        Corner::TopRight,
        Corner::BottomLeft,
        Corner::BottomRight,
    ] {
        let (x, y) = l.origin(corner, fw, fh).unwrap();
        assert!(x + w + m <= fw && y + h + m <= fh && x >= m && y >= m);
    }
    // Exactly fitting, and one pixel short.
    assert!(l.origin(Corner::TopLeft, w + 2 * m, h + 2 * m).is_some());
    assert!(
        l.origin(Corner::TopLeft, w + 2 * m - 1, h + 2 * m)
            .is_none()
    );
    assert!(
        l.origin(Corner::TopLeft, w + 2 * m, h + 2 * m - 1)
            .is_none()
    );
    assert!(l.origin(Corner::TopLeft, 320, 200).is_none());
    assert!(l.origin(Corner::TopLeft, 0, 0).is_none());
}

#[test]
fn the_corner_reads_from_its_switch() {
    assert_eq!(Corner::parse(None), Corner::TopLeft);
    assert_eq!(Corner::parse(Some("tr")), Corner::TopRight);
    assert_eq!(Corner::parse(Some("bl")), Corner::BottomLeft);
    assert_eq!(Corner::parse(Some(" br ")), Corner::BottomRight);
    assert_eq!(Corner::parse(Some("middle")), Corner::TopLeft);
}

#[test]
fn the_corners_are_a_circle_cut_to_whole_pixels() {
    assert_eq!(corner_insets(0), [0; 8]);
    assert_eq!(corner_insets(4), [2, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(corner_insets(6), [4, 2, 1, 1, 0, 0, 0, 0]);
    assert_eq!(corner_insets(8), [5, 3, 2, 1, 1, 0, 0, 0]);
    assert_eq!(corner_insets(50), corner_insets(8), "at most 8");
    for r in 0..=8 {
        let c = corner_insets(r);
        assert!(c.windows(2).all(|w| w[0] >= w[1]), "{r}: {c:?} never grows");
        assert!(c.iter().all(|&i| u32::from(i) < r.max(1)), "{r}");
        assert_eq!(c[7.min(r as usize)], 0, "{r}: flat after the corner");
    }
    // Each layout rounds as much as a dot is, between 3 and 8 pixels.
    assert_eq!(Layout::new(3, 1).corner(), 3);
    assert_eq!(Layout::new(3, 2).corner(), 4);
    assert_eq!(Layout::new(3, 3).corner(), 6);
    assert_eq!(Layout::new(3, 8).corner(), 8);
}

/// The copy regions the vk presenter makes of these insets leave out
/// exactly the pixels the card's frame treats as outside.
#[test]
fn the_presenters_bands_leave_out_what_the_border_runs_round() {
    for level in 1..=3u8 {
        for scale in 1..=8 {
            let l = Layout::new(level, scale);
            let sh = Shape::new(level, scale, false, 0);
            let (w, h) = (l.width(), l.height());
            assert_eq!(victory_vk::device::present::CORNER_ROWS, sh.insets.len());
            let (bands, n) = victory_vk::device::present::overlay_bands(w, h, &sh.insets);
            let mut covered = 0;
            for b in &bands[..n] {
                for y in b.row..b.row + b.rows {
                    assert_eq!(b.inset, sh.inset_at(y), "row {y}");
                    covered += 1;
                }
            }
            assert_eq!(covered, h);
        }
    }
}

// ---- the graph

#[test]
fn bars_are_the_frames_to_scale_the_newest_at_the_right() {
    let mut h = [9u16; 6];
    let mut c = [9u8; 6];
    // Three frames in six columns, a graph 24 high that tops at 20 ms.
    bars(&[5_000, 10_000, 20_000], 20_000, 24, &mut h, &mut c);
    assert_eq!(h, [0, 0, 0, 6, 12, 24]);
    assert_eq!(c, [NORMAL; 6], "no frame there: normal, never drawn");
    // Over the scale: the full height. 50 ms is not slow, over it is;
    // 100 ms is not a spike, over it is.
    bars(
        &[50_000, 50_001, 100_000, 100_001],
        20_000,
        24,
        &mut h,
        &mut c,
    );
    assert_eq!(h[2..], [24, 24, 24, 24]);
    assert_eq!(c[2..], [NORMAL, SLOW, SLOW, SPIKE]);
    // A frame of any length shows at least a pixel; none, none.
    bars(&[1, 0], 20_000, 24, &mut h, &mut c);
    assert_eq!(h[4..], [1, 0]);
    // No scale known: 100 ms.
    bars(&[50_000], 0, 24, &mut h, &mut c);
    assert_eq!(h[5], 12);
    // More frames than columns: the newest.
    let many: Vec<u32> = (1..=10).map(|i| i * 1_000).collect();
    bars(&many, 10_000, 10, &mut h, &mut c);
    assert_eq!(h, [5, 6, 7, 8, 9, 10]);
    // Nothing, no columns, a graph of no height, the longest frame there is.
    bars(&[], 20_000, 24, &mut h, &mut c);
    assert_eq!(h, [0; 6]);
    bars(&[5, 6], 20_000, 24, &mut [], &mut []);
    bars(&[5_000], 20_000, 0, &mut h, &mut c);
    assert_eq!(h[5], 1);
    bars(&[u32::MAX], 20_000, 24, &mut h, &mut c);
    assert_eq!((h[5], c[5]), (24, SPIKE));
}

#[test]
fn the_guides_are_where_60_and_30_fps_are_if_the_scale_reaches_them() {
    // 100 ms of 71 pixels: 16.7 ms is 12 up, 33.3 ms is 24.
    assert_eq!(guide_height(GUIDE_60_US, 100_000, 71), Some(12));
    assert_eq!(guide_height(GUIDE_30_US, 100_000, 71), Some(24));
    // A scale of 33.3 ms has 30 fps at the top, 60 fps halfway.
    assert_eq!(guide_height(GUIDE_30_US, 33_300, 40), Some(40));
    assert_eq!(guide_height(GUIDE_60_US, 33_300, 40), Some(20));
    // 16.7 ms holds the 60 fps guide only; 10 ms neither.
    assert_eq!(guide_height(GUIDE_60_US, 16_700, 40), Some(40));
    assert_eq!(guide_height(GUIDE_30_US, 16_700, 40), None);
    assert_eq!(guide_height(GUIDE_60_US, 10_000, 40), None);
    assert_eq!(guide_height(GUIDE_60_US, 0, 40), None);
    assert_eq!(
        guide_height(GUIDE_60_US, 5_000_000, 40),
        Some(1),
        "a pixel up at least"
    );
}

#[test]
fn health_is_green_from_55_blue_from_30_amber_from_20_and_coral_under() {
    assert_eq!(health(144.0), colour::GOOD);
    assert_eq!(health(55.0), colour::GOOD);
    assert_eq!(health(54.9), colour::SKY);
    assert_eq!(health(30.0), colour::SKY);
    assert_eq!(health(29.9), colour::AMBER);
    assert_eq!(health(20.0), colour::AMBER);
    assert_eq!(health(19.9), colour::CORAL);
    assert_eq!(health(0.1), colour::CORAL);
    assert_eq!(health(0.0), colour::LABEL, "not known");
    assert_eq!(
        health(f64::NAN),
        colour::CORAL,
        "not a number: not a good one"
    );
}

// ---- drawing

#[test]
fn rectangles_and_text_are_cut_at_the_buffer_s_edge() {
    let mut buf = vec![0xEEu8; 64 * 20];
    let mut c = Canvas {
        px: &mut buf,
        pitch: 64,
        w: 10,
        h: 8,
    };
    let red = rgb(255, 0, 0);
    c.rect(-5, -5, 8, 8, red);
    c.rect(8, 6, 50, 50, red);
    c.rect(100, 100, 5, 5, red);
    c.rect(-100, -100, 5, 5, red);
    c.rect(2, 2, 0, 5, red);
    c.rect(i64::MAX - 1, i64::MAX - 1, u32::MAX, u32::MAX, red);
    c.text(-30, -3, "FPS 12.3", 3, red);
    c.text(7, 5, "MS", 4, red);
    c.text(i64::MIN / 2, 0, "A", 2, red);
    // Only pixels inside 10 by 8 changed; the padding of each row and the
    // rows below are as they were.
    for y in 0..20usize {
        for x in 0..16usize {
            let p = &buf[y * 64 + x * 4..][..4];
            if x >= 10 || y >= 8 {
                assert_eq!(p, [0xEE; 4], "outside: {x},{y}");
            }
        }
    }
    assert_eq!(&buf[..4], rgb(255, 0, 0), "the rectangle's corner");
    assert_eq!(&buf[9 * 4 + 7 * 64..][..4], rgb(255, 0, 0));
}

#[test]
fn text_is_drawn_where_it_is_asked_with_its_shadow_a_pixel_down_and_right() {
    let mut buf = vec![0u8; 256 * 40];
    let mut c = Canvas {
        px: &mut buf,
        pitch: 256,
        w: 60,
        h: 40,
    };
    let end = c.text(10, 5, "1.", 2, colour::VALUE);
    // "1" row 0 is 00100: dot 2 of the glyph at x = 10, 2 pixels a dot.
    let at = |x: u32, y: u32| -> Px {
        buf[y as usize * 256 + x as usize * 4..][..4]
            .try_into()
            .unwrap()
    };
    assert_eq!(at(14, 5), colour::VALUE);
    assert_eq!(at(15, 6), colour::VALUE);
    assert_eq!(
        at(16, 6),
        colour::SHADOW,
        "the shadow of the dot, a pixel over"
    );
    assert_eq!(at(16, 7), colour::SHADOW);
    assert_eq!(at(13, 5), [0; 4]);
    // The text ends where its last dot cell does: 2 cells of 6 dots, less the gap.
    assert_eq!(end, 10 + 2 * 6 * 2 - 2);
    // Nothing above or left of the text.
    for y in 0..40 {
        for x in 0..60 {
            if x < 10 || y < 5 {
                assert_eq!(at(x, y), [0; 4], "{x},{y}");
            }
        }
    }
    // The lit pixels of the glyphs alone are the dots times the dot's area.
    let ink = (0..40u32)
        .flat_map(|y| (0..60u32).map(move |x| (x, y)))
        .filter(|&(x, y)| at(x, y) == colour::VALUE)
        .count();
    let dots: u32 = "1."
        .chars()
        .map(|c| glyph(c).iter().map(|r| r.count_ones()).sum::<u32>())
        .sum();
    assert_eq!(ink as u32, dots * 4);
}

#[test]
fn the_status_dot_and_the_font_are_drawn_from_the_same_dots() {
    let mut buf = vec![0u8; 64 * 12];
    let mut c = Canvas {
        px: &mut buf,
        pitch: 64,
        w: 16,
        h: 12,
    };
    for (row, bits) in DOT.into_iter().enumerate() {
        c.dots(0, row as i64 * 2, u32::from(bits), 5, 2, rgb(1, 2, 3));
    }
    let lit: u32 = (0..12usize)
        .flat_map(|y| (0..16usize).map(move |x| (x, y)))
        .filter(|&(x, y)| buf[y * 64 + x * 4..][..4] == rgb(1, 2, 3))
        .count() as u32;
    assert_eq!(lit, DOT.iter().map(|r| r.count_ones()).sum::<u32>() * 4);
}

#[test]
fn a_colour_mixes_toward_another() {
    let (a, b) = (rgb(200, 100, 0), rgb(0, 100, 200));
    assert_eq!(mix(a, b, 0), a);
    assert_eq!(mix(a, b, 128), rgb(100, 100, 100));
    assert_eq!(mix(a, b, 256), b);
}

#[test]
fn the_card_has_its_accent_border_and_cut_corners() {
    let source = source_with(&game_frames(300), &snap());
    let (p, data, _) = render(3, 2, &source);
    let (w, h) = (p.width, p.height);
    let l = Layout::new(3, 2);
    // 35 fps: the accent is sky blue, the border is the border's colour.
    assert_eq!(pixel(&p, &data, w / 2, 1 + 1), colour::SKY);
    assert_eq!(pixel(&p, &data, w / 2, 0), colour::BORDER);
    assert_eq!(pixel(&p, &data, w / 2, h - 1), colour::BORDER);
    assert_eq!(pixel(&p, &data, 0, h / 2), colour::BORDER);
    assert_eq!(pixel(&p, &data, w - 1, h / 2), colour::BORDER);
    // Below the accent, the card.
    assert_eq!(pixel(&p, &data, 3, l.accent() + 2), colour::CARD);
    // The corner: the very corner pixel is not the border (the copy
    // leaves it out), the first pixel of the top border is the inset in.
    let ins = u32::from(p.inset[0]);
    assert!(ins > 0);
    assert_ne!(pixel(&p, &data, 0, 0), colour::BORDER);
    assert_eq!(pixel(&p, &data, ins, 0), colour::BORDER);
    assert_eq!(pixel(&p, &data, w - 1 - ins, 0), colour::BORDER);
    assert_eq!(pixel(&p, &data, ins, h - 1), colour::BORDER);
    // The border is one connected curve round each corner: every row of the
    // corner has a border pixel at its inset.
    for y in 0..u32::from(p.inset.iter().filter(|&&i| i > 0).count() as u8) {
        assert_eq!(
            pixel(&p, &data, u32::from(p.inset[y as usize]), y),
            colour::BORDER
        );
        assert_eq!(
            pixel(&p, &data, w - 1 - u32::from(p.inset[y as usize]), y),
            colour::BORDER
        );
    }
    // The accent follows the frame rate: 60, 25, 10 fps.
    for (fps, want) in [
        (60.0, colour::GOOD),
        (25.0, colour::AMBER),
        (10.0, colour::CORAL),
    ] {
        let mut s = snap();
        s[F::Fps as usize] = fps;
        let (p, data, _) = render(3, 2, &source_with(&[], &s));
        assert_eq!(pixel(&p, &data, p.width / 2, 2), want, "{fps}");
    }
    // Not known yet: a muted accent, not a colour of health.
    let (p, data, _) = render(3, 2, &source_with(&[], &[0.0; FIELDS]));
    assert_eq!(pixel(&p, &data, p.width / 2, 2), colour::LABEL);
}

#[test]
fn the_headline_is_the_frame_rate_in_its_health_colour() {
    let source = source_with(&game_frames(300), &snap());
    let (p, data, _) = render(3, 3, &source);
    let l = Layout::new(3, 3);
    // The first rows of the headline hold the large digits: some pixel of
    // the health colour in its box, and none of another bright colour.
    let (_, y) = l.rows().next().unwrap();
    let count = |col: Px| {
        let mut n = 0;
        for yy in y..y + 14 * 3 {
            for xx in l.left()..l.left() + 5 * 12 * 3 {
                n += u32::from(pixel(&p, &data, xx, yy) == col);
            }
        }
        n
    };
    assert!(count(colour::SKY) > 200, "{}", count(colour::SKY));
    assert_eq!(count(colour::GOOD), 0);
    assert_eq!(count(colour::AMBER), 0);
}

// ---- the three tiers

/// How many pixels of colour `col` the rows of `item` have, in a card
/// drawn from `s` at `level` (dots of 3 pixels).
fn ink_of(level: u8, s: &Snap, item: Item, col: Px) -> u32 {
    let (p, data, _) = render(level, 3, &source_with(&game_frames(100), s));
    let l = Layout::new(level, 3);
    let (_, y) = l.rows().find(|&(i, _)| i == item).expect("the card has it");
    let mut n = 0;
    for yy in y..y + item_h(item, 3) {
        for xx in l.left()..l.left() + INNER_D * 3 {
            n += u32::from(pixel(&p, &data, xx, yy) == col);
        }
    }
    n
}

#[test]
fn the_medium_card_is_much_slimmer_than_the_full_one() {
    for scale in 1..=5 {
        let h = |level| Layout::new(level, scale).height();
        assert!(h(1) < h(2), "{scale}");
        assert!(2 * h(2) < h(3), "medium {} full {} at {scale}", h(2), h(3));
    }
    // Medium: the headline, the graph and three rows; nothing of the
    // developer numbers.
    let m = Layout::new(2, 2);
    let items: Vec<Item> = m.rows().map(|(i, _)| i).collect();
    assert_eq!(
        items
            .iter()
            .filter(|&&i| matches!(i, MedGpu | MedCpu | Res))
            .count(),
        3
    );
    for dev in [
        Peak, Hitch, Badges, Gpu, Cpu, Queue, Work, Pipes, Io, Mem, Free, Vram, Hint,
    ] {
        assert!(!items.contains(&dev), "{dev:?} is for the full card");
    }
    assert!(items.contains(&Headline) && items.contains(&Graph));
    // Full: every group the design names.
    let f = Layout::new(3, 2);
    let items: Vec<Item> = f.rows().map(|(i, _)| i).collect();
    for want in [
        Headline, Peak, Hitch, Graph, Badges, Res, Gpu, Cpu, Queue, Work, Pipes, Io, Mem, Free,
        Vram, Hint,
    ] {
        assert!(items.contains(&want), "{want:?}");
    }
    assert_eq!(
        items.iter().filter(|i| matches!(i, Section(_))).count(),
        SECTIONS.len()
    );
    // The A/B run's two lines go on both.
    for level in [2, 3] {
        let ab = Layout::with_ab(level, 2, true);
        assert_eq!(ab.rows().filter(|(i, _)| matches!(i, Ab(_))).count(), 2);
    }
}

#[test]
fn hitches_are_amber_over_50_ms_and_coral_over_100_ms_when_there_are_any() {
    let mut s = snap();
    s[F::Hitch50 as usize] = 0.0;
    s[F::Hitch100 as usize] = 0.0;
    assert_eq!(ink_of(3, &s, Hitch, colour::AMBER), 0);
    assert_eq!(ink_of(3, &s, Hitch, colour::CORAL), 0);
    s[F::Hitch50 as usize] = 5.0;
    assert!(ink_of(3, &s, Hitch, colour::AMBER) > 50);
    assert_eq!(ink_of(3, &s, Hitch, colour::CORAL), 0);
    s[F::Hitch100 as usize] = 2.0;
    assert!(ink_of(3, &s, Hitch, colour::CORAL) > 50);
}

#[test]
fn pipelines_compiling_are_amber_and_idle_ones_are_not() {
    let mut s = snap();
    s[F::PipesBusy as usize] = 0.0;
    assert_eq!(ink_of(3, &s, Pipes, colour::AMBER), 0);
    s[F::PipesBusy as usize] = 3.0;
    assert!(ink_of(3, &s, Pipes, colour::AMBER) > 50);
}

#[test]
fn the_medium_card_shows_pipelines_compiling_only_while_there_are_any_and_keeps_its_size() {
    let mut s = snap();
    s[F::PipesBusy as usize] = 0.0;
    assert_eq!(ink_of(2, &s, Res, colour::AMBER), 0);
    let idle = render(2, 3, &source_with(&game_frames(100), &s)).0;
    for busy in [1.0, 7.0, 42.0, 1234.0] {
        s[F::PipesBusy as usize] = busy;
        assert!(ink_of(2, &s, Res, colour::AMBER) > 20, "{busy}");
        // The card is not taller, wider or laid out otherwise.
        let on = render(2, 3, &source_with(&game_frames(100), &s)).0;
        assert_eq!(on, idle, "{busy}");
    }
    // Under a half is not busy (as the full card's row).
    s[F::PipesBusy as usize] = 0.4;
    assert_eq!(ink_of(2, &s, Res, colour::AMBER), 0);
    // The size text gives way to the count: a long one does not run over it.
    s[F::PipesBusy as usize] = 12.0;
    s[F::ResIn as usize] = f64::from(3000u32 << 16 | 1700);
    s[F::ResOut as usize] = f64::from(3840u32 << 16 | 2160);
    let (p, data, _) = render(2, 3, &source_with(&game_frames(100), &s));
    let l = Layout::new(2, 3);
    let (_, y) = l.rows().find(|&(i, _)| i == Res).unwrap();
    let from = l.left() + (stats::COLS - PIPES_LABEL_CELLS - 2 - 1) * CELL_D * 3;
    let mut value = 0;
    for yy in y..y + 7 * 3 {
        for xx in from..from + CELL_D * 3 {
            value += u32::from(pixel(&p, &data, xx, yy) == colour::VALUE);
        }
    }
    assert_eq!(value, 0, "the size text stops a character short of PIPES");
    // The full card is as it was: its own row, and no `PIPES` in RES.
    assert_eq!(ink_of(3, &s, Res, colour::AMBER), 0);
}

#[test]
fn the_pill_shows_pipelines_compiling_only_while_there_are_any_and_is_wider_for_it() {
    let mut s = snap();
    // Amber is not in the pill but for the count: the dot is the frame
    // rate's colour (sky blue at 35 fps).
    let amber = |s: &Snap| {
        let (p, data, _) = render(1, 3, &source_with(&game_frames(100), s));
        let mut n = 0;
        for y in 0..p.height {
            for x in 0..p.width {
                n += u32::from(pixel(&p, &data, x, y) == colour::AMBER);
            }
        }
        (n, p)
    };
    s[F::PipesBusy as usize] = 0.0;
    let (none, idle) = amber(&s);
    assert_eq!(none, 0);
    assert_eq!(idle.width, Layout::new(1, 3).width());
    let mut last = idle.width;
    for (busy, digits) in [(3.0, 1u32), (25.0, 2), (400.0, 3), (9999.0, 3)] {
        s[F::PipesBusy as usize] = busy;
        let (n, p) = amber(&s);
        assert!(n > 20, "{busy}");
        let extra = (PIPES_GAP_CELLS + PIPES_LABEL_CELLS + digits) * CELL_D * 3;
        assert_eq!(p.width, idle.width + extra, "{busy}");
        assert_eq!(p.height, idle.height, "{busy}");
        assert!(p.width >= last);
        last = p.width;
    }
    s[F::PipesBusy as usize] = 0.4;
    assert_eq!(amber(&s).0, 0);
    // Going from busy to idle on one overlay: the shape follows, and the
    // buffer is drawn again (a new version).
    let source = source_with(&game_frames(100), &s);
    let mut overlay = Overlay::default();
    s[F::PipesBusy as usize] = 5.0;
    source.snap.publish(&s);
    let busy = overlay
        .place(&source, &cfg(Some(3)), 1, (1920, 1080))
        .unwrap()
        .placed;
    let v = overlay.version();
    s[F::PipesBusy as usize] = 0.0;
    source.snap.publish(&s);
    let idle = overlay
        .place(&source, &cfg(Some(3)), 1, (1920, 1080))
        .unwrap()
        .placed;
    assert!(busy.width > idle.width);
    assert_ne!(overlay.version(), v);
    let mut out = vec![0u8; idle.size];
    overlay.fill(&source, &mut out, Some(v));
    let ambers = out
        .chunks_exact(4)
        .filter(|px| *px == &colour::AMBER[..])
        .count();
    assert_eq!(ambers, 0, "nothing of the count is left");
}

#[test]
fn the_badges_show_the_console_and_ray_tracing_on_the_full_card_only() {
    let mut s = snap();
    // Series X, RT on: two chips.
    assert!(ink_of(3, &s, Badges, colour::SKY) > 100, "the console");
    assert!(ink_of(3, &s, Badges, colour::GOOD) > 100, "RT ON");
    // RT off: a muted chip, none of the green.
    s[F::RtOn as usize] = 0.0;
    assert_eq!(ink_of(3, &s, Badges, colour::GOOD), 0);
    assert!(ink_of(3, &s, Badges, colour::LABEL) > 50, "RT OFF");
    // The medium card has no chips: its RES row is text alone, whatever
    // the modes are.
    for rt in [0.0, 1.0] {
        let mut s = snap();
        s[F::RtOn as usize] = rt;
        assert_eq!(ink_of(2, &s, Res, colour::GOOD), 0, "no RT chip on medium");
    }
    let items: Vec<Item> = Layout::new(2, 2).rows().map(|(i, _)| i).collect();
    assert!(!items.contains(&Badges));
}

#[test]
fn the_resolution_reads_render_arrow_output_and_is_not_made_up() {
    let mut s = [0.0; FIELDS];
    let pack = |w: u32, h: u32| f64::from(w << 16 | h);
    assert_eq!(res_text(&s), ("--".to_string(), colour::LABEL));
    s[F::ResIn as usize] = pack(2560, 1440);
    s[F::ResOut as usize] = pack(3840, 2160);
    assert_eq!(res_text(&s).0, "1440P -> 2160P");
    s[F::ResIn as usize] = pack(1920, 1200);
    assert_eq!(res_text(&s).0, "1920X1200 -> 2160P", "not 16 by 9: whole");
    s[F::ResIn as usize] = pack(3840, 2160);
    assert_eq!(res_text(&s).0, "2160P", "the same in and out");
    s[F::ResIn as usize] = 0.0;
    assert_eq!(res_text(&s).0, "2160P", "only the output is known");
    s[F::ResOut as usize] = 0.0;
    s[F::ResIn as usize] = pack(1280, 720);
    assert_eq!(res_text(&s).0, "720P");
    // Sizes that would overflow a sum are fine.
    assert_eq!(size_text(u32::MAX, u32::MAX), format!("{0}X{0}", u32::MAX));
}

#[test]
fn memory_and_the_idle_card_warn_before_they_hurt() {
    assert_eq!(vram_tone(0.5), colour::VALUE);
    assert_eq!(vram_tone(0.85), colour::AMBER);
    assert_eq!(vram_tone(0.95), colour::CORAL);
    let mut s = snap();
    s[F::VramUsedMb as usize] = 10.0 * 1024.0;
    s[F::VramBudgetMb as usize] = 0.0;
    assert_eq!(vram_full(&s), 0.0, "no budget known: not full");
    s[F::VramBudgetMb as usize] = 11.0 * 1024.0;
    assert!((vram_full(&s) - 10.0 / 11.0).abs() < 1e-9);
    s[F::VramUsedMb as usize] = 99.0 * 1024.0;
    assert_eq!(vram_full(&s), 1.0, "over the budget: the bar is full");
    // The PC's free RAM: 0 is not known, not none.
    assert_eq!(free_tone(0.0), colour::VALUE);
    assert_eq!(free_tone(3.1 * 1024.0), colour::VALUE);
    assert_eq!(free_tone(1200.0), colour::AMBER);
    assert_eq!(free_tone(500.0), colour::CORAL);
    // The VRAM bar's fill grows with the memory used.
    let (mut lo, mut hi) = (snap(), snap());
    lo[F::VramUsedMb as usize] = 2.0 * 1024.0;
    hi[F::VramUsedMb as usize] = 10.5 * 1024.0;
    let bar = |s: &Snap| {
        [colour::SKY, colour::AMBER, colour::CORAL]
            .iter()
            .map(|&c| ink_of(3, s, Vram, c))
            .sum::<u32>()
    };
    assert!(
        bar(&hi) > 3 * bar(&lo) / 2,
        "{} against {}",
        bar(&hi),
        bar(&lo)
    );
    // A card idler than busy is amber (the CPU is the limit).
    let mut s = snap();
    s[F::GpuBusy as usize] = 30.0;
    assert!(ink_of(3, &s, Queue, colour::AMBER) > 30);
    s[F::GpuBusy as usize] = 94.0;
    assert_eq!(ink_of(3, &s, Queue, colour::AMBER), 0);
}

// ---- the overlay

/// Every byte of the visible card is written, whatever the buffer held.
#[test]
fn the_card_is_written_whole_at_every_level_and_size_and_nothing_else_is() {
    let source = source_with(&game_frames(300), &snap());
    for level in 1..=3u8 {
        for scale in 1..=8 {
            for corner in [Corner::TopLeft, Corner::BottomRight] {
                let mut overlay = Overlay::default();
                let config = Config {
                    scale: Some(scale),
                    corner,
                    ab: false,
                };
                let frame = overlay
                    .place(&source, &config, level, (3840, 2160))
                    .expect("fits 4K");
                let p = frame.placed;
                assert_eq!(p.size, p.pitch * p.height as usize);
                assert_eq!(p.pitch % 256, 0);
                assert!(p.pitch >= p.width as usize * 4);
                assert!(p.x + p.width <= 3840 && p.y + p.height <= 2160, "{p:?}");
                // A buffer with guard bytes after the card: they stay.
                let mut zeros = vec![0u8; p.size + 64];
                let mut ones = vec![0xFFu8; p.size + 64];
                let t0 = overlay.fill(&source, &mut zeros[..p.size + 32], None);
                let t1 = overlay.fill(&source, &mut ones[..p.size], None);
                Overlay::count(&source, &frame, t0 + t1);
                assert!(zeros[p.size..].iter().all(|&b| b == 0), "{level} {scale}");
                assert!(ones[p.size..].iter().all(|&b| b == 0xFF));
                let visible = p.width as usize * 4;
                for y in 0..p.height as usize {
                    let row = y * p.pitch;
                    assert_eq!(
                        zeros[row..row + visible],
                        ones[row..row + visible],
                        "level {level} scale {scale} row {y}"
                    );
                    // Every visible pixel is opaque.
                    assert!(
                        zeros[row..row + visible].chunks(4).all(|p| p[3] == 255),
                        "row {y}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_buffer_that_holds_this_version_gets_only_the_graph_s_rows() {
    let source = source_with(&game_frames(300), &snap());
    let mut overlay = Overlay::default();
    let frame = overlay
        .place(&source, &cfg(Some(2)), 3, (1920, 1080))
        .unwrap();
    let p = frame.placed;
    let g = Layout::new(3, 2).graph().unwrap();
    let mut a = vec![0u8; p.size];
    let mut b = vec![0xEEu8; p.size];
    overlay.fill(&source, &mut a, None);
    let v = overlay.version();
    let writes = |s: &Source| {
        s.overlay_text_writes
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    assert_eq!(writes(&source), 1);
    // b is new (None): written whole. Then it holds the version.
    overlay.fill(&source, &mut b, None);
    assert_eq!(a, b);
    assert_eq!(writes(&source), 2);
    // A new frame with another frame length: only the graph's rows change,
    // and a buffer that holds the version gets only them.
    source.ring.push(95_000);
    let mut c = a.clone();
    c.iter_mut().for_each(|x| *x ^= 0x5A); // the old content, damaged
    let damaged = c.clone();
    overlay.fill(&source, &mut c, Some(v));
    assert_eq!(writes(&source), 2, "no text made");
    let (from, to) = (g.y as usize * p.pitch, (g.y + g.h) as usize * p.pitch);
    assert_eq!(c[..from], damaged[..from], "rows above the graph untouched");
    assert_eq!(c[to..], damaged[to..], "rows under it untouched");
    assert_ne!(c[from..to], damaged[from..to]);
    // The graph's rows are those of a whole write of the same frames.
    overlay.fill(&source, &mut a, None);
    assert_eq!(a[from..to], c[from..to]);
    // A buffer of another version (or a new snapshot) is written whole.
    let mut d = damaged.clone();
    overlay.fill(&source, &mut d, Some(v.wrapping_add(1)));
    assert_eq!(d, a);
    let mut s = snap();
    s[F::Fps as usize] = 61.0;
    source.snap.publish(&s);
    let frame = overlay
        .place(&source, &cfg(Some(2)), 3, (1920, 1080))
        .unwrap();
    assert_ne!(overlay.version(), v, "a new snapshot is a new version");
    let mut e = a.clone();
    overlay.fill(&source, &mut e, Some(v));
    assert_ne!(e[..from], a[..from], "the accent changed colour");
    assert_eq!(frame.placed, p);
    // Without a new snapshot the version stays: place again changes nothing.
    let v2 = overlay.version();
    overlay
        .place(&source, &cfg(Some(2)), 3, (1920, 1080))
        .unwrap();
    assert_eq!(overlay.version(), v2);
}

#[test]
fn a_new_level_or_size_is_a_new_shape_and_a_new_version() {
    let source = source_with(&game_frames(100), &snap());
    let mut overlay = Overlay::default();
    let place = |o: &mut Overlay, level, scale| {
        o.place(&source, &cfg(Some(scale)), level, (1920, 1080))
            .unwrap()
            .placed
    };
    let p3 = place(&mut overlay, 3, 2);
    let v3 = overlay.version();
    assert_eq!(place(&mut overlay, 3, 2), p3);
    assert_eq!(overlay.version(), v3);
    let p1 = place(&mut overlay, 1, 2);
    assert_ne!(overlay.version(), v3);
    assert!(p1.height < p3.height && p1.size < p3.size);
    // Shift+F8 back to 3: the card as it was, as a new version.
    let again = place(&mut overlay, 3, 2);
    assert_eq!(again, p3);
    assert_ne!(overlay.version(), v3);
    // A new size.
    assert!(place(&mut overlay, 3, 3).width > p3.width);
    // A buffer that held an old shape's version is written whole.
    let mut buf = vec![0u8; place(&mut overlay, 2, 2).size];
    overlay.fill(&source, &mut buf, Some(v3));
    assert!(buf.iter().any(|&b| b != 0));
}

#[test]
fn hidden_draws_nothing_and_costs_nothing() {
    let source = source_with(&game_frames(100), &snap());
    let mut overlay = Overlay::default();
    assert!(
        overlay
            .place(&source, &cfg(Some(2)), 0, (1920, 1080))
            .is_none()
    );
    assert!(overlay.shape.is_none(), "no shape, no buffers made for it");
    assert!(overlay.static_px.is_empty());
    // Filling an overlay that was never placed writes nothing.
    let mut buf = vec![0xAAu8; 4096];
    assert_eq!(overlay.fill(&source, &mut buf, None), 0);
    assert!(buf.iter().all(|&b| b == 0xAA));
    // Shown, then hidden again: place says none, and nothing is counted.
    assert!(
        overlay
            .place(&source, &cfg(Some(2)), 2, (1920, 1080))
            .is_some()
    );
    assert!(
        overlay
            .place(&source, &cfg(Some(2)), 0, (1920, 1080))
            .is_none()
    );
    use std::sync::atomic::Ordering::Relaxed;
    assert_eq!(source.overlay_frames.load(Relaxed), 0);
    assert_eq!(source.overlay_ns.load(Relaxed), 0);
    // The switch is read as the state: hidden is level 0 (`stats::Osd`).
    assert_eq!(
        stats::Osd::from_startup(stats::parse_level(Some("0"))).level,
        0
    );
}

#[test]
fn a_frame_too_small_for_the_card_gets_none_and_a_tiny_one_does_not_panic() {
    let source = source_with(&game_frames(100), &snap());
    let mut overlay = Overlay::default();
    for level in 1..=3u8 {
        for (w, h) in [
            (0, 0),
            (1, 1),
            (50, 30),
            (320, 200),
            (640, 360),
            (800, 100),
            (100, 800),
        ] {
            let placed = overlay.place(&source, &cfg(None), level, (w, h));
            if let Some(f) = placed {
                let p = f.placed;
                assert!(p.x + p.width <= w && p.y + p.height <= h, "{level} {w}x{h}");
                let mut buf = vec![0u8; p.size];
                overlay.fill(&source, &mut buf, None);
            }
        }
    }
    // The pill fits where the full card does not.
    let pill = overlay.place(&source, &cfg(None), 1, (640, 240));
    assert!(pill.is_some());
    assert!(overlay.place(&source, &cfg(None), 3, (640, 240)).is_none());
    // A big frame and the biggest dot.
    let big = overlay
        .place(&source, &cfg(Some(8)), 3, (7680, 4320))
        .unwrap();
    assert!(big.placed.x + big.placed.width <= 7680);
    // A buffer too short for the card is left alone.
    let mut short = vec![0x77u8; big.placed.size - 1];
    assert_eq!(overlay.fill(&source, &mut short, None), 0);
    assert!(short.iter().all(|&b| b == 0x77));
}

#[test]
fn the_graph_copes_with_no_frames_one_frame_and_absurd_ones() {
    let mut s = snap();
    for (frames, max) in [
        (vec![], 100_000.0),
        (vec![16_667], 100_000.0),
        (vec![0; 300], 100_000.0),
        (vec![u32::MAX; 300], 5_000_000.0),
        (vec![1; 300], 5_000.0),
        (game_frames(2048), 0.0),
        (game_frames(5000), 33_300.0),
    ] {
        s[F::GraphMaxUs as usize] = max;
        let source = source_with(&frames, &s);
        for level in 2..=3u8 {
            for scale in [1, 2, 4] {
                let (p, data, _) = render(level, scale, &source);
                assert_eq!(data.len(), p.size);
            }
        }
    }
    // No frames: the graph is its back only (nothing but the baseline and
    // the guides above the card colour).
    s[F::GraphMaxUs as usize] = 100_000.0;
    let (p, data, _) = render(3, 2, &source_with(&[], &s));
    let g = Layout::new(3, 2).graph().unwrap();
    for y in g.y..g.y + g.h - 1 {
        for x in g.x..g.x + g.w {
            let px = pixel(&p, &data, x, y);
            assert!(
                [colour::CARD, colour::GUIDE_60, colour::GUIDE_30].contains(&px),
                "{x},{y} {px:?}"
            );
        }
    }
    assert_eq!(
        pixel(&p, &data, g.x + 5, g.y + g.h - 1),
        colour::RULE,
        "the baseline"
    );
}

#[test]
fn the_graph_draws_a_spike_in_its_colour_with_a_bright_top_and_guides_behind() {
    let mut frames = vec![16_700u32; 300];
    frames[299] = 120_000; // newest: over 100 ms
    frames[298] = 70_000; // over 50 ms
    let source = source_with(&frames, &snap());
    let (p, data, _) = render(3, 3, &source);
    let g = Layout::new(3, 3).graph().unwrap();
    let t = 3;
    let col = |i: u32| g.x + i * t; // the column of the bar i from the left
    let base = g.y + g.h - 1;
    // The newest bar is the last column: 100 ms scale, a 120 ms frame is full height.
    let last = col(SAMPLES as u32 - 1);
    assert_eq!(
        pixel(&p, &data, last, base - (g.h - 1)),
        colour::CORAL,
        "bright top"
    );
    assert_eq!(
        pixel(&p, &data, last, base - 1),
        mix(colour::CORAL, colour::CARD, 100),
        "dim body"
    );
    // The one before: 70 ms of 100 is 70 per cent, amber.
    let prev = col(SAMPLES as u32 - 2);
    let top = base - (f64::from(70_000u32) * f64::from(g.h - 1) / 100_000.0).round() as u32;
    assert_eq!(pixel(&p, &data, prev, top), colour::AMBER);
    assert_eq!(
        pixel(&p, &data, prev, top - 1),
        colour::CARD,
        "nothing above it"
    );
    // A normal 16.7 ms frame is blue, a sixth of the height.
    let steady = col(100);
    let top = base - (16_700.0 * f64::from(g.h - 1) / 100_000.0).round() as u32;
    assert_eq!(pixel(&p, &data, steady, top), colour::SKY);
    // The gap between bars at this size: the pixel past a bar's width.
    assert_eq!(pixel(&p, &data, steady + t - 1, base - 1), colour::CARD);
    // The 33.3 ms guide, where no bar covers it: a dash of its colour.
    let guide = base - (33_300.0 * f64::from(g.h - 1) / 100_000.0).round() as u32;
    let dashes: Vec<Px> = (0..6).map(|i| pixel(&p, &data, g.x + i, guide)).collect();
    assert_eq!(dashes[..3], [colour::GUIDE_30; 3]);
    assert_eq!(dashes[3..], [colour::CARD; 3]);
}

#[test]
fn frames_before_the_overlay_was_hidden_do_not_come_back_with_it() {
    let source = Source::new();
    let mut overlay = Overlay::default();
    // Shown from the start (generation 0): frames are noted.
    overlay.note(&source, 0);
    overlay.note(&source, 0);
    overlay.note(&source, 0);
    assert_eq!(source.ring.count(), 2, "the first frame has no length yet");
    // Hidden a long while (no notes), shown again (generation 1): the time
    // since the last frame is not a frame, and the old frames are stale.
    std::thread::sleep(std::time::Duration::from_millis(20));
    overlay.note(&source, 1);
    assert_eq!(source.ring.count(), 2, "the gap is not noted as a frame");
    use std::sync::atomic::Ordering::Relaxed;
    assert_eq!(source.fresh_from.load(Relaxed), 2);
    overlay.note(&source, 1);
    assert_eq!(source.ring.count(), 3);
    let mut out = [0u32; 8];
    assert_eq!(
        source
            .ring
            .last_since(&mut out, source.fresh_from.load(Relaxed)),
        1
    );
    assert!(
        out[0] < 15_000,
        "a real frame's length, not the 20 ms gap: {}",
        out[0]
    );
}

#[test]
fn the_a_b_run_s_lines_are_on_the_card_in_their_tone() {
    let mut config = cfg(Some(2));
    config.ab = true;
    let mut overlay = Overlay::default();
    let source = source_with(&game_frames(100), &snap());
    let f = overlay.place(&source, &config, 3, (1920, 1080)).unwrap();
    // Waiting (no run in a test): two lines, dim.
    assert_eq!(overlay.ab.len(), 2);
    assert!(overlay.ab.iter().all(|l| l.tone == Tone::Dim));
    assert!(
        f.placed.height > Layout::new(3, 2).height(),
        "two lines more"
    );
    let mut buf = vec![0u8; f.placed.size];
    overlay.fill(&source, &mut buf, None);
    // Level 2 gets them too, and level 1 (the pill) has no room for them.
    let f2 = overlay.place(&source, &config, 2, (1920, 1080)).unwrap();
    assert!(f2.placed.height > Layout::with_ab(2, 2, false).height());
    let f1 = overlay.place(&source, &config, 1, (1920, 1080)).unwrap();
    assert_eq!(f1.placed.height, Layout::new(1, 2).height());
}

#[test]
fn the_numbers_in_the_card_never_leave_it() {
    // Absurd values: every row's text must stay inside the card (the canvas
    // cuts at its edge) and the card must stay a card.
    let mut s = [f64::MAX; FIELDS];
    s[F::Ms as usize] = 99_999.9;
    s[F::ResIn as usize] = f64::from(65_535u32 << 16 | 65_535);
    s[F::ResOut as usize] = f64::from(65_534u32 << 16 | 65_535);
    let source = source_with(&game_frames(300), &s);
    for level in 1..=3u8 {
        let (p, data, _) = render(level, 3, &source);
        assert_eq!(data.len(), p.size);
        // The border is unbroken on the sides at mid-height.
        assert_eq!(pixel(&p, &data, 0, p.height / 2), colour::BORDER);
        assert_eq!(pixel(&p, &data, p.width - 1, p.height / 2), colour::BORDER);
    }
    // Negative and not-a-number numbers.
    let mut s = snap();
    s[F::Fps as usize] = f64::NAN;
    s[F::GpuBusy as usize] = -5.0;
    s[F::VramBudgetMb as usize] = f64::NAN;
    let source = source_with(&game_frames(10), &s);
    let (p, data, _) = render(3, 2, &source);
    assert_eq!(data.len(), p.size);
}

#[test]
fn the_whole_overlay_is_cheap_on_the_cpu() {
    // Not a timing test of record (this build is unoptimized): a frame at
    // every level takes well under the 0.25 ms budget even so, at 1080p.
    let source = source_with(&game_frames(400), &snap());
    for level in 1..=3u8 {
        let mut overlay = Overlay::default();
        let f = overlay
            .place(&source, &cfg(None), level, (1920, 1080))
            .unwrap();
        let mut buf = vec![0u8; f.placed.size];
        overlay.fill(&source, &mut buf, None);
        let held = Some(overlay.version());
        let began = Instant::now();
        let n = 200;
        for _ in 0..n {
            let f = overlay
                .place(&source, &cfg(None), level, (1920, 1080))
                .unwrap();
            overlay.fill(&source, &mut buf, held);
            Overlay::count(&source, &f, 0);
        }
        let per_frame = began.elapsed() / n;
        eprintln!("level {level}: {per_frame:?} a frame");
        assert!(
            per_frame < std::time::Duration::from_millis(5),
            "{per_frame:?}"
        );
        // The frame that has a new snapshot (four times a second): the
        // text of the whole card made again, into a buffer of its own.
        let mut snap = snap();
        let began = Instant::now();
        for i in 0..n {
            snap[F::Fps as usize] = 30.0 + f64::from(i);
            source.snap.publish(&snap);
            let f = overlay
                .place(&source, &cfg(None), level, (1920, 1080))
                .unwrap();
            overlay.fill(&source, &mut buf, held);
            Overlay::count(&source, &f, 0);
        }
        let per_new = began.elapsed() / n;
        eprintln!("level {level}: {per_new:?} a frame with a new snapshot");
        assert!(
            per_new < std::time::Duration::from_millis(20),
            "{per_new:?}"
        );
    }
}

// ---- previews

/// A PNG of `rgb` (3 bytes a pixel), uncompressed (stored deflate blocks).
fn png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in bytes {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
        }
        !c
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend((data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend(crc(&body).to_be_bytes());
    }
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for row in rgb.chunks(w as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        z.extend((b.len() as u16).to_le_bytes());
        z.extend((!(b.len() as u16)).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut s) = (1u32, 0u32);
    for &b in &raw {
        a = (a + u32::from(b)) % 65_521;
        s = (s + a) % 65_521;
    }
    z.extend((s << 16 | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn the_test_png_writer_makes_a_valid_png() {
    let bytes = png(2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]);
    assert_eq!(
        &bytes[..8],
        [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
    assert_eq!(&bytes[12..16], b"IHDR");
    assert_eq!(&bytes[bytes.len() - 8..bytes.len() - 4], b"IEND");
    // The CRC of IEND is the well known one.
    assert_eq!(&bytes[bytes.len() - 4..], [0xAE, 0x42, 0x60, 0x82]);
}

/// A frame of 1920 by 1080 with a backdrop that is hard on an overlay: a
/// bright sky over a checkerboard at the top, a dark one under it.
fn backdrop(w: u32, h: u32) -> Vec<[u8; 3]> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let check = (x / 12 + y / 12) % 2 == 0;
            if y < h / 3 {
                let v = 200 + (x * 55 / w) as u8;
                if check {
                    [v - 60, v - 20, v]
                } else {
                    [v, v, v]
                }
            } else {
                let v = 20 + (y * 40 / h) as u8;
                if check {
                    [v + 30, v + 10, v]
                } else {
                    [v, v + 4, v + 12]
                }
            }
        })
        .collect()
}

/// The card on `back` as the presenter copies it: the bands only.
fn composite(back: &mut [[u8; 3]], frame_w: u32, p: &Placed, data: &[u8]) {
    let (bands, n) = victory_vk::device::present::overlay_bands(p.width, p.height, &p.inset);
    for b in &bands[..n] {
        for row in b.row..b.row + b.rows {
            for x in b.inset..p.width - b.inset {
                let [bl, g, r, _] = pixel(p, data, x, row);
                back[((p.y + row) * frame_w + p.x + x) as usize] = [r, g, bl];
            }
        }
    }
}

/// `VICTORY_OSD_PREVIEW_DIR=<dir> cargo test render_the_previews -- --ignored`:
/// the overlay as it looks on a bright and a dark picture: the full card,
/// the medium one and the pill, as PNGs (a crop of a 1080p frame each, and
/// at twice the size).
#[test]
#[ignore = "writes PNGs to VICTORY_OSD_PREVIEW_DIR; run by hand"]
fn render_the_previews() {
    let Some(dir) = std::env::var_os("VICTORY_OSD_PREVIEW_DIR") else {
        eprintln!("VICTORY_OSD_PREVIEW_DIR is not set: nothing written");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (fw, fh) = (1920u32, 1080u32);
    let source = source_with(&game_frames(400), &snap());
    // The 2x images of the medium and the full card, for the side by side one.
    let mut pair: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    for (name, level) in [
        ("preview_full", 3u8),
        ("preview_medium", 2),
        ("preview_compact", 1),
    ] {
        let mut overlay = Overlay::default();
        let config = Config {
            scale: None,
            corner: Corner::TopLeft,
            ab: false,
        };
        let frame = overlay.place(&source, &config, level, (fw, fh)).unwrap();
        let mut data = vec![0u8; frame.placed.size];
        overlay.fill(&source, &mut data, None);
        let mut back = backdrop(fw, fh);
        composite(&mut back, fw, &frame.placed, &data);
        // The card and its margin, from the frame's corner.
        let m = Layout::with_ab(level, Layout::scale_for(&config, fh), false).margin();
        let (cw, ch) = (
            frame.placed.x + frame.placed.width + m,
            frame.placed.y + frame.placed.height + m,
        );
        let mut rgb = Vec::new();
        for y in 0..ch {
            for x in 0..cw {
                rgb.extend_from_slice(&back[(y * fw + x) as usize]);
            }
        }
        std::fs::write(dir.join(format!("{name}.png")), png(cw, ch, &rgb)).unwrap();
        let mut big = Vec::new();
        for y in 0..ch * 2 {
            for x in 0..cw * 2 {
                big.extend_from_slice(&back[((y / 2) * fw + x / 2) as usize]);
            }
        }
        std::fs::write(
            dir.join(format!("{name}_2x.png")),
            png(cw * 2, ch * 2, &big),
        )
        .unwrap();
        if level >= 2 {
            pair.push((cw * 2, ch * 2, big));
        }
        eprintln!(
            "wrote {name}: {}x{} at ({}, {})",
            frame.placed.width, frame.placed.height, frame.placed.x, frame.placed.y
        );
    }
    // Medium (left) and full (right), side by side on a plain ground.
    pair.reverse();
    let gap = 24u32;
    let w = pair.iter().map(|p| p.0).sum::<u32>() + gap * (pair.len() as u32 + 1);
    let h = pair.iter().map(|p| p.1).max().unwrap_or(0);
    let mut rgb: Vec<u8> = [16u8, 20, 28].repeat((w * h) as usize);
    let mut x0 = gap;
    for (cw, ch, img) in &pair {
        for y in 0..*ch {
            let (from, to) = (((y * w + x0) * 3) as usize, (y * cw * 3) as usize);
            rgb[from..from + (*cw * 3) as usize].copy_from_slice(&img[to..to + (*cw * 3) as usize]);
        }
        x0 += cw + gap;
    }
    std::fs::write(dir.join("preview_medium_vs_full_2x.png"), png(w, h, &rgb)).unwrap();
}
