use super::*;
use crate::stats::{F, FIELDS};

fn cfg(scale: Option<u32>) -> Config {
    Config {
        scale,
        corner: Corner::TopLeft,
        ab: false,
    }
}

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
    s[F::RtOn as usize] = 1.0;
    s
}

fn source_with(frames: &[u32], snap: &Snap) -> Source {
    let source = Source::new();
    for &us in frames {
        source.ring.push(us);
    }
    source.snap.publish(snap);
    source
}

fn render(level: u8, scale: u32, source: &Source) -> (Placed, Vec<u8>) {
    let mut overlay = Overlay::default();
    let frame = overlay
        .place(source, &cfg(Some(scale)), level, (1920, 1080))
        .expect("fits 1920 by 1080");
    let mut out = vec![0u8; frame.placed.size];
    overlay.fill(source, &mut out, None);
    (frame.placed, out)
}

fn pixel(p: &Placed, data: &[u8], x: u32, y: u32) -> Px {
    data[y as usize * p.pitch + x as usize * 4..][..4]
        .try_into()
        .unwrap()
}

#[test]
fn card_layout_and_corners_fit_every_level() {
    let source = source_with(&[16_700; 64], &snap());
    for level in 1..=3u8 {
        for ab in [false, true] {
            for corner in [
                Corner::TopLeft,
                Corner::TopRight,
                Corner::BottomLeft,
                Corner::BottomRight,
            ] {
                let mut overlay = Overlay::default();
                let config = Config {
                    scale: Some(2),
                    corner,
                    ab,
                };
                let f = overlay
                    .place(&source, &config, level, (1920, 1080))
                    .expect("fits 1080p");
                assert!(f.placed.x + f.placed.width <= 1920);
                assert!(f.placed.y + f.placed.height <= 1080);
                let mut buf = vec![0u8; f.placed.size];
                overlay.fill(&source, &mut buf, None);
            }
        }
    }
    // Tiny frame refuses placement cleanly instead of panicking.
    let mut overlay = Overlay::default();
    assert!(overlay.place(&source, &cfg(Some(4)), 3, (16, 16)).is_none());
}

#[test]
fn overlay_renders_extreme_and_nan_values_within_bounds() {
    let mut s = [f64::MAX; FIELDS];
    s[F::Ms as usize] = 99_999.9;
    s[F::ResIn as usize] = f64::from(65_535u32 << 16 | 65_535);
    s[F::ResOut as usize] = f64::from(65_534u32 << 16 | 65_535);
    let source = source_with(&[120_000; 120], &s);
    for level in 1..=3u8 {
        let (p, data) = render(level, 3, &source);
        assert_eq!(data.len(), p.size);
        assert_eq!(pixel(&p, &data, 0, p.height / 2), colour::BORDER);
        assert_eq!(pixel(&p, &data, p.width - 1, p.height / 2), colour::BORDER);
    }
    let mut s = snap();
    s[F::Fps as usize] = f64::NAN;
    s[F::GpuBusy as usize] = -5.0;
    s[F::VramBudgetMb as usize] = f64::NAN;
    let source = source_with(&[16_700; 10], &s);
    let (p, data) = render(3, 2, &source);
    assert_eq!(data.len(), p.size);
}

#[test]
fn frames_before_the_overlay_was_hidden_do_not_come_back_with_it() {
    let source = Source::new();
    let mut overlay = Overlay::default();
    overlay.note(&source, 0);
    overlay.note(&source, 0);
    overlay.note(&source, 0);
    assert_eq!(source.ring.count(), 2);
    // Switching generation after being hidden drops the gap and marks old frames stale.
    overlay.note(&source, 1);
    assert_eq!(source.ring.count(), 2);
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
}
