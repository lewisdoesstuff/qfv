//! The graph's bars and guides.

use super::*;

/// The frame rate's colour: green from 55, sky blue from 30, amber from 20,
/// coral under; muted when not known.
pub(super) fn health(fps: f64) -> Px {
    if fps <= 0.0 {
        colour::LABEL
    } else if fps >= 55.0 {
        colour::GOOD
    } else if fps >= 30.0 {
        colour::SKY
    } else if fps >= 20.0 {
        colour::AMBER
    } else {
        colour::CORAL
    }
}

/// Class of a bar of the graph: the frame's length against the spike marks.
pub(crate) const NORMAL: u8 = 0;
pub(crate) const SLOW: u8 = 1;
pub(crate) const SPIKE: u8 = 2;
/// Frames over this many microseconds are [`SLOW`], over the next [`SPIKE`].
pub(crate) const SLOW_US: u32 = 50_000;
pub(crate) const SPIKE_US: u32 = 100_000;

/// The bars for `lengths` (microseconds, oldest first; the newest at the
/// right edge): each one's height in pixels of a graph `graph_h` high whose
/// top is `max_us`, and its class: normal, [`SLOW`] over 50 ms, [`SPIKE`] over
/// 100 ms. Columns left of the first frame are 0 high.
pub(crate) fn bars(
    lengths: &[u32],
    max_us: u32,
    graph_h: u32,
    heights: &mut [u16],
    class: &mut [u8],
) {
    let columns = heights.len().min(class.len());
    let first = columns - lengths.len().min(columns);
    heights[..first].fill(0);
    class[..first].fill(NORMAL);
    let max_us = f64::from(if max_us == 0 { 100_000 } else { max_us });
    for (i, &us) in lengths[lengths.len() - (columns - first)..]
        .iter()
        .enumerate()
    {
        heights[first + i] = if us == 0 {
            0
        } else {
            (f64::from(us) * f64::from(graph_h) / max_us)
                .round()
                .clamp(1.0, f64::from(graph_h.max(1))) as u16
        };
        class[first + i] = match us {
            u if u > SPIKE_US => SPIKE,
            u if u > SLOW_US => SLOW,
            _ => NORMAL,
        };
    }
}

/// How many pixels up from the graph's baseline a guide at `us` is, if the
/// scale `max_us` reaches it (no guide for a scale of nothing).
pub(crate) fn guide_height(us: u32, max_us: u32, graph_h: u32) -> Option<u32> {
    if max_us == 0 || us > max_us {
        return None;
    }
    Some(
        (f64::from(us) * f64::from(graph_h) / f64::from(max_us))
            .round()
            .clamp(1.0, f64::from(graph_h.max(1))) as u32,
    )
}

/// The 60 fps and 30 fps guides, microseconds.
pub(super) const GUIDE_60_US: u32 = 16_700;
pub(super) const GUIDE_30_US: u32 = 33_300;

/// What is behind the graph's bars: the baseline, and the guides at 60 and
/// 30 fps where the scale (`max_us`) reaches them, as dashes.
pub(super) fn draw_graph_back(c: &mut Canvas, sh: &Shape, y: u32, max_us: u32) {
    let l = &sh.layout;
    let t = l.scale;
    let (x, w, h) = (i64::from(l.left()), INNER_D * t, GRAPH_D * t);
    let base = y + h - 1;
    c.rect(x, i64::from(base), w, 1, colour::RULE);
    for (us, col) in [
        (GUIDE_60_US, colour::GUIDE_60),
        (GUIDE_30_US, colour::GUIDE_30),
    ] {
        let Some(up) = guide_height(us, max_us, h - 1) else {
            continue;
        };
        let line = i64::from(base - up);
        // Dashes of 3 pixels with 3 between (a pixel tall).
        let mut at = 0u32;
        while at < w {
            c.rect(x + i64::from(at), line, 3.min(w - at), 1, col);
            at += 6;
        }
    }
}

/// The bars of the graph, drawn over its rows in `out`: a column of `scale`
/// pixels a frame (a pixel narrower from 3, to leave a gap), the body dim and
/// the top bright.
pub(super) fn draw_bars(out: &mut [u8], sh: &Shape, g: Rect, heights: &[u16], class: &[u8]) {
    let t = sh.layout.scale;
    let mut c = Canvas {
        px: out,
        pitch: sh.pitch,
        w: sh.layout.width(),
        h: sh.layout.height(),
    };
    let base = i64::from(g.y + g.h - 1);
    let wide = if t >= 3 { t - 1 } else { t };
    let cap = if t >= 3 { 2 } else { 1 };
    for (i, (&h, &k)) in heights.iter().zip(class).enumerate() {
        if h == 0 {
            continue;
        }
        let h = u32::from(h);
        let (top, body) = sh.bars[usize::from(k).min(2)];
        let x = i64::from(g.x) + i as i64 * i64::from(t);
        let y = base - i64::from(h);
        if h > cap {
            c.rect(x, y + i64::from(cap), wide, h - cap, body);
        }
        c.rect(x, y, wide, cap.min(h), top);
    }
}
