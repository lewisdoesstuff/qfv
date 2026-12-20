//! The stats overlay (`VICTORY_STATS`, F8 in the game) drawn onto the back
//! buffer: a dark card (or, at level 1, a pill) with the frame rate, the
//! frame times and a frame-time graph, in a corner of the picture. Drawn on
//! the CPU into a buffer, copied onto the swap chain's image after the
//! title's frame (`vklist::flip`), before it is presented. The title's frame
//! is not touched.
//!
//! Why this and not a pass of our own or Dear ImGui: the card is about 400 by
//! 330 pixels; a copy of it costs the card microseconds and needs no
//! pipeline, shader, descriptor or state of the back buffer. See
//! `D:\src\victory-notes\stats-overlay.md`. The price of a copy is that
//! nothing can be blended with the picture: the card is opaque dark slate,
//! and its rounded corners are corners the copy leaves out
//! (`Placed::inset`, `victory_vk::device::present::overlay_bands`), so the
//! picture shows in them.
//!
//! **Look.** A pixel font (`fpsbox`, 5 by 7 dots, a dot is `scale` pixels)
//! with a one pixel shadow; muted capitals for labels, bright numbers; a
//! coloured bar across the top that follows the frame rate (green from 55,
//! sky blue from 30, amber from 20, coral under); one pixel rules between
//! the groups; and, in the middle, the graph of the last frames with
//! guides at 16.7 ms (60 fps) and 33.3 ms (30 fps) and spikes in amber (over
//! 50 ms) and red (over 100 ms).
//!
//! **Three tiers.** Level 1 is the pill. Level 2 is the everyday card: the
//! headline (frame rate, frame time, 1% low), the graph and three rows (GPU
//! busy and VRAM, CPU and RAM, resolution), no
//! footer. Pipelines compiling (the compile pool's busy count) show at every
//! level while there are any: `PIPES 3` after the pill's text (the pill is
//! that much wider, `Layout::pipes`), `PIPES 3` at the right end of the
//! medium card's resolution row (the card keeps its size), the full card's
//! `Pipes` row. Level 3 is the telemetry card: the headline and the peaks (P99,
//! longest, the hitches over 50 and 100 ms in the last 10 s), the graph, the
//! mode chips (console, RT), the resolution, and three groups,
//! GPU / TIMING, WORKLOAD (draws and dispatches, pipelines compiling, disk and
//! texture streaming) and MEMORY, then the keys. All of it is in the part
//! that is made four times a second; a frame only draws the graph.
//!
//! The cost is held down by splitting the card. Everything but the graph's
//! bars (changes four times a second, with the sampler's snapshot of the
//! numbers) is drawn once for a snapshot (`Overlay::version`) and kept; a
//! buffer that holds the current version is not written again but for the
//! graph's rows, which are the kept rows with the frames' bars on them, every
//! frame. A ring of buffers is kept, each one reused when the present that
//! last read it has finished, so no frame writes what a flight in the air
//! reads and nothing waits. Nothing is made or locked after the first few
//! frames: the scratch vectors and the buffers are kept.

use std::time::Instant;

/// `COMPILING SHADERS n/m` while the overlay is hidden.
pub(crate) mod banner;

use crate::fpsbox::{DOT, glyph};
use crate::stats::{self, F, Line, Snap, Source, Tone};

/// A pixel as the swap chain image holds it: blue, green, red, alpha.
type Px = [u8; 4];

const fn rgb(r: u8, g: u8, b: u8) -> Px {
    [b, g, r, 255]
}

/// The card's colours.
mod colour {
    use super::{Px, rgb};

    pub(super) const CARD: Px = rgb(14, 19, 29);
    pub(super) const BORDER: Px = rgb(46, 58, 78);
    pub(super) const RULE: Px = rgb(33, 42, 58);
    pub(super) const SHADOW: Px = rgb(3, 5, 9);
    /// Labels and units.
    pub(super) const LABEL: Px = rgb(122, 135, 156);
    /// Numbers.
    pub(super) const VALUE: Px = rgb(238, 243, 251);
    /// The hint at the foot.
    pub(super) const HINT: Px = rgb(86, 98, 120);
    pub(super) const GOOD: Px = rgb(52, 211, 153);
    pub(super) const SKY: Px = rgb(125, 211, 252);
    pub(super) const AMBER: Px = rgb(251, 191, 36);
    pub(super) const CORAL: Px = rgb(251, 113, 133);
    /// The graph's guides and baseline.
    pub(super) const GUIDE_60: Px = rgb(58, 72, 98);
    pub(super) const GUIDE_30: Px = rgb(84, 100, 130);
}

/// Where in the frame the card goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

static LIVE_CORNER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0xFF);

impl Corner {
    /// `tl`, `tr`, `bl` or `br`; the top left for anything else.
    pub(crate) fn parse(v: Option<&str>) -> Corner {
        match v.map(str::trim) {
            Some("tr") => Corner::TopRight,
            Some("bl") => Corner::BottomLeft,
            Some("br") => Corner::BottomRight,
            _ => Corner::TopLeft,
        }
    }

    pub(crate) fn as_u8(self) -> u8 {
        match self {
            Corner::TopLeft => 0,
            Corner::TopRight => 1,
            Corner::BottomLeft => 2,
            Corner::BottomRight => 3,
        }
    }

    pub(crate) fn from_u8(v: u8) -> Corner {
        match v {
            1 => Corner::TopRight,
            2 => Corner::BottomLeft,
            3 => Corner::BottomRight,
            _ => Corner::TopLeft,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Corner::TopLeft => "Top Left",
            Corner::TopRight => "Top Right",
            Corner::BottomLeft => "Bottom Left",
            Corner::BottomRight => "Bottom Right",
        }
    }
}

pub(crate) fn live_corner() -> Corner {
    let v = LIVE_CORNER.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0xFF {
        Corner::from_u8(v)
    } else {
        Config::get().corner
    }
}

pub(crate) fn set_live_corner(c: Corner) {
    LIVE_CORNER.store(c.as_u8(), std::sync::atomic::Ordering::Relaxed);
}

/// What the switches say (the level is not here: F8 changes it, `stats::level`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    /// `VICTORY_STATS_SCALE`: pixels a dot; by default from the frame's height.
    pub(crate) scale: Option<u32>,
    /// `VICTORY_STATS_CORNER`: `tl` (default), `tr`, `bl`, `br`.
    pub(crate) corner: Corner,
    /// Two more lines for an A/B run (`VICTORY_AB`, diagnostics builds).
    pub(crate) ab: bool,
}

impl Config {
    pub(crate) fn get() -> &'static Config {
        static CONFIG: std::sync::OnceLock<Config> = std::sync::OnceLock::new();
        CONFIG.get_or_init(|| Config {
            scale: std::env::var("VICTORY_STATS_SCALE")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map(|s| s.clamp(1, 8)),
            corner: Corner::parse(std::env::var("VICTORY_STATS_CORNER").ok().as_deref()),
            ab: stats::ab_enabled(),
        })
    }
}

/// Whether the overlay is on: shown now (F8; it starts as `VICTORY_STATS`
/// says, shown unless `=0`). In a diagnostics build
/// `VICTORY_AB=<s>,VICTORY_STATS` flips it in a run, to measure what the
/// overlay costs by the frame times of the same scene.
pub(crate) fn enabled() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_STATS") {
        return on && stats::level() > 0;
    }
    stats::level() > 0
}

// ---- geometry

/// Dots a character takes across: five of glyph and one between.
const CELL_D: u32 = 6;
/// Dots across the card's text: [`stats::COLS`] characters.
const INNER_D: u32 = stats::COLS * CELL_D - 1;
/// Frames the graph shows: a bar a frame, a bar `scale` pixels wide, across
/// the text's width.
pub(crate) const SAMPLES: usize = INNER_D as usize;
/// Dots of padding at the card's sides, and above and below its content.
const PAD_X_D: u32 = 4;
const PAD_Y_D: u32 = 3;
/// Dots the graph is high.
const GRAPH_D: u32 = 18;
/// Characters across the pill's text: the frame rate and its unit, a gap with
/// the rule in it, the frame time and its unit.
const PILL_CELLS: u32 = 21;
/// Dots across the pill: its status dot, a gap, and the text.
const PILL_INNER_D: u32 = 5 + 3 + PILL_CELLS * CELL_D - 1;
/// Characters the pipelines compiling take after the pill's text while there
/// are any: a gap, `PIPES ` and the count's digits (`Layout::pipes`).
const PIPES_GAP_CELLS: u32 = 1;
const PIPES_LABEL_CELLS: u32 = 6;

/// The pipeline pool's busy count (`F::PipesBusy`) as the pill and the medium
/// card show it: whole, at most 999, and none while nothing is compiling
/// (the full card's `Pipes` row uses the same `> 0.5` test).
fn pipes_count(busy: f64) -> Option<u32> {
    (busy > 0.5).then(|| (busy.round().max(1.0) as u32).min(999))
}

/// Digits of [`pipes_count`]: 0 when it is not shown.
fn pipes_digits(busy: f64) -> u8 {
    match pipes_count(busy) {
        None => 0,
        Some(n) if n >= 100 => 3,
        Some(n) if n >= 10 => 2,
        Some(_) => 1,
    }
}
/// Most pixels a corner is rounded by (and rows of it: `Placed::inset`).
const MAX_CORNER: u32 = 8;

/// What a card is made of, top to bottom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    /// The frame rate large, and the frame time and 1% low beside it.
    Headline,
    /// 99th percentile and longest frame.
    Peak,
    /// Frames over 50 ms and over 100 ms in the last 10 s.
    Hitch,
    /// A one pixel rule across.
    Rule,
    /// `FRAME TIME` and the graph's scale.
    GraphHead,
    /// The frame-time graph.
    Graph,
    /// The console and ray tracing as chips.
    Badges,
    /// `RES` the frame's render size and the presented one; on the medium
    /// card, `PIPES n` (the compile pool's busy count) at its right end
    /// while `n > 0`.
    Res,
    /// A group's name, with a rule running on from it (`SECTIONS`).
    Section(u8),
    /// Full: GPU busy and the submitter's wait for the card.
    Gpu,
    /// Full: cores busy and ms a frame preparing submissions.
    Cpu,
    /// Full: ms a frame the card had work of ours queued, and idle.
    Queue,
    /// Full: draws and dispatches a frame.
    Work,
    /// Full: pipelines compiling now and made so far.
    Pipes,
    /// Full: DirectStorage reads and streamed texture levels, MB a second.
    Io,
    /// Full: the process's working set and commit.
    Mem,
    /// Full: the PC's free RAM and the card's memory shared with it.
    Free,
    /// Full: the card's memory, in numbers and as a bar.
    Vram,
    /// Medium: GPU busy and the card's memory.
    MedGpu,
    /// Medium: cores busy and RAM.
    MedCpu,
    /// Line `n` of the A/B run's status.
    Ab(u8),
    /// The keys.
    Hint,
}

use Item::*;

/// The names of the full card's groups.
const SECTIONS: [&str; 3] = ["GPU / TIMING", "WORKLOAD", "MEMORY"];

/// Level 2 (medium: the everyday card, three rows under its graph), level 3
/// (full: the whole telemetry card), and each with an A/B run's two lines.
const MEDIUM: &[Item] = &[Headline, GraphHead, Graph, Rule, MedGpu, MedCpu, Res];
const FULL: &[Item] = &[
    Headline,
    Peak,
    Hitch,
    Rule,
    GraphHead,
    Graph,
    Rule,
    Badges,
    Res,
    Section(0),
    Gpu,
    Cpu,
    Queue,
    Section(1),
    Work,
    Pipes,
    Io,
    Section(2),
    Mem,
    Free,
    Vram,
    Rule,
    Hint,
];
const MEDIUM_AB: &[Item] = &[
    Headline,
    GraphHead,
    Graph,
    Rule,
    MedGpu,
    MedCpu,
    Res,
    Rule,
    Ab(0),
    Ab(1),
];
const FULL_AB: &[Item] = &[
    Headline,
    Peak,
    Hitch,
    Rule,
    GraphHead,
    Graph,
    Rule,
    Badges,
    Res,
    Section(0),
    Gpu,
    Cpu,
    Queue,
    Section(1),
    Work,
    Pipes,
    Io,
    Section(2),
    Mem,
    Free,
    Vram,
    Rule,
    Ab(0),
    Ab(1),
    Hint,
];

/// Dots a chip is high: the text and a dot above and below.
const CHIP_D: u32 = 9;

/// Pixels an item is high, and the space under it, for dots of `t` pixels.
fn item_h(item: Item, t: u32) -> u32 {
    match item {
        Headline => 15 * t,
        Rule => 1,
        Graph => GRAPH_D * t,
        Badges => CHIP_D * t,
        // A group's name has two dots of air above it.
        Section(_) => 9 * t,
        _ => 7 * t,
    }
}

fn item_after(item: Item, t: u32) -> u32 {
    match item {
        Headline => 4 * t,
        GraphHead | Section(_) => 2 * t,
        Hint => 0,
        _ => 3 * t,
    }
}

/// A rectangle in the card, pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rect {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) w: u32,
    pub(crate) h: u32,
}

/// The card's size and where things are in it: in pixels, for dots of
/// `scale` pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) scale: u32,
    pub(crate) level: u8,
    pub(crate) ab: bool,
    /// Digits of the pipelines-compiling count the pill carries after its
    /// text (`PIPES 3`), 0 when it carries none: the pill is that much wider.
    /// Always 0 on a card, whose size does not change (the medium card's
    /// count goes in its `Res` row).
    pub(crate) pipes: u8,
}

impl Layout {
    #[cfg(test)]
    pub(crate) fn new(level: u8, scale: u32) -> Layout {
        Layout::with_ab(level, scale, false)
    }

    /// As [`Layout::new`], with the two lines of an A/B run's status if `ab`.
    pub(crate) fn with_ab(level: u8, scale: u32, ab: bool) -> Layout {
        Layout {
            scale: scale.clamp(1, 8),
            level: level.clamp(1, 3),
            ab,
            pipes: 0,
        }
    }

    /// As it is, with `digits` of the pipelines compiling after the pill's
    /// text (see [`Layout::pipes`]); a card takes none.
    pub(crate) fn with_pipes(mut self, digits: u8) -> Layout {
        self.pipes = if self.pill() { digits.min(3) } else { 0 };
        self
    }

    /// Dots the pill's pipelines-compiling text adds to its width.
    fn pipes_d(&self) -> u32 {
        if self.pipes == 0 {
            0
        } else {
            (PIPES_GAP_CELLS + PIPES_LABEL_CELLS + u32::from(self.pipes)) * CELL_D
        }
    }

    /// Pixels a dot is for a frame this high: 2 up to 810 lines, 3 to
    /// 1350 (1440p), 4 to 2160 and 5 above; at most 5, at least 2.
    pub(crate) fn scale_for(config: &Config, frame_height: u32) -> u32 {
        config
            .scale
            .unwrap_or_else(|| ((frame_height + 270) / 540).clamp(2, 5))
    }

    /// Whether this is the pill (level 1) and not the card.
    fn pill(&self) -> bool {
        self.level == 1
    }

    fn items(&self) -> &'static [Item] {
        match (self.level, self.ab) {
            (2, false) => MEDIUM,
            (2, true) => MEDIUM_AB,
            (_, false) => FULL,
            (_, true) => FULL_AB,
        }
    }

    /// Pixels the accent bar across the top is high.
    fn accent(&self) -> u32 {
        self.scale.max(2)
    }

    /// Pixels the border is thick.
    const BORDER: u32 = 1;

    /// The pixel column the content begins at.
    fn left(&self) -> u32 {
        Self::BORDER + PAD_X_D * self.scale
    }

    /// The pixel row of the first item.
    fn top(&self) -> u32 {
        if self.pill() {
            Self::BORDER + PAD_Y_D * self.scale
        } else {
            Self::BORDER + self.accent() + PAD_Y_D * self.scale
        }
    }

    /// Each item and the pixel row it begins at.
    fn rows(&self) -> impl Iterator<Item = (Item, u32)> + '_ {
        let t = self.scale;
        let mut y = self.top();
        self.items().iter().map(move |&item| {
            let at = y;
            y += item_h(item, t) + item_after(item, t);
            (item, at)
        })
    }

    pub(crate) fn width(&self) -> u32 {
        let inner = if self.pill() {
            PILL_INNER_D + self.pipes_d()
        } else {
            INNER_D
        };
        2 * Self::BORDER + (inner + 2 * PAD_X_D) * self.scale
    }

    pub(crate) fn height(&self) -> u32 {
        let t = self.scale;
        if self.pill() {
            return self.top() + 7 * t + PAD_Y_D * t + Self::BORDER;
        }
        let (item, y) = self.rows().last().unwrap_or((Hint, self.top()));
        y + item_h(item, t) + PAD_Y_D * t + Self::BORDER
    }

    /// The graph's rectangle (the card's rows it is drawn over), if there is one.
    pub(crate) fn graph(&self) -> Option<Rect> {
        if self.pill() {
            return None;
        }
        self.rows()
            .find(|&(item, _)| item == Graph)
            .map(|(_, y)| Rect {
                x: self.left(),
                y,
                w: INNER_D * self.scale,
                h: GRAPH_D * self.scale,
            })
    }

    /// Pixels between the card and the frame's edge.
    pub(crate) fn margin(&self) -> u32 {
        4 * self.scale
    }

    /// How far the corners are rounded, pixels.
    pub(crate) fn corner(&self) -> u32 {
        (2 * self.scale).clamp(3, MAX_CORNER)
    }

    /// Where the card's top left pixel goes in a frame of this size, or
    /// none if the card and its margins do not fit.
    pub(crate) fn origin(&self, corner: Corner, width: u32, height: u32) -> Option<(u32, u32)> {
        let (w, h, m) = (self.width(), self.height(), self.margin());
        if w + 2 * m > width || h + 2 * m > height {
            return None;
        }
        Some(match corner {
            Corner::TopLeft => (m, m),
            Corner::TopRight => (width - w - m, m),
            Corner::BottomLeft => (m, height - h - m),
            Corner::BottomRight => (width - w - m, height - h - m),
        })
    }
}

/// Pixels left out at each end of the first rows of a card (and, mirrored,
/// its last) whose corners are rounded by `radius` pixels: the circle's, to
/// whole pixels. Rows past the corner are 0.
pub(crate) fn corner_insets(radius: u32) -> [u8; 8] {
    let r = f64::from(radius.min(MAX_CORNER));
    let mut out = [0u8; 8];
    for (i, o) in out.iter_mut().enumerate() {
        let down = r - i as f64 - 0.5;
        if down <= 0.0 {
            break;
        }
        let across = (r * r - down * down).sqrt();
        *o = (r - across).round().max(0.0) as u8;
    }
    out
}

// ---- drawing

/// A pixel buffer rows of `pitch` bytes apart, drawn on with clipping: a
/// rectangle or a glyph partly or wholly outside is cut, never wrapped or
/// out of bounds.
struct Canvas<'a> {
    px: &'a mut [u8],
    pitch: usize,
    w: u32,
    h: u32,
}

impl Canvas<'_> {
    fn rect(&mut self, x: i64, y: i64, w: u32, h: u32, c: Px) {
        let (x0, x1) = (
            x.max(0),
            x.saturating_add(i64::from(w)).min(i64::from(self.w)),
        );
        let (y0, y1) = (
            y.max(0),
            y.saturating_add(i64::from(h)).min(i64::from(self.h)),
        );
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let (x0, x1) = (x0 as usize, x1 as usize);
        let (r0, r1) = (y0 as usize, y1 as usize);
        let bytes = (x1 - x0) * 4;
        // The first row a pixel at a time; in a wide rectangle (the card's
        // ground) the rows under it are copies of it, a move of bytes.
        let first = r0 * self.pitch + x0 * 4;
        for px in self.px[first..first + bytes].chunks_exact_mut(4) {
            px.copy_from_slice(&c);
        }
        for row in r0 + 1..r1 {
            let from = row * self.pitch + x0 * 4;
            if bytes >= 256 {
                self.px.copy_within(first..first + bytes, from);
            } else {
                for px in self.px[from..from + bytes].chunks_exact_mut(4) {
                    px.copy_from_slice(&c);
                }
            }
        }
    }

    /// `text` in dots of `t` pixels, top left at (`x`, `y`), with the shadow
    /// a pixel to the lower right; the x it ends at.
    fn text(&mut self, x: i64, y: i64, text: &str, t: u32, c: Px) -> i64 {
        self.glyphs(x + 1, y + 1, text, t, colour::SHADOW);
        self.glyphs(x, y, text, t, c)
    }

    /// As [`Canvas::text`] without the shadow.
    fn glyphs(&mut self, x: i64, y: i64, text: &str, t: u32, c: Px) -> i64 {
        let t64 = i64::from(t);
        let mut at = 0i64;
        for ch in text.chars() {
            for (row, bits) in glyph(ch).into_iter().enumerate() {
                self.dots(x + at * t64, y + row as i64 * t64, u32::from(bits), 5, t, c);
            }
            at += i64::from(CELL_D);
        }
        x + at * t64 - t64
    }

    /// One row of `n` dots, the left one the high bit of `bits`, as runs.
    fn dots(&mut self, x: i64, y: i64, bits: u32, n: u32, t: u32, c: Px) {
        let mut col = 0;
        while col < n {
            if bits >> (n - 1 - col) & 1 == 0 {
                col += 1;
                continue;
            }
            let from = col;
            while col < n && bits >> (n - 1 - col) & 1 != 0 {
                col += 1;
            }
            self.rect(x + i64::from(from * t), y, (col - from) * t, t, c);
        }
    }
}

/// `a` of the way from `from` to `to`, per 256.
fn mix(from: Px, to: Px, a: u32) -> Px {
    let ch = |i: usize| ((u32::from(from[i]) * (256 - a) + u32::from(to[i]) * a) / 256) as u8;
    [ch(0), ch(1), ch(2), 255]
}

/// The frame rate's colour: green from 55, sky blue from 30, amber from 20,
/// coral under; muted when not known.
fn health(fps: f64) -> Px {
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
const GUIDE_60_US: u32 = 16_700;
const GUIDE_30_US: u32 = 33_300;

/// Everything that depends on the level, the dot size and the A/B lines:
/// computed once, kept.
struct Shape {
    key: (u8, u32, bool, u8),
    layout: Layout,
    /// The card's height, pixels (`layout.height()`, kept).
    height: u32,
    pitch: usize,
    insets: [u8; 8],
    /// A bar's cap and body, per class.
    bars: [(Px, Px); 3],
}

impl Shape {
    fn new(level: u8, scale: u32, ab: bool, pipes: u8) -> Shape {
        let layout = Layout::with_ab(level, scale, ab).with_pipes(pipes);
        let cap = [colour::SKY, colour::AMBER, colour::CORAL];
        Shape {
            key: (level, scale, ab, layout.pipes),
            layout,
            height: layout.height(),
            // Rows start 256 bytes apart (the old texture row alignment; the
            // buffer's layout stays).
            pitch: (layout.width() as usize * 4).next_multiple_of(256),
            insets: corner_insets(layout.corner()),
            bars: cap.map(|c| (c, mix(c, colour::CARD, 100))),
        }
    }

    /// Bytes a buffer for the card holds.
    fn size(&self) -> usize {
        self.pitch * self.height as usize
    }

    /// The pixels left out of row `y` at each end (the corners).
    fn inset_at(&self, y: u32) -> u32 {
        let edge = y.min(self.height.saturating_sub(1 + y)) as usize;
        self.insets.get(edge).map_or(0, |&i| u32::from(i))
    }
}

/// `text` in the grid of characters: at character `col` of the content.
fn cell_x(l: &Layout, col: u32) -> i64 {
    i64::from(l.left() + col * CELL_D * l.scale)
}

/// The first `n` characters of `text`: what a place for `n` has room for.
fn clip(text: &str, n: u32) -> &str {
    text.char_indices()
        .nth(n as usize)
        .map_or(text, |(i, _)| &text[..i])
}

/// The number text, the right end of which is at `end` (a character
/// column): never wider than the room up to `end`.
fn put_num(c: &mut Canvas, l: &Layout, y: u32, end: u32, text: &str, col: Px) {
    let text = clip(text, end);
    let start = end - text.chars().count() as u32;
    c.text(cell_x(l, start), i64::from(y), text, l.scale, col);
}

/// `text` at character column `col`, never past the card's last column.
fn put(c: &mut Canvas, l: &Layout, y: u32, col: u32, text: &str, colour: Px) {
    let text = clip(text, stats::COLS.saturating_sub(col));
    c.text(cell_x(l, col), i64::from(y), text, l.scale, colour);
}

/// Character column of the left group's numbers' right end, its unit, the
/// right group's label, its numbers' end and unit.
const L_END: u32 = 10;
const L_UNIT: u32 = 11;
const R_LABEL: u32 = 17;
const R_END: u32 = 29;
const R_UNIT: u32 = 30;
/// Where a left group's text that is not a right-aligned number begins.
const L_TEXT: u32 = 5;

/// A label and a number and a unit on each side: `GPU    74% BUSY    WAIT 3.2 MS`.
fn pair(
    c: &mut Canvas,
    l: &Layout,
    y: u32,
    left: (&str, &str, &str),
    right: Option<(&str, &str, &str)>,
    left_colour: Px,
) {
    put(c, l, y, 0, left.0, colour::LABEL);
    put_num(c, l, y, L_END, left.1, left_colour);
    put(c, l, y, L_UNIT, left.2, colour::LABEL);
    if let Some(r) = right {
        put(c, l, y, R_LABEL, r.0, colour::LABEL);
        put_num(c, l, y, R_END, r.1, colour::VALUE);
        put(c, l, y, R_UNIT, r.2, colour::LABEL);
    }
}

/// The card's rim and corners.
fn draw_frame(c: &mut Canvas, sh: &Shape, accent: Option<Px>) {
    let (w, h) = (sh.layout.width(), sh.height);
    c.rect(0, 0, w, h, colour::CARD);
    // The accent, inside the border: from where the border's run on each
    // row ends.
    if let Some(a) = accent {
        for y in 1..=sh.layout.accent() {
            let edge = sh.inset_at(y).max(sh.inset_at(y - 1)) + 1;
            if w > 2 * edge {
                c.rect(i64::from(edge), i64::from(y), w - 2 * edge, 1, a);
            }
        }
    }
    // The border: the top and bottom rows between the corners, and on each
    // row a run from its inset to the one of the row nearer the edge, so the
    // corner has no gaps.
    for y in 0..h {
        let near = y.min(h - 1 - y);
        let a = sh.inset_at(y);
        if near == 0 {
            c.rect(
                i64::from(a),
                i64::from(y),
                w.saturating_sub(2 * a),
                1,
                colour::BORDER,
            );
            continue;
        }
        let toward = if y == near { y - 1 } else { y + 1 };
        let b = sh.inset_at(toward).max(a);
        c.rect(i64::from(a), i64::from(y), b - a + 1, 1, colour::BORDER);
        c.rect(
            i64::from(w - 1 - b),
            i64::from(y),
            b - a + 1,
            1,
            colour::BORDER,
        );
    }
}

/// The card's status text at its level, from `snap`, for the pill.
fn draw_pill(c: &mut Canvas, sh: &Shape, snap: &Snap) {
    let l = &sh.layout;
    let t = l.scale;
    let g = |f: F| snap[f as usize];
    let known = g(F::Ms) > 0.0;
    draw_frame(c, sh, None);
    let (x, y) = (i64::from(l.left()), i64::from(l.top()));
    let dot = if known {
        health(g(F::Fps))
    } else {
        colour::LABEL
    };
    for (row, bits) in DOT.into_iter().enumerate() {
        c.dots(
            x,
            y + (row as i64 + 1) * i64::from(t),
            u32::from(bits),
            5,
            t,
            dot,
        );
    }
    let text_x = x + 8 * i64::from(t);
    let cell = |col: u32| text_x + i64::from(col * CELL_D * t);
    let (fps, ms) = if known {
        (format!("{:.1}", g(F::Fps)), format!("{:.1}", g(F::Ms)))
    } else {
        ("--".to_string(), "--".to_string())
    };
    // Nine characters of room for each: the number and its unit.
    let (fps, ms) = (clip(&fps, 5), clip(&ms, 6));
    let n = fps.chars().count() as u32;
    c.text(
        cell(0),
        y,
        fps,
        t,
        if known { colour::VALUE } else { colour::LABEL },
    );
    c.text(cell(n + 1), y, "FPS", t, colour::LABEL);
    // The rule between them.
    let rule = (t / 2).max(1);
    c.rect(cell(10) + i64::from(2 * t), y, rule, 7 * t, colour::HINT);
    let n = ms.chars().count() as u32;
    c.text(
        cell(12),
        y,
        ms,
        t,
        if known { colour::VALUE } else { colour::LABEL },
    );
    c.text(cell(12 + n + 1), y, "MS", t, colour::LABEL);
    // The pipelines compiling, after the text, while there are any (the
    // pill is as wide as that needs: `Layout::pipes`).
    if l.pipes > 0
        && let Some(n) = pipes_count(g(F::PipesBusy))
    {
        c.text(
            cell(PILL_CELLS + PIPES_GAP_CELLS),
            y,
            "PIPES",
            t,
            colour::LABEL,
        );
        let at = PILL_CELLS + PIPES_GAP_CELLS + PIPES_LABEL_CELLS;
        c.text(cell(at), y, &n.to_string(), t, colour::AMBER);
    }
}

/// A frame size as the card prints it: `1440P` for a 16 by 9 one, else
/// `WIDTHXHEIGHT`.
fn size_text(w: u32, h: u32) -> String {
    if u64::from(w) * 9 == u64::from(h) * 16 {
        format!("{h}P")
    } else {
        format!("{w}X{h}")
    }
}

/// The `RES` text and its colour: the render size, and `->` the presented
/// one when they differ (`1440P -> 2160P`); `--` when not known.
fn res_text(snap: &Snap) -> (String, Px) {
    let ((iw, ih), (ow, oh)) = (
        stats::unpack(snap[F::ResIn as usize]),
        stats::unpack(snap[F::ResOut as usize]),
    );
    match (iw != 0, ow != 0) {
        (true, true) if (iw, ih) != (ow, oh) => (
            format!("{} -> {}", size_text(iw, ih), size_text(ow, oh)),
            colour::VALUE,
        ),
        (true, _) => (size_text(iw, ih), colour::VALUE),
        (false, true) => (size_text(ow, oh), colour::VALUE),
        (false, false) => ("--".to_string(), colour::LABEL),
    }
}

/// How full the card's memory is, 0 to 1 (0 when the budget is not known).
fn vram_full(snap: &Snap) -> f64 {
    let (used, budget) = (snap[F::VramUsedMb as usize], snap[F::VramBudgetMb as usize]);
    if budget > 0.0 {
        (used / budget).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The card's memory near its budget is what lost the device in runs 277
/// and 279 (90 and 92 hundredths of it).
fn vram_tone(full: f64) -> Px {
    match full {
        f if f >= 0.95 => colour::CORAL,
        f if f >= 0.85 => colour::AMBER,
        _ => colour::VALUE,
    }
}

/// The PC's free RAM turns amber under 1.5 GB and coral under 0.75 (0 is
/// "not known").
fn free_tone(free_mb: f64) -> Px {
    match free_mb {
        f if f <= 0.0 || f.is_nan() => colour::VALUE,
        f if f < 768.0 => colour::CORAL,
        f if f < 1536.0 => colour::AMBER,
        _ => colour::VALUE,
    }
}

/// Pixels a chip with `text` is wide, for dots of `t`: the text, and three
/// dots of room at each side.
fn chip_w(text: &str, t: u32) -> u32 {
    (text.chars().count() as u32 * CELL_D + 5) * t
}

/// A chip (a small tinted label) with `text` at (`x`, `y`) and its colour
/// `fg`; the x it ends at.
fn chip(c: &mut Canvas, x: i64, y: i64, text: &str, t: u32, fg: Px) -> i64 {
    let (w, h) = (chip_w(text, t), CHIP_D * t);
    c.rect(x, y, w, h, mix(colour::CARD, fg, 96));
    c.rect(
        x + 1,
        y + 1,
        w.saturating_sub(2),
        h - 2,
        mix(colour::CARD, fg, 34),
    );
    c.glyphs(x + i64::from(3 * t), y + i64::from(t), text, t, fg);
    x + i64::from(w)
}

/// Character column of the medium card's right group: its label; its numbers
/// end at [`R_END`] and its unit is at [`R_UNIT`], as the full card's.
const M_LABEL: u32 = 16;

/// Everything of the card but the graph's bars, from `snap` and the A/B
/// lines `ab`; the graph's rows have what is behind the bars.
fn draw_card(c: &mut Canvas, sh: &Shape, snap: &Snap, ab: &[Line]) {
    let l = &sh.layout;
    let t = l.scale;
    let g = |f: F| snap[f as usize];
    let known = g(F::Ms) > 0.0;
    let hc = if known {
        health(g(F::Fps))
    } else {
        colour::LABEL
    };
    draw_frame(c, sh, Some(hc));
    for (item, y) in l.rows() {
        match item {
            Headline => {
                let fps = if known {
                    format!("{:.1}", g(F::Fps))
                } else {
                    "--".to_string()
                };
                // Room for "999.9" before the figures beside it.
                let fps = clip(&fps, 5);
                let end = c.text(i64::from(l.left()), i64::from(y), fps, 2 * t, hc);
                // The unit sits on the number's baseline.
                c.text(
                    end + i64::from(3 * t),
                    i64::from(y + 7 * t),
                    "FPS",
                    t,
                    colour::LABEL,
                );
                let ms = if known {
                    format!("{:.1}", g(F::Ms))
                } else {
                    "--".into()
                };
                let low = if g(F::P99Ms) > 0.0 {
                    format!("{:.1}", 1000.0 / g(F::P99Ms))
                } else {
                    "--".into()
                };
                put(c, l, y, R_LABEL, "MS/F", colour::LABEL);
                put_num(c, l, y, R_END, &ms, colour::VALUE);
                put(c, l, y, R_UNIT, "MS", colour::LABEL);
                put(c, l, y + 8 * t, R_LABEL, "1% LOW", colour::LABEL);
                put_num(c, l, y + 8 * t, R_END, &low, colour::VALUE);
            }
            Peak => pair(
                c,
                l,
                y,
                ("P99", &format!("{:.1}", g(F::P99Ms)), "MS"),
                Some(("MAX", &format!("{:.1}", g(F::MaxMs)), "MS")),
                colour::VALUE,
            ),
            Hitch => {
                // Frames over 50 ms and over 100 ms among those of the last
                // 10 s: amber and coral when there are any.
                let (slow, spike) = (g(F::Hitch50), g(F::Hitch100));
                let tone = |n: f64, hot: Px| if n > 0.0 { hot } else { colour::VALUE };
                put(c, l, y, 0, "HITCH", colour::LABEL);
                put(c, l, y, 6, ">50MS", colour::LABEL);
                put_num(
                    c,
                    l,
                    y,
                    14,
                    &format!("{slow:.0}"),
                    tone(slow, colour::AMBER),
                );
                put(c, l, y, R_LABEL, ">100MS", colour::LABEL);
                put_num(
                    c,
                    l,
                    y,
                    R_END,
                    &format!("{spike:.0}"),
                    tone(spike, colour::CORAL),
                );
            }
            Rule => c.rect(
                i64::from(l.left()),
                i64::from(y),
                INNER_D * t,
                1,
                colour::RULE,
            ),
            GraphHead => {
                put(c, l, y, 0, "FRAME TIME", colour::LABEL);
                let scale = format!("0-{} MS", stats::ms_label(g(F::GraphMaxUs)));
                put_num(c, l, y, stats::COLS, &scale, colour::LABEL);
            }
            Graph => draw_graph_back(c, sh, y, g(F::GraphMaxUs) as u32),
            Badges => {
                // The console and ray tracing, as chips.
                let (y, gap) = (i64::from(y), i64::from(3 * t));
                let console = if g(F::SeriesS) > 0.5 {
                    "SERIES S"
                } else {
                    "SERIES X"
                };
                let x = chip(c, i64::from(l.left()), y, console, t, colour::SKY) + gap;
                let (rt, tone) = if g(F::RtOn) > 0.5 {
                    ("RT ON", colour::GOOD)
                } else {
                    ("RT OFF", colour::LABEL)
                };
                chip(c, x, y, rt, t, tone);
            }
            Res => {
                let (text, tone) = res_text(snap);
                put(c, l, y, 0, "RES", colour::LABEL);
                // The medium card's size does not change, so the pipelines
                // compiling take the right end of this row while there are
                // any (`PIPES 3`), and the size text gives way to them.
                let pipes = if l.level == 2 {
                    pipes_count(g(F::PipesBusy)).map(|n| n.to_string())
                } else {
                    None
                };
                match pipes {
                    Some(num) => {
                        let start = stats::COLS - PIPES_LABEL_CELLS - num.len() as u32;
                        put(c, l, y, L_TEXT, clip(&text, start - 1 - L_TEXT), tone);
                        put(c, l, y, start, "PIPES", colour::LABEL);
                        put_num(c, l, y, stats::COLS, &num, colour::AMBER);
                    }
                    None => put(c, l, y, L_TEXT, &text, tone),
                }
            }
            Section(n) => {
                let name = SECTIONS[usize::from(n).min(SECTIONS.len() - 1)];
                let (y, tone) = (y + 2 * t, mix(colour::SKY, colour::CARD, 150));
                let end = c.text(i64::from(l.left()), i64::from(y), name, t, tone);
                // A rule runs on from the name to the card's text edge.
                let from = end + i64::from(4 * t);
                let right = i64::from(l.left() + INNER_D * t);
                if right > from {
                    c.rect(
                        from,
                        i64::from(y + 3 * t),
                        (right - from) as u32,
                        1,
                        colour::RULE,
                    );
                }
            }
            Gpu => pair(
                c,
                l,
                y,
                ("GPU", &format!("{:.0}%", g(F::GpuBusy)), "BUSY"),
                Some(("WAIT", &format!("{:.1}", g(F::WaitMs)), "MS")),
                colour::VALUE,
            ),
            Cpu => pair(
                c,
                l,
                y,
                ("CPU", &format!("{:.1}", g(F::Cores)), "CORES"),
                Some(("PREP", &format!("{:.1}", g(F::PrepMs)), "MS")),
                colour::VALUE,
            ),
            Queue => {
                // Of each frame, the time the card had work of ours queued,
                // and the time it had none (the CPU's or the title's wait).
                let busy = (g(F::GpuBusy) / 100.0).clamp(0.0, 1.0);
                let queued = g(F::Ms).max(0.0) * busy;
                let idle = g(F::Ms).max(0.0) - queued;
                let tone = if known && idle >= 0.5 * g(F::Ms) {
                    colour::AMBER
                } else {
                    colour::VALUE
                };
                put(c, l, y, 0, "QUEUED", colour::LABEL);
                put_num(c, l, y, 11, &format!("{queued:.1}"), colour::VALUE);
                put(c, l, y, 12, "MS", colour::LABEL);
                put(c, l, y, R_LABEL, "IDLE", colour::LABEL);
                put_num(c, l, y, R_END, &format!("{idle:.1}"), tone);
                put(c, l, y, R_UNIT, "MS", colour::LABEL);
            }
            Work => pair(
                c,
                l,
                y,
                ("DRAWS", &format!("{:.0}", g(F::Draws)), "/F"),
                Some(("DISP", &format!("{:.0}", g(F::Dispatches)), "/F")),
                colour::VALUE,
            ),
            Pipes => {
                let busy = g(F::PipesBusy);
                let tone = if busy > 0.5 {
                    colour::AMBER
                } else {
                    colour::VALUE
                };
                pair(
                    c,
                    l,
                    y,
                    ("PIPES", &format!("{busy:.0}"), "COMP"),
                    Some(("BUILT", &format!("{:.0}", g(F::PipesBuilt)), "")),
                    tone,
                );
            }
            Io => {
                put(c, l, y, 0, "IO", colour::LABEL);
                put_num(
                    c,
                    l,
                    y,
                    L_END,
                    &format!("{:.1}", g(F::IoMbs)),
                    colour::VALUE,
                );
                put(c, l, y, L_UNIT, "MB/S", colour::LABEL);
                put(c, l, y, R_LABEL, "TEX", colour::LABEL);
                put_num(c, l, y, 26, &format!("{:.1}", g(F::TexMbs)), colour::VALUE);
                put(c, l, y, 27, "MB/S", colour::LABEL);
            }
            Mem => pair(
                c,
                l,
                y,
                ("RAM", &stats::gb(g(F::RamMb)), "GB"),
                Some(("COMMIT", &stats::gb(g(F::CommitMb)), "GB")),
                colour::VALUE,
            ),
            Free => pair(
                c,
                l,
                y,
                ("FREE", &stats::gb(g(F::FreeMb)), "GB"),
                Some(("SHARED", &stats::gb(g(F::SharedMb)), "GB")),
                free_tone(g(F::FreeMb)),
            ),
            Vram => {
                let full = vram_full(snap);
                let tone = vram_tone(full);
                let used = format!(
                    "{}/{}",
                    stats::gb(g(F::VramUsedMb)),
                    stats::gb(g(F::VramBudgetMb))
                );
                put(c, l, y, 0, "VRAM", colour::LABEL);
                put(c, l, y, L_TEXT, &used, tone);
                put(
                    c,
                    l,
                    y,
                    L_TEXT + used.chars().count() as u32 + 1,
                    "GB",
                    colour::LABEL,
                );
                // How full it is, as a bar over the right group's columns.
                let x = cell_x(l, R_LABEL);
                let w = ((stats::COLS - R_LABEL) * CELL_D - 1) * t;
                let fill = (full * f64::from(w)).round() as u32;
                let bar = if tone == colour::VALUE {
                    colour::SKY
                } else {
                    tone
                };
                c.rect(x, i64::from(y + 2 * t), w, 3 * t, colour::RULE);
                c.rect(x, i64::from(y + 2 * t), fill, 3 * t, bar);
            }
            MedGpu => {
                put(c, l, y, 0, "GPU", colour::LABEL);
                put_num(c, l, y, 8, &format!("{:.0}%", g(F::GpuBusy)), colour::VALUE);
                put(c, l, y, 9, "BUSY", colour::LABEL);
                let used = format!(
                    "{}/{}",
                    stats::gb(g(F::VramUsedMb)),
                    stats::gb(g(F::VramBudgetMb))
                );
                put(c, l, y, M_LABEL, "VRAM", colour::LABEL);
                put_num(c, l, y, R_END, &used, vram_tone(vram_full(snap)));
                put(c, l, y, R_UNIT, "GB", colour::LABEL);
            }
            MedCpu => {
                put(c, l, y, 0, "CPU", colour::LABEL);
                put_num(c, l, y, 8, &format!("{:.1}", g(F::Cores)), colour::VALUE);
                put(c, l, y, 9, "CORES", colour::LABEL);
                put(c, l, y, M_LABEL, "RAM", colour::LABEL);
                put_num(c, l, y, R_END, &stats::gb(g(F::RamMb)), colour::VALUE);
                put(c, l, y, R_UNIT, "GB", colour::LABEL);
            }
            Ab(n) => {
                if let Some(line) = ab.get(usize::from(n)) {
                    let tone = match line.tone {
                        Tone::On => colour::GOOD,
                        Tone::Off => colour::AMBER,
                        Tone::Dim => colour::LABEL,
                    };
                    put(c, l, y, 0, &line.text, tone);
                }
            }
            Hint => {
                if let Some((rec, segs, secs, wps)) = crate::bench::record_status() {
                    if rec {
                        put(
                            c,
                            l,
                            y,
                            0,
                            &format!("F9 STOP  REC {secs}S {wps}WP"),
                            colour::CORAL,
                        );
                    } else if segs > 0 {
                        put(
                            c,
                            l,
                            y,
                            0,
                            &format!("F9 REC  {segs} SEG SAVED"),
                            colour::GOOD,
                        );
                    } else {
                        put(c, l, y, 0, "F9 REC ROUTE  F8 HIDE", colour::SKY);
                    }
                } else {
                    put(c, l, y, 0, "F8 HIDE  SHIFT+F8 DETAIL", colour::HINT);
                }
            }
        }
    }
}

/// What is behind the graph's bars: the baseline, and the guides at 60 and
/// 30 fps where the scale (`max_us`) reaches them, as dashes.
fn draw_graph_back(c: &mut Canvas, sh: &Shape, y: u32, max_us: u32) {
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
fn draw_bars(out: &mut [u8], sh: &Shape, g: Rect, heights: &[u16], class: &[u8]) {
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

/// Where the card is in the frame and how its bytes are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    /// The card's top left corner in the frame, pixels.
    pub(crate) x: u32,
    pub(crate) y: u32,
    /// The card's size, pixels.
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Bytes a row of the card takes (a multiple of 256), and the whole card.
    pub(crate) pitch: usize,
    pub(crate) size: usize,
    /// The rounded corners: see [`corner_insets`].
    pub(crate) inset: [u8; 8],
}

/// A frame's card as [`Overlay::place`] made it: where it goes, and when the
/// work began and how long its text took so far.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub(crate) placed: Placed,
    began: Instant,
    text_ns: u64,
}

/// The overlay's state: kept by the presenter, used by the thread that
/// presents, so nothing here is locked.
#[derive(Default)]
pub(crate) struct Overlay {
    shape: Option<Shape>,
    /// The numbers the card shows and the A/B lines, and the snapshot they
    /// are of.
    snap: Snap,
    ab: Vec<Line>,
    built: Option<u32>,
    /// Moves on with every new snapshot and every new shape: a buffer that
    /// holds this version has the card's static part.
    version: u32,
    /// The card's static part drawn once for a version (`static_ver`), that
    /// each buffer takes by copying: drawn again for each buffer in rotation
    /// it would cost five times a copy.
    static_px: Vec<u8>,
    static_ver: Option<u32>,
    max_us: u32,
    /// The graph's scratch: the lengths, and each column's bar.
    lengths: Vec<u32>,
    heights: Vec<u16>,
    class: Vec<u8>,
    last: Option<Instant>,
    /// `stats::shown_generation` as of the last frame noted.
    shown: u32,
}

impl Overlay {
    /// Notes this frame's length: from the one before, into the ring. Called
    /// at every present while the stats are on, drawn or not (a diagnostics
    /// A/B has phases without the overlay, and the sampler's numbers must
    /// not stop in them). `shown` is `stats::shown_generation`: when the
    /// overlay has been shown again after being hidden (F8) the time since
    /// the frame before is not a frame, and the frames before the hiding are
    /// not shown.
    pub(crate) fn note(&mut self, source: &Source, shown: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let now = Instant::now();
        if self.shown != shown {
            self.shown = shown;
            self.last = None;
            source.fresh_from.store(source.ring.count(), Relaxed);
        }
        if let Some(last) = self.last.replace(now) {
            source.ring.push(
                now.duration_since(last)
                    .as_micros()
                    .min(u128::from(u32::MAX)) as u32,
            );
        }
    }

    /// What a buffer must hold to need no more than the graph's rows written:
    /// see [`Overlay::fill`].
    pub(crate) fn version(&self) -> u32 {
        self.version
    }

    /// Makes this frame's card: its shape and place in a frame of `width` by
    /// `height` pixels, and the numbers again for a new snapshot. Writes
    /// nothing into a buffer: [`Overlay::fill`] does that, into
    /// `Frame::placed::size` bytes. None if `level` is 0 (hidden) or the card
    /// does not fit the frame.
    pub(crate) fn place(
        &mut self,
        source: &Source,
        config: &Config,
        level: u8,
        (width, height): (u32, u32),
    ) -> Option<Frame> {
        let began = Instant::now();
        if level == 0 {
            return None;
        }
        let level = level.min(3);
        let scale = Layout::scale_for(config, height).clamp(1, 8);
        // The numbers, again for a new snapshot: before the shape, as the
        // pill's width follows the pipelines compiling.
        let mut text_ns = 0u64;
        let generation = source.snap.generation();
        if self.built != Some(generation) {
            let text_began = Instant::now();
            self.snap = source.snap.load();
            stats::ab_text(stats::ab_slot(config.ab), &mut self.ab);
            self.max_us = self.snap[F::GraphMaxUs as usize] as u32;
            self.built = Some(generation);
            self.version = self.version.wrapping_add(1);
            text_ns += text_began.elapsed().as_nanos() as u64;
        }
        let pipes = if level == 1 {
            pipes_digits(self.snap[F::PipesBusy as usize])
        } else {
            0
        };
        if self
            .shape
            .as_ref()
            .is_none_or(|s| s.key != (level, scale, config.ab, pipes))
        {
            let shape = Shape::new(level, scale, config.ab, pipes);
            self.static_px.clear();
            self.static_px.resize(shape.size(), 0);
            self.static_ver = None;
            self.lengths.resize(SAMPLES, 0);
            self.heights.resize(SAMPLES, 0);
            self.class.resize(SAMPLES, NORMAL);
            self.version = self.version.wrapping_add(1);
            self.shape = Some(shape);
        }
        let shape = self.shape.as_ref()?;
        let (x, y) = shape.layout.origin(config.corner, width, height)?;
        Some(Frame {
            placed: Placed {
                x,
                y,
                width: shape.layout.width(),
                height: shape.layout.height(),
                pitch: shape.pitch,
                size: shape.size(),
                inset: shape.insets,
            },
            began,
            text_ns,
        })
    }

    /// Writes the card `place` made into `out` (at least `Placed::size`
    /// bytes; none are written if it is shorter): the graph's rows, every
    /// frame; the rest too unless the bytes already hold this version
    /// (`held`: the [`Overlay::version`] a buffer was last written as, None
    /// if it is new). Returns the nanoseconds the text took here.
    pub(crate) fn fill(&mut self, source: &Source, out: &mut [u8], held: Option<u32>) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        let Self {
            shape,
            snap,
            ab,
            version,
            static_px,
            static_ver,
            max_us,
            lengths,
            heights,
            class,
            ..
        } = self;
        let Some(shape) = shape.as_ref() else {
            return 0;
        };
        let size = shape.size();
        if out.len() < size || static_px.len() < size {
            return 0;
        }
        let mut text_ns = 0u64;
        let whole = held != Some(*version);
        if whole {
            let text_began = Instant::now();
            // Drawn once for this version, copied into each buffer.
            if *static_ver != Some(*version) {
                let mut canvas = Canvas {
                    px: &mut static_px[..size],
                    pitch: shape.pitch,
                    w: shape.layout.width(),
                    h: shape.layout.height(),
                };
                if shape.layout.pill() {
                    draw_pill(&mut canvas, shape, snap);
                } else {
                    draw_card(&mut canvas, shape, snap, ab);
                }
                *static_ver = Some(*version);
            }
            out[..size].copy_from_slice(&static_px[..size]);
            text_ns += text_began.elapsed().as_nanos() as u64;
            source.overlay_text_writes.fetch_add(1, Relaxed);
        }
        if let Some(g) = shape.layout.graph() {
            if !whole {
                let (from, to) = (
                    g.y as usize * shape.pitch,
                    (g.y + g.h) as usize * shape.pitch,
                );
                out[from..to].copy_from_slice(&static_px[from..to]);
            }
            let n = source
                .ring
                .last_since(&mut lengths[..], source.fresh_from.load(Relaxed));
            bars(&lengths[..n], *max_us, g.h - 1, heights, class);
            draw_bars(&mut out[..size], shape, g, heights, class);
        }
        text_ns
    }

    /// Adds a drawn frame to the overlay's counters: its time since `place`
    /// began, and its text's time (`place`'s and `fill`'s).
    pub(crate) fn count(source: &Source, frame: &Frame, fill_text_ns: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        source
            .overlay_ns
            .fetch_add(frame.began.elapsed().as_nanos() as u64, Relaxed);
        source
            .overlay_text_ns
            .fetch_add(frame.text_ns + fill_text_ns, Relaxed);
        source.overlay_frames.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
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
                        assert!(end + 1 <= h, "{item:?}");
                        assert!(end + PAD_Y_D * scale + 1 <= h);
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
        assert!(SAMPLES <= stats::RING - 16);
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
    #[cfg(feature = "vk")]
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
        drop(c);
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
        drop(c);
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
        drop(c);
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
    #[cfg(feature = "vk")]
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
    #[cfg(feature = "vk")]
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
    #[cfg(feature = "vk")]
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
                rgb[from..from + (*cw * 3) as usize]
                    .copy_from_slice(&img[to..to + (*cw * 3) as usize]);
            }
            x0 += cw + gap;
        }
        std::fs::write(dir.join("preview_medium_vs_full_2x.png"), png(w, h, &rgb)).unwrap();
    }
}
