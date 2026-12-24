//! What the card is made of and where each thing goes, in dots and pixels.

use super::*;

// ---- geometry

/// Dots a character takes across: five of glyph and one between.
pub(super) const CELL_D: u32 = 6;
/// Dots across the card's text: [`stats::COLS`] characters.
pub(super) const INNER_D: u32 = stats::COLS * CELL_D - 1;
/// Frames the graph shows: a bar a frame, a bar `scale` pixels wide, across
/// the text's width.
pub(crate) const SAMPLES: usize = INNER_D as usize;
/// Dots of padding at the card's sides, and above and below its content.
pub(super) const PAD_X_D: u32 = 4;
pub(super) const PAD_Y_D: u32 = 3;
/// Dots the graph is high.
pub(super) const GRAPH_D: u32 = 18;
/// Characters across the pill's text: the frame rate and its unit, a gap with
/// the rule in it, the frame time and its unit.
pub(super) const PILL_CELLS: u32 = 21;
/// Dots across the pill: its status dot, a gap, and the text.
pub(super) const PILL_INNER_D: u32 = 5 + 3 + PILL_CELLS * CELL_D - 1;
/// Characters the pipelines compiling take after the pill's text while there
/// are any: a gap, `PIPES ` and the count's digits (`Layout::pipes`).
pub(super) const PIPES_GAP_CELLS: u32 = 1;
pub(super) const PIPES_LABEL_CELLS: u32 = 6;

/// The pipeline pool's busy count (`F::PipesBusy`) as the pill and the medium
/// card show it: whole, at most 999, and none while nothing is compiling
/// (the full card's `Pipes` row uses the same `> 0.5` test).
pub(super) fn pipes_count(busy: f64) -> Option<u32> {
    (busy > 0.5).then(|| (busy.round().max(1.0) as u32).min(999))
}

/// Digits of [`pipes_count`]: 0 when it is not shown.
pub(super) fn pipes_digits(busy: f64) -> u8 {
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
pub(super) enum Item {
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

/// The names of the full card's groups.
pub(super) const SECTIONS: [&str; 3] = ["GPU / TIMING", "WORKLOAD", "MEMORY"];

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
pub(super) const CHIP_D: u32 = 9;

/// Pixels an item is high, and the space under it, for dots of `t` pixels.
pub(super) fn item_h(item: Item, t: u32) -> u32 {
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

pub(super) fn item_after(item: Item, t: u32) -> u32 {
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

    /// The layout at `level` and `scale`, with the two lines of an A/B run's status if `ab`.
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
    pub(super) fn pill(&self) -> bool {
        self.level == 1
    }

    pub(super) fn items(&self) -> &'static [Item] {
        match (self.level, self.ab) {
            (2, false) => MEDIUM,
            (2, true) => MEDIUM_AB,
            (_, false) => FULL,
            (_, true) => FULL_AB,
        }
    }

    /// Pixels the accent bar across the top is high.
    pub(super) fn accent(&self) -> u32 {
        self.scale.max(2)
    }

    /// Pixels the border is thick.
    pub(super) const BORDER: u32 = 1;

    /// The pixel column the content begins at.
    pub(super) fn left(&self) -> u32 {
        Self::BORDER + PAD_X_D * self.scale
    }

    /// The pixel row of the first item.
    pub(super) fn top(&self) -> u32 {
        if self.pill() {
            Self::BORDER + PAD_Y_D * self.scale
        } else {
            Self::BORDER + self.accent() + PAD_Y_D * self.scale
        }
    }

    /// Each item and the pixel row it begins at.
    pub(super) fn rows(&self) -> impl Iterator<Item = (Item, u32)> + '_ {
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
