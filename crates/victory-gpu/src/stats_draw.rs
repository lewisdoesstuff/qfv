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

// `COMPILING SHADERS n/m` while the overlay is hidden.
pub(crate) mod banner;

use crate::fpsbox::{DOT, glyph};
use crate::stats::{self, F, Line, Snap, Source, Tone};

mod canvas;
mod card;
mod graph;
mod layout;
mod overlay;
mod text;

use canvas::*;
use card::*;
pub(crate) use graph::*;
pub(crate) use layout::*;
pub(crate) use overlay::*;
use text::*;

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

    pub(crate) fn toml_key(self) -> &'static str {
        match self {
            Corner::TopLeft => "tl",
            Corner::TopRight => "tr",
            Corner::BottomLeft => "bl",
            Corner::BottomRight => "br",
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

use Item::*;

#[cfg(test)]
mod tests;
