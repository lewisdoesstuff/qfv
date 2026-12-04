//! The stats overlay (`VICTORY_STATS`) drawn onto the back buffer: a box of
//! text and a graph of the last frames' lengths, in the same place and the
//! same way as the frame-rate box (`fpsbox`): drawn on the CPU into a buffer,
//! copied onto the swap chain's back buffer after the title's frame, before
//! it is presented. The title's frame is not touched.
//!
//! Why this and not a pass of our own or Dear ImGui: the box is about
//! 220 by 100 dots; a copy of it costs the card microseconds and needs no
//! pipeline, shader, descriptor or state of the back buffer beyond the one
//! the frame-rate box already uses. See `D:\src\victory-notes\stats-overlay.md`.
//!
//! The cost is held down by splitting the box. The text (changes four times
//! a second) is drawn when a buffer is first used for a new snapshot of the
//! numbers (`stats`); the graph rows (change with every frame) are written
//! every frame. A ring of buffers is kept, each one reused when the present
//! that last read it has finished, so no frame writes what a flight in the
//! air reads and nothing waits. Nothing is made or locked after the first
//! few frames: the scratch vectors and the buffers are kept.

use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::stats::{self, COLS, Line, Snap, Source};

/// Dots of padding round the box.
pub(crate) const PAD: u32 = 2;
/// Dots a line of text takes: seven of glyph and two between lines.
pub(crate) const LINE: u32 = 9;
/// Dots the graph is high.
pub(crate) const GRAPH_H: u32 = 24;
/// The box's width in dots: the text columns and the padding.
pub(crate) const WIDTH_D: u32 = 2 * PAD + COLS * 6 - 1;
/// Frames the graph shows: a dot a frame, across the text's width.
pub(crate) const SAMPLES: usize = (COLS * 6 - 1) as usize;
/// Buffers kept at most; a frame finding all in flight draws nothing.
const MOST_SLOTS: usize = 16;

/// Palette indices (the text ones are `stats`'s).
const BG: u8 = 0;
const GREEN: u8 = 4;
const GRID: u8 = 7;
const COLOURS: [(f32, f32, f32); 8] = [
    (0.03, 0.03, 0.03),
    (1.0, 0.92, 0.16),
    (0.92, 0.92, 0.92),
    (0.55, 0.58, 0.62),
    (0.25, 0.85, 0.45),
    (1.0, 0.70, 0.12),
    (1.0, 0.27, 0.22),
    (0.42, 0.46, 0.52),
];

/// Where in the frame the box goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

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
}

/// What the switches say.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub(crate) level: u8,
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
            level: stats::level(),
            scale: std::env::var("VICTORY_STATS_SCALE")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map(|s| s.clamp(1, 8)),
            corner: Corner::parse(std::env::var("VICTORY_STATS_CORNER").ok().as_deref()),
            ab: stats::ab_enabled(),
        })
    }
}

/// Whether the overlay is on (and so the small frame-rate box is not drawn).
/// On unless `VICTORY_STATS=0`. In a diagnostics build
/// `VICTORY_AB=<s>,VICTORY_STATS` flips it in a run (the off phases draw
/// the small frame-rate box), to measure what the overlay costs
/// by the frame times of the same scene.
pub(crate) fn enabled() -> bool {
    if let Some(on) = crate::ab::pick("VICTORY_STATS") {
        return on && stats::level() > 0;
    }
    stats::level() > 0
}

/// The box's size and where things are in it: in dots (one is `scale`
/// pixels) and, where the name says so, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) scale: u32,
    pub(crate) lines: u32,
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
            lines: stats::line_count(level, ab),
        }
    }

    /// Pixels a dot is for a frame this high (a third of a hundred of it,
    /// as the frame-rate box, but at most 4).
    pub(crate) fn scale_for(config: &Config, frame_height: u32) -> u32 {
        config
            .scale
            .unwrap_or_else(|| (frame_height / 360).clamp(2, 4))
    }

    /// The dot row the graph's part of the box begins at: below the text.
    pub(crate) fn text_rows_d(&self) -> u32 {
        PAD + self.lines * LINE
    }

    pub(crate) fn height_d(&self) -> u32 {
        self.text_rows_d() + GRAPH_H + PAD
    }

    /// The box's size in pixels.
    pub(crate) fn width(&self) -> u32 {
        WIDTH_D * self.scale
    }

    pub(crate) fn height(&self) -> u32 {
        self.height_d() * self.scale
    }

    /// The pixel row the graph begins at, and its height.
    pub(crate) fn graph_top(&self) -> u32 {
        self.text_rows_d() * self.scale
    }

    pub(crate) fn graph_h(&self) -> u32 {
        GRAPH_H * self.scale
    }

    /// Where line `i` of text begins, in dots.
    pub(crate) fn line_at(&self, i: u32) -> (u32, u32) {
        (PAD, PAD + i * LINE)
    }

    /// Pixels between the box and the frame's edge.
    pub(crate) fn margin(&self) -> u32 {
        4 * self.scale
    }

    /// Where the box's top left pixel goes in a frame of this size, or
    /// none if the box and its margins do not fit.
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

/// The colours of a swap chain format, as bytes of its pixels.
struct Palette {
    px: [[u8; 8]; 8],
}

impl Palette {
    fn new(format: DXGI_FORMAT, bpp: usize) -> Palette {
        let mut px = [[0u8; 8]; 8];
        for (p, c) in px.iter_mut().zip(COLOURS) {
            crate::fpsbox::pixel_rgb(format, c, &mut p[..bpp]);
        }
        Palette { px }
    }
}

/// Everything that depends on the frame's format and size and the level:
/// computed once, kept.
struct Shape {
    key: (u8, u32, i32),
    layout: Layout,
    pal: Palette,
    bpp: usize,
    pitch: usize,
    /// A row of the box's background, and one with the graph's middle line.
    bg_row: Vec<u8>,
    grid_row: Vec<u8>,
}

impl Shape {
    #[cfg(test)]
    fn new(level: u8, scale: u32, format: DXGI_FORMAT, bpp: usize) -> Shape {
        Shape::with_ab(level, false, scale, format, bpp)
    }

    fn with_ab(level: u8, ab: bool, scale: u32, format: DXGI_FORMAT, bpp: usize) -> Shape {
        let layout = Layout::with_ab(level, scale, ab);
        let pal = Palette::new(format, bpp);
        let row_bytes = layout.width() as usize * bpp;
        let mut bg_row = Vec::with_capacity(row_bytes);
        for _ in 0..layout.width() {
            bg_row.extend_from_slice(&pal.px[BG as usize][..bpp]);
        }
        let mut grid_row = bg_row.clone();
        let (from, to) = (PAD * layout.scale, (PAD + SAMPLES as u32) * layout.scale);
        for x in from..to {
            grid_row[x as usize * bpp..][..bpp].copy_from_slice(&pal.px[GRID as usize][..bpp]);
        }
        Shape {
            key: (level | if ab { 0x80 } else { 0 }, layout.scale, format.0),
            layout,
            bpp,
            pitch: row_bytes.next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize),
            pal,
            bg_row,
            grid_row,
        }
    }

    /// Bytes a buffer for the box holds.
    fn size(&self) -> u64 {
        (self.pitch * self.layout.height() as usize) as u64
    }
}

/// Dots of `text` into `ink` (a palette index a dot, `WIDTH_D` wide) at
/// dot (`x`, `y`).
pub(crate) fn put_text(ink: &mut [u8], x: u32, y: u32, text: &str, colour: u8) {
    for (i, c) in text.chars().enumerate() {
        for (row, bits) in crate::fpsbox::glyph(c).into_iter().enumerate() {
            for column in 0..5u32 {
                if bits >> (4 - column) & 1 != 0 {
                    let at = (y as usize + row) * WIDTH_D as usize
                        + (x + i as u32 * 6 + column) as usize;
                    ink[at] = colour;
                }
            }
        }
    }
}

/// The bars for `lengths` (microseconds, oldest first; the newest at the
/// right edge): each one's height in pixels of a graph `graph_h` high
/// whose top is `max_us`, and its colour: green, amber from a quarter more
/// than the usual frame, red from twice it. Columns left of the first
/// frame are 0. Returns the tallest bar.
pub(crate) fn bars(
    lengths: &[u32],
    max_us: u32,
    usual_us: f64,
    graph_h: u32,
    heights: &mut [u16],
    colours: &mut [u8],
) -> u32 {
    let columns = heights.len();
    let first = columns - lengths.len().min(columns);
    heights[..first].fill(0);
    colours[..first].fill(GREEN);
    let max_us = f64::from(if max_us == 0 { 100_000 } else { max_us });
    let mut tallest = 0;
    for (i, &us) in lengths[lengths.len() - (columns - first)..]
        .iter()
        .enumerate()
    {
        let h = if us == 0 {
            0
        } else {
            (f64::from(us) * f64::from(graph_h) / max_us)
                .round()
                .clamp(1.0, f64::from(graph_h)) as u32
        };
        heights[first + i] = h as u16;
        tallest = tallest.max(h);
        colours[first + i] = if usual_us <= 0.0 || f64::from(us) <= usual_us * 1.25 {
            GREEN
        } else if f64::from(us) <= usual_us * 2.0 {
            stats::AMBER
        } else {
            stats::RED
        };
    }
    tallest
}

/// The static part of the box, from `ink`: the text rows (each dot a block
/// of `scale` pixels square) and the rows under the graph.
fn write_static<const BPP: usize>(sh: &Shape, ink: &[u8], out: &mut [u8]) {
    let l = &sh.layout;
    let scale = l.scale as usize;
    let row_bytes = l.width() as usize * BPP;
    let pal: [[u8; BPP]; 8] = std::array::from_fn(|i| sh.pal.px[i][..BPP].try_into().unwrap());
    for r in 0..l.text_rows_d() as usize {
        let row0 = r * scale;
        let row = &mut out[row0 * sh.pitch..][..row_bytes];
        for (x, &c) in ink[r * WIDTH_D as usize..][..WIDTH_D as usize]
            .iter()
            .enumerate()
        {
            let px = &pal[c as usize];
            for k in 0..scale {
                row[(x * scale + k) * BPP..][..BPP].copy_from_slice(px);
            }
        }
        for k in 1..scale {
            out.copy_within(
                row0 * sh.pitch..row0 * sh.pitch + row_bytes,
                (row0 + k) * sh.pitch,
            );
        }
    }
    for y in l.graph_top() as usize..l.height() as usize {
        out[y * sh.pitch..][..row_bytes].copy_from_slice(&sh.bg_row);
    }
}

/// The 33.3 ms target, microseconds.
pub(crate) const TARGET_US: u32 = 33_333;

/// How many pixels up from the graph's bottom its line goes: the 33.3 ms
/// target where the scale (`max_us`) covers it, else the middle.
pub(crate) fn line_from_bottom(max_us: u32, graph_h: u32) -> u32 {
    if max_us >= 33_300 {
        (f64::from(TARGET_US) * f64::from(graph_h) / f64::from(max_us))
            .round()
            .clamp(1.0, f64::from(graph_h)) as u32
    } else {
        graph_h - graph_h / 2
    }
}

/// The graph's rows, written every frame: from the bottom, a bar a
/// column up to its height, the line (`line_from_bottom` pixels up) behind
/// them.
fn write_graph<const BPP: usize>(
    sh: &Shape,
    heights: &[u16],
    colours: &[u8],
    tallest: u32,
    line: u32,
    out: &mut [u8],
) {
    let l = &sh.layout;
    let scale = l.scale as usize;
    let row_bytes = l.width() as usize * BPP;
    let rows = l.graph_h() as usize;
    let top = l.graph_top() as usize;
    let x0 = PAD as usize * scale;
    let pal: [[u8; BPP]; 8] = std::array::from_fn(|i| sh.pal.px[i][..BPP].try_into().unwrap());
    for y in 0..rows {
        let from_bottom = (rows - y) as u32;
        let row = &mut out[(top + y) * sh.pitch..][..row_bytes];
        row.copy_from_slice(if from_bottom == line {
            &sh.grid_row
        } else {
            &sh.bg_row
        });
        if from_bottom > tallest {
            continue;
        }
        for (c, (&h, &colour)) in heights.iter().zip(colours).enumerate() {
            if u32::from(h) >= from_bottom {
                let px = &pal[colour as usize];
                let at = (x0 + c * scale) * BPP;
                for k in 0..scale {
                    row[at + k * BPP..][..BPP].copy_from_slice(px);
                }
            }
        }
    }
}

/// Where the box is in the frame and how its bytes are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    /// The box's top left corner in the frame, pixels.
    pub(crate) x: u32,
    pub(crate) y: u32,
    /// The box's size, pixels.
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Bytes a row of the box takes (a multiple of 256), and the whole box.
    pub(crate) pitch: usize,
    pub(crate) size: usize,
}

/// A frame's box as [`Overlay::place`] made it: where it goes, and when the
/// work began and how long its text took so far.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub(crate) placed: Placed,
    began: Instant,
    text_ns: u64,
}

/// A buffer the card copies the box from.
struct Slot {
    buffer: ID3D12Resource,
    data: *mut u8,
    size: usize,
    /// The submission this was last copied in (0: none, or waited for);
    /// the buffer is written again once that one has finished.
    flown: u64,
    /// The snapshot (`SnapCell::generation`) whose text it holds.
    generation: Option<u32>,
}

// SAFETY: a free-threaded D3D12 buffer and the pointer to its mapping, used
// by the one thread that presents.
unsafe impl Send for Slot {}

/// The overlay's state: kept by the presenter, used by the thread that
/// presents, so nothing here is locked.
#[derive(Default)]
pub(crate) struct Overlay {
    slots: Vec<Slot>,
    /// Buffers of another shape, let go once they have been read.
    stale: Vec<Slot>,
    shape: Option<Shape>,
    /// The text: its lines, its dots, and what it was made from.
    lines: Vec<Line>,
    ink: Vec<u8>,
    built: Option<u32>,
    usual_us: f64,
    max_us: u32,
    /// The graph's scratch: the lengths, and each column's bar.
    lengths: Vec<u32>,
    heights: Vec<u16>,
    colours: Vec<u8>,
    last: Option<Instant>,
    /// The box's static part drawn once for a snapshot (`static_built`),
    /// that each buffer takes by copying: the text is made again for each
    /// buffer in rotation, and a copy costs a fifth of drawing it.
    static_px: Vec<u8>,
    static_built: Option<u32>,
}

impl Overlay {
    /// Notes this frame's length: from the one before, into the ring. Called
    /// at every present while the stats are on, drawn or not (a diagnostics
    /// A/B has phases without the overlay, and the sampler's numbers must
    /// not stop in them).
    pub(crate) fn note(&mut self, source: &Source) {
        let now = Instant::now();
        if let Some(last) = self.last.replace(now) {
            source.ring.push(
                now.duration_since(last)
                    .as_micros()
                    .min(u128::from(u32::MAX)) as u32,
            );
        }
    }

    /// Makes this frame's box: its shape and place in the frame, and the
    /// text again for a new snapshot of the numbers. Drops the stale buffers
    /// no flight reads (`finished`: the last submission the card finished;
    /// `u64::MAX` when nothing is in the air). Writes nothing into a buffer:
    /// [`Overlay::fill`] does that, into `Frame::placed::size` bytes. None if
    /// the format is not ours or the box does not fit the frame.
    pub(crate) fn place(
        &mut self,
        source: &Source,
        config: &Config,
        (width, height, format): (u32, u32, DXGI_FORMAT),
        finished: u64,
    ) -> Option<Frame> {
        let began = Instant::now();
        let bpp = crate::fpsbox::pixel_bytes(format)?;
        let level = config.level;
        let scale = Layout::scale_for(config, height);
        if self
            .shape
            .as_ref()
            .is_none_or(|s| s.key != (level | if config.ab { 0x80 } else { 0 }, scale, format.0))
        {
            self.stale.append(&mut self.slots);
            self.shape = Some(Shape::with_ab(level, config.ab, scale, format, bpp));
            self.built = None;
            self.static_built = None;
            self.static_px.clear();
            self.static_px
                .resize(self.shape.as_ref()?.size() as usize, 0);
            self.lengths.resize(SAMPLES, 0);
            self.heights.resize(SAMPLES, 0);
            self.colours.resize(SAMPLES, GREEN);
            self.ink.resize(
                (WIDTH_D * self.shape.as_ref()?.layout.text_rows_d()) as usize,
                0,
            );
        }
        self.stale.retain(|s| s.flown > finished);
        let shape = self.shape.as_ref()?;
        let (x, y) = shape.layout.origin(config.corner, width, height)?;
        // The text, again for a new snapshot of the numbers.
        let mut text_ns = 0u64;
        let generation = source.snap.generation();
        if self.built != Some(generation) {
            let text_began = Instant::now();
            let snap: Snap = source.snap.load();
            stats::lines(&snap, level, stats::ab_slot(config.ab), &mut self.lines);
            self.ink.fill(BG);
            for (i, line) in self.lines.iter().enumerate() {
                let (tx, ty) = shape.layout.line_at(i as u32);
                put_text(&mut self.ink, tx, ty, &line.text, line.colour);
            }
            self.usual_us = snap[stats::F::UsualUs as usize];
            self.max_us = snap[stats::F::GraphMaxUs as usize] as u32;
            self.built = Some(generation);
            text_ns += text_began.elapsed().as_nanos() as u64;
        }
        Some(Frame {
            placed: Placed {
                x,
                y,
                width: shape.layout.width(),
                height: shape.layout.height(),
                pitch: shape.pitch,
                size: shape.size() as usize,
            },
            began,
            text_ns,
        })
    }

    /// Writes the box `place` made into `out` (at least `Placed::size`
    /// bytes): the bars and the line, every frame; the text rows too unless
    /// the bytes already hold this text (`held`: the snapshot a buffer was
    /// last written as, None if it is new), and then the rows under the
    /// graph as well. Returns the nanoseconds the text took here.
    pub(crate) fn fill(&mut self, source: &Source, out: &mut [u8], held: Option<u32>) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        let mut text_ns = 0u64;
        let Some(shape) = self.shape.as_ref() else {
            return 0;
        };
        // The frames, as bars.
        let n = source.ring.last(&mut self.lengths);
        let tallest = bars(
            &self.lengths[..n],
            self.max_us,
            self.usual_us,
            shape.layout.graph_h(),
            &mut self.heights,
            &mut self.colours,
        );
        let line = line_from_bottom(self.max_us, shape.layout.graph_h());
        if held != self.built {
            let text_began = Instant::now();
            // Drawn once for this snapshot, copied into each buffer: the
            // text rows, and (for a buffer new or of another shape) the
            // rows under the graph.
            if self.static_built != self.built {
                match shape.bpp {
                    4 => write_static::<4>(shape, &self.ink, &mut self.static_px),
                    _ => write_static::<8>(shape, &self.ink, &mut self.static_px),
                }
                self.static_built = self.built;
            }
            let text_end = shape.layout.graph_top() as usize * shape.pitch;
            out[..text_end].copy_from_slice(&self.static_px[..text_end]);
            if held.is_none() {
                let under =
                    (shape.layout.graph_top() + shape.layout.graph_h()) as usize * shape.pitch;
                out[under..].copy_from_slice(&self.static_px[under..]);
            }
            text_ns += text_began.elapsed().as_nanos() as u64;
            source.overlay_text_writes.fetch_add(1, Relaxed);
        }
        match shape.bpp {
            4 => write_graph::<4>(shape, &self.heights, &self.colours, tallest, line, out),
            _ => write_graph::<8>(shape, &self.heights, &self.colours, tallest, line, out),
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

    /// Notes the frame's length ([`Overlay::note`]) and records the overlay's
    /// copy onto `back` (a frame of `width` by `height` pixels of `format`,
    /// which `list` holds as a copy's destination). `make` makes a buffer of
    /// a size, mapped; `finished` is the last submission the card finished.
    /// Returns the buffer used: hand it to [`Overlay::sent`] with the
    /// submission the list goes in. None if nothing was drawn (the format
    /// is not ours, the frame too small, no buffer free).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(
        &mut self,
        source: &Source,
        config: &Config,
        make: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (width, height, format): (u32, u32, DXGI_FORMAT),
        finished: u64,
    ) -> Option<usize> {
        let frame = self.place(source, config, (width, height, format), finished)?;
        let placed = frame.placed;
        // A buffer no flight in the air reads.
        let index = match self.slots.iter().position(|s| s.flown <= finished) {
            Some(i) => i,
            None if self.slots.len() < MOST_SLOTS => {
                let (buffer, data) = make(placed.size as u64)?;
                self.slots.push(Slot {
                    buffer,
                    data,
                    size: placed.size,
                    flown: 0,
                    generation: None,
                });
                self.slots.len() - 1
            }
            None => return None,
        };
        let (data, size, held) = {
            let s = &self.slots[index];
            (s.data, s.size, s.generation)
        };
        // SAFETY: the buffer's own mapped bytes, `size` of them; no flight in
        // the air reads it (`flown <= finished`), and this is the only thread
        // that writes it.
        let out = unsafe { std::slice::from_raw_parts_mut(data, size) };
        let text_ns = self.fill(source, out, held);
        self.slots[index].generation = self.built;
        let buffer = &self.slots[index].buffer;
        // SAFETY: an open list; the back buffer is a copy's destination in it
        // and the box lies inside it; our buffer holds `pitch * height` bytes
        // and is kept until the copy has run (`flown`).
        unsafe {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: placed.width,
                            Height: placed.height,
                            Depth: 1,
                            RowPitch: placed.pitch as u32,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.CopyTextureRegion(&to, placed.x, placed.y, 0, &from, None);
        }
        Overlay::count(source, &frame, text_ns);
        Some(index)
    }

    /// The list that [`Overlay::draw`] recorded into went in submission
    /// `flown` (0 if it ran and was waited for).
    pub(crate) fn sent(&mut self, slot: usize, flown: u64) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.flown = flown;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{F, FIELDS};

    #[test]
    fn the_box_has_the_text_then_the_graph() {
        for level in 1..=3u8 {
            let l = Layout::new(level, 3);
            let lines = stats::line_count(level, false);
            assert_eq!(l.lines, lines);
            assert_eq!(l.width(), (2 * 2 + 36 * 6 - 1) * 3);
            assert_eq!(l.text_rows_d(), 2 + 9 * lines);
            assert_eq!(l.height_d(), 2 + 9 * lines + 24 + 2);
            assert_eq!(l.graph_top(), l.text_rows_d() * 3);
            assert_eq!(l.graph_top() + l.graph_h() + PAD * 3, l.height());
            // Every line sits inside the box, one under another, in the text's rows.
            for i in 0..lines {
                let (x, y) = l.line_at(i);
                assert_eq!(x, PAD);
                assert!(y + 7 + PAD <= l.text_rows_d(), "line {i}");
                if i > 0 {
                    assert_eq!(y - l.line_at(i - 1).1, LINE);
                }
            }
        }
        // As many dots across as the longest line has, and a dot a frame.
        assert_eq!(SAMPLES as u32, COLS * 6 - 1);
        assert_eq!(WIDTH_D, SAMPLES as u32 + 2 * PAD);
        assert!(SAMPLES <= stats::RING - 16);
    }

    #[test]
    fn the_scale_follows_the_frame_s_height_unless_told() {
        let mut c = Config {
            level: 1,
            scale: None,
            corner: Corner::TopLeft,
            ab: false,
        };
        assert_eq!(Layout::scale_for(&c, 720), 2);
        assert_eq!(Layout::scale_for(&c, 1080), 3);
        assert_eq!(Layout::scale_for(&c, 2160), 4, "at most 4");
        assert_eq!(Layout::scale_for(&c, 240), 2, "at least 2");
        c.scale = Some(5);
        assert_eq!(Layout::scale_for(&c, 1080), 5);
        assert_eq!(Layout::new(1, 99).scale, 8);
        assert_eq!(Layout::new(1, 0).scale, 1);
    }

    #[test]
    fn the_box_goes_in_its_corner_inside_the_margin_or_not_at_all() {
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
        // The last pixel of the box is inside the frame, margin to spare.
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
    }

    #[test]
    fn the_corner_reads_from_its_switch() {
        assert_eq!(Corner::parse(None), Corner::TopLeft);
        assert_eq!(Corner::parse(Some("tr")), Corner::TopRight);
        assert_eq!(Corner::parse(Some("bl")), Corner::BottomLeft);
        assert_eq!(Corner::parse(Some("br")), Corner::BottomRight);
        assert_eq!(Corner::parse(Some("middle")), Corner::TopLeft);
    }

    #[test]
    fn text_is_put_where_it_is_asked_and_nowhere_else() {
        let mut ink = vec![0u8; (WIDTH_D * 20) as usize];
        put_text(&mut ink, 2, 3, "1.", 2);
        let at = |x: u32, y: u32| ink[(y * WIDTH_D + x) as usize];
        // "1": row 0 is 00100, so dot 2 of the glyph at x = 2.
        assert_eq!(at(2 + 2, 3), 2);
        assert_eq!(at(2, 3), 0);
        // ".": its own cell 6 dots on, rows 5 and 6, dots 1 and 2 of 01100.
        assert_eq!(at(2 + 6 + 1, 3 + 5), 2);
        assert_eq!(at(2 + 6 + 2, 3 + 6), 2);
        assert_eq!(at(2 + 6 + 1, 3), 0);
        // Nothing above or left of the text.
        assert!(ink[..(3 * WIDTH_D) as usize].iter().all(|&v| v == 0));
        assert!((0..20).all(|y| at(0, y) == 0 && at(1, y) == 0));
        let lit = ink.iter().filter(|&&v| v == 2).count();
        let want: u32 = "1."
            .chars()
            .map(|c| {
                crate::fpsbox::glyph(c)
                    .iter()
                    .map(|r| r.count_ones())
                    .sum::<u32>()
            })
            .sum();
        assert_eq!(lit as u32, want);
    }

    #[test]
    fn bars_are_the_frames_to_scale_the_newest_at_the_right() {
        let mut h = [9u16; 6];
        let mut c = [9u8; 6];
        // Three frames in six columns, a graph 24 high that tops at 20 ms.
        let tallest = bars(
            &[5_000, 10_000, 20_000],
            20_000,
            10_000.0,
            24,
            &mut h,
            &mut c,
        );
        assert_eq!(h, [0, 0, 0, 6, 12, 24]);
        assert_eq!(tallest, 24);
        assert_eq!(c[..3], [GREEN; 3], "no frame there: green, never drawn");
        // 5 and 10 ms are the usual frame or less; 20 ms is exactly twice.
        assert_eq!(c[3..], [GREEN, GREEN, stats::AMBER]);
        // Over twice the usual: red; over the scale: the full height.
        let tallest = bars(&[25_000, 100_000], 20_000, 10_000.0, 24, &mut h, &mut c);
        assert_eq!(h[4..], [24, 24]);
        assert_eq!(c[4..], [stats::RED, stats::RED]);
        assert_eq!(tallest, 24);
        // A frame of any length shows at least a pixel; none, none.
        bars(&[1, 0], 20_000, 0.0, 24, &mut h, &mut c);
        assert_eq!(h[4..], [1, 0]);
        // No usual frame known yet: all green; no scale known: 100 ms.
        bars(&[50_000], 0, 0.0, 24, &mut h, &mut c);
        assert_eq!((h[5], c[5]), (12, GREEN));
        // More frames than columns: the newest.
        let many: Vec<u32> = (1..=10).map(|i| i * 1_000).collect();
        bars(&many, 10_000, 10_000.0, 10, &mut h, &mut c);
        assert_eq!(h, [5, 6, 7, 8, 9, 10]);
    }

    fn test_shape(format: DXGI_FORMAT, scale: u32, level: u8) -> Shape {
        Shape::new(
            level,
            scale,
            format,
            crate::fpsbox::pixel_bytes(format).unwrap(),
        )
    }

    fn pixel_of(sh: &Shape, data: &[u8], x: u32, y: u32) -> Vec<u8> {
        data[y as usize * sh.pitch + x as usize * sh.bpp..][..sh.bpp].to_vec()
    }

    fn colour_of(sh: &Shape, i: u8) -> Vec<u8> {
        sh.pal.px[i as usize][..sh.bpp].to_vec()
    }

    #[test]
    fn the_static_part_is_the_ink_blown_up_and_the_graph_s_surround() {
        for (format, scale) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM, 3),
            (DXGI_FORMAT_B8G8R8A8_UNORM, 2),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 2),
        ] {
            let sh = test_shape(format, scale, 1);
            let l = sh.layout;
            let mut ink = vec![BG; (WIDTH_D * l.text_rows_d()) as usize];
            put_text(&mut ink, 2, 2, "F", stats::YELLOW);
            let mut data = vec![0xEEu8; sh.size() as usize];
            if sh.bpp == 4 {
                write_static::<4>(&sh, &ink, &mut data);
            } else {
                write_static::<8>(&sh, &ink, &mut data);
            }
            let s = scale;
            // "F" row 0 is 11111: dots 2..7 of the first row, each s by s pixels.
            for dy in 0..s {
                for dx in 0..5 * s {
                    assert_eq!(
                        pixel_of(&sh, &data, 2 * s + dx, 2 * s + dy),
                        colour_of(&sh, stats::YELLOW),
                        "{format:?} {dx},{dy}"
                    );
                }
                // The dot after the glyph's five, and the one before, are background.
                assert_eq!(
                    pixel_of(&sh, &data, 2 * s + 5 * s, 2 * s + dy),
                    colour_of(&sh, BG)
                );
                assert_eq!(
                    pixel_of(&sh, &data, 2 * s - 1, 2 * s + dy),
                    colour_of(&sh, BG)
                );
            }
            // Row 1 of "F" is 10000: only the left dot.
            assert_eq!(
                pixel_of(&sh, &data, 2 * s, 3 * s),
                colour_of(&sh, stats::YELLOW)
            );
            assert_eq!(pixel_of(&sh, &data, 3 * s, 3 * s), colour_of(&sh, BG));
            // The first and last pixels of every row of the box are background, and
            // so is the strip under the graph.
            for y in 0..l.height() {
                assert_eq!(pixel_of(&sh, &data, 0, y), colour_of(&sh, BG), "row {y}");
                assert_eq!(
                    pixel_of(&sh, &data, l.width() - 1, y),
                    colour_of(&sh, BG),
                    "row {y}"
                );
            }
            assert_eq!(
                pixel_of(&sh, &data, 100, l.height() - 1),
                colour_of(&sh, BG)
            );
            // The padding between a row's end and the pitch was not touched.
            if sh.pitch > l.width() as usize * sh.bpp {
                assert_eq!(data[l.width() as usize * sh.bpp], 0xEE);
            }
        }
    }

    #[test]
    fn the_graph_rows_stand_the_bars_on_the_bottom_with_a_line_across_the_middle() {
        for (format, scale) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM, 3),
            (DXGI_FORMAT_R10G10B10A2_UNORM, 2),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 3),
        ] {
            let sh = test_shape(format, scale, 2);
            let l = sh.layout;
            let rows = l.graph_h();
            let mut heights = vec![0u16; SAMPLES];
            let mut colours = vec![GREEN; SAMPLES];
            heights[0] = rows as u16;
            colours[0] = stats::RED;
            heights[1] = 5;
            heights[SAMPLES - 1] = 1;
            colours[SAMPLES - 1] = stats::AMBER;
            let mut data = vec![0u8; sh.size() as usize];
            let line = rows - rows / 2;
            if sh.bpp == 4 {
                write_graph::<4>(&sh, &heights, &colours, rows, line, &mut data);
            } else {
                write_graph::<8>(&sh, &heights, &colours, rows, line, &mut data);
            }
            let top = l.graph_top();
            let col_x = |c: u32| (PAD + c) * scale;
            let at = |c: u32, k: u32, y: u32| pixel_of(&sh, &data, col_x(c) + k, top + y);
            for k in 0..scale {
                // Column 0, a full red bar: red from the top row to the bottom row.
                assert_eq!(at(0, k, 0), colour_of(&sh, stats::RED));
                assert_eq!(at(0, k, rows - 1), colour_of(&sh, stats::RED));
                // Column 1, five pixels: the bottom five rows only.
                assert_eq!(at(1, k, rows - 5), colour_of(&sh, GREEN));
                assert_eq!(at(1, k, rows - 6), colour_of(&sh, BG));
                assert_eq!(at(1, k, 0), colour_of(&sh, BG));
                // The newest column, one pixel: only the bottom row.
                assert_eq!(
                    at(SAMPLES as u32 - 1, k, rows - 1),
                    colour_of(&sh, stats::AMBER)
                );
                assert_eq!(at(SAMPLES as u32 - 1, k, rows - 2), colour_of(&sh, BG));
                // A column with no bar: the middle line, background above and below it.
                assert_eq!(at(10, k, rows / 2), colour_of(&sh, GRID));
                assert_eq!(at(10, k, rows / 2 + 1), colour_of(&sh, BG));
                assert_eq!(at(10, k, rows / 2 - 1), colour_of(&sh, BG));
            }
            // A bar crossing the middle line covers it.
            assert_eq!(at(0, 0, rows / 2), colour_of(&sh, stats::RED));
            // Beside the graph, in the padding, the line does not reach.
            assert_eq!(
                pixel_of(&sh, &data, PAD * scale - 1, top + rows / 2),
                colour_of(&sh, BG)
            );
            assert_eq!(
                pixel_of(&sh, &data, (PAD + SAMPLES as u32) * scale, top + rows / 2),
                colour_of(&sh, BG)
            );
        }
    }

    #[test]
    fn a_graph_with_nothing_tall_is_only_its_template_rows() {
        let sh = test_shape(DXGI_FORMAT_R8G8B8A8_UNORM, 2, 1);
        let rows = sh.layout.graph_h() as usize;
        let mut data = vec![0u8; sh.size() as usize];
        write_graph::<4>(
            &sh,
            &vec![0u16; SAMPLES],
            &vec![GREEN; SAMPLES],
            0,
            rows as u32 - rows as u32 / 2,
            &mut data,
        );
        let top = sh.layout.graph_top() as usize;
        for y in 0..rows {
            let row = &data[(top + y) * sh.pitch..][..sh.bg_row.len()];
            assert_eq!(
                row,
                if y == rows / 2 {
                    &sh.grid_row[..]
                } else {
                    &sh.bg_row[..]
                }
            );
        }
    }

    #[test]
    fn the_line_is_the_33_ms_target_where_the_scale_holds_it_else_the_middle() {
        // 72 pixels of graph: 100 ms scale -> 33.3 ms is 24 up; 50 ms -> 48; 33.3 -> the top.
        assert_eq!(line_from_bottom(100_000, 72), 24);
        assert_eq!(line_from_bottom(50_000, 72), 48);
        assert_eq!(line_from_bottom(33_300, 72), 72);
        assert_eq!(line_from_bottom(2_000_000, 72), 1, "at least a pixel up");
        // A scale that does not reach it: the middle (36 of 72; 36 of 71).
        assert_eq!(line_from_bottom(20_000, 72), 36);
        assert_eq!(line_from_bottom(16_700, 71), 36);
        assert_eq!(line_from_bottom(0, 72), 36);
        // In the rows: that line, in the line's colour, where no bar covers it.
        for (format, scale) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM, 3),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 2),
        ] {
            let sh = test_shape(format, scale, 3);
            let rows = sh.layout.graph_h();
            let line = line_from_bottom(100_000, rows);
            let mut heights = vec![0u16; SAMPLES];
            heights[3] = (rows / 2) as u16;
            let colours = vec![GREEN; SAMPLES];
            let mut data = vec![0u8; sh.size() as usize];
            if sh.bpp == 4 {
                write_graph::<4>(&sh, &heights, &colours, rows / 2, line, &mut data);
            } else {
                write_graph::<8>(&sh, &heights, &colours, rows / 2, line, &mut data);
            }
            let top = sh.layout.graph_top();
            let y = top + rows - line;
            let x = |c: u32| (PAD + c) * scale;
            assert_eq!(pixel_of(&sh, &data, x(10), y), colour_of(&sh, GRID));
            assert_eq!(pixel_of(&sh, &data, x(10), y - 1), colour_of(&sh, BG));
            assert_eq!(pixel_of(&sh, &data, x(10), y + 1), colour_of(&sh, BG));
            // No second line in the middle.
            assert_eq!(
                pixel_of(&sh, &data, x(10), top + rows / 2 + 1),
                colour_of(&sh, BG)
            );
            // A bar taller than the line stands over it.
            let tall = vec![rows as u16; SAMPLES];
            if sh.bpp == 4 {
                write_graph::<4>(&sh, &tall, &colours, rows, line, &mut data);
            } else {
                write_graph::<8>(&sh, &tall, &colours, rows, line, &mut data);
            }
            assert_eq!(pixel_of(&sh, &data, x(10), y), colour_of(&sh, GREEN));
        }
    }

    // ---- The overlay on a device (WARP by default; `VICTORY_STATS_TEST_GPU=1`: the card).

    /// A device, a direct queue and a fence to wait on.
    #[test]
    fn the_cpu_box_for_vulkan_is_placed_inside_the_frame_and_written_whole() {
        // `place` then `fill` (what Vulkan does into its ring buffers): every
        // visible byte of the box is written, whatever the buffer held before.
        let config = Config {
            level: 3,
            scale: Some(2),
            corner: Corner::BottomRight,
            ab: false,
        };
        let source = source_with(16_667, 60.0);
        let mut overlay = Overlay::default();
        let frame = overlay
            .place(
                &source,
                &config,
                (1920, 1080, DXGI_FORMAT_B8G8R8A8_UNORM),
                u64::MAX,
            )
            .expect("the box fits a 1920 by 1080 frame");
        let p = frame.placed;
        assert_eq!(p.size, p.pitch * p.height as usize);
        assert_eq!(p.pitch % 256, 0);
        assert!(p.pitch >= p.width as usize * 4);
        assert!(p.x + p.width <= 1920 && p.y + p.height <= 1080, "{p:?}");
        let mut zeros = vec![0u8; p.size];
        let mut ones = vec![0xFFu8; p.size];
        let t0 = overlay.fill(&source, &mut zeros, None);
        let t1 = overlay.fill(&source, &mut ones, None);
        Overlay::count(&source, &frame, t0 + t1);
        let visible = p.width as usize * 4;
        for y in 0..p.height as usize {
            let row = y * p.pitch;
            assert_eq!(
                zeros[row..row + visible],
                ones[row..row + visible],
                "row {y}"
            );
        }
    }

    struct Gpu {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        event: windows::Win32::Foundation::HANDLE,
        value: std::cell::Cell<u64>,
    }

    impl Gpu {
        fn new() -> Option<Gpu> {
            use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: plain object creation.
            unsafe {
                if std::env::var_os("VICTORY_STATS_TEST_GPU").is_some() {
                    crate::gate::card("stats_draw::Gpu on the card");
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                } else {
                    let adapter = crate::host::warp_adapter().ok()?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                }
                let device = device?;
                let queue = device
                    .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC::default())
                    .ok()?;
                let fence = device
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                    .ok()?;
                let event =
                    windows::Win32::System::Threading::CreateEventW(None, false, false, None)
                        .ok()?;
                Some(Gpu {
                    device,
                    queue,
                    fence,
                    event,
                    value: std::cell::Cell::new(0),
                })
            }
        }

        fn buffer(
            &self,
            heap: D3D12_HEAP_TYPE,
            size: u64,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: heap,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buffer,
                    )
                    .expect("a buffer");
            }
            buffer.unwrap()
        }

        /// A buffer the CPU writes, mapped.
        fn upload(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
            let b = self.buffer(
                D3D12_HEAP_TYPE_UPLOAD,
                size,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut data = std::ptr::null_mut();
            // SAFETY: mapping our own buffer.
            unsafe { b.Map(0, None, Some(&mut data)).ok()? };
            Some((b, data.cast()))
        }

        fn texture(&self, w: u32, h: u32, format: DXGI_FORMAT) -> ID3D12Resource {
            let mut t: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(w),
                            Height: h,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: format,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut t,
                    )
                    .expect("a texture");
            }
            t.unwrap()
        }

        fn list(&self) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
            // SAFETY: plain creation.
            unsafe {
                let a: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let l: ID3D12GraphicsCommandList = self
                    .device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)
                    .unwrap();
                (a, l)
            }
        }

        /// The last submission the queue has finished.
        fn completed(&self) -> u64 {
            // SAFETY: a plain query of our fence.
            unsafe { self.fence.GetCompletedValue() }
        }

        /// Runs a closed list and waits for it; the submission's number.
        fn run(&self, list: &ID3D12GraphicsCommandList) -> u64 {
            use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
            use windows::core::Interface;
            self.value.set(self.value.get() + 1);
            let v = self.value.get();
            // SAFETY: our queue, a closed list and our fence.
            unsafe {
                self.queue
                    .ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
                self.queue.Signal(&self.fence, v).unwrap();
                self.fence.SetEventOnCompletion(v, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
            }
            v
        }
    }

    fn footprint(
        format: DXGI_FORMAT,
        w: u32,
        h: u32,
        pitch: u32,
    ) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format,
                Width: w,
                Height: h,
                Depth: 1,
                RowPitch: pitch,
            },
        }
    }

    /// `texture` (in `state`) copied into a readback buffer and returned as
    /// `w * h * bpp` bytes, rows packed.
    fn read_texture(
        gpu: &Gpu,
        texture: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
        format: DXGI_FORMAT,
        w: u32,
        h: u32,
    ) -> Vec<u8> {
        let bpp = crate::fpsbox::pixel_bytes(format).unwrap() as u32;
        let pitch = (w * bpp).next_multiple_of(256);
        let rb = gpu.buffer(
            D3D12_HEAP_TYPE_READBACK,
            u64::from(pitch * h),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (a, list) = gpu.list();
        // SAFETY: an open list of ours and resources of ours.
        unsafe {
            if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    state,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint(format, w, h, pitch),
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    state,
                )]);
            }
            list.Close().unwrap();
        }
        gpu.run(&list);
        drop(a);
        let mut data = std::ptr::null_mut();
        let mut out = Vec::with_capacity((w * h * bpp) as usize);
        // SAFETY: the readback buffer is `pitch * h` bytes, finished.
        unsafe {
            rb.Map(0, None, Some(&mut data)).unwrap();
            for y in 0..h as usize {
                out.extend_from_slice(std::slice::from_raw_parts(
                    data.cast::<u8>().add(y * pitch as usize),
                    (w * bpp) as usize,
                ));
            }
            rb.Unmap(0, None);
        }
        out
    }

    /// The title's frame: a pattern no overlay colour matches.
    fn title_pixel(x: u32, y: u32) -> [u8; 4] {
        [(x % 251) as u8, (y % 241) as u8, ((x ^ y) % 239) as u8, 255]
    }

    /// Fills `texture` (COMMON) with the pattern; it ends in COPY_SOURCE.
    fn fill_title(gpu: &Gpu, texture: &ID3D12Resource, w: u32, h: u32) {
        let pitch = (w * 4).next_multiple_of(256);
        let (up, data) = gpu.upload(u64::from(pitch * h)).unwrap();
        for y in 0..h {
            for x in 0..w {
                // SAFETY: inside the mapped buffer.
                unsafe {
                    data.add((y * pitch + x * 4) as usize)
                        .copy_from_nonoverlapping(title_pixel(x, y).as_ptr(), 4)
                };
            }
        }
        let (a, list) = gpu.list();
        // SAFETY: an open list of ours and resources of ours.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                texture,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint(DXGI_FORMAT_R8G8B8A8_UNORM, w, h, pitch),
                },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.ResourceBarrier(&[crate::host::transition(
                texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.Close().unwrap();
        }
        gpu.run(&list);
        drop(a);
    }

    /// The numbers the overlay shows in these tests.
    fn source_with(frames_us: u32, generation_fps: f64) -> Source {
        let source = Source::new();
        for _ in 0..SAMPLES {
            source.ring.push(frames_us);
        }
        let mut snap = [0.0; FIELDS];
        snap[F::Fps as usize] = generation_fps;
        snap[F::Ms as usize] = 1000.0 / generation_fps;
        snap[F::UsualUs as usize] = 10_000.0;
        snap[F::GraphMaxUs as usize] = 20_000.0;
        snap[F::VramBudgetMb as usize] = 11_000.0;
        snap[F::VramUsedMb as usize] = 9_000.0;
        source.snap.publish(&snap);
        source
    }

    /// One present's worth: the title's frame copied onto `back`, the
    /// overlay over it, both read back. Returns (title, back, slot).
    fn present_once(
        gpu: &Gpu,
        overlay: &mut Overlay,
        source: &Source,
        config: &Config,
        title: &ID3D12Resource,
        back: &ID3D12Resource,
        (w, h): (u32, u32),
    ) -> (Vec<u8>, Vec<u8>, Option<usize>) {
        let (a, list) = gpu.list();
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut make = |size: u64| gpu.upload(size);
        overlay.note(source);
        let finished = gpu.completed();
        let slot;
        // SAFETY: an open list of ours and resources of ours.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyResource(back, title);
            slot = overlay.draw(
                source,
                config,
                &mut make,
                &list,
                back,
                (w, h, format),
                finished,
            );
            list.ResourceBarrier(&[crate::host::transition(
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            )]);
            list.Close().unwrap();
        }
        let flown = gpu.run(&list);
        if let Some(s) = slot {
            overlay.sent(s, flown);
        }
        drop(a);
        let t = read_texture(gpu, title, D3D12_RESOURCE_STATE_COPY_SOURCE, format, w, h);
        let b = read_texture(gpu, back, D3D12_RESOURCE_STATE_PRESENT, format, w, h);
        (t, b, slot)
    }

    #[test]
    fn warp_the_overlay_draws_on_the_back_buffer_and_the_title_s_frame_stays_as_it_was() {
        let Some(gpu) = Gpu::new() else {
            eprintln!("skipped: no device (WARP missing?)");
            return;
        };
        let (w, h) = (1280u32, 720u32);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let title = gpu.texture(w, h, format);
        let back = gpu.texture(w, h, format);
        fill_title(&gpu, &title, w, h);
        let original: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).flat_map(move |x| title_pixel(x, y)))
            .collect();
        let config = Config {
            level: stats::parse_level(None),
            scale: Some(2),
            corner: Corner::TopLeft,
            ab: false,
        };
        let mut overlay = Overlay::default();
        let source = source_with(10_000, 12.0);

        // Frame 1.
        let (t1, b1, slot) =
            present_once(&gpu, &mut overlay, &source, &config, &title, &back, (w, h));
        assert_eq!(slot, Some(0));
        assert!(
            t1 == original,
            "the title's frame was changed by the overlay"
        );
        let layout = Layout::new(config.level, 2);
        let (ox, oy) = layout.origin(Corner::TopLeft, w, h).unwrap();
        let sh = test_shape(format, 2, config.level);
        let px = |data: &[u8], x: u32, y: u32| data[((y * w + x) * 4) as usize..][..4].to_vec();
        let inside = |x: u32, y: u32| {
            x >= ox && x < ox + layout.width() && y >= oy && y < oy + layout.height()
        };
        // Outside the box the back buffer is the title's frame, to the byte.
        let mut changed = 0;
        for y in 0..h {
            for x in 0..w {
                if inside(x, y) {
                    if px(&b1, x, y) != title_pixel(x, y).to_vec() {
                        changed += 1;
                    }
                } else {
                    assert_eq!(
                        px(&b1, x, y),
                        title_pixel(x, y).to_vec(),
                        "outside the box at {x},{y}"
                    );
                }
            }
        }
        // Inside, the box: all but a handful of the pattern's own pixels are replaced.
        let area = layout.width() * layout.height();
        assert!(changed > area * 99 / 100, "{changed} of {area}");
        // Its corners are background, its first line's text is yellow, and the
        // graph has its bars (10 ms of a 20 ms scale: half height, green).
        assert_eq!(px(&b1, ox, oy), colour_of(&sh, BG));
        assert_eq!(
            px(&b1, ox + layout.width() - 1, oy + layout.height() - 1),
            colour_of(&sh, BG)
        );
        let yellow = colour_of(&sh, stats::YELLOW);
        let mut found = 0;
        for y in oy..oy + layout.text_rows_d() * 2 {
            for x in ox..ox + layout.width() {
                found += usize::from(px(&b1, x, y) == yellow);
            }
        }
        assert!(found > 100, "the frame-rate line's yellow: {found}");
        let top = oy + layout.graph_top();
        let rows = layout.graph_h();
        let col = ox + (PAD + 5) * 2;
        assert_eq!(
            px(&b1, col, top + rows - 1),
            colour_of(&sh, GREEN),
            "a bar's foot"
        );
        assert_eq!(
            px(&b1, col, top + rows / 2 + 1),
            colour_of(&sh, GREEN),
            "a bar's top"
        );
        assert_eq!(px(&b1, col, top + 2), colour_of(&sh, BG), "above a bar");
        // The rows the card copied are the rows the CPU wrote.
        let slot0 = &overlay.slots[0];
        // SAFETY: the buffer's mapping, `size` bytes.
        let written = unsafe { std::slice::from_raw_parts(slot0.data, slot0.size) };
        for y in 0..layout.height() {
            assert_eq!(
                &b1[(((oy + y) * w + ox) * 4) as usize..][..(layout.width() * 4) as usize],
                &written[y as usize * sh.pitch..][..(layout.width() * 4) as usize],
                "row {y}"
            );
        }

        // Frame 2: other frame times (the graph changes), the same text.
        for _ in 0..SAMPLES {
            source.ring.push(20_000);
        }
        let (t2, b2, slot) =
            present_once(&gpu, &mut overlay, &source, &config, &title, &back, (w, h));
        assert_eq!(slot, Some(0), "the same buffer, its flight finished");
        assert!(t2 == original);
        assert_eq!(overlay.slots.len(), 1);
        // Twice the usual, so amber and full height, up to the top row.
        assert_eq!(px(&b2, col, top), colour_of(&sh, stats::AMBER));
        assert_eq!(px(&b2, col, top + rows - 1), colour_of(&sh, stats::AMBER));
        let text_rows = oy + layout.graph_top();
        for y in oy..text_rows {
            assert_eq!(
                &b2[((y * w + ox) * 4) as usize..][..(layout.width() * 4) as usize],
                &b1[((y * w + ox) * 4) as usize..][..(layout.width() * 4) as usize],
                "the text row {y} stayed"
            );
        }
        // Frame 3: new numbers: the text changes, the title's frame does not.
        let mut snap = source.snap.load();
        snap[F::Fps as usize] = 88.0;
        snap[F::Ms as usize] = 1000.0 / 88.0;
        source.snap.publish(&snap);
        let (t3, b3, _) = present_once(&gpu, &mut overlay, &source, &config, &title, &back, (w, h));
        assert!(t3 == original);
        let differs = (oy..text_rows).any(|y| {
            b3[((y * w + ox) * 4) as usize..][..(layout.width() * 4) as usize]
                != b2[((y * w + ox) * 4) as usize..][..(layout.width() * 4) as usize]
        });
        assert!(differs, "the text of new numbers");
    }

    #[test]
    fn warp_a_buffer_in_flight_is_not_written_a_second_one_is_made_and_both_come_back() {
        let Some(gpu) = Gpu::new() else {
            return;
        };
        let (w, h) = (640u32, 360u32);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let title = gpu.texture(w, h, format);
        let back = gpu.texture(w, h, format);
        fill_title(&gpu, &title, w, h);
        let config = Config {
            level: 1,
            scale: Some(1),
            corner: Corner::BottomRight,
            ab: false,
        };
        let source = source_with(10_000, 30.0);
        let mut overlay = Overlay::default();
        let mut made = 0;
        let mut make = |size: u64| {
            made += 1;
            gpu.upload(size)
        };
        let (a, list) = gpu.list();
        // SAFETY: an open list of ours and resources of ours.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                &back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        // Nothing finished; the first buffer is sent in submission 5, the
        // next present finds it in the air and takes a second.
        let first = overlay.draw(&source, &config, &mut make, &list, &back, (w, h, format), 0);
        assert_eq!(first, Some(0));
        overlay.sent(0, 5);
        let second = overlay.draw(&source, &config, &mut make, &list, &back, (w, h, format), 4);
        assert_eq!(second, Some(1), "submission 5 has not finished");
        overlay.sent(1, 6);
        let again = overlay.draw(&source, &config, &mut make, &list, &back, (w, h, format), 5);
        assert_eq!(again, Some(0), "5 has finished: its buffer is free");
        overlay.sent(0, 7);
        // A format that is not ours, and a frame too small for the box.
        assert_eq!(
            overlay.draw(
                &source,
                &config,
                &mut make,
                &list,
                &back,
                (w, h, DXGI_FORMAT_D32_FLOAT),
                9
            ),
            None
        );
        let mut small = Overlay::default();
        assert_eq!(
            small.draw(
                &source,
                &config,
                &mut make,
                &list,
                &back,
                (100, 60, format),
                9
            ),
            None
        );
        assert_eq!(made, 2, "two buffers, whatever the number of frames");
        // SAFETY: closing our list.
        unsafe { list.Close().unwrap() };
        drop(a);
    }

    #[test]
    fn warp_frame_lengths_are_noted_from_the_second_draw_on() {
        let Some(gpu) = Gpu::new() else {
            return;
        };
        let (w, h) = (640u32, 360u32);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let back = gpu.texture(w, h, format);
        let config = Config {
            level: 1,
            scale: Some(1),
            corner: Corner::TopLeft,
            ab: false,
        };
        let source = Source::new();
        let mut overlay = Overlay::default();
        let mut make = |size: u64| gpu.upload(size);
        let (a, list) = gpu.list();
        let mut go = |overlay: &mut Overlay| {
            overlay.note(&source);
            let s = overlay.draw(
                &source,
                &config,
                &mut make,
                &list,
                &back,
                (w, h, format),
                u64::MAX,
            );
            overlay.sent(s.unwrap(), 0);
        };
        go(&mut overlay);
        assert_eq!(
            source.ring.count(),
            0,
            "the first frame has no gap before it"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        go(&mut overlay);
        assert_eq!(source.ring.count(), 1);
        let mut out = [0u32; 1];
        source.ring.last(&mut out);
        assert!((20_000..200_000).contains(&out[0]), "{} µs", out[0]);
        // SAFETY: closing our list.
        unsafe { list.Close().unwrap() };
        drop(a);
        assert_eq!(
            source
                .overlay_frames
                .load(std::sync::atomic::Ordering::Relaxed),
            2
        );
    }

    // ---- What it costs. `cargo test ... stats_cost -- --ignored --nocapture --test-threads=1`
    // (behind wait-quiet.sh; `VICTORY_STATS_TEST_GPU=1` for the card's own numbers).

    /// As the game: ~17 frames a second, a new snapshot every 4 frames, and
    /// presents sent ahead so that 4 buffers are in rotation (each buffer's
    /// text is made again for every snapshot): the mean cost a frame.
    #[test]
    #[ignore = "a measurement, not a test"]
    fn warp_stats_cost_cpu_rotating() {
        let Some(gpu) = Gpu::new() else {
            return;
        };
        let (w, h, format) = (1920u32, 1080u32, DXGI_FORMAT_R8G8B8A8_UNORM);
        let back = gpu.texture(w, h, format);
        for level in [1u8, 2, 3] {
            let config = Config {
                level,
                scale: None,
                corner: Corner::TopLeft,
                ab: false,
            };
            let source = source_with(56_000, 17.0);
            let mut overlay = Overlay::default();
            let mut make = |size: u64| gpu.upload(size);
            let (a, list) = gpu.list();
            let mut snap = source.snap.load();
            let mut total = 0.0;
            let mut worst: f64 = 0.0;
            let frames = 1200u64;
            for i in 0..frames {
                source.ring.push(56_000);
                if i % 4 == 0 {
                    snap[F::Fps as usize] += 0.1;
                    source.snap.publish(&snap);
                }
                let finished = i.saturating_sub(3);
                let t = Instant::now();
                let s = overlay.draw(
                    &source,
                    &config,
                    &mut make,
                    &list,
                    &back,
                    (w, h, format),
                    finished,
                );
                let us = t.elapsed().as_secs_f64() * 1e6;
                overlay.sent(s.unwrap(), i + 1);
                if i >= 40 {
                    total += us;
                    worst = worst.max(us);
                }
            }
            println!(
                "stats_cost_cpu_rotating 1080p level {level}: {} buffers, mean {:.1} µs a frame, worst {:.1} µs; overlay's own count {:.1} µs a frame",
                overlay.slots.len(),
                total / (frames - 40) as f64,
                worst,
                source.overlay_ns.load(std::sync::atomic::Ordering::Relaxed) as f64
                    / source
                        .overlay_frames
                        .load(std::sync::atomic::Ordering::Relaxed) as f64
                    / 1e3,
            );
            // SAFETY: closing our list.
            unsafe { list.Close().unwrap() };
            drop(a);
        }
    }

    #[test]
    #[ignore = "a measurement, not a test"]
    fn warp_stats_cost_cpu() {
        let Some(gpu) = Gpu::new() else {
            return;
        };
        for (name, w, h, format) in [
            (
                "1080p R8G8B8A8",
                1920u32,
                1080u32,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            (
                "1080p R10G10B10A2",
                1920,
                1080,
                DXGI_FORMAT_R10G10B10A2_UNORM,
            ),
            ("2160p R8G8B8A8", 3840, 2160, DXGI_FORMAT_R8G8B8A8_UNORM),
            (
                "2160p R16G16B16A16F",
                3840,
                2160,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ),
        ] {
            let back = gpu.texture(w, h, format);
            for level in [1u8, 2, 3] {
                let config = Config {
                    level,
                    scale: None,
                    corner: Corner::TopLeft,
                    ab: false,
                };
                let source = source_with(83_000, 12.0);
                let mut overlay = Overlay::default();
                let mut make = |size: u64| gpu.upload(size);
                let (a, list) = gpu.list();
                // Spread frame lengths, as a game's.
                let mut seed = 12345u32;
                let mut jitter = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    60_000 + (seed >> 16) % 60_000
                };
                for _ in 0..SAMPLES {
                    source.ring.push(jitter());
                }
                // Warm up, then time the call alone: steady frames, and a frame
                // that also draws the text (a new snapshot) separately.
                let mut steady = Vec::new();
                let mut text = Vec::new();
                let mut snap = source.snap.load();
                for i in 0..1200u32 {
                    source.ring.push(jitter());
                    let renew = i % 15 == 0;
                    if renew {
                        snap[F::Fps as usize] += 0.1;
                        source.snap.publish(&snap);
                    }
                    let t = Instant::now();
                    let s = overlay.draw(
                        &source,
                        &config,
                        &mut make,
                        &list,
                        &back,
                        (w, h, format),
                        u64::MAX,
                    );
                    let us = t.elapsed().as_secs_f64() * 1e6;
                    overlay.sent(s.unwrap(), 0);
                    if i >= 30 {
                        // A renewed snapshot makes every slot's text again once; with
                        // one slot in use here, that is each renewal.
                        if renew {
                            text.push(us)
                        } else {
                            steady.push(us)
                        }
                    }
                }
                steady.sort_by(f64::total_cmp);
                text.sort_by(f64::total_cmp);
                let med = |v: &[f64]| v[v.len() / 2];
                let p99 = |v: &[f64]| v[v.len() * 99 / 100];
                let s = Layout::scale_for(&config, h);
                let l = Layout::new(level, s);
                println!(
                    "stats_cost_cpu {name} level {level} scale {s} box {}x{}: draw() steady median {:.1} µs p99 {:.1} µs; with the text {:.1} µs median, {:.1} µs p99 (4 a second)",
                    l.width(),
                    l.height(),
                    med(&steady),
                    p99(&steady),
                    med(&text),
                    p99(&text),
                );
                // SAFETY: closing our list.
                unsafe { list.Close().unwrap() };
                drop(a);
            }
        }
    }

    #[test]
    #[ignore = "a measurement, not a test"]
    fn warp_stats_cost_gpu() {
        let Some(gpu) = Gpu::new() else {
            return;
        };
        // SAFETY: the queue's own frequency query.
        let freq = unsafe { gpu.queue.GetTimestampFrequency() }.unwrap() as f64;
        for (name, w, h, format) in [
            (
                "1080p R8G8B8A8",
                1920u32,
                1080u32,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ),
            ("2160p R8G8B8A8", 3840, 2160, DXGI_FORMAT_R8G8B8A8_UNORM),
            (
                "2160p R16G16B16A16F",
                3840,
                2160,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ),
        ] {
            let title = gpu.texture(w, h, format);
            let back = gpu.texture(w, h, format);
            let source = source_with(83_000, 12.0);
            for level in [1u8, 3] {
                let config = Config {
                    level,
                    scale: None,
                    corner: Corner::TopLeft,
                    ab: false,
                };
                let mut overlay = Overlay::default();
                let mut make = |size: u64| gpu.upload(size);
                let mut heap: Option<ID3D12QueryHeap> = None;
                // SAFETY: plain creation.
                unsafe {
                    gpu.device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: 4,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .unwrap();
                }
                let heap = heap.unwrap();
                let rb = gpu.buffer(
                    D3D12_HEAP_TYPE_READBACK,
                    4 * 8,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let mut copy_us = Vec::new();
                let mut overlay_us = Vec::new();
                for i in 0..120 {
                    let (a, list) = gpu.list();
                    let finished = gpu.completed();
                    // SAFETY: an open list of ours and resources of ours.
                    let slot = unsafe {
                        list.ResourceBarrier(&[
                            crate::host::transition(
                                &title,
                                D3D12_RESOURCE_STATE_COMMON,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            ),
                            crate::host::transition(
                                &back,
                                D3D12_RESOURCE_STATE_COMMON,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            ),
                        ]);
                        list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                        list.CopyResource(&back, &title);
                        list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                        let slot = overlay.draw(
                            &source,
                            &config,
                            &mut make,
                            &list,
                            &back,
                            (w, h, format),
                            finished,
                        );
                        list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                        list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 3, &rb, 0);
                        list.ResourceBarrier(&[
                            crate::host::transition(
                                &title,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                                D3D12_RESOURCE_STATE_COMMON,
                            ),
                            crate::host::transition(
                                &back,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_COMMON,
                            ),
                        ]);
                        list.Close().unwrap();
                        slot
                    };
                    let flown = gpu.run(&list);
                    overlay.sent(slot.unwrap(), flown);
                    drop(a);
                    if i >= 20 {
                        let mut data = std::ptr::null_mut();
                        // SAFETY: the readback buffer's three timestamps, finished.
                        let t: [u64; 3] = unsafe {
                            rb.Map(0, None, Some(&mut data)).unwrap();
                            let t = std::ptr::read(data.cast::<[u64; 3]>());
                            rb.Unmap(0, None);
                            t
                        };
                        copy_us.push((t[1] - t[0]) as f64 / freq * 1e6);
                        overlay_us.push((t[2] - t[1]) as f64 / freq * 1e6);
                    }
                }
                copy_us.sort_by(f64::total_cmp);
                overlay_us.sort_by(f64::total_cmp);
                let l = Layout::new(level, Layout::scale_for(&config, h));
                println!(
                    "stats_cost_gpu {name} level {level} box {}x{}: the title's frame copy {:.1} µs median; the overlay's copy {:.1} µs median, {:.1} µs p99",
                    l.width(),
                    l.height(),
                    copy_us[copy_us.len() / 2],
                    overlay_us[overlay_us.len() / 2],
                    overlay_us[overlay_us.len() * 99 / 100],
                );
            }
        }
    }
}
