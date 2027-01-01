//! The overlay's state from frame to frame, and which rows a buffer needs.

use super::*;

/// Everything that depends on the level, the dot size and the A/B lines:
/// computed once, kept.
pub(super) struct Shape {
    key: (u8, u32, bool, u8),
    pub(super) layout: Layout,
    /// The card's height, pixels (`layout.height()`, kept).
    pub(super) height: u32,
    pub(super) pitch: usize,
    pub(super) insets: [u8; 8],
    /// A bar's cap and body, per class.
    pub(super) bars: [(Px, Px); 3],
}

impl Shape {
    pub(super) fn new(level: u8, scale: u32, ab: bool, pipes: u8) -> Shape {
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
    pub(super) fn size(&self) -> usize {
        self.pitch * self.height as usize
    }

    /// The pixels left out of row `y` at each end (the corners).
    pub(super) fn inset_at(&self, y: u32) -> u32 {
        let edge = y.min(self.height.saturating_sub(1 + y)) as usize;
        self.insets.get(edge).map_or(0, |&i| u32::from(i))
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
    pub(super) began: Instant,
    text_ns: u64,
}

/// The overlay's state: kept by the presenter, used by the thread that
/// presents, so nothing here is locked.
#[derive(Default)]
pub(crate) struct Overlay {
    pub(super) shape: Option<Shape>,
    /// The numbers the card shows and the A/B lines, and the snapshot they
    /// are of.
    pub(super) snap: Snap,
    pub(super) ab: Vec<Line>,
    pub(super) built: Option<u32>,
    /// Moves on with every new snapshot and every new shape: a buffer that
    /// holds this version has the card's static part.
    pub(super) version: u32,
    /// The card's static part drawn once for a version (`static_ver`), that
    /// each buffer takes by copying: drawn again for each buffer in rotation
    /// it would cost five times a copy.
    pub(super) static_px: Vec<u8>,
    static_ver: Option<u32>,
    pub(super) max_us: u32,
    /// The graph's scratch: the lengths, and each column's bar.
    pub(super) lengths: Vec<u32>,
    pub(super) heights: Vec<u16>,
    pub(super) class: Vec<u8>,
    pub(super) last: Option<Instant>,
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

    /// Row range `y0..y1` redrawn on every frame for the graph, if present.
    pub(crate) fn graph_rows(&self) -> Option<std::ops::Range<usize>> {
        let g = self.shape.as_ref()?.layout.graph()?;
        Some(g.y as usize..(g.y + g.h) as usize)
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
