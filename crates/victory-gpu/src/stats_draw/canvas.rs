//! Rectangles and text into rows of pixels, cut at the buffer's edge.

use super::*;

// ---- drawing

/// A pixel buffer rows of `pitch` bytes apart, drawn on with clipping: a
/// rectangle or a glyph partly or wholly outside is cut, never wrapped or
/// out of bounds.
pub(super) struct Canvas<'a> {
    pub(super) px: &'a mut [u8],
    pub(super) pitch: usize,
    pub(super) w: u32,
    pub(super) h: u32,
}

impl Canvas<'_> {
    pub(super) fn rect(&mut self, x: i64, y: i64, w: u32, h: u32, c: Px) {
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
    pub(super) fn text(&mut self, x: i64, y: i64, text: &str, t: u32, c: Px) -> i64 {
        self.glyphs(x + 1, y + 1, text, t, colour::SHADOW);
        self.glyphs(x, y, text, t, c)
    }

    /// As [`Canvas::text`] without the shadow.
    pub(super) fn glyphs(&mut self, x: i64, y: i64, text: &str, t: u32, c: Px) -> i64 {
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
    pub(super) fn dots(&mut self, x: i64, y: i64, bits: u32, n: u32, t: u32, c: Px) {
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
pub(super) fn mix(from: Px, to: Px, a: u32) -> Px {
    let ch = |i: usize| ((u32::from(from[i]) * (256 - a) + u32::from(to[i]) * a) / 256) as u8;
    [ch(0), ch(1), ch(2), 255]
}
