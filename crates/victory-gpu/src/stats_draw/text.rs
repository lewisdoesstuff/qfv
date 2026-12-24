//! Text and numbers on the card's grid of characters.

use super::*;

/// `text` in the grid of characters: at character `col` of the content.
pub(super) fn cell_x(l: &Layout, col: u32) -> i64 {
    i64::from(l.left() + col * CELL_D * l.scale)
}

/// The first `n` characters of `text`: what a place for `n` has room for.
pub(super) fn clip(text: &str, n: u32) -> &str {
    text.char_indices()
        .nth(n as usize)
        .map_or(text, |(i, _)| &text[..i])
}

/// The number text, the right end of which is at `end` (a character
/// column): never wider than the room up to `end`.
pub(super) fn put_num(c: &mut Canvas, l: &Layout, y: u32, end: u32, text: &str, col: Px) {
    let text = clip(text, end);
    let start = end - text.chars().count() as u32;
    c.text(cell_x(l, start), i64::from(y), text, l.scale, col);
}

/// `text` at character column `col`, never past the card's last column.
pub(super) fn put(c: &mut Canvas, l: &Layout, y: u32, col: u32, text: &str, colour: Px) {
    let text = clip(text, stats::COLS.saturating_sub(col));
    c.text(cell_x(l, col), i64::from(y), text, l.scale, colour);
}

/// Character column of the left group's numbers' right end, its unit, the
/// right group's label, its numbers' end and unit.
pub(super) const L_END: u32 = 10;
pub(super) const L_UNIT: u32 = 11;
pub(super) const R_LABEL: u32 = 17;
pub(super) const R_END: u32 = 29;
pub(super) const R_UNIT: u32 = 30;
/// Where a left group's text that is not a right-aligned number begins.
pub(super) const L_TEXT: u32 = 5;

/// A label and a number and a unit on each side: `GPU    74% BUSY    WAIT 3.2 MS`.
pub(super) fn pair(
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
