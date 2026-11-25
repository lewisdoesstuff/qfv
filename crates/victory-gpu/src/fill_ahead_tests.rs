//! The fork's fills that read ahead of flights (`fill_ahead`), with the
//! fallback per 64 KiB piece: a fill whose bytes a landing then changed
//! makes the fills of its piece wait, and only those.

use super::*;

/// Title memory of three whole pieces (a buffer of our own: `read_into`
/// reads any of the process's memory).
fn pieces() -> (Vec<u8>, usize) {
    let mem = vec![1u8; 4 * PIECE];
    let at = (mem.as_ptr() as usize).next_multiple_of(PIECE);
    (mem, at)
}

#[test]
fn a_changed_fill_makes_only_its_piece_wait() {
    if global() || !on() {
        return;
    }
    let (_mem, at) = pieces();
    let fill = at + 0x300;
    read(fill, 480);
    assert!(ahead(fill, 480));
    // A landing puts other bytes where the fill read: the fill missed them.
    wrote(fill, &[2u8; 480]);
    assert!(!ahead(fill, 480), "the fill's piece waits");
    assert!(!ahead(at + 0x8000, 16), "so does the rest of its piece");
    assert!(
        ahead(at + PIECE + 16, 16),
        "the next piece still reads ahead"
    );
    assert!(on(), "and fills elsewhere are not all made to wait");
}

#[test]
fn a_landing_that_puts_the_same_bytes_back_changes_nothing() {
    if global() || !on() {
        return;
    }
    let (_mem, at) = pieces();
    let fill = at + 2 * PIECE + 0x100;
    read(fill, 64);
    // Title memory holds 1s: the same bytes come back.
    wrote(fill, &[1u8; 64]);
    assert!(ahead(fill, 64));
}
