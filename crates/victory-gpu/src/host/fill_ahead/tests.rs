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
fn serial_a_changed_fill_makes_only_its_piece_wait() {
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
fn serial_a_landing_that_puts_the_same_bytes_back_changes_nothing() {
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

/// Fills noted together when the batch goes (`blocked_by` ending either
/// way) are checked as when noted one by one.
#[test]
fn serial_fills_noted_in_a_batch_are_checked_at_landing() {
    if global() || !on() {
        return;
    }
    let (_mem, at) = pieces();
    let fill = at + PIECE + 0x400;
    {
        let mut batch = Batch::new(true);
        batch.read(at + PIECE + 0x40, 32);
        batch.read(fill, 128);
        // Not counted: not noted.
        Batch::new(false).read(at + 3 * PIECE - 64, 16);
    }
    wrote(fill, &[3u8; 128]);
    assert!(
        !ahead(fill, 128),
        "a batched fill the landing changed waits"
    );
    // (Piece 0 may wait from another test: the waiting set is global.)
    assert!(
        ahead(at + 2 * PIECE + 16, 16),
        "the next piece still reads ahead"
    );
}
