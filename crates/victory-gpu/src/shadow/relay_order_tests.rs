//! Which bytes of a relay fetch the merge takes (`left_to_title`), with
//! fetches on the main queue and on the relay's copy queue.

use super::{left_to_title, merge_piece, outside};

/// Sends numbered 3, 5 and 8 went up to a card copy; the flights being
/// landed were sent after send 5 (so the card had 3 and 5 when they had
/// run). A fetch on the main queue sent after send 8 counts all three; on
/// the copy queue it counts only 3 and 5: send 8's bytes stay the title's.
#[test]
fn a_fetch_on_the_copy_queue_leaves_later_sends_to_the_title() {
    let sent = [(0, 10, 3), (20, 30, 5), (40, 50, 8)];
    let dirty = [(60, 70)];
    let main = left_to_title(&dirty, &sent, 8, 0, 100);
    assert_eq!(main, [(60, 70)]);
    let copy = left_to_title(&dirty, &sent, 5, 0, 100);
    assert_eq!(copy, [(60, 70), (40, 50)]);
    // Only what touches the merged stretch.
    assert_eq!(
        left_to_title(&dirty, &sent, 0, 25, 45),
        [(20, 30), (40, 50)]
    );
    assert!(left_to_title(&dirty, &sent, 9, 10, 20).is_empty());
}

/// The merge over a stretch where a later send may not have reached the
/// card: the card's older bytes there are not taken; the shaders' bytes
/// beside it are, into title memory and into the CPU side.
#[test]
fn the_card_s_older_bytes_under_a_later_send_are_not_taken() {
    // The CPU side (reference): what was sent up; bytes 40..50 hold the
    // title's newer bytes, sent as send 8 (after the landed flights).
    let mut held = vec![1u8; 64];
    held[40..50].fill(9);
    // The card, as fetched: the shaders wrote 0..8; 40..50 still old.
    let mut card = [1u8; 64];
    card[0..8].fill(7);
    card[40..50].fill(1);
    // Title memory: as the CPU side.
    let mut title = held.clone();
    let skip = left_to_title(&[], &[(40, 50, 8)], 5, 0, 64);
    let mut changed = false;
    for (a, b) in outside(0, 64, skip) {
        changed |= merge_piece(&card[a..b], &mut held[a..b], &mut title[a..b]);
    }
    assert!(changed);
    assert!(title[0..8].iter().all(|&b| b == 7), "the shaders' bytes");
    assert!(
        title[40..50].iter().all(|&b| b == 9),
        "the title's bytes stay"
    );
    assert_eq!(held, title);
    // Had the send been counted (as a main-queue fetch after it would),
    // the card's old bytes would have gone over the title's.
    let mut held2 = vec![1u8; 64];
    held2[40..50].fill(9);
    let mut title2 = held2.clone();
    for (a, b) in outside(0, 64, left_to_title(&[], &[(40, 50, 8)], 8, 0, 64)) {
        merge_piece(&card[a..b], &mut held2[a..b], &mut title2[a..b]);
    }
    assert!(title2[40..50].iter().all(|&b| b == 1));
}
