//! `VICTORY_BARRIER_CENSUS` (toggled!, off): what our moves of title
//! textures' host copies between states are, per frame (cpath, main 12-01;
//! cpath/card-ours-sizing-2026-12-01.md). Run 889 (gpu/card-account.md, C3)
//! split the house's ~2,600 host transitions by pair; this says what a cut
//! could do with them:
//!
//! - how far each move is from the texture's last use in the state it
//!   leaves, in commands of the list (draws, dispatches, copies, resolves):
//!   a move far from that use could begin there and end here (a split
//!   barrier), so the card would not drain for it;
//! - moves that undo the one before with no command between (a round trip
//!   that could go);
//! - the groups the moves come in: moves with no command between them are
//!   one drain of the card.
//!
//! Counted on the thread that records a list, by the commands it records
//! there (a list is recorded on one thread). Nothing changes what is
//! recorded.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether moves are counted.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_BARRIER_CENSUS")
}

/// Since the last line: moves, groups, by pair (7), by commands since the
/// last use (6: 0, 1, 2-3, 4-15, 16+, not seen), round trips, uses.
static STATS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

struct Seen {
    /// The command count at its last use in this list.
    last_use: u64,
    /// The command count at its last move, and the state that move left.
    moved_at: u64,
    moved_from: u32,
}

#[derive(Default)]
struct Here {
    list: usize,
    /// Commands recorded on this thread.
    cmd: u64,
    /// The command count at the list's last move.
    last_move: u64,
    seen: HashMap<usize, Seen>,
}

thread_local! {
    static HERE: RefCell<Here> = RefCell::new(Here::default());
}

/// A draw, dispatch, copy or resolve recorded on this thread.
pub(crate) fn command() {
    if !on() {
        return;
    }
    HERE.with(|h| h.borrow_mut().cmd += 1);
}

/// A use of host texture `texture` (any key the list keeps it by) in `list`
/// in state `after`, the list having it in `before` (`None`: its first use
/// in the list, which records no move).
pub(crate) fn used(list: usize, texture: usize, before: Option<u32>, after: u32) {
    if !on() {
        return;
    }
    HERE.with(|h| {
        let h = &mut *h.borrow_mut();
        if h.list != list {
            h.list = list;
            h.seen.clear();
            h.last_move = u64::MAX;
        }
        let cmd = h.cmd;
        STATS[16].fetch_add(1, Relaxed);
        let moved = before.filter(|&b| b != after);
        if let Some(b) = moved {
            STATS[0].fetch_add(1, Relaxed);
            if h.last_move != cmd {
                STATS[1].fetch_add(1, Relaxed);
                h.last_move = cmd;
            }
            STATS[2 + pair(b, after)].fetch_add(1, Relaxed);
            match h.seen.get(&texture) {
                Some(s) => {
                    STATS[9 + bucket(cmd.saturating_sub(s.last_use))].fetch_add(1, Relaxed);
                    if s.moved_at == cmd && s.moved_from == after {
                        STATS[15].fetch_add(1, Relaxed);
                    }
                }
                None => {
                    STATS[14].fetch_add(1, Relaxed);
                }
            }
        }
        let s = h.seen.entry(texture).or_insert(Seen {
            last_use: cmd,
            moved_at: u64::MAX,
            moved_from: u32::MAX,
        });
        s.last_use = cmd;
        if let Some(b) = moved {
            s.moved_at = cmd;
            s.moved_from = b;
        }
    });
}

/// The pair a move from `a` to `b` is counted under (D3D12 state bits):
/// shader read <-> unordered access, copy destination, copy source, depth,
/// render target, resolve, other.
fn pair(a: u32, b: u32) -> usize {
    const RT: u32 = 0x4;
    const UAV: u32 = 0x8;
    const DEPTH: u32 = 0x10 | 0x20;
    const SR: u32 = 0x40 | 0x80;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    const RESOLVE: u32 = 0x1000 | 0x2000;
    let either = |m: u32| a & m != 0 || b & m != 0;
    if (a & UAV != 0 && b & SR != 0) || (b & UAV != 0 && a & SR != 0) {
        0
    } else if either(COPY_DEST) {
        1
    } else if either(COPY_SOURCE) {
        2
    } else if either(DEPTH) {
        3
    } else if either(RT) {
        4
    } else if either(RESOLVE) {
        5
    } else {
        6
    }
}

/// Commands since the last use: 0, 1, 2-3, 4-15, 16+.
fn bucket(d: u64) -> usize {
    match d {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=15 => 3,
        _ => 4,
    }
}

/// The census's line with the frame lines, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "barrier census per frame (VICTORY_BARRIER_CENSUS): {:.0} uses of title textures' host copies, {:.0} moves in {:.0} groups (a drain each); by pair: shader read <-> unordered {:.0}, copy destination {:.0}, copy source {:.0}, depth {:.0}, render target {:.0}, resolve {:.0}, other {:.0}; commands since the texture's last use before its move: 0: {:.0}, 1: {:.0}, 2-3: {:.0}, 4-15: {:.0}, 16+: {:.0}, not seen in the list on this thread: {:.0}; moved back with no command between: {:.0}",
        s[16],
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        s[9],
        s[10],
        s[11],
        s[12],
        s[13],
        s[14],
        s[15]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_and_buckets() {
        assert_eq!(pair(0x40 | 0x80, 0x8), 0);
        assert_eq!(pair(0x8, 0x80), 0);
        assert_eq!(pair(0x400, 0xC0), 1);
        assert_eq!(pair(0x800, 0), 2);
        assert_eq!(pair(0xC0, 0x10), 3);
        assert_eq!(pair(0x4, 0xC0), 4);
        assert_eq!(pair(0x1000, 0xC0), 5);
        assert_eq!(pair(0x1, 0xC0), 6);
        assert_eq!(
            [0, 1, 2, 3, 4, 15, 16, 1000].map(bucket),
            [0, 1, 2, 2, 3, 3, 4, 4]
        );
    }
}
