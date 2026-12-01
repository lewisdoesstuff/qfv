//! `VICTORY_REPLAY_CACHE` (toggled!, on; `=0` off; flips in-run; landed on
//! run 951: -1.7 ms, t=-3.2, 4/4): the replay's
//! per-call work on the defer threads (cpath, main 11-30; run 861's ETW:
//! 216 thread-ms a frame of replay, `State::tables` 128 of it,
//! cpath/frame-chain-861-2026-11-30.md "Replay").
//!
//! - #1: a table the list bound already (its cache of tables made afresh,
//!   or R2.4's at their title slots) keeps the views its slots were found
//!   to hold, so a hit does not look each one up again (`table_again`:
//!   23.6 ms a frame, `view_at` 13.9 of it). A hit means the table's record
//!   words are those of the first bind (compared there); a kept view is
//!   used only while its slot holds the same words and those still name it
//!   (`descriptor::record_still_names`: constant and placed views are held
//!   whole in their words, an entry's generation is checked against
//!   `LIVE`). What a view needs for the draw (`readable`) is done every
//!   time, as before.
//! - #4 (with it): the table caches hashed by their key's words, not SipHash
//!   (`VICTORY_TABLES_TIGHT` on with it).
//! - #2 (with it): answers and views kept past changes of the copies' tables
//!   that did not touch their memory (run 946: ~1-2 changes a frame, title
//!   buffers registered and released, each emptied every thread's kept
//!   table buffer views, 8.4k of the 14k made a frame made again, and its
//!   memory of shadow look-ups, 30k of 106k asks a frame to the tables).
//!   `crate::shadow` logs the memory each change touched
//!   (`shadow::untouched`); a kept answer or view from an earlier count is
//!   used only if none of the changes since touched it and the log still
//!   holds them all, else asked or made again.
//!
//! Counters on one line every 2^20 asks (release builds too).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::View;

/// Whether the replay's caches are used now.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_REPLAY_CACHE", on)
}

/// [kept view used, looked up and kept, kept one gone stale, a table view
/// kept past a change, one made again].
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static ASKS: AtomicU64 = AtomicU64::new(0);

/// #2: a kept table buffer view used after changes of the copies' tables
/// that did not touch it (`descriptor::host::table_views`).
pub(crate) const VIEW_KEPT: usize = 3;
/// #2: a kept table buffer view made again (a change touched it).
pub(crate) const VIEW_REMADE: usize = 4;

thread_local! {
    /// This thread's counts not yet added to [`COUNTS`], and how many.
    static LOCAL: std::cell::Cell<([u64; 5], u32)> = const { std::cell::Cell::new(([0; 5], 0)) };
}

/// Counted on the calling thread and added to the shared counts once in
/// [`BATCH`]: two shared adds a call, from the pool's threads at once, were
/// 7.1 thread-ms a frame in run 961 (cpath, 12-01).
const BATCH: u32 = 4096;

pub(crate) fn count(what: usize) {
    let full = LOCAL.with(|l| {
        let (mut c, n) = l.get();
        c[what] += 1;
        if n + 1 < BATCH {
            l.set((c, n + 1));
            None
        } else {
            l.set(([0; 5], 0));
            Some(c)
        }
    });
    let Some(c) = full else {
        return;
    };
    for (i, &v) in c.iter().enumerate() {
        if v != 0 {
            COUNTS[i].fetch_add(v, Relaxed);
        }
    }
    let before = ASKS.fetch_add(u64::from(BATCH), Relaxed);
    if before >> 20 != (before + u64::from(BATCH)) >> 20 {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
        tracing::info!(
            "replay cache (VICTORY_REPLAY_CACHE): since the last line, table slots' views {} kept and used, {} looked up, {} kept but gone stale; table buffer views {} kept past changes of the copies' tables, {} made again",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4]
        );
    }
}

/// One bound table's slots: per slot, the record words a view was found
/// under and the view (`None`: not asked yet).
#[derive(Default)]
pub(crate) struct Resolved {
    slots: Vec<Option<([u32; 3], Option<View>)>>,
}

impl Resolved {
    /// The view at slot `k` of the table at `table` (as
    /// `descriptor::view(table + 32 k)`), kept while it is still the one.
    pub(crate) fn view(&mut self, table: u64, k: u32) -> Option<&View> {
        let k = k as usize;
        if self.slots.len() <= k {
            self.slots.resize(k + 1, None);
        }
        let handle = table + k as u64 * 32;
        let words = crate::descriptor::record_words(handle);
        let kept = matches!(&self.slots[k], Some((w, _)) if *w == words)
            && crate::descriptor::record_still_names(words);
        if kept {
            count(0);
        } else {
            count(if self.slots[k].is_some() { 2 } else { 1 });
            self.slots[k] = Some((words, crate::descriptor::view(handle)));
        }
        self.slots[k].as_ref().and_then(|(_, view)| view.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_whose_words_change_is_looked_up_again() {
        // A slot that holds no record of ours: no view, and asked again
        // once its words change.
        let mut slots = vec![[0u32; 8]; 2];
        let table = slots.as_mut_ptr() as u64;
        let mut r = Resolved::default();
        assert!(r.view(table, 1).is_none());
        let before = r.slots[1].as_ref().map(|(w, _)| *w);
        slots[1][0] = 7;
        assert!(r.view(table, 1).is_none());
        let after = r.slots[1].as_ref().map(|(w, _)| *w);
        assert_ne!(before, after);
        assert_eq!(after.map(|w| w[0]), Some(7));
    }
}
