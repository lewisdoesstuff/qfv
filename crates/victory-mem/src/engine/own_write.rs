//! Our own stores into a CPU watch's range without a fault
//! (vk-eliminate-11mb-cpu-watch): the engine's side of
//! `guard/own_write.rs`, whose module doc has the why and the rules.

use super::{CpuWatch, Engine};
use crate::guard::own_write::{self, OwnMiss, OwnWrites};
// The map is shared with the backend outside any model (never loom's).
use std::sync::Arc;

impl Engine {
    /// CPU watch `w`'s own-store map (the same one at every ask while the
    /// watch lives). `None`: an inert handle or a watch that is gone. The
    /// caller keeps it for [`write_own`](Engine::write_own); after the watch
    /// goes, every store through it is left to the title address.
    pub fn own_writes(&self, w: CpuWatch) -> Option<Arc<OwnWrites>> {
        if w.0 == 0 {
            return None;
        }
        self.guards.own_writes(w.0)
    }

    /// Stores `src` at title address `va` (inside `own`'s watched range):
    /// our own store, whose meaning the caller takes care of itself (it
    /// mirrors what it wrote), so the watch need not hear of it. Through the
    /// pages' section views when every page of it may (the units stay armed
    /// and are not reported); true then. False: the caller stores all of
    /// `src` at `va` itself, which faults and is recorded as before (the
    /// pages before the one that may not can hold their part already: the
    /// same bytes).
    ///
    /// **Locks.** None on the way that succeeds (a look at a page not seen
    /// since it changed takes the guard table's lock twice, and asks
    /// [`PageBytes::alias`](super::PageBytes::alias) with no lock held). The
    /// caller has read `src` already (a fault while a store is in flight
    /// could wait for a lock whose holder waits for that store).
    pub fn write_own(&self, own: &Arc<OwnWrites>, va: u64, src: &[u8]) -> bool {
        // One look per page the bytes span, at most, then the store.
        let pages = (src.len() as u64).div_ceil(crate::PAGE) as usize + 2;
        for _ in 0..pages {
            match own.try_write(va, src) {
                Ok(()) => {
                    own_write::count(own_write::C_ALIAS, 1);
                    own_write::count(own_write::C_ALIAS_BYTES, src.len() as u64);
                    return true;
                }
                Err(OwnMiss::NotOurs) => return false,
                Err(OwnMiss::Title) => break,
                Err(OwnMiss::Unknown(j)) => self.own_look(own, j),
            }
        }
        own_write::count(own_write::C_TITLE, 1);
        false
    }

    /// Looks at page `j` of `own`: finds its alias if own stores may go
    /// there, and sets the slot (or leaves it unknown when the page changed
    /// meanwhile).
    fn own_look(&self, own: &Arc<OwnWrites>, j: usize) {
        own_write::count(own_write::C_FILLS, 1);
        let Some(page) = self.guards.own_probe(own, j) else {
            return;
        };
        let alias = self
            .page_bytes
            .get()
            .and_then(|b| b.alias(page))
            .map(|p| p.as_ptr() as usize);
        if self.guards.own_commit(own, j, page, alias) {
            own_write::count(own_write::C_FILLED, 1);
        }
    }
}
