//! The CPU's writes to texture sources in the title's large-page pools, found
//! by content (`VICTORY_TITLE_LARGE_PAGES`, `victory_hle` xmem's `large`).
//!
//! The kernel's write watch works by the page, and there a page is 2 MiB: any
//! store near a texture would mark it. A false mark is not only wasted work:
//! the release hook would upload the source's bytes over what the card has
//! written since. So each 4 KiB of such a source has a print (a hash of its
//! bytes), taken when the texture is made. In the 2 MiB pages the kernel says
//! were written, a pass reports the 4 KiB pages whose print has changed. The rest of the harvest sees 4 KiB pages as before. A
//! store of the bytes that are there already is not reported: nothing changed.
//!
//! The first print is taken at the texture's registration, before its first
//! upload reads the source, so a store after it is seen by the next pass.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use super::sources::GRAIN;

/// Page address -> the print of its bytes when last looked at.
#[derive(Default)]
pub(super) struct Prints {
    pages: Mutex<HashMap<u64, u128>>,
}

/// The pages of `[start, end)`, rounded out.
fn pages(start: u64, end: u64) -> impl Iterator<Item = u64> {
    (start / GRAIN * GRAIN..end).step_by(GRAIN as usize)
}

impl Prints {
    /// Held over a change to the set of ranges together with its prints, so
    /// that no pass sees one without the other.
    pub(super) fn lock(&self) -> MutexGuard<'_, HashMap<u64, u128>> {
        self.pages.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Takes the prints of `[start, end)` where there is none (a page another
    /// texture shares keeps its own: a store not yet reported stays seen).
    pub(super) fn begin(
        held: &mut HashMap<u64, u128>,
        (start, end): (u64, u64),
        print: impl Fn(u64) -> u128,
    ) {
        for p in pages(start, end) {
            held.entry(p).or_insert_with(|| print(p));
        }
    }

    /// Drops the prints of `[start, end)` except of pages `kept` still covers.
    pub(super) fn end(
        held: &mut HashMap<u64, u128>,
        (start, end): (u64, u64),
        kept: impl Fn(u64) -> bool,
    ) {
        for p in pages(start, end) {
            if !kept(p) {
                held.remove(&p);
            }
        }
    }

    /// The pages of `[start, end)` whose bytes have changed since they were
    /// last looked at, appended to `out` as `(start, bytes)`, neighbours
    /// merged. Pages without a print belong to no texture and are skipped.
    pub(super) fn changed(
        &self,
        (start, end): (u64, u64),
        print: impl Fn(u64) -> u128,
        out: &mut Vec<(u64, u64)>,
    ) {
        Self::changed_in(&mut self.lock(), (start, end), print, out);
    }

    /// [`Prints::changed`] with the lock held.
    pub(super) fn changed_in(
        held: &mut HashMap<u64, u128>,
        (start, end): (u64, u64),
        print: impl Fn(u64) -> u128,
        out: &mut Vec<(u64, u64)>,
    ) {
        for p in pages(start, end) {
            let Some(old) = held.get_mut(&p) else {
                continue;
            };
            let new = print(p);
            if *old == new {
                continue;
            }
            *old = new;
            match out.last_mut() {
                Some((s, l)) if *s + *l == p => *l += GRAIN,
                _ => out.push((p, GRAIN)),
            }
        }
    }
}

/// The print of the 4 KiB at `at`.
///
/// # Safety
///
/// `[at, at + 4096)` is committed and readable, and stays so for the call.
#[cfg(windows)]
pub(super) unsafe fn print_of(at: u64) -> u128 {
    // The title may be writing: copied first, so the hash reads bytes that
    // hold still. A torn copy differs from what the store leaves, and the
    // next pass sees that.
    let mut bytes = [0u8; GRAIN as usize];
    // SAFETY: the caller's contract.
    unsafe {
        std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), bytes.len());
    }
    twox_hash::XxHash3_128::oneshot(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn a_page_is_reported_once_for_each_change_and_only_while_a_texture_is_there() {
        let memory = RefCell::new(HashMap::<u64, u128>::new());
        let print = |p: u64| memory.borrow().get(&p).copied().unwrap_or(0);
        let prints = Prints::default();
        let look = |a: u64, b: u64| {
            let mut out = Vec::new();
            prints.changed((a, b), print, &mut out);
            out
        };
        // Written before the texture is made: its first upload reads it.
        memory.borrow_mut().insert(0x1_1000, 7);
        Prints::begin(&mut prints.lock(), (0x1_0000, 0x1_3800), print);
        assert_eq!(look(0, 0x10_0000), vec![]);
        // Two neighbouring pages change, and one no texture covers.
        for p in [0x1_1000, 0x1_2000, 0x1_4000] {
            memory.borrow_mut().insert(p, 9);
        }
        assert_eq!(look(0, 0x10_0000), vec![(0x1_1000, 0x2000)]);
        assert_eq!(look(0, 0x10_0000), vec![]);
        // The same bytes again: nothing.
        memory.borrow_mut().insert(0x1_1000, 9);
        assert_eq!(look(0, 0x10_0000), vec![]);
        // A second texture shares the last page, which has just changed: the
        // change is still reported.
        memory.borrow_mut().insert(0x1_3000, 5);
        Prints::begin(&mut prints.lock(), (0x1_3800, 0x1_5000), print);
        assert_eq!(look(0, 0x10_0000), vec![(0x1_3000, 0x1000)]);
        // The first one goes: the shared page stays looked at.
        Prints::end(&mut prints.lock(), (0x1_0000, 0x1_3800), |p| p >= 0x1_3000);
        for p in [0x1_0000, 0x1_3000] {
            memory.borrow_mut().insert(p, 11);
        }
        assert_eq!(look(0, 0x10_0000), vec![(0x1_3000, 0x1000)]);
    }
}
