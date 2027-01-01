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
//! **Who waits.** The title thread's pass only tries the lock: a piece it
//! cannot have at once is the sweep's (`large.rs` keeps its page noted). The
//! sweep hashes with no lock held, since it runs below the title's threads
//! and may lose its processor at any point; it then takes the lock to compare,
//! and hashes again if anything else had it meanwhile ([`Prints::turn`]).
//!
//! The first print is taken at the texture's registration, before its first
//! upload reads the source, so a store after it is seen by the next pass.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard};

use super::sources::GRAIN;

/// Page address -> the print of its bytes when last looked at.
#[derive(Default)]
pub(super) struct Prints {
    pages: Mutex<HashMap<u64, u128>>,
    /// Moves with every hold that changes prints or the bytes under them
    /// ([`Held`]): odd while one is under way.
    turn: AtomicU64,
}

/// The lock, held to change the ranges, the prints or the bytes under them.
pub(super) struct Held<'a> {
    pub(super) pages: MutexGuard<'a, HashMap<u64, u128>>,
    turn: &'a AtomicU64,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        // Before the guard goes: who has the lock next sees the turn moved.
        self.turn.fetch_add(1, SeqCst);
    }
}

/// The pages of `[start, end)`, rounded out.
fn pages(start: u64, end: u64) -> impl Iterator<Item = u64> {
    (start / GRAIN * GRAIN..end).step_by(GRAIN as usize)
}

impl Prints {
    /// Held over a change to the set of ranges together with its prints, so
    /// that no pass sees one without the other.
    pub(super) fn lock(&self) -> Held<'_> {
        self.hold(self.pages.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// [`Prints::lock`], or nothing if somebody has it.
    pub(super) fn try_lock(&self) -> Option<Held<'_>> {
        match self.pages.try_lock() {
            Ok(pages) => Some(self.hold(pages)),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(self.hold(e.into_inner())),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    fn hold<'a>(&'a self, pages: MutexGuard<'a, HashMap<u64, u128>>) -> Held<'a> {
        self.turn.fetch_add(1, SeqCst);
        Held {
            pages,
            turn: &self.turn,
        }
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

    /// The sweep's [`Prints::changed_in`]: `read` hashes the pages of
    /// `[start, end)` in order with no lock held (`false`: the memory is
    /// gone). A few tries undisturbed, then under the lock.
    pub(super) fn changed_apart(
        &self,
        (start, end): (u64, u64),
        read: impl Fn(&mut Vec<u128>) -> bool,
        out: &mut Vec<(u64, u64)>,
    ) {
        let mut new = Vec::new();
        for _ in 0..4 {
            let turn = self.turn.load(SeqCst);
            if turn % 2 == 1 {
                std::thread::yield_now();
                continue;
            }
            new.clear();
            if !read(&mut new) {
                return;
            }
            let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
            if self.turn.load(SeqCst) == turn {
                let at = |p: u64| new[((p - start / GRAIN * GRAIN) / GRAIN) as usize];
                Self::changed_in(&mut pages, (start, end), at, out);
                return;
            }
        }
        let mut held = self.lock();
        new.clear();
        if read(&mut new) {
            let at = |p: u64| new[((p - start / GRAIN * GRAIN) / GRAIN) as usize];
            Self::changed_in(&mut held.pages, (start, end), at, out);
        }
    }

    /// The pages of `[start, end)` whose bytes have changed since they were
    /// last looked at, appended to `out` as `(start, bytes)`, neighbours
    /// merged. Pages without a print belong to no texture and are skipped.
    pub(super) fn changed_in(
        held: &mut HashMap<u64, u128>,
        (start, end): (u64, u64),
        print: impl Fn(u64) -> u128,
        out: &mut Vec<(u64, u64)>,
    ) {
        if held.is_empty() {
            return;
        }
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
    // next pass sees that. Use `MaybeUninit` to skip a redundant 4 KiB memset
    // immediately before overwriting every byte.
    let mut bytes = std::mem::MaybeUninit::<[u8; GRAIN as usize]>::uninit();
    // SAFETY: the caller's contract guarantees `[at, at + GRAIN)` is readable,
    // and `copy_nonoverlapping` initializes all `GRAIN` bytes before `assume_init`.
    let bytes = unsafe {
        std::ptr::copy_nonoverlapping(
            at as *const u8,
            bytes.as_mut_ptr().cast::<u8>(),
            GRAIN as usize,
        );
        bytes.assume_init()
    };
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
            Prints::changed_in(&mut prints.lock().pages, (a, b), print, &mut out);
            out
        };
        // Written before the texture is made: its first upload reads it.
        memory.borrow_mut().insert(0x1_1000, 7);
        Prints::begin(&mut prints.lock().pages, (0x1_0000, 0x1_3800), print);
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
        Prints::begin(&mut prints.lock().pages, (0x1_3800, 0x1_5000), print);
        assert_eq!(look(0, 0x10_0000), vec![(0x1_3000, 0x1000)]);
        // The first one goes: the shared page stays looked at.
        Prints::end(&mut prints.lock().pages, (0x1_0000, 0x1_3800), |p| {
            p >= 0x1_3000
        });
        for p in [0x1_0000, 0x1_3000] {
            memory.borrow_mut().insert(p, 11);
        }
        assert_eq!(look(0, 0x10_0000), vec![(0x1_3000, 0x1000)]);
    }

    /// The sweep hashes with no lock: a landing (or a pass that found a
    /// change) meanwhile makes it look again, so old or half-stored bytes are
    /// never taken for a change.
    #[test]
    fn a_landing_while_the_sweep_hashes_is_not_a_change() {
        let prints = Prints::default();
        let bytes = RefCell::new([1u128, 1]);
        let range = (0x1_0000, 0x1_2000);
        Prints::begin(&mut prints.lock().pages, range, |_| 1);
        let looks = RefCell::new(0);
        let mut out = Vec::new();
        let read = |new: &mut Vec<u128>| {
            *looks.borrow_mut() += 1;
            new.push(bytes.borrow()[0]);
            if *looks.borrow() == 1 {
                // Between the two pages: a landing stores both and takes its
                // own bytes as seen.
                let mut held = prints.lock();
                *bytes.borrow_mut() = [2, 2];
                for p in [0x1_0000, 0x1_1000] {
                    held.pages.insert(p, 2);
                }
            }
            new.push(bytes.borrow()[1]);
            true
        };
        prints.changed_apart(range, read, &mut out);
        assert_eq!((out.clone(), *looks.borrow()), (vec![], 2));
        // A store of the title's is found.
        bytes.borrow_mut()[1] = 3;
        prints.changed_apart(range, read, &mut out);
        assert_eq!(out, vec![(0x1_1000, 0x1000)]);
        // Memory that is gone is left alone.
        out.clear();
        prints.changed_apart(range, |_| false, &mut out);
        assert_eq!(out, vec![]);
        // Whoever only tries does not wait.
        let held = prints.lock();
        assert!(prints.try_lock().is_none());
        drop(held);
        assert!(prints.try_lock().is_some());
    }
}
