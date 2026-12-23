//! The pages of the title's GPU page pool, published when a command list is
//! closed (an experiment; it needs the heap feed's check to pass first).
//!
//! **What it is for.** The title writes constants and descriptor tables into
//! a 174 MiB ring that the card reads. QFV finds the written pages with the
//! kernel's write watch, which costs the title a page fault for each page after
//! each look: 5.5 thread-ms a frame with the look itself. The heap feed
//! (victory-gpu `heap_feed`) can learn them from the title instead. Its first
//! hooks announce each range when it is **handed out** ([`crate::heap_feed_hook`]).
//! That failed: a range may be filled long after, so 11–14% of the written
//! pages were missed and 60–72% too many were read.
//!
//! **The change.** A context carves its allocations downward from the end of a
//! page, and every list of the title is closed in one of two places
//! ([`CLOSE`]), always before it is submitted. What a list wrote into its
//! context's pages is final then. So for each context this publishes:
//! - at a close, `[top, what was published last)` of its page, and the rest of
//!   the pages that it left since the last close;
//! - at a page take ([`TAKE`]), nothing yet: the page that is left is kept for
//!   the close.
//!
//! That is one range a list and one a page, instead of one an allocation.
//!
//! **What it does not cover**, by reading the code: a thread's batch of cull
//! records that stays open across a close, and tables that one context builds
//! and another one's list uses first. The pool is one of the ring's three
//! parts; the other two have writers at any time and keep the write watch.
//!
//! **How to use it.**
//! 1. `VICTORY_HOOK_POOL_CLOSE=1 VICTORY_VK_HEAP_CHECK=1
//!    VICTORY_VK_HEAP_FEED_COVER=pool`: the kernel is still asked about
//!    everything, and the log counts what this missed. `late` and `unfed` must
//!    both be 0 in the house and in a drive.
//! 2. Only then the same with `VICTORY_VK_HEAP_FEED=1` in place of the check:
//!    the pool is no longer watched.
//!
//! Without the heap feed's switches it is left out, also from the parity
//! group. It replaces the feed's hooks at hand-out.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "pool-close",
    switch: "VICTORY_HOOK_POOL_CLOSE",
    class: Class::Parity,
    what: "GPU page pool: written pages published when a list is closed (heap feed)",
    plan,
    live: None,
    report: Some(report),
};

/// After a list is closed, for the graphics and the compute allocator of a
/// context (`rsi`): `mov [rsi+48h], 0 ; lea rax, [rsi+68h] ; mov rcx,
/// [rsi+68h]`. The branch that skips the error path lands on the first byte.
const CLOSE: [usize; 2] = [0x72C1, 0x10_E101];
const CLOSE_CODE: [u8; 16] = [
    0x48, 0xC7, 0x46, 0x48, 0x00, 0x00, 0x00, 0x00, // mov qword [rsi+48h], 0
    0x48, 0x8D, 0x46, 0x68, // lea rax, [rsi+68h]
    0x48, 0x8B, 0x4E, 0x68, // mov rcx, [rsi+68h]
];
/// After the pool gave a context (`rsi`) a page: `rax` is its record, `[r14]`
/// its start. The allocator still has the old page.
const TAKE: [usize; 2] = [0x4A53, 0x3_1C33];
const TAKE_CODE: [u8; 15] = [
    0xF0, 0x81, 0x07, 0x00, 0x01, 0x00, 0x00, // lock add dword [rdi], 100h
    0x48, 0xC7, 0x40, 0x18, 0xFE, 0xFF, 0xFF, 0xFF, // mov qword [rax+18h], -2
];
/// Where the two allocators lie in a context.
const GRAPHICS: usize = 0x1_2780;
const COMPUTE: usize = 0x1_2300;
/// In an allocator: the record of its page (0: none) and its top.
const RECORD: usize = 0x88;
const TOP: usize = 0x90;
/// In a page's record: its start.
const START: usize = 0x10;
/// The pool's page size (a `u32`).
const PAGE_SIZE: usize = 0x75D_F1CC;

/// Where to publish: the feed's ring, as victory-mem's `producer_addrs` gives
/// it.
struct Ring {
    head: usize,
    slots: usize,
    mask: u32,
}

static RING: OnceLock<Ring> = OnceLock::new();
static PUBLISHED: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether the switch asks for this in place of the hooks at hand-out.
pub fn asked() -> bool {
    super::parity_asked(HOOK.switch)
}

/// The heap feed is on, and this is its ring. Before [`super::install_asked`].
pub fn feed(head: usize, slots: usize, mask: u32) {
    let _ = RING.set(Ring { head, slots, mask });
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    if RING.get().is_none() {
        return Err(Refused::NotNeeded("the heap feed is off"));
    }
    let back = |at: usize, len: usize| super::plan::far_jump(d.image.base + at + len);
    let mut stubs = Vec::new();
    for at in CLOSE {
        // mov rcx, rsi ; call hook ; the title's three ; jump back
        let mut c = vec![0x48, 0x89, 0xF1];
        c.extend(call(closed as *const () as usize));
        c.extend(CLOSE_CODE);
        c.extend(back(at, CLOSE_CODE.len()));
        stubs.push(("list closed", at, &CLOSE_CODE[..], c));
    }
    let taken = [
        took_graphics as *const () as usize,
        took_compute as *const () as usize,
    ];
    for (at, hook) in TAKE.into_iter().zip(taken) {
        // The title's two ; keep rax ; hook(rsi, [r14]) ; jump back
        let mut c = TAKE_CODE.to_vec();
        c.extend([0x48, 0x83, 0xEC, 0x30]); // sub rsp, 30h
        c.extend([0x48, 0x89, 0x44, 0x24, 0x20]); // mov [rsp+20h], rax
        c.extend([0x48, 0x89, 0xF1]); // mov rcx, rsi
        c.extend([0x49, 0x8B, 0x16]); // mov rdx, [r14]
        c.extend(call(hook));
        c.extend([0x48, 0x8B, 0x44, 0x24, 0x20]); // mov rax, [rsp+20h]
        c.extend([0x48, 0x83, 0xC4, 0x30]); // add rsp, 30h
        c.extend(back(at, TAKE_CODE.len()));
        stubs.push(("page taken", at, &TAKE_CODE[..], c));
    }
    for (what, at, old, stub) in stubs {
        let to = d.place(&stub);
        let mut new = vec![0xE9]; // jmp stub ; int3
        new.extend(d.rel32(what, at + 5, to)?);
        d.code(what, at, old, &new)?;
    }
    Ok("two closes, two page takes".into())
}

/// `call hook` with its address in the code: `call [rip+2] ; jmp +8 ; dq hook`.
fn call(hook: usize) -> Vec<u8> {
    let mut c = vec![0xFF, 0x15, 0x02, 0, 0, 0, 0xEB, 0x08];
    c.extend((hook as u64).to_le_bytes());
    c
}

fn report() -> String {
    format!(
        "{} ranges, {} MB published",
        PUBLISHED.load(Relaxed),
        BYTES.load(Relaxed) >> 20
    )
}

/// What one allocator has written and not published.
#[derive(Default, Debug)]
struct Allocator {
    /// The start of its page (0: none), and the lowest byte published of it.
    page: usize,
    from: usize,
    /// What it left behind in pages since the last close.
    left: Vec<(usize, usize)>,
}

impl Allocator {
    /// The unpublished part of the page at `page` (`size` bytes) down to
    /// `top`.
    fn part(&self, page: usize, size: usize, top: usize) -> Option<(usize, usize)> {
        // A page that was there before the hooks: all of it.
        let from = if self.page == page {
            self.from
        } else {
            page + size
        };
        (top < from).then_some((top, from))
    }

    /// The allocator goes from `old` (its page's start and top) to the page at
    /// `new`.
    fn take(&mut self, old: Option<(usize, usize)>, new: usize, size: usize) {
        if let Some((page, top)) = old {
            self.left.extend(self.part(page, size, top));
        }
        self.page = new;
        self.from = new + size;
    }

    /// A list was closed with the allocator at `now`: hands out what it wrote.
    fn close(
        &mut self,
        now: Option<(usize, usize)>,
        size: usize,
        mut publish: impl FnMut(usize, usize),
    ) {
        for (start, end) in self.left.drain(..) {
            publish(start, end);
        }
        if let Some((page, top)) = now {
            if let Some((start, end)) = self.part(page, size, top) {
                publish(start, end);
            }
            self.page = page;
            self.from = top;
        }
    }
}

static ALLOCATORS: Mutex<Option<HashMap<usize, Allocator>>> = Mutex::new(None);

/// Runs `f` with what is known of the allocator at `at`, its page and top now,
/// and the page size.
fn with(at: usize, f: impl FnOnce(&mut Allocator, Option<(usize, usize)>, usize)) {
    // SAFETY: an allocator of a live context, used by this thread alone, its
    // page's record, and a word of the title's `.data`.
    let (now, size) = unsafe {
        let record = *((at + RECORD) as *const usize);
        let top = *((at + TOP) as *const usize);
        let now = (record != 0).then(|| (*((record + START) as *const usize), top));
        (now, *(title(PAGE_SIZE) as *const u32) as usize)
    };
    let mut all = ALLOCATORS.lock().unwrap_or_else(|e| e.into_inner());
    let known = all.get_or_insert_with(HashMap::new).entry(at).or_default();
    f(known, now, size);
}

/// A list of the allocator at `at` was closed.
extern "win64" fn closed(at: usize) {
    with(at, |a, now, size| a.close(now, size, publish));
}

extern "win64" fn took_graphics(context: usize, page: usize) {
    with(context + GRAPHICS, |a, old, size| a.take(old, page, size));
}

extern "win64" fn took_compute(context: usize, page: usize) {
    with(context + COMPUTE, |a, old, size| a.take(old, page, size));
}

/// Announces `[start, end)` in the feed's ring, as its machine-code producers
/// do: a ticket, the range, then the ticket plus one.
fn publish(start: usize, end: usize) {
    let Some(ring) = RING.get() else {
        return;
    };
    // SAFETY: the ring lives as long as the process; its slots are 32 bytes.
    unsafe {
        let ticket = (*(ring.head as *const AtomicU64)).fetch_add(1, Ordering::AcqRel);
        let slot = ring.slots + 32 * (ticket & u64::from(ring.mask)) as usize;
        let word = |i: usize| &*((slot + 8 * i) as *const AtomicU64);
        word(0).store(start as u64, Relaxed);
        word(1).store(end as u64, Relaxed);
        word(2).store(ticket + 1, Ordering::Release);
    }
    PUBLISHED.fetch_add(1, Relaxed);
    BYTES.fetch_add((end - start) as u64, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 0x1000;

    fn closed_at(a: &mut Allocator, now: Option<(usize, usize)>) -> Vec<(usize, usize)> {
        let mut out = vec![];
        a.close(now, SIZE, |s, e| out.push((s, e)));
        out
    }

    #[test]
    fn a_close_publishes_what_was_written_since_the_last_one() {
        let mut a = Allocator::default();
        assert_eq!(closed_at(&mut a, None), [], "no page yet");
        a.take(None, 0x10000, SIZE);
        // Three lists in one page, the second without an allocation.
        assert_eq!(
            closed_at(&mut a, Some((0x10000, 0x10E00))),
            [(0x10E00, 0x11000)]
        );
        assert_eq!(closed_at(&mut a, Some((0x10000, 0x10E00))), []);
        assert_eq!(
            closed_at(&mut a, Some((0x10000, 0x10800))),
            [(0x10800, 0x10E00)]
        );
    }

    #[test]
    fn a_page_that_is_left_is_published_at_the_close() {
        let mut a = Allocator::default();
        a.take(None, 0x10000, SIZE);
        closed_at(&mut a, Some((0x10000, 0x10C00)));
        // Two pages in one list: the rest of the first, all of the second.
        a.take(Some((0x10000, 0x10100)), 0x30000, SIZE);
        a.take(Some((0x30000, 0x30040)), 0x20000, SIZE);
        assert_eq!(
            closed_at(&mut a, Some((0x20000, 0x20F00))),
            [(0x10100, 0x10C00), (0x30040, 0x31000), (0x20F00, 0x21000)]
        );
        assert_eq!(closed_at(&mut a, Some((0x20000, 0x20F00))), []);
    }

    #[test]
    fn a_page_from_before_the_hooks_is_published_whole() {
        let mut a = Allocator::default();
        assert_eq!(
            closed_at(&mut a, Some((0x50000, 0x50300))),
            [(0x50300, 0x51000)]
        );
        // The pool gives a page back that this allocator had once.
        a.take(Some((0x50000, 0x50200)), 0x60000, SIZE);
        a.take(Some((0x60000, 0x60000)), 0x50000, SIZE);
        assert_eq!(
            closed_at(&mut a, Some((0x50000, 0x50F80))),
            [(0x50200, 0x50300), (0x60000, 0x61000), (0x50F80, 0x51000)]
        );
    }
}
