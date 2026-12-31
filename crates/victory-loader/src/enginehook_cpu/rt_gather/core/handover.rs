//! The hand-over of a walk's blocks from those who look to the commit.
//!
//! The commit takes the blocks in the walk's order, on the walk's
//! thread. The look of a block may be made by a helper on another
//! thread, or by the walk's thread itself: whoever takes a block looks
//! into rows that are that block's alone and marks it ready. The
//! walk's thread never waits for a block: one that nobody has taken it
//! takes itself; for one a helper holds it first looks at the next
//! free block, and if the helper is still not done it looks at the
//! block itself into rows of its own and the helper's answer is
//! dropped. So a helper that is slow or never comes costs its help and
//! nothing else. A helper whose block was dropped is told so
//! ([`Hold::on`]) and stops looking at it.
//!
//! One locked instruction a block (the claim), none a record or a
//! call. A block's rows and each helper's seat are on lines of their
//! own.
//!
//! The walk ends ([`Board::close`]) only when no helper is inside: what
//! the look reads is the title's for the walk's time and no longer. By
//! then every block a helper still holds has been dropped, so one that
//! has a processor is out within a few records. One the system has taken
//! the processor from cannot be hurried by turning: the walk's thread
//! turns for [`TURNING`] at most, then has the helper lifted above the
//! threads that keep it off (the caller's `lift`) and sleeps until the
//! helper is out, so that its own processor is free too. A helper that never leaves is
//! named ([`Board::close_within`]), not passed over.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// A block's state once it is claimed.
const HELD: u8 = 0;
const READY: u8 = 1;
const DROPPED: u8 = 2;

#[repr(align(128))]
struct Slot<B> {
    state: AtomicU8,
    rows: UnsafeCell<B>,
}

/// Where a helper is: outside every walk, inside one, or inside one whose
/// thread sleeps until it is out.
const OUT: u8 = 0;
const INSIDE: u8 = 1;
const AWAITED: u8 = 2;

/// How long the close turns before it sleeps: more than the few records a
/// running helper still looks at, and about what a sleep and a wake cost.
pub const TURNING: Duration = Duration::from_micros(20);

/// One helper's word, and the walk's thread to wake when it is
/// [`AWAITED`].
#[repr(align(128))]
struct Seat {
    state: AtomicU8,
    walker: UnsafeCell<Option<Thread>>,
}

/// A helper's hold on the block it looks at.
pub struct Hold<'a>(&'a AtomicU8);

impl Hold<'_> {
    /// Whether the block is still the helper's: once the walk's thread has
    /// dropped it nobody reads the rows, and the look may stop anywhere.
    /// A plain load of the block's own line.
    #[inline]
    pub fn on(&self) -> bool {
        self.0.load(Relaxed) == HELD
    }
}

#[repr(align(128))]
struct Claim(AtomicUsize);

/// The blocks of one walk at a time. `B`: a block's rows.
pub struct Board<B> {
    slots: Box<[Slot<B>]>,
    seats: Box<[Seat]>,
    /// The first block nobody has claimed.
    next: Claim,
    /// The walk's blocks; 0 between walks.
    blocks: AtomicUsize,
}

// SAFETY: a block's rows are reached only by the one that claimed the
// block (`next` gives each number once) until it is marked ready, and
// after that only by the walk's thread; `B` goes from thread to thread.
// A seat's `walker` is written by the walk's thread before it marks the
// seat awaited and read by the helper after it has seen that mark and
// before it takes it away.
unsafe impl<B: Send> Sync for Board<B> {}

/// How the walk's thread got a block: from the board's rows, or looked
/// at by itself into its own after a helper was too slow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Board,
    Own,
}

impl<B> Board<B> {
    /// Room for `blocks` blocks and `helpers` helpers.
    pub fn new(blocks: usize, helpers: usize, mut rows: impl FnMut() -> B) -> Self {
        Self {
            slots: (0..blocks)
                .map(|_| Slot {
                    state: AtomicU8::new(HELD),
                    rows: UnsafeCell::new(rows()),
                })
                .collect(),
            seats: (0..helpers)
                .map(|_| Seat {
                    state: AtomicU8::new(OUT),
                    walker: UnsafeCell::new(None),
                })
                .collect(),
            next: Claim(AtomicUsize::new(0)),
            blocks: AtomicUsize::new(0),
        }
    }

    /// How many blocks a walk can put on the board.
    pub fn room(&self) -> usize {
        self.slots.len()
    }

    /// The walk's thread, at the walk's begin: `blocks` blocks are free
    /// to take (at most [`Board::room`]). Only after [`Board::close`]
    /// of the walk before.
    pub fn open(&self, blocks: usize) {
        debug_assert_eq!(self.blocks.load(SeqCst), 0, "the walk before is closed");
        let blocks = blocks.min(self.slots.len());
        for slot in &self.slots[..blocks] {
            slot.state.store(HELD, SeqCst);
        }
        self.next.0.store(0, SeqCst);
        self.blocks.store(blocks, SeqCst);
    }

    /// The walk's thread, at the walk's end: nothing more can be taken,
    /// and the call returns when no helper is inside.
    pub fn close(&self) -> Waited {
        match self.close_within(Duration::MAX, |_, _| {}) {
            Ok(waited) | Err((_, waited)) => waited,
        }
    }

    /// [`Board::close`] that gives up on a helper still inside after
    /// `patience` and names it: the walk is then not over, and the
    /// caller must not return to the title as if it were. `lift(helper,
    /// true)` is called before the thread sleeps for a helper, and
    /// `lift(helper, false)` once that one is out.
    pub fn close_within(
        &self,
        patience: Duration,
        mut lift: impl FnMut(usize, bool),
    ) -> Result<Waited, (usize, Waited)> {
        self.blocks.store(0, SeqCst);
        let mut waited = Waited::default();
        for (helper, seat) in self.seats.iter().enumerate() {
            if seat.state.load(SeqCst) == OUT {
                continue;
            }
            let since = Instant::now();
            while seat.state.load(SeqCst) != OUT && since.elapsed() < TURNING {
                waited.turns += 1;
                std::hint::spin_loop();
            }
            if seat.state.load(SeqCst) == OUT {
                continue;
            }
            // SAFETY: the helper reads the cell only once the seat is
            // marked awaited, and it is not yet.
            unsafe { *seat.walker.get() = Some(std::thread::current()) };
            if seat
                .state
                .compare_exchange(INSIDE, AWAITED, SeqCst, SeqCst)
                .is_err()
            {
                continue;
            }
            waited.sleeps += 1;
            lift(helper, true);
            // Until the mark is gone, not until the seat is out: the helper
            // that took it away may already ask at the board again, which
            // is closed to it, and nobody would wake this thread twice.
            while seat.state.load(SeqCst) == AWAITED {
                let Some(rest) = patience.checked_sub(since.elapsed()) else {
                    return Err((helper, waited));
                };
                std::thread::park_timeout(rest);
            }
            lift(helper, false);
        }
        Ok(waited)
    }

    /// A helper comes in. `false`: no walk is open; it is not inside.
    pub fn enter(&self, helper: usize) -> bool {
        // The seat first, then the walk: the close reads them the other
        // way round, so one of the two sees the other.
        self.seats[helper].state.store(INSIDE, SeqCst);
        if self.blocks.load(SeqCst) == 0 {
            self.leave(helper);
            return false;
        }
        true
    }

    /// A helper goes out: it reads nothing of the walk after this.
    pub fn leave(&self, helper: usize) {
        let seat = &self.seats[helper];
        if seat
            .state
            .compare_exchange(INSIDE, OUT, SeqCst, SeqCst)
            .is_ok()
        {
            return;
        }
        // The walk's thread sleeps for this helper. Its handle is taken
        // before the seat is given up: after that the seat is the next
        // walk's.
        // SAFETY: the seat is awaited: the walk's thread has written the
        // cell and does not touch it until the seat is out.
        let walker = unsafe { (*seat.walker.get()).take() };
        seat.state.store(OUT, SeqCst);
        if let Some(walker) = walker {
            walker.unpark();
        }
    }

    /// Claims the next free block, if the walk has one.
    fn take(&self) -> Option<usize> {
        let mut at = self.next.0.load(SeqCst);
        loop {
            if at >= self.blocks.load(SeqCst) {
                return None;
            }
            match self.next.0.compare_exchange(at, at + 1, SeqCst, SeqCst) {
                Ok(_) => return Some(at),
                Err(now) => at = now,
            }
        }
    }

    /// A helper's whole work inside a walk: takes free blocks and looks
    /// at each, until none is left. `look` fills the rows of the block
    /// it is given; what it leaves of a block that is no longer held
    /// ([`Hold::on`]) nobody reads. Between [`Board::enter`] and
    /// [`Board::leave`].
    pub fn help(&self, mut look: impl FnMut(usize, &mut B, &Hold<'_>)) -> usize {
        let mut done = 0;
        while let Some(k) = self.take() {
            // SAFETY: the claim gave `k` to this thread alone.
            look(
                k,
                unsafe { &mut *self.slots[k].rows.get() },
                &Hold(&self.slots[k].state),
            );
            // A block the walk's thread has dropped stays dropped.
            let _ = self.slots[k]
                .state
                .compare_exchange(HELD, READY, SeqCst, SeqCst);
            done += 1;
        }
        done
    }

    /// The walk's thread: the rows of block `k` for the commit, the
    /// blocks before it having been fetched. Never waits: see the
    /// module's text. `own`: rows of the walk's thread for a block a
    /// helper holds too long.
    pub fn fetch<'a>(
        &'a self,
        k: usize,
        own: &'a mut B,
        mut look: impl FnMut(usize, &mut B),
    ) -> (&'a B, From) {
        let slot = &self.slots[k];
        let mut helped = false;
        loop {
            if slot.state.load(SeqCst) == READY {
                // SAFETY: ready rows are read by the walk's thread only.
                return (unsafe { &*slot.rows.get() }, From::Board);
            }
            if self
                .next
                .0
                .compare_exchange(k, k + 1, SeqCst, SeqCst)
                .is_ok()
            {
                // Nobody had it: the walk's thread looks itself.
                // SAFETY: the claim gave `k` to this thread alone.
                let rows = unsafe { &mut *slot.rows.get() };
                look(k, rows);
                slot.state.store(READY, SeqCst);
                return (rows, From::Board);
            }
            // A helper holds it. Once, the walk's thread does the next
            // free block instead of waiting.
            if !helped {
                helped = true;
                if let Some(j) = self.take() {
                    // SAFETY: as above, for `j`.
                    look(j, unsafe { &mut *self.slots[j].rows.get() });
                    self.slots[j].state.store(READY, SeqCst);
                    continue;
                }
            }
            if slot
                .state
                .compare_exchange(HELD, DROPPED, SeqCst, SeqCst)
                .is_ok()
            {
                look(k, own);
                return (own, From::Own);
            }
        }
    }
}

/// What a walk's close waited for helpers still inside.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waited {
    /// Turns of the loop before a sleep.
    pub turns: u64,
    /// Helpers slept for.
    pub sleeps: u32,
}

#[cfg(test)]
#[path = "tests/handover.rs"]
mod tests;
