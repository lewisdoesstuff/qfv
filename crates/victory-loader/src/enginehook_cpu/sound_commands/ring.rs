//! The four slots of the game update's sound command client: made, handed
//! over, taken by the mixer and freed. Layout and rules match the title's own
//! functions.
//!
//! Ported from `SavageCore/EngineHook` v3.3.0 (`a0f91fcef`, GPL-3.0-or-later).

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering, fence};

/// The client's slots by the title's index, in the order of the hand-over.
/// Indices 2..=5 overlap the title's own buffers and fields.
pub const RING: [i32; 4] = [0, 1, 6, 7];

/// The two added slots and the byte offset of each slot's buffer record.
const ADDED: [(i32, usize); 2] = [(RING[2], RECORDS), (RING[3], RECORDS + RECORD_BYTES)];

/// Byte offset of the added buffer records (immediately after slot 7).
const RECORDS: usize = 8 * SLOT_BYTES;

/// The expanded client allocation size: 0xD8 title bytes + 2 slots + 2 records.
pub const BYTES: u32 = (RECORDS + 2 * RECORD_BYTES) as u32;

/// Title's original client allocation size.
pub const TITLE_BYTES: u32 = 0xD8;

const SLOT_BYTES: usize = 0x28;
const RECORD_BYTES: usize = 0x38;

/// Fields of the client struct.
mod client {
    /// Current slot index (`i32`).
    pub const INDEX: usize = 0xC8;
    /// Sequence number of the next hand-over.
    pub const NEXT: usize = 0xCC;
    /// Sequence number of the last buffer taken by the mixer.
    pub const TAKEN: usize = 0xD0;
}

/// Fields of a slot struct; its first field points to its buffer record.
mod slot {
    pub const COMMANDS: usize = 0x08;
}

/// Fields of a buffer record; its first field is its semaphore handle.
mod record {
    /// `1` from hand-over until the mixer finishes draining it.
    pub const FULL: usize = 0x28;
    /// Block count noted by the update at hand-over.
    pub const NOTED: usize = 0x2C;
    /// Sequence number assigned at hand-over.
    pub const NUMBER: usize = 0x30;
}

/// The title's walk state over a slot's commands (24 bytes on its stack).
#[repr(C)]
#[derive(Default)]
pub struct Walk {
    pub slot: usize,
    pub at: u32,
    pub seen: u32,
    pub kept: u32,
}

/// Resolved pointers to the title's own functions and globals.
#[cfg(all(windows, target_arch = "x86_64"))]
pub struct Calls {
    /// Address of the pointer to the list of clients.
    pub clients: usize,
    /// Offset of the mixer's block counter.
    pub block_count: usize,
    /// Number of blocks after `noted` before a buffer may be taken.
    pub delay: u32,
    pub create: extern "system" fn(u32, u32) -> u32,
    pub slot_init: extern "system" fn(usize) -> usize,
    /// Initializes two consecutive buffer records, each with its semaphore (free: 1).
    pub buffers_init: extern "system" fn(usize) -> usize,
    /// Allocates a slot's command buffer and binds its buffer record.
    pub slot_fill: extern "system" fn(usize, u32, usize, u32) -> usize,
    pub slot_free: extern "system" fn(usize) -> usize,
    pub close_handle: extern "system" fn(usize) -> i32,
    pub walk_begin: extern "system" fn(*mut Walk, usize) -> usize,
    pub walk_next: extern "system" fn(*mut Walk) -> usize,
    pub run: extern "system" fn(usize, usize) -> usize,
    pub walk_end: extern "system" fn(usize, u32),
    pub release: extern "system" fn(usize, i32) -> i32,
}

/// A client of the title allocated with [`BYTES`].
#[derive(Clone, Copy)]
pub struct Client(pub usize);

/// # Safety
/// `at` points to a live, aligned `u32` accessed atomically or before sharing.
unsafe fn word<'a>(at: usize) -> &'a AtomicU32 {
    // SAFETY: by this function's contract.
    unsafe { AtomicU32::from_ptr(at as *mut u32) }
}

/// # Safety
/// `record` points to a live buffer record whose `FULL` byte is aligned.
unsafe fn full<'a>(record: usize) -> &'a AtomicU8 {
    // SAFETY: by this function's contract.
    unsafe { AtomicU8::from_ptr((record + record::FULL) as *mut u8) }
}

impl Client {
    pub fn slot(self, index: i32) -> usize {
        self.0 + index as usize * SLOT_BYTES
    }

    /// # Safety
    /// Live client whose slot `index` has been initialized.
    unsafe fn record(self, index: i32) -> usize {
        // SAFETY: slot's first field points to its buffer record.
        unsafe { (self.slot(index) as *const usize).read() }
    }

    /// Initializes the two added slots using the title's own functions.
    ///
    /// # Safety
    /// Client just allocated by the title with [`BYTES`]; nothing handed over yet.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub unsafe fn widen(self, id: u32, bytes: u32, calls: &Calls) -> Result<(), &'static str> {
        for (index, _) in ADDED {
            (calls.slot_init)(self.slot(index));
        }
        (calls.buffers_init)(self.0 + RECORDS);
        for (index, record) in ADDED {
            (calls.slot_fill)(self.slot(index), bytes, self.0 + record, id);
            // SAFETY: slot and record just written inside the client allocation.
            let (commands, semaphore) = unsafe {
                (
                    ((self.slot(index) + slot::COMMANDS) as *const usize).read(),
                    ((self.0 + record) as *const usize).read(),
                )
            };
            if commands == 0 || semaphore == 0 {
                return Err("sound-commands: added buffer or semaphore allocation failed");
            }
        }
        Ok(())
    }

    /// Hands over the current slot and advances to the next slot in the 4-buffer ring.
    /// Returns `Err(current_index)` if the current index is not in [`RING`].
    ///
    /// # Safety
    /// Live widened client, called on the thread that filled the current slot.
    pub unsafe fn hand_over(self, noted: u32) -> Result<(), i32> {
        // SAFETY: client fields and current slot's record.
        unsafe {
            let index = word(self.0 + client::INDEX);
            let current = index.load(Ordering::Relaxed) as i32;
            let at = RING
                .iter()
                .position(|slot| *slot == current)
                .ok_or(current)?;
            let record = self.record(current);
            word(record + record::NOTED).store(noted, Ordering::Relaxed);
            let next = word(self.0 + client::NEXT);
            let number = next.load(Ordering::Relaxed);
            next.store(number.wrapping_add(1), Ordering::Relaxed);
            word(record + record::NUMBER).store(number, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            full(record).store(1, Ordering::Release);
            index.store(RING[(at + 1) % RING.len()] as u32, Ordering::Release);
        }
        Ok(())
    }

    /// Returns the slot index of the oldest full buffer (lowest sequence number).
    ///
    /// # Safety
    /// Live widened client.
    unsafe fn first_full(self) -> Option<i32> {
        let mut first: Option<(u32, i32)> = None;
        for index in RING {
            // SAFETY: sequence number is read after Acquire load of `full`.
            let number = unsafe {
                let record = self.record(index);
                if full(record).load(Ordering::Acquire) & 1 == 0 {
                    continue;
                }
                word(record + record::NUMBER).load(Ordering::Relaxed)
            };
            if first.is_none_or(|(least, _)| number < least) {
                first = Some((number, index));
            }
        }
        first.map(|(_, index)| index)
    }

    /// Drains ready buffers in hand-over order on `mixer` and releases them.
    ///
    /// # Safety
    /// Live widened client and mixer, on the mixer's thread.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub unsafe fn collect(self, mixer: usize, blocks: u32, calls: &Calls) {
        for _ in RING {
            // Double-check guards against the update handing over two slots
            // while the first scan passes between them.
            // SAFETY: by this function's contract.
            let Some(index) = (unsafe { self.first_full().and_then(|_| self.first_full()) }) else {
                return;
            };
            // SAFETY: a full slot is owned by the mixer until `full` is cleared.
            unsafe {
                let record = self.record(index);
                if blocks
                    < word(record + record::NOTED)
                        .load(Ordering::Relaxed)
                        .wrapping_add(calls.delay)
                {
                    return;
                }
                let number = word(record + record::NUMBER).load(Ordering::Relaxed);
                word(self.0 + client::TAKEN).store(number, Ordering::Relaxed);
                let mut walk = Walk::default();
                (calls.walk_begin)(&mut walk, self.slot(index));
                loop {
                    let command = (calls.walk_next)(&mut walk);
                    if command == 0 {
                        break;
                    }
                    (calls.run)(mixer, command);
                }
                (calls.walk_end)(walk.slot, walk.kept);
                full(record).store(0, Ordering::Release);
                (calls.release)((record as *const usize).read(), 1);
            }
        }
    }

    /// Closes the added semaphores and frees the added slots' command buffers.
    ///
    /// # Safety
    /// Widened client at shutdown; no other thread accesses it.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub unsafe fn close(self, calls: &Calls) {
        for (index, record) in ADDED.into_iter().rev() {
            // SAFETY: semaphore created by `widen`.
            (calls.close_handle)(unsafe { ((self.0 + record) as *const usize).read() });
            (calls.slot_free)(self.slot(index));
        }
    }
}
