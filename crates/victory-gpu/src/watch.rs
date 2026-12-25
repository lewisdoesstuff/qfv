//! What the runtime tells the GPU side about title memory, and which of it
//! the title wrote since we last looked.
//!
//! **Told.** victory-hle says when it reserves, commits, maps or unmaps title
//! memory and when it (or the kernel, for it) writes there: xmem for the
//! memory itself, DirectStorage and the file reads for the bytes. Each entry
//! point here hands that to whoever follows it:
//!
//! - a reservation ([`title_memory_reserved`]) and a commit
//!   ([`title_memory_committed`]) go to the arenas (`crate::vk_arenas`),
//!   which home the range for the card;
//! - a change of mapping ([`title_memory_remapped`]) ends the texture
//!   read-backs still to land there (`crate::texback`) and the acceleration
//!   structures built from it (`crate::vkrt`);
//! - a kernel write ([`writing`]) opens the memory engine's guards for as
//!   long as it is under way (`crate::kernel_writes`);
//! - any write ([`title_memory_written`], [`writing`]) drops the bytes the
//!   card holds for that range ([`victory_vk::produced`]).
//!
//! The title's own writes are not told: the memory engine sees them
//! (victory-mem's guards).
//!
//! **Asked.** The descriptor heaps' shadows ([`track`]) want to know which
//! pages the title wrote. The runtime reserves title GPU memory with write
//! watching (xmem), so the kernel keeps a dirty bit per 4 KiB page; asking
//! for a range's written pages also clears them. Two heaps may share a page,
//! so what one asks is kept for the others: a journal of each page's last
//! write, numbered by the asking ([`writes`]). Memory the kernel does not
//! watch (views of a section, plain allocations) is not tracked.

use std::collections::BTreeMap;
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it).
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// What the kernel's write watch said so far, for every asker.
struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
}

/// Held over a whole asking: the kernel forgets what it answered, so nobody
/// may ask between its answer and the note of it here.
static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
});

/// Diagnostics: write-watch askings of a millisecond or more since the last
/// frame line, their microseconds, and the longest asking: whether a few
/// askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    SLOW.each_ref()
        .map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched memory of
/// one reservation (nothing is noted then).
fn writes(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut journal = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *journal;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    if j.found.len() < count {
        j.found.resize(count, 0);
    }
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let began = Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        if failed {
            add(C::WatchFailed, 1);
        } else {
            let us = began.elapsed().as_micros() as u64;
            add(C::Watches, 1);
            add(C::WatchUs, us);
            slow(us);
        }
    }
    if failed {
        return None;
    }
    j.asked += 1;
    let now = j.asked;
    // One of the kernel's pages is smaller than ours, or (the title's pools in
    // 2 MiB pages) holds many.
    let grain = (granularity as usize).max(1);
    for &at in &j.found[..count] {
        for page in at / PAGE..(at + grain).div_ceil(PAGE) {
            j.written.insert(page, now);
        }
    }
    let written = j.written.range(first..last).map(|(&p, &w)| (p, w));
    Some((now, written.collect()))
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    /// Page number → the asking whose write was last taken.
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a range of the runtime's write-watched GPU memory. `None` for
/// memory the kernel does not watch: its writes cannot be known.
pub(crate) fn track(start: usize, len: usize) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 {
        return None;
    }
    writes(start, end)?;
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from && ((page + 1) * PAGE).min(self.end) <= to {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Before a write into title memory `[at, at + len)` through the kernel
/// (which does not fault into our handler: a page the memory engine guards
/// fails the call instead). The runtime calls it (as `kernel_will_write`)
/// before the title's kernel reads into its own memory.
///
/// Until what it returns is dropped (after the write) the engine keeps the
/// range open; when it is dropped the bytes count as written there
/// (`crate::kernel_writes`).
pub fn writing(at: usize, len: usize) -> Writing {
    // As in [`title_memory_written`]: a write is coming there.
    victory_vk::produced::invalidate(at as u64, len as u64);
    #[cfg(feature = "diagnostics")]
    crate::readback_probe::kernel_writing(at, len);
    Writing(crate::kernel_writes::begin(&[(at, len)]))
}

/// Before a kernel write that only the memory engine hears of
/// (`ReadFileEx`): what the card holds for the range is not dropped here.
pub fn writing_vk_only(at: usize, len: usize) -> Writing {
    Writing(crate::kernel_writes::begin(&[(at, len)]))
}

/// Before a `ReadFileScatter`: the kernel writes each of `segments` (the
/// addresses of its `page`-sized pieces, `len` bytes in all, the last piece
/// short). Only the memory engine hears of it, as with [`writing_vk_only`].
pub fn writing_scatter(segments: &[usize], page: usize, len: usize) -> Writing {
    Writing(crate::kernel_writes::begin(&pieces(segments, page, len)))
}

/// The `(address, length)` of each piece of a `ReadFileScatter`
/// ([`writing_scatter`]).
fn pieces(segments: &[usize], page: usize, len: usize) -> Vec<(usize, usize)> {
    segments
        .iter()
        .enumerate()
        .map(|(i, &at)| (at, page.min(len.saturating_sub(i * page))))
        .collect()
}

/// A write through the kernel under way ([`writing`]): the memory engine's
/// part of it (none before there is an engine), ended when this is dropped
/// or, for an overlapped read, when the read completes
/// ([`Writing::keep_until_complete`]).
#[must_use = "the write is under way until this is dropped"]
pub struct Writing(Option<crate::kernel_writes::VkWrite>);

impl Writing {
    /// For an overlapped read that returned pending: the write stays under
    /// way until the `OVERLAPPED` at `overlapped` has completed
    /// (`kernel_writes`). The kernel writes after the call returns, and the
    /// units must stay open and unannounced until then.
    pub fn keep_until_complete(self, overlapped: usize) {
        if let Some(vk) = self.0 {
            vk.keep(overlapped);
        }
    }
}

/// The runtime reserved `[at, at + len)` for the title with protection
/// `protect` and allocation type `kind` as the title asked (console bits
/// included): the arenas home it for the card. The title frees reservations
/// with the host's own call, unseen: a new reservation replaces what was
/// noted at its addresses.
pub fn title_memory_reserved(at: usize, len: usize, protect: u32, kind: u32) {
    if len == 0 {
        return;
    }
    if crate::vk_arenas::active() {
        crate::vk_arenas::on_reserved(at, len, protect, kind);
    }
    #[cfg(feature = "diagnostics")]
    crate::reservations::note(at, len, protect);
}

/// The title memory `[at, at + len)`, about to be reported reserved, is in the
/// host's 2 MiB pages, and so is its write watch: the CPU's writes to textures
/// there are told apart by content (`vk_heap::prints`).
pub fn title_memory_large(at: usize, len: usize) {
    crate::vk_heap::large_pool(at as u64, len as u64);
}

/// The title is about to release the memory said large at `at`.
pub fn title_memory_large_gone(at: usize) {
    crate::vk_heap::large_pool_gone(at as u64);
}

/// The runtime committed title memory `[at, at + len)` for the title
/// (`XMemVirtualAlloc` with a commit).
pub fn title_memory_committed(at: usize, len: usize) {
    if crate::vk_arenas::active() {
        crate::vk_arenas::on_committed(at, len);
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new.
pub fn title_memory_remapped(at: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    crate::readback_probe::remapped(at, len);
    // Texture read-backs into it no longer land there.
    crate::texback::remapped(at, len);
    // Acceleration structures keyed in it are of memory that is gone.
    crate::vkrt::title_memory_freed(at as u64, len as u64);
}

/// The runtime wrote title memory `[at, at + len)` and the bytes are there:
/// a DirectStorage request into a plain address, or into physical pages,
/// said for each address that shows them. (A read through the kernel was
/// also told of before it began: [`writing`].)
///
/// The bytes the card holds for the range (`VICTORY_VK_GPU_BCPACK_DIRECT`:
/// a BCPack destination's) no longer match: dstorage offers its slot only
/// after this call for its own write. The memory engine is not told here: it
/// hears of a plain write from [`writing`] and of the pages from xmem itself.
pub fn title_memory_written(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    victory_vk::produced::invalidate(at as u64, len as u64);
}

/// Held shared by a write or read of ours in title memory in place, and
/// alone by the runtime while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread using them in
/// place takes an access violation: run 71 in `Layout::detile`, run 74 in
/// the hash before it, both of which had asked whether the texture was all
/// mapped and been told yes. Asking cannot help; not changing the mapping
/// while such an access is under way does. The texture read-backs' landings
/// hold it now (`crate::texback::while_valid_each`).
static MAPPING: RwLock<()> = RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(
    #[allow(dead_code)] RwLockWriteGuard<'static, ()>,
    /// When it asked for the lock.
    Instant,
);

impl Drop for Remapping {
    fn drop(&mut self) {
        // From asking for the lock until it is let go (the frame log).
        crate::framelog::add(
            crate::framelog::T::RemapUs,
            self.1.elapsed().as_micros() as u64,
        );
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no access of ours to title
/// memory in place is under way and none begins ([`title_memory_reading`]).
/// Taken around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    let asked = Instant::now();
    let held = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(
        crate::framelog::T::RemapWaitUs,
        asked.elapsed().as_micros() as u64,
    );
    Remapping(held, asked)
}

/// What an access to title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] RwLockReadGuard<'static, ()>);

/// For using title memory in place: until what it returns is dropped, the
/// runtime changes no mapping, so memory found mapped stays mapped. Not to
/// be taken twice by one thread, nor held across anything that maps title
/// memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
mod tests;
