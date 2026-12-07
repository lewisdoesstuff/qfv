//! Stage 1's P-C (`VICTORY_RING_HOME`, launch time, on; `=0` off;
//! `stage3-section-views-2026-11-30.md` §4 "P-C"): the title's 0x8404 ring,
//! with the rest of its reservation, as an arena shared with the card at its
//! own address.
//!
//! - **At the split.** The title splits the ring off a placeholder
//!   (`XMemVirtualAlloc` with `MEM_REPLACE_PLACEHOLDER`). Here the range is
//!   taken off the host placeholder too and released ([`carve_with`]), and
//!   the GPU side makes an arena in the PC's memory mapped at exactly that
//!   address (`victory_gpu::ring_home_place`, inside the address-space
//!   squeeze). Refused: the placeholder is put back, as before.
//! - **A map into it is a copy.** The page's bytes now go into the arena at
//!   its address; xmem keeps the page in `shown` and in `Physical::homed`, not
//!   in `views`. Both map paths (the title's calls and the queue's page
//!   mapping copies) pass through `map` and `unmap`, which hand homed
//!   ranges here.
//! - **The safety net** (U4: no page of the ring shows anywhere else, no
//!   maps or unmaps after load; each case is counted and logged):
//!   - a homed page mapped at a second address: that view gets the arena's
//!     bytes when it is mapped; from then on the two differ (an error: P-C
//!     is wrong for that page). shortcut: no demotion to P-A;
//!   - an unmap in the ring: the arena's bytes go back into the page when
//!     another address still shows it;
//!   - DirectStorage into a homed page: the bytes are copied into the arena
//!     after the write (`pages_written`).
//! - **U3 (title reads of the ring).** The arena is the PC's memory, CPU
//!   write-back: the title reads it cached (run 805: in the card's memory,
//!   uncached through the BAR, the frame doubled).
//! - shortcut: the arena lives as long as the process, as class C's. We do
//!   not see the title free the ring or its parent; a host `VirtualFree` of
//!   the arena's range fails (it is a driver mapping, not ours to release).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
    MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{Changing, PAGE, Physical, Slice, View};

/// The title's bits for the ring (U4's class).
const RING_PROTECT: u32 = 0x8404;
/// The most an arena takes past the ring, to its placeholder piece's end.
const MOST: usize = 512 << 20;
/// Smaller splits with the ring's bits stay placeholders. (The house's
/// ring split is 27 MB at 0x57910000, run 792's hint census; run 794 at
/// 64 MiB carved nothing.)
const LEAST: usize = 16 << 20;

/// Counts since the start: splits placed, refused; pages homed; homed pages
/// shown at a second address; homed pages unmapped; of those, copied back to
/// the page; DirectStorage writes copied into the arena; queue page mapping
/// copies into the ring.
const PLACED: usize = 0;
const REFUSED: usize = 1;
const HOMED: usize = 2;
const ALIASED: usize = 3;
const UNMAPPED: usize = 4;
const COPIED_BACK: usize = 5;
const STORAGE: usize = 6;
const QUEUE: usize = 7;
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Pages homed now (a quick no for DirectStorage's notices).
static LIVE: AtomicU64 = AtomicU64::new(0);

fn count(which: usize) -> u64 {
    COUNTS[which].fetch_add(1, Relaxed) + 1
}

/// Logs the first 16 of an event, then at powers of two.
fn event(what: &str, at: usize, n: u64, error: bool) {
    if n <= 16 || n.is_power_of_two() {
        if error {
            tracing::error!(at = format_args!("{at:#x}"), n, "ring home: {what}");
        } else {
            tracing::warn!(at = format_args!("{at:#x}"), n, "ring home: {what}");
        }
    }
}

/// Whether a split of `size` bytes with the title's `protect` is the ring.
pub(super) fn ring_split(protect: u32, size: usize) -> bool {
    victory_gpu::ring_home_on() && protect == RING_PROTECT && size >= LEAST && size % PAGE == 0
}

/// Wave 42: whether a 32-bit placeholder split is a write-combined (`0x2404`)
/// GPU buffer range suitable for direct Class C `BarArena` placement under Vulkan.
/// Excludes `0x2004` (CPU-cached garlic), which would crawl at ~44 MB/s on CPU reads
/// if placed in write-combined BAR memory.
pub(super) fn wc_split(base: usize, protect: u32, size: usize) -> bool {
    const WC_PROTECT: u32 = 0x2404;
    const MIN_BAR: usize = 32 << 20;
    std::env::var("VICTORY_BACKEND").as_deref() == Ok("vk")
        && std::env::var("VICTORY_VK_RING_BAR").as_deref() == Ok("1")
        && protect == WC_PROTECT
        && (base as u64) < (4u64 << 30)
        && size >= MIN_BAR
        && size <= MOST
        && size % PAGE == 0
}

/// Wave 42: place a write-combined (`0x2404`) placeholder split directly as a
/// Class C `BarArena` (896 GB/s GDDR7 ReBAR VRAM).
pub(super) fn carve_wc_bar(base: usize, size: usize, protect: u32) {
    if victory_gpu::ring_home_inside(base, size) {
        return;
    }
    let mut physical = Changing::new();
    carve_once(
        &mut physical,
        base,
        size,
        base + size,
        protect,
        &mut victory_gpu::ring_home_place_bar,
    );
}

/// Wave 43: whether a 32-bit placeholder split is the CPU-cached (`0x2004`)
/// garlic split suitable for opt-in Class A `InPlace` (`VICTORY_VK_RING_CACHED=1`).
pub(super) fn cached_split(base: usize, protect: u32, size: usize) -> bool {
    const CACHED_PROTECT: u32 = 0x2004;
    const MIN_CACHED: usize = 32 << 20;
    std::env::var("VICTORY_BACKEND").as_deref() == Ok("vk")
        && std::env::var("VICTORY_VK_RING_CACHED").as_deref() == Ok("1")
        && protect == CACHED_PROTECT
        && (base as u64) < (4u64 << 30)
        && size >= MIN_CACHED
        && size <= MOST
        && size % PAGE == 0
}

/// Wave 43: place the CPU-cached (`0x2004`) placeholder split as Class A `InPlace`
/// (cached PC RAM, avoiding both Class B write-fault/hash storms and WC BAR read stalls).
pub(super) fn carve_cached_inplace(base: usize, size: usize, protect: u32) {
    if victory_gpu::ring_home_inside(base, size) {
        return;
    }
    let mut physical = Changing::new();
    carve_once(
        &mut physical,
        base,
        size,
        base + size,
        protect,
        &mut victory_gpu::ring_home_place_cached,
    );
}

/// The title's placeholder reservations as xmem made them: start -> end.
static RESERVATIONS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// xmem made a placeholder reservation `[at, at + size)` for the title.
pub(super) fn reserved(at: usize, size: usize) {
    let end = at.saturating_add(size);
    let mut r = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    // An address used again: what was there is gone.
    let stale: Vec<usize> = r
        .range(..end)
        .filter(|&(&s, &e)| s < end && at < e)
        .map(|(&s, _)| s)
        .collect();
    for s in stale {
        r.remove(&s);
    }
    r.insert(at, end);
}

/// The end of the title's placeholder reservation holding `at`.
fn reservation_end(at: usize) -> Option<usize> {
    let r = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    r.range(..=at)
        .next_back()
        .and_then(|(_, &e)| (at < e).then_some(e))
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: a plain query into a structure of ours.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let got = unsafe {
        VirtualQueryEx(
            GetCurrentProcess(),
            at as *const c_void,
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    (got != 0).then_some(info)
}

/// A placeholder over `[at, at + len)` again (after a refusal).
fn put_back(at: usize, len: usize) -> bool {
    // SAFETY: free address space we released ourselves.
    let back = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            at as *const c_void,
            len,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    };
    if back as usize != at {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "ring home: the placeholder could not be put back; the title's maps there will fail"
        );
    }
    back as usize == at
}

/// The title split the ring `[base, base + size)` off its placeholder.
pub(super) fn carve_ring(base: usize, size: usize, protect: u32) {
    carve_with(base, size, protect, victory_gpu::ring_home_place);
}

/// [`carve_ring`], placing the arena with `place` (tests stand plain
/// memory in for it). The home is the ring and the rest of the title's
/// reservation after it: the title's 174 MB buffer starts at the ring and
/// covers it and the 0x2404 and 0x2004 parts after it, to the
/// reservation's end (runs 796, 799: an arena of the ring alone left that
/// buffer straddling it, copied whole from card memory). The title's splits
/// are bookkeeping here, so our placeholder there is in pieces only where
/// pages were mapped; pages already mapped after the ring (the later
/// parts', mapped before the ring's split) are unmapped, the pieces
/// released and the arena placed over all of it, and those pages copied in.
/// Refused at any step, the placeholder and the views are put back as they
/// were. Under the page table's lock throughout.
pub(super) fn carve_with(
    base: usize,
    size: usize,
    protect: u32,
    mut place: impl FnMut(usize, usize) -> bool,
) {
    if victory_gpu::ring_home_inside(base, size) {
        return; // a split inside an arena made already: bookkeeping only
    }
    let mut physical = Changing::new();
    // Wave 40/42: under Vulkan, home only the 27 MiB `0x8404` split (the dynamic
    // descriptor heap) in `MEM_WRITE_WATCH` PC RAM; the `0x2404` write-combined
    // split is homed separately via `carve_wc_bar` as a Class C `BarArena`,
    // leaving `0x2004` (CPU-cached garlic) in cached CPU memory.
    // Bisect (runs 1390 vs 1392): splitting the 174 MiB 0x8404/0x2404/0x2004
    // ring across Class A / Class C BarArena / Class B broke per-draw constants
    // and made the house/terrain/foliage disappear. Keep the full 174 MiB ring
    // homed whole by default (`VICTORY_VK_RING_HOME_FULL=0` opts into split).
    let split_only = std::env::var("VICTORY_BACKEND").as_deref() == Ok("vk")
        && std::env::var("VICTORY_VK_RING_HOME_FULL").as_deref() == Ok("0");
    let end = if split_only {
        base + size
    } else {
        reservation_end(base)
            .filter(|&e| e >= base + size && e - base <= MOST && (e - base) % PAGE == 0)
            .unwrap_or(base + size)
    };
    // An old reservation's end (one the title freed, its range reused) finds
    // other memory there: then the ring alone (inplace's review).
    if carve_once(&mut physical, base, size, end, protect, &mut place) == Outcome::NotPieces
        && end != base + size
    {
        carve_once(&mut physical, base, size, base + size, protect, &mut place);
    }
}

#[derive(PartialEq)]
enum Outcome {
    Placed,
    Refused,
    /// The range is not placeholder pieces of ours; nothing changed.
    NotPieces,
}

/// One try of [`carve_with`] over `[base, end)`.
fn carve_once(
    physical: &mut Physical,
    base: usize,
    size: usize,
    end: usize,
    protect: u32,
    place: &mut dyn FnMut(usize, usize) -> bool,
) -> Outcome {
    let started = std::time::Instant::now();
    let len = end - base;
    let refuse = |why: &str| {
        #[cfg(test)]
        eprintln!("ring home: refused ({why}) at {base:#x}, {len} bytes");
        let n = count(REFUSED);
        tracing::warn!(
            base = format_args!("{base:#x}"),
            len,
            n,
            "ring home: not homed ({why}); as before"
        );
    };
    // Views there now: whole inside the range, or nothing is done.
    let straddles = physical
        .views
        .range(..base)
        .next_back()
        .is_some_and(|(&a, (l, _))| a + l > base);
    let views: Vec<(usize, usize, Slice)> = physical
        .views
        .range(base..end)
        .map(|(&a, (l, s))| (a, *l, s.clone()))
        .collect();
    if straddles || views.iter().any(|&(a, l, _)| a + l > end) {
        refuse("a view crosses its ends");
        return Outcome::Refused;
    }
    super::unmap(physical, base, len);
    // Our placeholder over the range, in pieces: the one holding `base` is
    // split there first.
    // (A piece's start is its allocation base: VirtualQuery's base address
    // is only the page asked about.)
    if let Some(i) = query(base) {
        let (pb, pe) = (
            i.AllocationBase as usize,
            i.BaseAddress as usize + i.RegionSize,
        );
        if pb < base && i.State == MEM_RESERVE {
            // SAFETY: splits the title's placeholder at `base`.
            unsafe {
                VirtualFree(
                    base as *mut c_void,
                    pe.min(end) - base,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
        }
    }
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let mut at = base;
    while at < end {
        match query(at) {
            Some(i)
                if i.AllocationBase as usize == at
                    && i.State == MEM_RESERVE
                    && at + i.RegionSize <= end =>
            {
                pieces.push((at, i.RegionSize));
                at += i.RegionSize;
            }
            // A piece past the end (one split at `base` by a try to a farther
            // end): split at the end, then walked again.
            Some(i)
                if i.AllocationBase as usize == at
                    && i.State == MEM_RESERVE
                    // SAFETY: splits a placeholder piece of ours at `end`.
                    && unsafe {
                        VirtualFree(
                            at as *mut c_void,
                            end - at,
                            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                        )
                    } != 0 => {}
            _ => break,
        }
    }
    let remap = |physical: &mut Physical, views: &[(usize, usize, Slice)]| {
        for (a, l, s) in views {
            super::map(physical, *a, *l, s.clone());
        }
    };
    if at != end {
        remap(physical, &views);
        refuse("its range is not placeholder pieces of ours");
        return Outcome::NotPieces;
    }
    for (k, &(b, _)) in pieces.iter().enumerate() {
        // SAFETY: a placeholder piece of ours, nothing mapped in it.
        if unsafe { VirtualFree(b as *mut c_void, 0, MEM_RELEASE) } == 0 {
            for &(b, s) in &pieces[..k] {
                put_back(b, s);
            }
            remap(physical, &views);
            refuse("a placeholder piece not released");
            return Outcome::Refused;
        }
    }
    let placed = place(base, len);
    if placed {
        count(PLACED);
        for (a, l, s) in &views {
            map_into(physical, *a, *l, s.clone());
        }
    } else {
        count(REFUSED);
        if put_back(base, len) {
            remap(physical, &views);
        }
    }
    tracing::info!(
        base = format_args!("{base:#x}"),
        size,
        len,
        views = views.len(),
        protect = format_args!("{protect:#x}"),
        placed,
        ms = started.elapsed().as_millis() as u64,
        "ring home (VICTORY_RING_HOME): the title's 0x8404 split, homed with the rest of its reservation"
    );
    if placed {
        Outcome::Placed
    } else {
        Outcome::Refused
    }
}

/// `map` over `[base, base + len)`, some of it the ring's arena: each of
/// its pages gets the page's bytes now; pages past the arena (not seen) are
/// mapped the usual way, one at a time.
pub(super) fn map_into(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    for k in 0..len.div_ceil(PAGE) {
        let at = base + k * PAGE;
        let page = Slice {
            section: slice.section.clone(),
            index: slice.index + k,
        };
        if !victory_gpu::ring_home_inside(at, PAGE) {
            if !super::map(physical, at, PAGE, page) {
                return false;
            }
            continue;
        }
        let Some(mut view) = View::map(&page, 1) else {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "ring home: a page's bytes not read for the ring"
            );
            return false;
        };
        // SAFETY: the arena's mapping at `at` holds a page; the view is ours.
        unsafe { std::ptr::copy_nonoverlapping(view.bytes(0, PAGE).as_ptr(), at as *mut u8, PAGE) };
        drop(view);
        let shown = physical.shown.entry(page.key(0)).or_default();
        if !shown.is_empty() {
            let n = count(ALIASED);
            event(
                "a page mapped into the ring shows elsewhere too: P-C is wrong for it (the copies differ from now on)",
                at,
                n,
                true,
            );
        }
        shown.push(at);
        if physical.homed.insert(at, page).is_none() {
            LIVE.fetch_add(1, Relaxed);
        }
        count(HOMED);
        // The pages past the arena were told by `map`.
        victory_gpu::title_memory_remapped(at, PAGE);
    }
    true
}

/// `map` of a page at `at` (not the ring) that the ring also shows at
/// `homed`: the arena's bytes into the new view first.
pub(super) fn aliased(homed: usize, at: usize) {
    let n = count(ALIASED);
    event(
        "a page of the ring mapped at a second address: P-C is wrong for it (the copies differ from now on)",
        at,
        n,
        true,
    );
    // SAFETY: the arena's page and the view just mapped at `at`, a page each.
    unsafe { std::ptr::copy_nonoverlapping(homed as *const u8, at as *mut u8, PAGE) };
}

/// `unmap` over `[base, end)`: its homed pages leave the ring, each with
/// the arena's bytes back in the page (another address may show it, or the
/// title map it again later; inplace's review).
pub(super) fn unmap_in(physical: &mut Physical, base: usize, end: usize) {
    let hit: Vec<usize> = physical.homed.range(base..end).map(|(&a, _)| a).collect();
    for at in hit {
        let Some(page) = physical.homed.remove(&at) else {
            continue;
        };
        LIVE.fetch_sub(1, Relaxed);
        let n = count(UNMAPPED);
        event("a page of the ring unmapped", at, n, false);
        let key = page.key(0);
        let others: Vec<usize> = physical.shown.get_mut(&key).map_or(Vec::new(), |a| {
            a.retain(|&x| x != at);
            a.clone()
        });
        if others.is_empty() {
            physical.shown.remove(&key);
        }
        if let Some(mut view) = View::map(&page, 1) {
            // SAFETY: the arena's page at `at`, and our view of a page.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    at as *const u8,
                    view.bytes(0, PAGE).as_mut_ptr(),
                    PAGE,
                )
            };
            drop(view);
            count(COPIED_BACK);
            // The addresses that still show it changed with no write
            // through them: their copies (on the table too) are told.
            if victory_gpu::known_writes_on() {
                for o in others {
                    victory_gpu::title_alias_unmapped(o, PAGE);
                }
            }
        }
        victory_gpu::title_memory_remapped(at, PAGE);
    }
}

/// The page the ring shows at `at`, for the queue's page mapping copies
/// out of it.
pub(super) fn slice_at(physical: &Physical, at: usize) -> Option<Slice> {
    physical.homed.get(&(at - at % PAGE)).cloned()
}

/// A queue page mapping copy into the ring (U4 saw none).
pub(super) fn queue_remap(to: usize) {
    let n = count(QUEUE);
    event("a queue page mapping copy into the ring", to, n, false);
}

/// After DirectStorage wrote bytes `[offset, offset + len)` of `pages`
/// through a view of our own: where the ring shows any of them, the bytes
/// into the arena (U4: never at the house).
pub(super) fn storage_written(pages: &[usize], offset: usize, len: usize) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let Some(end) = offset.checked_add(len) else {
        return;
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return;
    };
    // (the page, the ring's address of it, the bytes the write covers)
    let mut copies: Vec<(Slice, usize, usize, usize)> = Vec::new();
    {
        let physical = super::physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(slice) = physical.pages.get(page) else {
                continue;
            };
            let Some(addresses) = physical.shown.get(&slice.key(0)) else {
                continue;
            };
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            for &at in addresses {
                if physical.homed.contains_key(&at) {
                    copies.push((slice.clone(), at, lo, hi));
                }
            }
        }
    }
    for (slice, at, lo, hi) in copies {
        let Some(mut view) = View::map(&slice, 1) else {
            continue;
        };
        // SAFETY: our view of a page and the arena's page at `at`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                view.bytes(lo, hi - lo).as_ptr(),
                (at + lo) as *mut u8,
                hi - lo,
            )
        };
        let n = count(STORAGE);
        event("DirectStorage wrote a page the ring shows", at, n, false);
    }
}

/// [`storage_written`] for bytes `[lo, hi)` of each page, already looked
/// up (`super::Written`).
pub(super) fn storage_written_slices(ranges: &[(Slice, usize, usize)]) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let mut copies: Vec<(Slice, usize, usize, usize)> = Vec::new();
    {
        let physical = super::physical();
        for (slice, lo, hi) in ranges {
            let Some(addresses) = physical.shown.get(&slice.key(0)) else {
                continue;
            };
            for &at in addresses {
                if physical.homed.contains_key(&at) {
                    copies.push((slice.clone(), at, *lo, *hi));
                }
            }
        }
    }
    for (slice, at, lo, hi) in copies {
        let Some(mut view) = View::map(&slice, 1) else {
            continue;
        };
        // SAFETY: our view of a page and the arena's page at `at`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                view.bytes(lo, hi - lo).as_ptr(),
                (at + lo) as *mut u8,
                hi - lo,
            )
        };
        let n = count(STORAGE);
        event("DirectStorage wrote a page the ring shows", at, n, false);
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{ALIASED, COPIED_BACK, COUNTS, STORAGE};
    use std::sync::atomic::Ordering::Relaxed;

    /// Run 792's sequence, in pages: the title reserves a placeholder
    /// (0x42000) and splits it into parts, 0x1004 [0, 2), 0x8404 [2, 5) (the
    /// ring), 0x2404 [5, 8), 0x2004 [8, 12); pages are mapped into the 0x1004
    /// and 0x2404 parts before the ring's split. Returns the reservation, the
    /// pages (A's one, C's two) and the bytes C's pages start with.
    fn the_houses_sequence() -> (usize, [usize; 3]) {
        const PLACEHOLDER: u32 = 0x4_0000;
        let parent = XMemVirtualAlloc(
            std::ptr::null_mut(),
            12 * PAGE,
            MEM_RESERVE | PLACEHOLDER,
            0,
            1,
        ) as usize;
        assert_ne!(parent, 0);
        let split = |at: usize, pages: usize, protect: u32| {
            let got = XMemVirtualAlloc(
                (parent + at * PAGE) as _,
                pages * PAGE,
                0x2040_6000,
                0,
                protect,
            );
            assert_eq!(got as usize, parent + at * PAGE);
        };
        split(0, 2, 0x1004);
        let (mut p, mut n) = ([0usize; 3], 3);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, p.as_mut_ptr()), 1);
        assert!(write_physical(&p[1..2], 0, &[0xc1; 4]));
        assert!(write_physical(&p[2..3], 0, &[0xc2; 4]));
        let at = |page: usize| (parent + page * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(at(0), 1, p.as_ptr()), at(0));
        // The 0x2404 part's pages, mapped before the ring's split (our
        // placeholder is split around them, so the piece at the ring ends
        // where they begin: runs 796 and 799).
        split(5, 3, 0x2404);
        assert_eq!(XMemMapPhysicalPages(at(5), 2, p[1..].as_ptr()), at(5));
        (parent, p)
    }

    /// One ring test at a time: the arena that is pretended is one for all.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Plain memory at the hole stands for the arena.
    fn stand_in(at: usize, len: usize) -> bool {
        // SAFETY: the hole the carve left.
        let got = unsafe { VirtualAlloc(at as _, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if got as usize == at {
            victory_gpu::ring_home_pretend(at, len);
        }
        got as usize == at
    }

    fn region(at: usize) -> (usize, usize, u32) {
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a plain query.
        unsafe { VirtualQueryEx(GetCurrentProcess(), at as _, &mut i, size_of_val(&i)) };
        (i.BaseAddress as usize, i.RegionSize, i.State)
    }

    /// The ring's split homes the ring and the rest of the reservation, 10
    /// pages from page 2, the 0x2404 part's mapped pages with it (their
    /// bytes copied in); the 0x1004 part's view stays; later splits inside
    /// are bookkeeping and later maps into them copies.
    #[test]
    fn the_ring_is_homed_with_the_rest_of_its_reservation() {
        let _serial = serial();
        let (parent, p) = the_houses_sequence();
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        super::carve_with(parent + 2 * PAGE, 3 * PAGE, 0x8404, stand_in);
        assert_eq!(
            region(parent + 2 * PAGE),
            (parent + 2 * PAGE, 10 * PAGE, MEM_COMMIT),
            "one arena from the ring to the reservation's end"
        );
        assert!(victory_gpu::ring_home_inside(parent + 2 * PAGE, 10 * PAGE));
        assert_eq!(byte(parent + 5 * PAGE), 0xc1, "the 0x2404 page's bytes");
        assert_eq!(byte(parent + 6 * PAGE), 0xc2);
        assert!(
            physical()
                .views
                .range(parent + 2 * PAGE..parent + 12 * PAGE)
                .next()
                .is_none()
        );
        assert_eq!(
            physical().homed.range(parent..parent + 12 * PAGE).count(),
            2
        );
        assert!(
            physical().views.contains_key(&parent),
            "the 0x1004 part's view"
        );
        assert_eq!(region(parent).2, MEM_COMMIT);
        // A later split inside, and a map into the 0x2004 part.
        let split = XMemVirtualAlloc((parent + 8 * PAGE) as _, 4 * PAGE, 0x2040_6000, 0, 0x2004);
        assert_eq!(split as usize, parent + 8 * PAGE);
        assert_eq!(
            XMemMapPhysicalPages((parent + 9 * PAGE) as _, 1, p[2..].as_ptr()),
            (parent + 9 * PAGE) as _
        );
        assert_eq!(byte(parent + 9 * PAGE), 0xc2);
        assert_eq!(
            physical().homed.range(parent..parent + 12 * PAGE).count(),
            3
        );
        // Clean up: the homed pages, the view, the stand-in, the reservation.
        let at = (parent + 2 * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(at, 10, std::ptr::null()), at);
        assert_eq!(
            XMemMapPhysicalPages(parent as _, 1, std::ptr::null()),
            parent as _
        );
        victory_gpu::ring_home_pretend(0, 0);
        assert_eq!(XMemFreePhysicalPages(3, p.as_ptr()), 1);
        // SAFETY: ours.
        unsafe {
            VirtualFree(at, 0, MEM_RELEASE);
            VirtualFree(parent as _, 0, MEM_RELEASE);
        }
    }

    /// A stale reservation's end (memory not ours past the real one): the
    /// carve to it finds no placeholder there and changes nothing; the ring
    /// alone is homed then.
    #[test]
    fn a_stale_reservation_end_homes_the_ring_alone() {
        let _serial = serial();
        const PLACEHOLDER: u32 = 0x4_0000;
        let parent = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 * PAGE,
            MEM_RESERVE | PLACEHOLDER,
            0,
            1,
        ) as usize;
        assert_ne!(parent, 0);
        // Pages [12, 16) become plain memory of someone else's, in place.
        // SAFETY: our placeholder, split and its tail replaced.
        let tail = unsafe {
            VirtualFree(
                (parent + 12 * PAGE) as _,
                4 * PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
            VirtualAlloc2(
                GetCurrentProcess(),
                (parent + 12 * PAGE) as _,
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(tail as usize, parent + 12 * PAGE);
        let ring = parent + 2 * PAGE;
        super::carve_with(ring, 3 * PAGE, 0x8404, stand_in);
        assert_eq!(region(ring), (ring, 3 * PAGE, MEM_COMMIT), "the ring alone");
        assert!(victory_gpu::ring_home_inside(ring, 3 * PAGE));
        assert_eq!(region(ring + 3 * PAGE).2, MEM_RESERVE, "the rest stays");
        assert_eq!(region(parent + 12 * PAGE).2, MEM_COMMIT, "not touched");
        victory_gpu::ring_home_pretend(0, 0);
        // SAFETY: ours.
        unsafe {
            VirtualFree(ring as _, 0, MEM_RELEASE);
            VirtualFree(parent as _, 0, MEM_RELEASE);
            VirtualFree((ring + 3 * PAGE) as _, 0, MEM_RELEASE);
            VirtualFree(tail, 0, MEM_RELEASE);
        }
    }

    /// Refused (no device here), the carve leaves everything as it was: the
    /// 0x2404 part's pages mapped again with their bytes, the rest a
    /// placeholder that takes maps.
    #[test]
    fn a_refused_carve_puts_everything_back() {
        let _serial = serial();
        let (parent, p) = the_houses_sequence();
        let refused = COUNTS[super::REFUSED].load(Relaxed);
        super::carve_with(parent + 2 * PAGE, 3 * PAGE, 0x8404, |_, _| false);
        assert!(COUNTS[super::REFUSED].load(Relaxed) > refused);
        assert!(physical().views.contains_key(&(parent + 5 * PAGE)));
        // SAFETY: mapped again.
        assert_eq!(unsafe { ((parent + 5 * PAGE) as *const u8).read() }, 0xc1);
        assert_eq!(region(parent + 2 * PAGE).2, MEM_RESERVE);
        let at = (parent + 3 * PAGE) as *mut c_void;
        assert_eq!(
            XMemMapPhysicalPages(at, 1, p.as_ptr()),
            at,
            "a placeholder still"
        );
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        assert_eq!(
            XMemMapPhysicalPages((parent + 5 * PAGE) as _, 2, std::ptr::null()),
            (parent + 5 * PAGE) as _
        );
        assert_eq!(
            XMemMapPhysicalPages(parent as _, 1, std::ptr::null()),
            parent as _
        );
        assert_eq!(XMemFreePhysicalPages(3, p.as_ptr()), 1);
    }

    /// With plain memory standing for the arena: a map into the ring copies
    /// the page's bytes; a title write there stays there; a second address
    /// of the page gets the arena's bytes; DirectStorage into the page
    /// reaches the arena; an unmap gives the bytes back to an address that
    /// still shows the page; the queue's page mapping copy maps into it too.
    #[test]
    fn the_ring_holds_copies_of_its_pages() {
        let _serial = serial();
        let (mut p, mut n) = ([0usize; 2], 2);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, p.as_mut_ptr()), 1);
        assert!(write_physical(&p[..1], 0, &[0x11; 8]));
        // SAFETY: plain memory of ours, standing for the arena.
        let ring = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(ring, 0);
        victory_gpu::ring_home_pretend(ring, 2 * PAGE);
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        let write = |at: usize, v: u8| unsafe { (at as *mut u8).write_volatile(v) };

        assert_eq!(XMemMapPhysicalPages(ring as _, 2, p.as_ptr()), ring as _);
        assert_eq!(byte(ring + 7), 0x11, "the page's bytes, copied");
        assert!(physical().views.get(&ring).is_none(), "no view");
        assert_eq!(physical().homed.range(ring..ring + 2 * PAGE).count(), 2);

        // A title write to the ring, then the page at a second address.
        write(ring, 0x22);
        let x = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        let aliased = COUNTS[ALIASED].load(Relaxed);
        assert_eq!(XMemMapPhysicalPages(x, 1, p.as_ptr()), x);
        assert_eq!(byte(x as usize), 0x22, "the arena's bytes");
        assert!(COUNTS[ALIASED].load(Relaxed) > aliased);

        // DirectStorage into the second page.
        let stored = COUNTS[STORAGE].load(Relaxed);
        assert!(write_physical(&p[1..], 5, &[0x33]));
        pages_written(&p[1..], 5, 1);
        assert_eq!(byte(ring + PAGE + 5), 0x33);
        assert!(COUNTS[STORAGE].load(Relaxed) > stored);

        // Unmaps: the second page shows nowhere else, and gets the ring's
        // bytes back all the same; the first is shown at `x`, which gets
        // them.
        write(ring + PAGE + 9, 0x66);
        assert_eq!(
            XMemMapPhysicalPages((ring + PAGE) as _, 1, std::ptr::null()),
            (ring + PAGE) as _
        );
        let second = physical().pages.get(&p[1]).cloned().expect("known page");
        let got = View::map_own(&second, 1).expect("mapped").bytes(9, 1)[0];
        assert_eq!(got, 0x66, "the ring's bytes, back in the page");
        write(ring, 0x44);
        let back = COUNTS[COPIED_BACK].load(Relaxed);
        assert_eq!(
            XMemMapPhysicalPages(ring as _, 1, std::ptr::null()),
            ring as _
        );
        assert_eq!(byte(x as usize), 0x44);
        assert!(COUNTS[COPIED_BACK].load(Relaxed) > back);
        assert_eq!(physical().homed.range(ring..ring + 2 * PAGE).count(), 0);

        // The queue's page mapping copy, from `x` into the ring.
        write(x as usize + 1, 0x55);
        assert!(map_alias(ring as u64, x as u64, PAGE as u64));
        assert_eq!(byte(ring + 1), 0x55);
        assert!(map_alias(ring as u64, 0, PAGE as u64));
        assert_eq!(physical().homed.range(ring..ring + 2 * PAGE).count(), 0);

        assert_eq!(XMemMapPhysicalPages(x, 1, std::ptr::null()), x);
        victory_gpu::ring_home_pretend(0, 0);
        assert_eq!(XMemFreePhysicalPages(2, p.as_ptr()), 1);
        // SAFETY: ours.
        unsafe { VirtualFree(ring as _, 0, MEM_RELEASE) };
    }
}
