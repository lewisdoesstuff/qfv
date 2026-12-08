//! xmem's part of a trace (`victory_gpu::trace`): the shape of title memory.
//!
//! **Capture.** The title's reservations and physical page allocations and
//! frees are told as they happen (history, replayed in order from the
//! replay's start, so its sections and page numbers come out the same);
//! maps only within the window. At the window's start xmem writes its
//! views (`Kind::Views`): every address range that shows a section's pages
//! now, with the section by the order it was made in.
//!
//! **Replay.** [`replay_event`] makes each reservation again at the address
//! the capture got (`take_forced`; the range kept free by a guard from the
//! replay's start), the physical pages in the same order, and maps within
//! the window; [`replay_views`] maps every view again through xmem's own
//! `map`, so the vk engine, the ring's home and the GPU side are told as in
//! the game.
//!
//! **Event payloads** (first byte the kind): 1 reservation `(base, size,
//! kind, flags, protect, got)`, 2 physical pages `(flags, n, first)`, 3
//! free `(n, pages)`, 4 map `(address, n, has pages, pages)`.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, Weak};

use victory_gpu::trace::format::{Dec, Enc};
use windows_sys::Win32::System::Memory::{
    MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
};

use super::{PAGE, Section, Slice, physical};

const RESERVE: u8 = 1;
const ALLOC: u8 = 2;
const FREE: u8 = 3;
const MAP: u8 = 4;

static ORDINAL: Mutex<u64> = Mutex::new(1);
/// Sections by ordinal (only while a trace or a replay is on).
static SECTIONS: Mutex<Option<HashMap<u64, Weak<Section>>>> = Mutex::new(None);

pub(super) fn next_ordinal() -> u64 {
    let mut o = ORDINAL.lock().unwrap_or_else(|e| e.into_inner());
    let n = *o;
    *o += 1;
    n
}

/// Whether sections are kept by ordinal (a trace or a replay).
fn keeping() -> bool {
    victory_gpu::trace::on() || victory_gpu::trace::replay_running()
}

pub(super) fn made(s: &Arc<Section>) {
    if keeping() {
        SECTIONS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(s.5, Arc::downgrade(s));
    }
}

fn section(ordinal: u64) -> Option<Arc<Section>> {
    SECTIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&ordinal)?
        .upgrade()
}

/// Registers the views writer (xmem's init).
pub(super) fn register() {
    victory_gpu::trace::set_views_writer(write_views);
}

pub(super) fn virtual_alloc(
    base: usize,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    got: usize,
) {
    if !victory_gpu::trace::on() {
        return;
    }
    let mut e = Enc::new();
    e.u8(RESERVE)
        .u64(base as u64)
        .u64(size as u64)
        .u32(kind)
        .u64(flags)
        .u32(protect)
        .u64(got as u64);
    victory_gpu::trace::xmem_event(&e.0);
    if base == 0 && got != 0 {
        victory_gpu::trace::reserved(got as u64, size as u64);
    }
}

pub(super) fn alloc_physical(flags: u64, n: usize, first: usize) {
    if !victory_gpu::trace::on() {
        return;
    }
    let mut e = Enc::new();
    e.u8(ALLOC).u64(flags).u64(n as u64).u64(first as u64);
    victory_gpu::trace::xmem_event(&e.0);
}

pub(super) fn free_physical(pages: &[usize]) {
    if !victory_gpu::trace::on() {
        return;
    }
    let mut e = Enc::with_capacity(16 + pages.len() * 8);
    e.u8(FREE).u64(pages.len() as u64);
    for &p in pages {
        e.u64(p as u64);
    }
    victory_gpu::trace::xmem_event(&e.0);
}

pub(super) fn map_physical(address: usize, n: usize, pages: *const usize) {
    if !victory_gpu::trace::in_window() {
        return;
    }
    let mut e = Enc::with_capacity(32 + n * 8);
    e.u8(MAP).u64(address as u64).u64(n as u64);
    if pages.is_null() {
        e.u8(0);
    } else {
        e.u8(1);
        for i in 0..n {
            // SAFETY: the title passes `n` page numbers.
            e.u64(unsafe { *pages.add(i) } as u64);
        }
    }
    victory_gpu::trace::xmem_event(&e.0);
}

/// The views (and the ring's homed pages) at the window's start, in
/// records of at most 64k: `(base, len, section ordinal, index)` each.
fn write_views(out: &mut dyn FnMut(&[u8])) {
    let physical = physical();
    let mut entries: Vec<(u64, u64, u64, u64)> = physical
        .views
        .iter()
        .map(|(&base, (len, s))| (base as u64, *len as u64, s.section.5, s.index as u64))
        .collect();
    entries.extend(
        physical
            .homed
            .iter()
            .map(|(&at, s)| (at as u64, PAGE as u64, s.section.5, s.index as u64)),
    );
    drop(physical);
    for chunk in entries.chunks(1 << 16) {
        let mut e = Enc::with_capacity(chunk.len() * 32);
        for &(b, l, o, i) in chunk {
            e.u64(b).u64(l).u64(o).u64(i);
        }
        out(&e.0);
    }
    tracing::info!(views = entries.len(), "trace: xmem views written");
}

// ---- the replay ------------------------------------------------------------------

thread_local! {
    static FORCED: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(super) fn take_forced() -> Option<usize> {
    FORCED.with(Cell::take)
}

/// The replay's guards: reservations keeping the capture's ranges free
/// until xmem or the vk heap makes them again, by start.
static GUARDS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// Reserves each range (start, len) so nothing else takes it before the
/// replay makes it again. Returns the ranges that could not be reserved.
pub fn reserve_guards(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut g = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    let mut failed = Vec::new();
    for &(at, len) in ranges {
        // SAFETY: a plain reservation at a fixed address.
        let got = unsafe {
            VirtualAlloc(
                at as *const c_void,
                len as usize,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        if got as u64 == at {
            g.insert(at as usize, len as usize);
        } else {
            if !got.is_null() {
                // SAFETY: what we just reserved.
                unsafe { VirtualFree(got, 0, MEM_RELEASE) };
            }
            failed.push((at, len));
        }
    }
    failed
}

/// Lets go of the guard over `at` (before something is made there).
pub fn release_guard(at: usize) {
    let mut g = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    let hit = g
        .range(..=at)
        .next_back()
        .filter(|(s, l)| at < *s + *l)
        .map(|(&s, _)| s);
    if let Some(s) = hit {
        g.remove(&s);
        // SAFETY: our own guard reservation, unused.
        unsafe { VirtualFree(s as *mut c_void, 0, MEM_RELEASE) };
    }
}

/// Counts of the replay's xmem work: reservations, physical page calls,
/// maps, and the ones that came out other than in the capture.
pub static REPLAYED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One event of the capture, made again.
pub fn replay_event(payload: &[u8]) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut d = Dec::new(payload);
    let r = (|| -> Result<(), victory_gpu::trace::format::Short> {
        match d.u8()? {
            RESERVE => {
                let (base, size, kind, flags, protect, got) =
                    (d.u64()?, d.u64()?, d.u32()?, d.u64()?, d.u32()?, d.u64()?);
                if base == 0 {
                    if got == 0 {
                        return Ok(());
                    }
                    FORCED.with(|f| f.set(Some(got as usize)));
                }
                let at = super::XMemVirtualAlloc(
                    base as *mut c_void,
                    size as usize,
                    kind,
                    flags,
                    protect,
                );
                FORCED.with(|f| f.set(None));
                REPLAYED[0].fetch_add(1, Relaxed);
                if at as u64 != got {
                    REPLAYED[3].fetch_add(1, Relaxed);
                    tracing::error!(
                        base = format_args!("{base:#x}"),
                        size,
                        want = format_args!("{got:#x}"),
                        got = format_args!("{:#x}", at as u64),
                        "replay: a title reservation did not come back where it was"
                    );
                }
            }
            ALLOC => {
                let (flags, n, first) = (d.u64()?, d.u64()? as usize, d.u64()? as usize);
                let mut count = n;
                let mut pages = vec![0usize; n.max(1)];
                super::XMemAllocatePhysicalPages(flags, &mut count, pages.as_mut_ptr());
                REPLAYED[1].fetch_add(1, Relaxed);
                if pages[0] != first {
                    REPLAYED[3].fetch_add(1, Relaxed);
                    tracing::error!(
                        want = first,
                        got = pages[0],
                        "replay: physical page numbers came out other than in the capture"
                    );
                }
            }
            FREE => {
                let n = d.u64()? as usize;
                let mut pages = Vec::with_capacity(n);
                for _ in 0..n {
                    pages.push(d.u64()? as usize);
                }
                super::XMemFreePhysicalPages(n, pages.as_ptr());
                REPLAYED[1].fetch_add(1, Relaxed);
            }
            MAP => {
                let (address, n) = (d.u64()? as usize, d.u64()? as usize);
                let pages = if d.u8()? == 0 {
                    None
                } else {
                    let mut p = Vec::with_capacity(n);
                    for _ in 0..n {
                        p.push(d.u64()? as usize);
                    }
                    Some(p)
                };
                super::XMemMapPhysicalPages(
                    address as *mut c_void,
                    n,
                    pages.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                );
                REPLAYED[2].fetch_add(1, Relaxed);
            }
            _ => {}
        }
        Ok(())
    })();
    if r.is_err() {
        tracing::error!("replay: an xmem event could not be read");
    }
}

/// The views at the window's start, mapped again.
pub fn replay_views(payload: &[u8]) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut d = Dec::new(payload);
    let mut physical = super::Changing::new();
    while d.left() >= 32 {
        let (Ok(base), Ok(len), Ok(ord), Ok(index)) = (d.u64(), d.u64(), d.u64(), d.u64()) else {
            break;
        };
        let Some(section) = section(ord) else {
            REPLAYED[3].fetch_add(1, Relaxed);
            continue;
        };
        let slice = Slice {
            section,
            index: index as usize,
        };
        if !super::map(&mut physical, base as usize, len as usize, slice) {
            REPLAYED[3].fetch_add(1, Relaxed);
        }
        REPLAYED[2].fetch_add(1, Relaxed);
    }
}

/// The window's start's views again over `ranges` (`(address, pages)`, the
/// pages the window's maps touched), before a later loop: the maps a loop
/// made (texture pages streamed in and out) undone, as the window's start
/// had them (12-08: loop 1 read pages loop 0 had unmapped and faulted).
pub fn restore_views(views: &[u8], ranges: &[(u64, u64)]) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut physical = super::Changing::new();
    for &(at, n) in ranges {
        super::map_pages_in(
            &mut physical,
            at as *mut c_void,
            n as usize,
            std::ptr::null(),
        );
    }
    let mut d = Dec::new(views);
    while d.left() >= 32 {
        let (Ok(base), Ok(len), Ok(ord), Ok(index)) = (d.u64(), d.u64(), d.u64(), d.u64()) else {
            break;
        };
        for &(at, n) in ranges {
            let (lo, hi) = (base.max(at), (base + len).min(at + n * PAGE as u64));
            if lo >= hi {
                continue;
            }
            let Some(section) = section(ord) else {
                REPLAYED[3].fetch_add(1, Relaxed);
                continue;
            };
            let slice = Slice {
                section,
                index: index as usize + (lo - base) as usize / PAGE,
            };
            if !super::map(&mut physical, lo as usize, (hi - lo) as usize, slice) {
                REPLAYED[3].fetch_add(1, Relaxed);
            }
            REPLAYED[2].fetch_add(1, Relaxed);
        }
    }
}

/// xmem's init for the replay (its hooks into the GPU side, as `module`
/// does for a game).
pub fn replay_init() {
    let _ = super::module();
}
