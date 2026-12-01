//! Cold write-watched memory guarded instead of walked
//! (`VICTORY_COLD_GUARD=1`; off by default; in-run A/B).
//!
//! The kernel's write watch walks the whole range it is asked about, written
//! or not (0.86 us a MiB on this PC). A submission asks about every host
//! copy it refreshes, the same ones each time, about 11 times a frame. In
//! run 545, ~755 of the ~1,000 MB walked a frame lay in 2 MiB chunks no
//! asking had found written for 64 askings in a row.
//!
//! Such a chunk (committed read-write private memory, wholly in the range
//! just walked, not lazy copy-back's) is made read-only and left out of
//! the walks from then on. What was written between the walk and the
//! protection is asked once more at once (the watch bits are still set) and
//! noted. A write later faults: the chunk is made read-write again and
//! leaves the set before the write is made again, which sets its watch bit,
//! so the next asking that walks it finds that page. A failed protection
//! (a block pinned elsewhere) leaves the chunk walked as before.
//!
//! What can change a chunk with no fault: our own kernel writes
//! ([`open_range`], from [`super::writing`] and `host::write_mapped`), the
//! runtime remapping or reserving over it ([`changed`]), and the title's own
//! calls that change protection or commitment (not told to us). For those,
//! one in [`TURN`] askings walks a cold chunk anyway (by chunk number), and
//! a write found there takes it out of the set (counted as missed);
//! `VICTORY_COLD_GUARD_VERIFY=1` walks them all every time and counts what
//! it finds.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// 2 MiB chunks.
pub(super) const SHIFT: u32 = 21;
pub(super) const CHUNK: usize = 1 << SHIFT;

/// Askings in a row that found a chunk unwritten before it is guarded.
const COLD_AFTER: u32 = 64;

/// One in this many askings of a guarded chunk walks it anyway.
const TURN: u64 = 16;

/// Whether cold chunks are guarded and left out of the walks.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    crate::toggled!("VICTORY_COLD_GUARD")
}

#[cfg(test)]
thread_local! {
    /// Tests: the switch for this thread.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether guarded chunks are walked anyway, to count writes the guard
/// missed (`VICTORY_COLD_GUARD_VERIFY=1`).
pub(super) fn verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COLD_GUARD_VERIFY").is_some_and(|v| v == "1"))
}

/// Guarded chunks (chunk numbers).
static COLD: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
/// How many: the fault path's check without the lock.
static COLD_N: AtomicUsize = AtomicUsize::new(0);
/// Per chunk: askings in a row that found it unwritten.
static STREAKS: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);
/// Askings of guarded chunks, for the turn walk.
static TURNS: AtomicU64 = AtomicU64::new(0);

/// Since the last frame line: chunks guarded, protections refused, faults
/// that opened one, chunks opened by our writes or the runtime, bytes left
/// out of walks, writes found in a guarded chunk (missed by the guard).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Since the last frame line: chunks that turned cold, of them skipped as
/// lazy copy-back's, and refusals by reason (not committed read-write
/// throughout, write-combined, the protection call failed).
static WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A chunk turned cold (`lazy`: and was left to lazy copy-back).
pub(super) fn turned(lazy: bool) {
    WHY[0].fetch_add(1, Relaxed);
    if lazy {
        WHY[1].fetch_add(1, Relaxed);
    }
}

fn cold() -> std::sync::MutexGuard<'static, BTreeSet<usize>> {
    COLD.lock().unwrap_or_else(|e| e.into_inner())
}

/// The parts of pages `[first, last)` (of `page` bytes each) to walk:
/// without the guarded chunks wholly inside, unless their turn came or
/// verify is on (`walked_anyway` then lists those chunks).
pub(super) fn parts(
    first: usize,
    last: usize,
    page: usize,
    walked_anyway: &mut Vec<usize>,
) -> Vec<(usize, usize)> {
    if COLD_N.load(Relaxed) == 0 || first >= last {
        return vec![(first, last)];
    }
    let (start, end) = (first * page, last * page);
    let set = cold();
    let mut out = Vec::new();
    let mut at = first;
    for &chunk in set.range(start >> SHIFT..=(end - 1) >> SHIFT) {
        let (a, b) = (chunk << SHIFT, (chunk + 1) << SHIFT);
        if a < start || b > end {
            continue;
        }
        if !on() || verify() || TURNS.fetch_add(1, Relaxed) % TURN == 0 {
            walked_anyway.push(chunk);
            continue;
        }
        let (pa, pb) = (a / page, b / page);
        if pa > at {
            out.push((at, pa));
        }
        at = pb;
        COUNTS[4].fetch_add(CHUNK as u64, Relaxed);
    }
    if at < last {
        out.push((at, last));
    }
    out
}

/// A walk of `[start, end)` (bytes) found the addresses `found` written:
/// streaks move; writes found in guarded chunks walked anyway take them
/// out (missed); the chunks that turned cold are returned, to be guarded.
pub(super) fn walked(start: usize, end: usize, found: &[usize], anyway: &[usize]) -> Vec<usize> {
    if start >= end {
        return Vec::new();
    }
    let mut written: Vec<usize> = found.iter().map(|&a| a >> SHIFT).collect();
    written.sort_unstable();
    written.dedup();
    for &chunk in anyway {
        // Still guarded and found written: a write the guard did not see
        // (one a fault opened meanwhile has left the set already).
        if written.binary_search(&chunk).is_ok() && open(chunk) {
            COUNTS[5].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 8 {
                    tracing::warn!(
                        chunk = format_args!("{:#x}", chunk << SHIFT),
                        "a guarded cold chunk was found written by a walk (VICTORY_COLD_GUARD): the guard missed a write"
                    );
                }
            }
        }
    }
    let mut turned = Vec::new();
    let mut guard = STREAKS.lock().unwrap_or_else(|e| e.into_inner());
    let streaks = guard.get_or_insert_with(HashMap::new);
    if streaks.len() > 1 << 20 {
        streaks.clear();
    }
    let first = start.div_ceil(CHUNK);
    let last = end >> SHIFT;
    for chunk in first..last {
        let streak = streaks.entry(chunk).or_insert(0);
        if written.binary_search(&chunk).is_ok() {
            *streak = 0;
        } else {
            *streak = streak.saturating_add(1);
            if *streak == COLD_AFTER {
                turned.push(chunk);
            }
        }
    }
    turned
}

/// Guards chunk `chunk` if it is committed read-write memory throughout;
/// false if it was not guarded (its streak starts again).
pub(super) fn guard(chunk: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
        VirtualQuery,
    };
    let at = chunk << SHIFT;
    // Home memory (`crate::vram_home`): a question to Windows there takes
    // 4.4 ms (the run of its pages is 2.2 GB long), and it is never
    // plain read-write memory.
    if crate::vram_home::touches(at, CHUNK) {
        return false;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    crate::vram_home::asked(at, crate::vram_home::Ask::Query);
    // SAFETY: a valid out pointer of the right size.
    let answered = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } != 0;
    let whole = answered
        && info.State == MEM_COMMIT
        && info.Protect == PAGE_READWRITE
        && info.BaseAddress as usize + info.RegionSize >= at + CHUNK;
    if !whole {
        const PAGE_WRITECOMBINE: u32 = 0x400;
        WHY[if answered && info.State == MEM_COMMIT && info.Protect & PAGE_WRITECOMBINE != 0 {
            3
        } else {
            2
        }]
        .fetch_add(1, Relaxed);
    }
    let mut set = cold();
    let guarded = whole && {
        let mut old = 0;
        // SAFETY: committed read-write title memory, made read-only; a write
        // faults into [`on_fault`].
        unsafe {
            crate::vram_home::asked_range(at, CHUNK, crate::vram_home::Ask::Protect);
            VirtualProtect(at as *const _, CHUNK, PAGE_READONLY, &mut old) != 0
        }
    };
    if guarded {
        set.insert(chunk);
        COLD_N.store(set.len(), Relaxed);
        COUNTS[0].fetch_add(1, Relaxed);
    } else {
        COUNTS[1].fetch_add(1, Relaxed);
        if whole {
            WHY[4].fetch_add(1, Relaxed);
        }
        drop(set);
        reset(chunk);
    }
    guarded
}

fn reset(chunk: usize) {
    if let Some(streaks) = STREAKS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        streaks.insert(chunk, 0);
    }
}

/// Takes `chunk` out of the set and makes it read-write again; false if it
/// was not guarded.
fn open(chunk: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut set = cold();
    if !set.remove(&chunk) {
        return false;
    }
    COLD_N.store(set.len(), Relaxed);
    let mut old = 0;
    // SAFETY: a chunk this module made read-only.
    unsafe {
        VirtualProtect(
            (chunk << SHIFT) as *const _,
            CHUNK,
            PAGE_READWRITE,
            &mut old,
        )
    };
    drop(set);
    reset(chunk);
    true
}

/// A write fault at `at`: true if it was a guarded chunk, now open (the
/// write is made again).
pub(super) fn on_fault(at: usize) -> bool {
    if COLD_N.load(Relaxed) == 0 {
        return false;
    }
    let opened = open(at >> SHIFT);
    if opened {
        COUNTS[2].fetch_add(1, Relaxed);
    }
    opened
}

/// We are about to write `[at, at + len)` without a fault (the kernel, or
/// our own kernel writes): guarded chunks there are opened first.
pub(crate) fn open_range(at: usize, len: usize) {
    if COLD_N.load(Relaxed) == 0 || len == 0 {
        return;
    }
    for chunk in at >> SHIFT..=(at.saturating_add(len) - 1) >> SHIFT {
        if open(chunk) {
            COUNTS[3].fetch_add(1, Relaxed);
        }
    }
}

/// The runtime mapped, unmapped or reserved `[at, at + len)`: chunks there
/// leave the set as they are (what is there now is new memory).
pub(super) fn changed(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (a, b) = (at >> SHIFT, (at.saturating_add(len) - 1) >> SHIFT);
    if COLD_N.load(Relaxed) != 0 {
        let mut set = cold();
        let gone: Vec<usize> = set.range(a..=b).copied().collect();
        for chunk in gone {
            set.remove(&chunk);
            COUNTS[3].fetch_add(1, Relaxed);
        }
        COLD_N.store(set.len(), Relaxed);
    }
    if let Some(streaks) = STREAKS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for chunk in a..=b {
            streaks.remove(&chunk);
        }
    }
}

/// The frame line.
pub(super) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let [guarded, refused, faults, opened, skipped, missed] =
        [0, 1, 2, 3, 4, 5].map(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames);
    let n = COLD_N.load(Relaxed);
    tracing::info!(
        "cold write-watched chunks guarded, not walked (VICTORY_COLD_GUARD={}{}): {n} now ({} MB); per frame {guarded:.1} guarded, \
         {refused:.1} refused, {faults:.1} opened by a write fault, {opened:.1} by our writes or the runtime, {:.0} MB left out \
         of walks, {missed:.2} found written by a walk anyway (missed)",
        u8::from(on()),
        if verify() { ", verify" } else { "" },
        n * CHUNK >> 20,
        skipped / (1 << 20) as f64
    );
    let [turned, lazy, not_whole, wc, failed] =
        [0, 1, 2, 3, 4].map(|i| WHY[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "  cold chunks per frame: {turned:.2} turned cold, {lazy:.2} of them left to lazy copy-back; refused: {not_whole:.2} not committed \
         read-write throughout, {wc:.2} write-combined, {failed:.2} the protection call failed"
    );
}

#[cfg(test)]
mod tests {
    use super::{CHUNK, SHIFT, TEST_ON, changed, open_range};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn guarded(chunk: usize) -> bool {
        super::cold().contains(&chunk)
    }

    /// 8 MiB of write-watched memory and a 2 MiB chunk wholly inside it.
    fn memory() -> (usize, usize, usize) {
        let len = 8 << 20;
        // SAFETY: a fresh reservation of ours, let go by the test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        let chunk = at.div_ceil(CHUNK);
        (at, len, chunk)
    }

    /// Asks about `[at, at + len)` `n` times; the pages found written the
    /// last time, by address.
    fn ask(at: usize, len: usize, n: usize) -> Vec<usize> {
        let mut last = Vec::new();
        for _ in 0..n {
            let (now, written) = super::super::written_now(at, len + at).expect("write-watched");
            last = written
                .iter()
                .filter(|&&(_, w)| w == now)
                .map(|&(p, _)| p * super::super::PAGE)
                .collect();
        }
        last
    }

    /// A chunk unwritten for 64 askings is guarded and left out; a write
    /// faults it open and the next asking finds the page; our own writes
    /// and the runtime open or drop it; switched off, nothing is guarded.
    #[test]
    fn serial_a_cold_chunk_is_guarded_and_a_write_opens_it_and_is_found() {
        super::super::install();
        TEST_ON.with(|t| t.set(Some(true)));
        let (at, len, chunk) = memory();
        let base = chunk << SHIFT;
        ask(at, len, 1);
        assert!(!guarded(chunk));
        ask(at, len, 64);
        assert!(guarded(chunk), "cold for 64 askings: guarded");
        // A write into it faults it open; the next asking finds the page.
        // SAFETY: committed memory of ours (read-only now: the write faults
        // into the handler, which opens it).
        unsafe { ((base + 0x1_2345) as *mut u8).write_volatile(7) };
        assert!(!guarded(chunk), "opened by the write fault");
        let found = ask(at, len, 1);
        assert!(
            found.contains(&((base + 0x1_2345) / super::super::PAGE * super::super::PAGE)),
            "the write is found: {found:x?}"
        );
        // Cold again, then our own kernel write opens it first.
        ask(at, len, 65);
        assert!(guarded(chunk));
        open_range(base + 100, 10);
        assert!(!guarded(chunk));
        // Cold again, then the runtime changes it: dropped from the set.
        ask(at, len, 65);
        assert!(guarded(chunk));
        changed(base, CHUNK);
        assert!(!guarded(chunk));
        // A chunk not wholly committed read-write is not guarded.
        // SAFETY: a page of our own reservation decommitted.
        unsafe { VirtualFree(base as *mut _, 0x1_0000, MEM_DECOMMIT) };
        ask(at, len, 65);
        assert!(
            !guarded(chunk),
            "a chunk with a decommitted page is not guarded"
        );
        // Off: nothing is guarded, however cold.
        TEST_ON.with(|t| t.set(Some(false)));
        let (at2, len2, chunk2) = memory();
        ask(at2, len2, 70);
        assert!(!guarded(chunk2));
        TEST_ON.with(|t| t.set(None));
        // SAFETY: our reservations.
        unsafe {
            VirtualFree(at as *mut _, 0, MEM_RELEASE);
            VirtualFree(at2 as *mut _, 0, MEM_RELEASE);
        }
        changed(at, len);
        changed(at2, len2);
    }
}
