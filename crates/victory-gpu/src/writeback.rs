//! `VICTORY_CLWB_HOOK` (on by default since run 744, `=0` off; step 3, victory-notes
//! gdk-survey-2026-11-29.md item 2): the title's own write-backs of
//! cached-garlic memory, against the guards' faults; and, always, what the
//! guards cost by the protection of the title's reservations.
//!
//! Protection 0x2004 is cached garlic on the console: CPU-cached, GPU
//! read-write, not coherent. The title writes its CPU lines back before the
//! GPU reads them, through a helper (image offset 0x4e4b670, `start` in rcx,
//! `length` in rdx, `clwb` per 64-byte line; 33 callers) and one inlined
//! loop (+0x532f1b0, not hooked). The exe has no `clflush`. If those
//! write-backs cover what the guards find written, they are an exact dirty
//! signal: no guards, faults or hashing for that memory.
//!
//! Run 727: 46-55k write-back calls a second, all into 0x2004 memory, which
//! the write watch does not track (its pages are guarded); the first hook
//! took locks on every call and cost about 30 ms of wall. Now the thunk
//! ([`note`]) and the guard fault handler ([`faulted`]) only push onto a
//! buffer of their thread's own; the line ([`line`], every 5 s) drains them
//! and does the matching. A guard fault in one span counts as covered when
//! a write-back named its page in that span or the next (the title writes,
//! then writes back). `VICTORY_CLWB_RECORD` (toggled!, on) turns the
//! recording off live, leaving a hook that returns at once: an in-run A/B
//! of the hook's own cost.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Image offset of the title's write-back helper (game_scarlett_master.exe
/// 1.0.2.1), and its first 16 bytes (`lea rax, [rdx+rcx-1]; and rcx, -64;
/// nop dword [rax+0]`), compared before it is patched.
pub const HELPER: usize = 0x4e4b670;
pub const HELPER_BYTES: [u8; 16] = [
    0x48, 0x8D, 0x44, 0x0A, 0xFF, 0x48, 0x83, 0xE1, 0xC0, 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00,
];

/// The title's write-back loops inlined in one function (+0x532f140, five:
/// the image holds six clwb, the helper's and these): each from its
/// `mov ecx, eax` (the length, from the call before) through its loop's
/// `jbe`, the start at `[rdi + offset]`. Run 733 saw 0x2004 faults not on
/// pages the helper wrote back (99.9% in one span): these.
pub const INLINED: [(usize, u8, &[u8]); 5] = [
    (
        0x532f197,
        0x00,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x07, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0, 0xc0,
            0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0f, 0xae,
            0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3,
        ],
    ),
    (
        0x532f1df,
        0x10,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x10, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x66, 0x90, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8,
            0x76, 0xf3,
        ],
    ),
    (
        0x532f21f,
        0x20,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x20, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x66, 0x90, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8,
            0x76, 0xf3,
        ],
    ),
    (
        0x532f26d,
        0x30,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x30, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x0f, 0x1f, 0x40, 0x00, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48,
            0x39, 0xc8, 0x76, 0xf3,
        ],
    ),
    (
        0x532f2ab,
        0x40,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x40, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3,
        ],
    ),
];

/// The code for [`INLINED`]`[i]`: `mov r11, stub; call r11` (r11 and rdx are
/// dead after the call before each site), then nops to the site's end. The
/// stub gives [`thunk`] the start and length, which notes them and returns;
/// as at the helper, no clwb runs (the PC's memory is coherent).
pub fn inlined_code(i: usize) -> Vec<u8> {
    let stubs: [unsafe extern "C" fn(); 5] = [stub0, stub1, stub2, stub3, stub4];
    let mut code = vec![0x49, 0xBB];
    code.extend_from_slice(&(stubs[i] as usize as u64).to_le_bytes());
    code.extend_from_slice(&[0x41, 0xFF, 0xD3]);
    code.resize(INLINED[i].2.len(), 0x90);
    code
}

macro_rules! stub {
    ($name:ident, $off:literal) => {
        /// An [`INLINED`] site's: rcx the start, rdx the length, then [`thunk`].
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "mov edx, eax",
                concat!("mov rcx, [rdi + ", $off, "]"),
                "jmp {thunk}",
                thunk = sym thunk,
            );
        }
    };
}
stub!(stub0, "0x00");
stub!(stub1, "0x10");
stub!(stub2, "0x20");
stub!(stub3, "0x30");
stub!(stub4, "0x40");

/// Whether the hook is asked for (`VICTORY_CLWB_HOOK`, on; `=0` off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On by default since run 744 (CLWB_DIRTY's picture check); `=0` off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLWB_HOOK").is_none_or(|v| v != "0"))
}

/// `VICTORY_CLWB_RECORD` (toggled!, live, on): with the hook in, whether it
/// records what it is given.
fn record() -> bool {
    crate::toggled!("VICTORY_CLWB_RECORD", on)
}

/// The loader's word on the patch at [`HELPER`] (`Done`, `Differs`, ...).
/// Sites patched: the helper and the five inlined loops. [`dirty_on`] needs
/// all six: a title build whose bytes differ keeps its guards.
static PATCHED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether every write-back site is hooked ([`PATCHED`]).
pub fn all_hooked() -> bool {
    PATCHED.load(Relaxed) == 1 + INLINED.len() as u32
}

pub fn said_hooked(done: &str) {
    if done.ends_with("Done") {
        PATCHED.fetch_add(1, Relaxed);
    }
    tracing::info!(
        done,
        at = format_args!("{HELPER:#x}"),
        "the title's write-back helper hooked (VICTORY_CLWB_HOOK=1)"
    );
}

/// The bytes the loader writes at the helper's entry: `mov rax, thunk;
/// jmp rax` (12 bytes).
pub fn entry_code() -> Vec<u8> {
    let mut code = vec![0x48, 0xB8];
    code.extend_from_slice(&(thunk as usize as u64).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]);
    code
}

const PAGE: usize = 4096;

/// A thread's own buffers, drained by [`line`]: ranges written back, and
/// addresses of guard faults.
#[derive(Default)]
struct Buf {
    backs: Mutex<Vec<(usize, usize)>>,
    faults: Mutex<Vec<usize>>,
}

static BUFS: Mutex<Vec<Arc<Buf>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Buf> = {
        let b = Arc::new(Buf::default());
        BUFS.lock().unwrap_or_else(|e| e.into_inner()).push(b.clone());
        b
    };
    /// This thread is one of ours (named victory-...): 0 not asked yet, 1
    /// no, 2 yes.
    static OURS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

fn ours() -> bool {
    OURS.with(|o| {
        if o.get() == 0 {
            let mine = std::thread::current()
                .name()
                .is_some_and(|n| n.starts_with("victory"));
            o.set(1 + u8::from(mine));
        }
        o.get() == 2
    })
}

/// The title's reservations: start -> (end, protection).
static REGIONS: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());

/// [`protection`], for the pool census and stage 3's classes.
pub(crate) fn protection_of(at: usize) -> u32 {
    protection(at)
}

fn protection(at: usize) -> u32 {
    if nested() {
        return nested_protection(at);
    }
    flat_protection(at)
}

/// [`protection`] from the one map reservations and parts share (without
/// [`nested`]).
fn flat_protection(at: usize) -> u32 {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions
        .range(..=at)
        .next_back()
        .filter(|(_, (end, _))| at < *end)
        .map_or(0, |(_, (_, protect))| *protect)
}

/// `VICTORY_REGION_NESTED` (toggled!, live, off): [`protection`] from
/// reservations and the parts xmem allocated into them kept apart: an
/// address in a part has the part's protection, any other address in a
/// reservation the reservation's. In the one map both share, a part hides
/// the reservation from the addresses after it (0, "other"), and a part at
/// the reservation's start replaces it.
pub(crate) fn nested() -> bool {
    crate::toggled!("VICTORY_REGION_NESTED", on)
}

static RESERVATIONS: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());
static PARTS: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());

fn containing(map: &RwLock<BTreeMap<usize, (usize, u32)>>, at: usize) -> Option<u32> {
    let m = map.read().unwrap_or_else(|e| e.into_inner());
    m.range(..=at)
        .next_back()
        .filter(|(_, (end, _))| at < *end)
        .map(|(_, (_, protect))| *protect)
}

fn nested_protection(at: usize) -> u32 {
    containing(&PARTS, at)
        .or_else(|| containing(&RESERVATIONS, at))
        .unwrap_or(0)
}

fn insert(map: &RwLock<BTreeMap<usize, (usize, u32)>>, at: usize, len: usize, protect: u32) {
    let end = at.saturating_add(len);
    let mut m = map.write().unwrap_or_else(|e| e.into_inner());
    // What it covers is gone (a new reservation, a new part there).
    let gone: Vec<usize> = m.range(at..end).map(|(&k, _)| k).collect();
    for k in gone {
        m.remove(&k);
    }
    m.insert(at, (end, protect));
}

/// A title reservation (`watch::title_memory_reserved`): as [`reserved`],
/// and for [`nested`], kept apart from parts, whose inside it drops.
pub(crate) fn reservation(at: usize, len: usize, protect: u32) {
    reserved(at, len, protect);
    if len == 0 {
        return;
    }
    insert(&RESERVATIONS, at, len, protect);
    let end = at.saturating_add(len);
    let mut parts = PARTS.write().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<usize> = parts.range(at..end).map(|(&k, _)| k).collect();
    for k in gone {
        parts.remove(&k);
    }
}

/// A part xmem allocated into a reservation (`hints::title_memory_within_hint`):
/// as [`reserved`], and for [`nested`], kept apart.
pub(crate) fn part(at: usize, len: usize, protect: u32) {
    reserved(at, len, protect);
    if len == 0 {
        return;
    }
    insert(&PARTS, at, len, protect);
}

/// A title reservation (`watch::title_memory_reserved`), or a part xmem
/// allocated into one (`hints::title_memory_within_hint`). Kept whatever
/// the switches: [`skip_declared`], [`changed_back`] and the guard costs
/// read it.
pub(crate) fn reserved(at: usize, len: usize, protect: u32) {
    if len == 0 {
        return;
    }
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    regions.insert(at, (at.saturating_add(len), protect));
}

#[cfg(test)]
mod nested_tests {
    /// A part hides its reservation only inside itself.
    #[test]
    fn a_part_hides_its_reservation_only_inside_it() {
        let base = 0x7f00_0000_0000;
        super::reservation(base, 0x100_0000, 0x2004);
        super::part(base, 0x10_0000, 0x8404);
        super::part(base + 0x40_0000, 0x10_0000, 0x4);
        let p = super::nested_protection;
        assert_eq!(p(base), 0x8404);
        assert_eq!(p(base + 0x20_0000), 0x2004);
        assert_eq!(p(base + 0x40_0000), 0x4);
        assert_eq!(p(base + 0x80_0000), 0x2004);
        assert_eq!(p(base + 0x100_0000), 0);
        // The one map: past a part, nothing.
        assert_eq!(super::flat_protection(base + 0x20_0000), 0);
        // A new reservation drops the parts inside it.
        super::reservation(base, 0x100_0000, 0x2404);
        assert_eq!(p(base), 0x2404);
    }
}

/// The title wrote back `[start, start + len)`.
pub extern "C" fn note(start: usize, len: usize) {
    // `VICTORY_VK_HEAP_FEED_COVER=ring`: the graphics ring's lines feed
    // the heap feed (one relaxed load when off).
    crate::heap_feed::wrote_back(start, len);
    if dirty_on() && len > 0 {
        mark_dirty(start, len);
    }
    if !record() {
        return;
    }
    MINE.with(|b| {
        b.backs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((start, len))
    });
}

/// `VICTORY_CLWB_DIRTY` (toggled!, live, off; step 3): blocks of cached
/// garlic (0x2004) are not guarded; the title's write-backs say which are
/// written (run 729: 100.0% of the 0x2004 guard faults fell on pages it
/// wrote back; those faults cost 194 ms a second on the title's threads).
/// One block in 16 stays guarded, a verify: its faults must all be on
/// pages written back (the write-backs line's coverage for 0x2004).
pub(crate) fn dirty_on() -> bool {
    #[cfg(test)]
    if TEST_DIRTY.load(Relaxed) {
        return true;
    }
    on() && all_hooked() && crate::toggled!("VICTORY_CLWB_DIRTY", on)
}

/// Tests: [`dirty_on`] whatever the environment.
#[cfg(test)]
pub(crate) static TEST_DIRTY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Blocks of the guards' unit (64 KiB) under the title-VA table's span
/// (2^37): one bit each, and one summary bit per word of them.
const BLOCKS: usize = 1 << 21;
static DIRTY: [AtomicU64; BLOCKS / 64] = [const { AtomicU64::new(0) }; BLOCKS / 64];
static DIRTY_SUMMARY: [AtomicU64; BLOCKS / 64 / 64] =
    [const { AtomicU64::new(0) }; BLOCKS / 64 / 64];
static DIRTY_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Since the last line: write-backs above the span (not marked), blocks
/// taken as written.
static DIRTY_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Marks the blocks of `[start, start + len)` written (also stage 3's
/// class hooks, `crate::classhooks`).
pub(crate) fn mark_dirty(start: usize, len: usize) {
    const BLOCK: usize = 64 << 10;
    let (first, last) = (start / BLOCK, (start + len - 1) / BLOCK);
    if last >= BLOCKS {
        DIRTY_COUNTS[0].fetch_add(1, Relaxed);
        return;
    }
    for block in first..=last {
        let word = block / 64;
        let bit = 1u64 << (block % 64);
        if DIRTY[word].load(Relaxed) & bit == 0 {
            DIRTY[word].fetch_or(bit, Relaxed);
            DIRTY_SUMMARY[word / 64].fetch_or(1 << (word % 64), Relaxed);
        }
    }
    DIRTY_PENDING.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether write-backs wait to be taken ([`take_dirty`]).
pub(crate) fn dirty_pending() -> bool {
    DIRTY_PENDING.load(std::sync::atomic::Ordering::Acquire)
}

/// Takes the blocks written back since the last call, each once.
pub(crate) fn take_dirty(mut f: impl FnMut(usize)) {
    DIRTY_PENDING.store(false, std::sync::atomic::Ordering::Release);
    for (s, summary) in DIRTY_SUMMARY.iter().enumerate() {
        let mut words = summary.swap(0, std::sync::atomic::Ordering::AcqRel);
        while words != 0 {
            let w = s * 64 + words.trailing_zeros() as usize;
            words &= words - 1;
            let mut bits = DIRTY[w].swap(0, std::sync::atomic::Ordering::AcqRel);
            while bits != 0 {
                let block = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                DIRTY_COUNTS[1].fetch_add(1, Relaxed);
                f(block);
            }
        }
    }
}

/// Whether guard block `block` (64 KiB) is cached garlic left to the
/// write-backs ([`dirty_on`]), not one of the verify's (1 in 16).
pub(crate) fn dirty_block(block: usize) -> bool {
    block % 16 != 0 && protection(block * (64 << 10)) == 0x2004
}

/// The guards' costs by the protection of the title's reservation: 0x2004,
/// 0x2404, 0x22004, 0x8404, 0x4, 0x1004 or 0x1404, the rest (run 729's
/// "other", 4,382 faults a second, split). Since the last line, each: faults on the
/// title's threads, on ours, their handler's ns; `VirtualProtect` calls
/// that guard (read-only or no access), their ns and bytes; calls that open,
/// their ns.
static GUARD: [[AtomicU64; 8]; 7] = [const { [const { AtomicU64::new(0) }; 8] }; 7];

/// The names of [`bucket`]'s buckets, as the lines give them.
const NAMES: [&str; 7] = [
    "0x2004", "0x2404", "0x22004", "0x8404", "0x4", "0x1x04", "other",
];

/// The bucket of title address `at`'s protection (the guard line's).
pub(crate) fn bucket_at(at: usize) -> usize {
    bucket(protection(at))
}

/// `VICTORY_REFRESH_SITES=1` (read once, off; a counter): each refresh of a
/// GPU copy of title memory (`Shadow::refresh`) is counted by the bucket of
/// its address's protection and by the code that asked it, with its bytes.
/// What reads the GPU copies of the guarded regions outside cached garlic
/// (run 729's "other" row: 4,382 faults a second), and so whether their
/// guards can go by contract.
pub(crate) fn refresh_sites() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_SITES").is_some_and(|v| v == "1"))
}

type Sites = HashMap<(u8, &'static str, u32), [u64; 2]>;
static SITE_BUFS: Mutex<Vec<Arc<Mutex<Sites>>>> = Mutex::new(Vec::new());
thread_local! {
    static MY_SITES: Arc<Mutex<Sites>> = {
        let b = Arc::new(Mutex::new(HashMap::new()));
        SITE_BUFS.lock().unwrap_or_else(|e| e.into_inner()).push(b.clone());
        b
    };
}

/// [`refresh_sites`]: `site` asked a refresh of `len` bytes at `at`.
pub(crate) fn refreshed(at: u64, len: u64, site: &'static std::panic::Location<'static>) {
    if !refresh_sites() {
        return;
    }
    let b = bucket_at(at as usize) as u8;
    MY_SITES.with(|m| {
        let mut m = m.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry((b, site.file(), site.line())).or_default();
        e[0] += 1;
        e[1] += len;
    });
}

fn sites_line(secs: f64) {
    let mut all: Sites = HashMap::new();
    for b in SITE_BUFS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let taken = std::mem::take(&mut *b.lock().unwrap_or_else(|e| e.into_inner()));
        for (k, v) in taken {
            let e = all.entry(k).or_default();
            e[0] += v[0];
            e[1] += v[1];
        }
    }
    let mut text = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let mut rows: Vec<_> = all
            .iter()
            .filter(|((b, _, _), _)| usize::from(*b) == i)
            .collect();
        if rows.is_empty() {
            continue;
        }
        rows.sort_by_key(|(_, v)| std::cmp::Reverse(v[1]));
        let [n, bytes] = rows
            .iter()
            .fold([0u64; 2], |a, (_, v)| [a[0] + v[0], a[1] + v[1]]);
        let top: Vec<String> = rows
            .iter()
            .take(6)
            .map(|((_, file, line), v)| {
                format!(
                    "{}:{} {:.0} ({:.1} MB)",
                    file.rsplit(['/', '\\']).next().unwrap_or(file),
                    line,
                    v[0] as f64 / secs,
                    v[1] as f64 / secs / f64::from(1u32 << 20)
                )
            })
            .collect();
        text.push(format!(
            "{name}: {:.0} ({:.1} MB) by {}",
            n as f64 / secs,
            bytes as f64 / secs / f64::from(1u32 << 20),
            top.join(", ")
        ));
    }
    if !text.is_empty() {
        tracing::info!(
            "refreshes of GPU copies of title memory by the protection of its reservation and by who asked (VICTORY_REFRESH_SITES=1), a second: {}",
            text.join("; ")
        );
    }
}

fn bucket(protect: u32) -> usize {
    match protect {
        0x2004 => 0,
        0x2404 => 1,
        0x22004 => 2,
        0x8404 => 3,
        0x4 => 4,
        0x1004 | 0x1404 => 5,
        _ => 6,
    }
}

/// `watch`'s fault handler took a write to a guarded page at `at`, in `ns`
/// (our handler's own time; the system's dispatch of the exception, some
/// microseconds more, is not in it).
/// `watch`'s `VICTORY_GUARD_RUN_OPEN` since the last line: faults that
/// opened blocks ahead of their own, and those blocks.
pub(crate) static RUN_OPEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn faulted(at: usize, ns: u64) {
    let g = &GUARD[bucket(protection(at))];
    g[usize::from(ours())].fetch_add(1, Relaxed);
    g[2].fetch_add(ns, Relaxed);
    if on() && record() {
        MINE.with(|b| b.faults.lock().unwrap_or_else(|e| e.into_inner()).push(at));
    }
}

/// `watch`'s `VirtualProtect` of `len` bytes at `at` to `protect`, in `ns`.
pub(crate) fn protected(at: usize, len: usize, protect: u32, ns: u64) {
    const PAGE_NOACCESS: u32 = 1;
    const PAGE_READONLY: u32 = 2;
    let g = &GUARD[bucket(protection(at))];
    if protect & 0xff == PAGE_READONLY || protect & 0xff == PAGE_NOACCESS {
        g[3].fetch_add(1, Relaxed);
        g[4].fetch_add(ns, Relaxed);
        g[5].fetch_add(len as u64, Relaxed);
    } else {
        g[6].fetch_add(1, Relaxed);
        g[7].fetch_add(ns, Relaxed);
    }
}

/// The helper's replacement: the title's registers as a call leaves them
/// (every volatile one kept, so a caller that knows the helper's own few
/// is safe), [`note`] called with its two arguments.
#[unsafe(naked)]
pub unsafe extern "C" fn thunk() {
    core::arch::naked_asm!(
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "sub rsp, 0x88",
        "movdqu [rsp + 0x20], xmm0",
        "movdqu [rsp + 0x30], xmm1",
        "movdqu [rsp + 0x40], xmm2",
        "movdqu [rsp + 0x50], xmm3",
        "movdqu [rsp + 0x60], xmm4",
        "movdqu [rsp + 0x70], xmm5",
        "call {note}",
        "movdqu xmm0, [rsp + 0x20]",
        "movdqu xmm1, [rsp + 0x30]",
        "movdqu xmm2, [rsp + 0x40]",
        "movdqu xmm3, [rsp + 0x50]",
        "movdqu xmm4, [rsp + 0x60]",
        "movdqu xmm5, [rsp + 0x70]",
        "add rsp, 0x88",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "ret",
        note = sym note,
    );
}

/// Whether the title's reservation at `at` gives the GPU no write: read-only
/// (0x1000), execute (0x4000) or execute-read (0x8000), and neither
/// read-write (0x2000), execute-read-write (0x10000) nor "no access"
/// (0x800, which placeholders carry whatever their pages' real bits are:
/// the pool takes them from its physical mapping). The console's GPU page
/// tables enforce these bits (gdk-survey-2026-11-29.md item 4).
pub(crate) fn no_gpu_write(at: usize) -> bool {
    let p = protection(at);
    p & (0x1000 | 0x4000 | 0x8000) != 0 && p & (0x800 | 0x2000 | 0x10000) == 0
}

/// `VICTORY_GPU_BITS_RULE` (toggled!, live, off): shader writes declared
/// into memory whose reservation gives the GPU no write ([`no_gpu_write`])
/// are not declared: no snapshot, no copy-back fetch and compare. Region
/// [11] (0x8404, GPU execute-read) declared 125-350 MB a frame of shader
/// writes and changed 0.00 (runs 686, 697). Every 16th frame they are
/// declared as before, a canary: [`changed_back`] counts the bytes a
/// copy-back then finds changed there, which must stay 0.
pub(crate) fn gpu_bits_rule() -> bool {
    crate::toggled!("VICTORY_GPU_BITS_RULE")
}

/// Since the last line: shader-write declarations [`skip_declared`] left
/// out and their bytes; bytes a copy-back found changed in memory without
/// GPU write ([`changed_back`]), and in how many write-backs.
static GPU_BITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `Shadow::gpu_writes`: whether to leave out a declaration of `len`
/// bytes at `at` ([`gpu_bits_rule`]).
pub(crate) fn skip_declared(at: usize, len: usize) -> bool {
    if !gpu_bits_rule() || crate::frame::current().is_multiple_of(16) || !no_gpu_write(at) {
        return false;
    }
    GPU_BITS[0].fetch_add(1, Relaxed);
    GPU_BITS[1].fetch_add(len as u64, Relaxed);
    true
}

/// `Shadow::write_back`: a copy-back found `len` bytes at `at` changed and
/// writes them into title memory. Counted when the GPU may not write there.
pub(crate) fn changed_back(at: usize, len: usize) {
    if no_gpu_write(at) {
        GPU_BITS[2].fetch_add(len as u64, Relaxed);
        GPU_BITS[3].fetch_add(1, Relaxed);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                len,
                "a copy-back found bytes changed in memory whose reservation gives the GPU no write"
            );
        }
    }
}

/// Every five seconds, `secs` since the last: the lines.
pub(crate) fn line(secs: f64) {
    let secs = secs.max(0.001);
    let [skipped, skipped_bytes, changed, writes] =
        [0, 1, 2, 3].map(|i| GPU_BITS[i].swap(0, Relaxed));
    if gpu_bits_rule() || changed > 0 {
        tracing::info!(
            "memory without GPU write, a second (VICTORY_GPU_BITS_RULE={}): {:.1} shader-write declarations left out ({:.1} MB); {:.0} bytes found changed by copy-backs there, in {:.1} write-backs (the canary: 0)",
            u8::from(gpu_bits_rule()),
            skipped as f64 / secs,
            skipped_bytes as f64 / secs / f64::from(1u32 << 20),
            changed as f64 / secs,
            writes as f64 / secs,
        );
    }
    guard_line(secs);
    if crate::watch::run_open() || RUN_OPEN.iter().any(|a| a.load(Relaxed) > 0) {
        let [faults, ahead] = [0, 1].map(|i| RUN_OPEN[i].swap(0, Relaxed));
        tracing::info!(
            "guarded runs opened at a fault (VICTORY_GUARD_RUN_OPEN={}, {} blocks), a second: {:.0} faults opened more than their block, {:.0} blocks opened ahead",
            u8::from(crate::watch::run_open()),
            crate::watch::run_open_blocks(),
            faults as f64 / secs,
            ahead as f64 / secs
        );
    }
    if refresh_sites() {
        let _ = std::thread::Builder::new()
            .name("victory-sites-line".into())
            .spawn(move || sites_line(secs));
    }
    if on() {
        let [above, taken] = [0, 1].map(|i| DIRTY_COUNTS[i].swap(0, Relaxed));
        if dirty_on() || taken > 0 {
            tracing::info!(
                "cached garlic left to the title's write-backs (VICTORY_CLWB_DIRTY={}), a second: {:.0} blocks taken as written, {:.1} write-backs above the table's span (not marked)",
                u8::from(dirty_on()),
                taken as f64 / secs,
                above as f64 / secs
            );
        }
        // The matching on a thread of its own, not the submitting one (run
        // 729: +2.5 ms of victory-submit busy).
        let _ = std::thread::Builder::new()
            .name("victory-clwb-line".into())
            .spawn(move || hook_line(secs));
    }
}

fn guard_line(secs: f64) {
    let text: Vec<String> = GUARD
        .iter()
        .zip(NAMES)
        .filter_map(|(g, name)| {
            let c = g.each_ref().map(|a| a.swap(0, Relaxed));
            c.iter().any(|&n| n > 0).then(|| {
                let per = |n: u64| n as f64 / secs;
                let ms = |ns: u64| ns as f64 / 1e6 / secs;
                format!(
                    "{name}: faults {:.0} (title {:.0}, ours {:.0}) in {:.2} ms, guarding {:.0} calls {:.2} ms {:.1} MB, opening {:.0} calls {:.2} ms",
                    per(c[0] + c[1]),
                    per(c[0]),
                    per(c[1]),
                    ms(c[2]),
                    per(c[3]),
                    ms(c[4]),
                    c[5] as f64 / secs / f64::from(1u32 << 20),
                    per(c[6]),
                    ms(c[7])
                )
            })
        })
        .collect();
    tracing::info!(
        "the guards, a second, by the title reservations' protection (VICTORY_REGION_NESTED={}; our handler's time; the system's dispatch is more): {}",
        u8::from(nested()),
        text.join("; ")
    );
}

/// The spans' matching: guard faults of the span before, and the pages
/// written back in it.
type Span = (Vec<usize>, HashSet<usize>);
static SPANS: Mutex<Option<Span>> = Mutex::new(None);

fn hook_line(secs: f64) {
    let bufs: Vec<Arc<Buf>> = BUFS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (mut backs, mut faults) = (Vec::new(), Vec::new());
    for b in &bufs {
        backs.append(&mut b.backs.lock().unwrap_or_else(|e| e.into_inner()));
        faults.append(&mut b.faults.lock().unwrap_or_else(|e| e.into_inner()));
    }
    let calls = backs.len() as u64;
    let bytes: u64 = backs.iter().map(|&(_, n)| n as u64).sum();
    let mut pages: HashSet<usize> = HashSet::new();
    let mut back_by: HashMap<u32, u64> = HashMap::new();
    for &(start, len) in &backs {
        if len == 0 {
            continue;
        }
        let (first, last) = (start / PAGE, (start + len - 1) / PAGE);
        *back_by.entry(protection(start)).or_default() += (last - first + 1) as u64;
        pages.extend(first..=last);
    }
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let (before, before_pages) = spans.take().unwrap_or_default();
    // By protection: guard faults of the span before, of them covered.
    let mut cover: HashMap<u32, [u64; 2]> = HashMap::new();
    for &at in &before {
        let page = at / PAGE;
        let c = cover.entry(protection(at)).or_default();
        c[0] += 1;
        c[1] += u64::from(pages.contains(&page) || before_pages.contains(&page));
    }
    *spans = Some((faults, pages));
    drop(spans);
    let mut rows: Vec<(u32, [u64; 2], u64)> = cover
        .iter()
        .map(|(&p, &c)| (p, c, back_by.get(&p).copied().unwrap_or(0)))
        .chain(
            back_by
                .iter()
                .filter(|(p, _)| !cover.contains_key(p))
                .map(|(&p, &n)| (p, [0, 0], n)),
        )
        .collect();
    rows.sort_by_key(|(_, c, n)| std::cmp::Reverse(c[0].max(*n)));
    let text: Vec<String> = rows
        .iter()
        .take(8)
        .map(|(p, [f, c], n)| {
            format!(
                "{p:#x}: {:.0} guard faults a second, {:.1}% of them on pages written back, {:.0} pages written back a second",
                *f as f64 / secs,
                if *f > 0 { 100.0 * *c as f64 / *f as f64 } else { 0.0 },
                *n as f64 / secs
            )
        })
        .collect();
    tracing::info!(
        "the title's write-backs (VICTORY_CLWB_HOOK=1, VICTORY_CLWB_RECORD={}): {:.0} calls a second, {:.1} MB a second; by its reservations' protection: {}",
        u8::from(record()),
        calls as f64 / secs,
        bytes as f64 / secs / f64::from(1u32 << 20),
        text.join("; ")
    );
}

#[cfg(test)]
mod tests {
    /// Read-only, execute and execute-read reservations give the GPU no
    /// write; read-write, execute-read-write and placeholders' "no access"
    /// do not count as such, nor does memory no reservation holds.
    #[test]
    fn the_gpu_bits_say_which_memory_shaders_cannot_write() {
        let base = 0x3000_0000_0000usize;
        for (i, (protect, none)) in [
            (0x8404u32, true),
            (0x1004, true),
            (0x4004, true),
            (0x2404, false),
            (0x2004, false),
            (0x10004, false),
            (0x801, false),
        ]
        .into_iter()
        .enumerate()
        {
            let at = base + i * 0x10_0000;
            super::reservation(at, 0x10_0000, protect);
            assert_eq!(super::no_gpu_write(at + 0x1000), none, "{protect:#x}");
        }
        assert!(!super::no_gpu_write(base - 0x1000));
    }

    /// The thunk keeps the registers a call to the helper leaves, and the
    /// Each inlined site's code, run as the title runs it (eax the length,
    /// rdi the struct whose `[rdi + offset]` is the start), notes that range
    /// and comes back to the site's end.
    #[test]
    fn the_inlined_sites_note_their_ranges() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let mut fields = [0u64; 9];
        for (i, &(_, off, bytes)) in super::INLINED.iter().enumerate() {
            let start = 0x6100_0000 + i * 0x1000 + 0x24;
            let len = 300 + i as u32;
            fields[usize::from(off) / 8] = start as u64;
            let code = super::inlined_code(i);
            assert_eq!(code.len(), bytes.len());
            // push rdi; mov rdi, fields; mov eax, len; <site>; pop rdi; ret
            let mut f = vec![0x57, 0x48, 0xBF];
            f.extend_from_slice(&(fields.as_ptr() as u64).to_le_bytes());
            f.push(0xB8);
            f.extend_from_slice(&len.to_le_bytes());
            f.extend_from_slice(&code);
            f.extend_from_slice(&[0x5F, 0xC3]);
            // SAFETY: a fresh executable allocation, freed below.
            unsafe {
                let at = VirtualAlloc(
                    std::ptr::null(),
                    4096,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                );
                assert!(!at.is_null());
                std::ptr::copy_nonoverlapping(f.as_ptr(), at as *mut u8, f.len());
                let run: unsafe extern "C" fn() = std::mem::transmute(at);
                run();
                VirtualFree(at, 0, MEM_RELEASE);
            }
            let noted =
                super::MINE.with(|b| b.backs.lock().unwrap().contains(&(start, len as usize)));
            assert!(noted, "site {i}");
        }
    }

    /// range it notes is the one passed.
    #[test]
    fn the_thunk_notes_the_range_and_keeps_the_registers() {
        let (r8, r9, r10, r11): (u64, u64, u64, u64);
        // SAFETY: the thunk follows the helper's convention (rcx, rdx in;
        // rax the only register it may change).
        unsafe {
            core::arch::asm!(
                "mov r8, 8",
                "mov r9, 9",
                "mov r10, 10",
                "mov r11, 11",
                "call {thunk}",
                thunk = sym super::thunk,
                in("rcx") 0x7000_0000usize,
                in("rdx") 100usize,
                out("r8") r8,
                out("r9") r9,
                out("r10") r10,
                out("r11") r11,
                out("rax") _,
                clobber_abi("C"),
            );
        }
        assert_eq!((r8, r9, r10, r11), (8, 9, 10, 11));
        let noted = super::MINE.with(|b| b.backs.lock().unwrap().contains(&(0x7000_0000, 100)));
        assert!(noted);
    }
}
