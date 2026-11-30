//! Diagnostics: which code writes the title memory whose host copies cost
//! the frame (`VICTORY_WRITE_SITES`). Step 1 of hooking the title's own
//! writers: find them.
//!
//! Two sources of write sites:
//!
//! - **Guard faults** (`VICTORY_WRITE_SITES=1`): the first write to a
//!   guarded 64 KiB block of view memory faults into `watch.rs`'s handler,
//!   which notes the faulting instruction and the address written here.
//! - **Samples** (`VICTORY_WRITE_SITES=sample`, which also does the
//!   above): write watching gives no instruction, so once every
//!   `VICTORY_WRITE_SITES_EVERY` seconds (10) the private 64 KiB pages
//!   copied in the last ~60 s that no title code was seen writing (no
//!   writer, or only our own kernel writes), most bytes first, are made
//!   read-only for one frame (present to present). The first write to
//!   each unit (`VICTORY_WRITE_SITES_UNIT_KB`, 4) faults, is noted, and
//!   gets its protection back; the rest is given back at the next present.
//!   Write watching still sees every write (the write runs after the
//!   fault). At most `VICTORY_WRITE_SITES_MB` MB (512) are taken.
//!   (Run 17 sampled the costliest whole host copies instead: their pages
//!   were written by our copy-back only, and no title write was seen.)
//!
//! Kernel writes (file reads, the title's buffer copies we do at
//! submission, our copy-back) are announced through `watch::writing`; there
//! the guarded or sampled blocks they open are noted with the caller's
//! stack (source "kernel").
//!
//! Each note keeps the instruction and up to five return addresses. They
//! are grouped by (instruction, first title-image caller, range class);
//! the class is where the write landed, as `shadow.rs` names memory: a
//! title buffer's copy, a window outside buffers, or neither, and whether
//! the memory is a view or write-watched. What a site costs is shared out
//! from the bytes copied ([`copied`]) and compared ([`compared`]) per 64 KiB
//! page: a page's bytes go to the sites that wrote it, by how many units
//! each wrote.
//!
//! Every ~10 s a ranked line goes to the log, and two CSV files are
//! written (rewritten whole, so a killed run keeps the last):
//! `write-sites.csv` (the last ~60 s) and `write-sites-total.csv` (the whole
//! run), in `VICTORY_WRITE_SITES_DIR`, else next to the capture folder
//! (`VICTORY_CAPTURE`'s parent: the run folder), else the working folder.
//! A file `write-sites.dump` there writes them at once (and is removed).
//!
//! Safety of the sampling: the handler holds no lock while the title runs;
//! a page found freed or remapped is not given its protection back by us;
//! memory held in place (`VICTORY_INPLACE`) refuses the protection and is
//! skipped. shortcut: a system call other than those announced writing
//! into a sampled page fails for that one frame (none is known to write
//! into write-watched graphics memory). With `VICTORY_INPLACE`, a range
//! asked to be opened in place during a sample frame gets a copy instead
//! (its pages are not all read-write then).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_POINTERS, RtlCaptureStackBackTrace, RtlLookupFunctionEntry,
    RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};

use crate::watch::PAGE;

/// Off (0), guard faults (1), guard faults and samples (2); set by [`init`].
static MODE: AtomicU8 = AtomicU8::new(0);

fn mode_from_env() -> u8 {
    match std::env::var("VICTORY_WRITE_SITES")
        .as_deref()
        .map(str::trim)
    {
        Ok("sample") => 2,
        Ok("") | Ok("0") | Err(_) => 0,
        Ok(_) => 1,
    }
}

/// Whether write sites are being noted. One relaxed load.
#[inline]
pub(crate) fn on() -> bool {
    MODE.load(Relaxed) != 0
}

fn env_num(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Reads the switches, once. Called from the present path and before the
/// handler is installed, never from the handler (reading the environment
/// allocates).
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mode = mode_from_env();
        if mode == 0 {
            return;
        }
        RECS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserve_exact(CAPACITY);
        let unit = (env_num("VICTORY_WRITE_SITES_UNIT_KB", 4).clamp(4, 64) << 10)
            .next_power_of_two() as usize;
        SAMPLE.lock().unwrap_or_else(|e| e.into_inner()).unit = unit;
        MODE.store(mode, Relaxed);
        tracing::info!(
            mode,
            unit_kb = unit >> 10,
            dir = %out_dir().display(),
            "write sites: noting writes to guarded and sampled title memory"
        );
    });
}

/// Where a write was seen.
const GUARD: u8 = 0;
const SAMPLE_FAULT: u8 = 1;
const KERNEL: u8 = 2;
const SOURCES: [&str; 3] = ["guard", "sample", "kernel"];

/// Frames kept per note: the instruction and five return addresses.
const DEPTH: usize = 6;

/// One write noted: the instruction (or, for kernel writes, our caller's
/// frames) and its callers, the address and bytes it opened.
#[derive(Clone, Copy)]
struct Rec {
    frames: [usize; DEPTH],
    at: usize,
    len: usize,
    thread: u32,
    source: u8,
}

/// Notes since the last present. The handler pushes only within the
/// capacity reserved at [`init`]: no allocation inside it.
const CAPACITY: usize = 1 << 17;
static RECS: Mutex<Vec<Rec>> = Mutex::new(Vec::new());
static DROPPED: AtomicU64 = AtomicU64::new(0);

fn push(rec: Rec) {
    let mut recs = RECS.lock().unwrap_or_else(|e| e.into_inner());
    if recs.len() < recs.capacity() {
        recs.push(rec);
    } else {
        DROPPED.fetch_add(1, Relaxed);
    }
}

fn thread() -> u32 {
    // SAFETY: no arguments.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// A `CONTEXT` at the alignment `RtlVirtualUnwind` stores with.
#[repr(C, align(16))]
struct Aligned16(CONTEXT);

/// The faulting instruction and up to `DEPTH - 1` return addresses above
/// it, by each image's unwind data (a frame without it is taken to have
/// its return address at `rsp`). Stops at the stack's bounds.
pub(crate) fn frames_of(context: &CONTEXT) -> [usize; DEPTH] {
    let mut out = [0usize; DEPTH];
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: writes the current thread's stack bounds.
    unsafe {
        windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut high)
    };
    let mut aligned = Aligned16(*context);
    let c = &mut aligned.0;
    out[0] = c.Rip as usize;
    for slot in out.iter_mut().skip(1) {
        let rsp = c.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0u64;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(c.Rip, &mut image, std::ptr::null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack.
            c.Rip = unsafe { (rsp as *const u64).read() };
            c.Rsp += 8;
        } else {
            let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    c.Rip,
                    entry,
                    c,
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                )
            };
        }
        if c.Rip == 0 {
            break;
        }
        *slot = c.Rip as usize;
    }
    out
}

/// From the handler: a write to `at` opened `len` bytes guarded by
/// `watch.rs` (a view block).
///
/// # Safety
/// `info` is the exception being dispatched.
pub(crate) unsafe fn guard_fault(info: *mut EXCEPTION_POINTERS, at: usize, len: usize) {
    if !on() {
        return;
    }
    // SAFETY: the caller's.
    let frames = frames_of(unsafe { &*(*info).ContextRecord });
    // `VICTORY_TEX_BY_WRITE`: a texture changed by no known writer, in
    // guarded (mapped) memory, which the sampler does not take (run 779:
    // it holds private memory only); kept to be named at the next present.
    if let Ok(mut p) = PREFERRED.try_lock()
        && p.0.contains(&(at / PAGE))
        && p.1.len() < 400
    {
        p.1.push((at, frames));
    }
    push(Rec {
        frames,
        at,
        len,
        thread: thread(),
        source: GUARD,
    });
}

/// Before a write through the kernel into `[at, at + len)`: opens what a
/// sample holds there, and notes the blocks guarded or sampled that were
/// opened (`guarded`: bytes of view blocks `watch.rs` just opened).
pub(crate) fn kernel_writing(at: usize, len: usize, guarded: usize) {
    if !on() {
        return;
    }
    let sampled = if SAMPLING.load(Relaxed) {
        open_sampled(at, at.saturating_add(len))
    } else {
        0
    };
    if guarded == 0 && sampled == 0 {
        return;
    }
    let mut raw = [std::ptr::null_mut(); DEPTH];
    // SAFETY: room for `DEPTH` frames; skips this function.
    let n = unsafe {
        RtlCaptureStackBackTrace(1, DEPTH as u32, raw.as_mut_ptr(), std::ptr::null_mut())
    };
    let mut frames = [0usize; DEPTH];
    for (f, r) in frames.iter_mut().zip(&raw[..usize::from(n)]) {
        *f = *r as usize;
    }
    push(Rec {
        frames,
        at,
        len,
        thread: thread(),
        source: KERNEL,
    });
}

// ---------------------------------------------------------------------------
// Sampling write-watched ranges.

/// A run of pages made read-only for a sample: its end, the protection it
/// had and its allocation (to know it again when giving it back).
struct Run {
    end: usize,
    old: u32,
    base: usize,
}

struct Sample {
    /// By start address.
    runs: BTreeMap<usize, Run>,
    /// Units given back during the sample (their first address).
    opened: std::collections::BTreeSet<usize>,
    unit: usize,
    /// Since the sample began: faults taken, bytes made read-only, the
    /// microseconds that took.
    faults: u64,
    bytes: u64,
    protect_us: u64,
    began: Option<std::time::Instant>,
    began_frame: u64,
}

static SAMPLE: Mutex<Sample> = Mutex::new(Sample {
    runs: BTreeMap::new(),
    opened: std::collections::BTreeSet::new(),
    unit: 4096,
    faults: 0,
    bytes: 0,
    protect_us: 0,
    began: None,
    began_frame: 0,
});
static SAMPLING: AtomicBool = AtomicBool::new(false);

fn sample() -> std::sync::MutexGuard<'static, Sample> {
    SAMPLE.lock().unwrap_or_else(|e| e.into_inner())
}

fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    crate::vram_home::asked(at, crate::vram_home::Ask::Query);
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

fn protect(at: usize, len: usize, to: u32) -> bool {
    let mut old = 0;
    // SAFETY: title memory a sample holds; only its protection changes.
    unsafe {
        {
            crate::vram_home::asked_range(at, len, crate::vram_home::Ask::Protect);
            windows_sys::Win32::System::Memory::VirtualProtect(at as *const _, len, to, &mut old)
                != 0
        }
    }
}

/// From the handler, before `watch.rs` looks: a write to `at`, if a sample
/// holds it read-only, is noted and its unit given its protection back.
/// True if the write can run again.
///
/// # Safety
/// `info` is the exception being dispatched.
pub(crate) unsafe fn sampled_fault(info: *mut EXCEPTION_POINTERS, at: usize) -> bool {
    if !SAMPLING.load(Relaxed) {
        return false;
    }
    let (from, len) = {
        let mut s = sample();
        let unit = s.unit;
        let Some((&start, run)) = s.runs.range(..=at).next_back() else {
            return false;
        };
        if at >= run.end {
            return false;
        }
        let (end, old) = (run.end, run.old);
        let from = (at & !(unit - 1)).max(start);
        let to = ((at & !(unit - 1)) + unit).min(end);
        if !s.opened.insert(from) {
            // Another thread opened it after this one faulted; or it went
            // away (then this is no write of ours to let through).
            drop(s);
            return query(at).is_some_and(|i| {
                i.State == windows_sys::Win32::System::Memory::MEM_COMMIT
                    && i.Protect == windows_sys::Win32::System::Memory::PAGE_READWRITE
            });
        }
        if !protect(from, to - from, old) {
            s.opened.remove(&from);
            return false;
        }
        s.faults += 1;
        (from, to - from)
    };
    // SAFETY: the caller's.
    let frames = frames_of(unsafe { &*(*info).ContextRecord });
    // `VICTORY_TEX_BY_WRITE`: a texture page changed by no known writer
    // was written here; kept to be named from the next present.
    if let Ok(mut p) = PREFERRED.try_lock()
        && p.0.contains(&(at / PAGE))
        && p.1.len() < 400
    {
        p.1.push((at, frames));
    }
    push(Rec {
        frames,
        at: from,
        len,
        thread: thread(),
        source: SAMPLE_FAULT,
    });
    true
}

/// Gives the sampled units of `[from, to)` their protection back (for a
/// write through the kernel); the bytes opened.
fn open_sampled(from: usize, to: usize) -> usize {
    let mut s = sample();
    let unit = s.unit;
    let runs: Vec<(usize, usize, u32)> = s
        .runs
        .range(..to)
        .rev()
        .take_while(|(_, r)| r.end > from)
        .map(|(&a, r)| (a, r.end, r.old))
        .collect();
    let mut opened = 0;
    for (start, end, old) in runs {
        let (a, e) = (from.max(start), to.min(end));
        if a >= e {
            continue;
        }
        // Units not yet opened, joined into spans: one protection change
        // per span, not per unit (our copy-back writes megabytes into the
        // sampled pages; a change per 4 KiB unit made sample frames
        // ~300 ms slower in run 23).
        let mut span: Option<(usize, usize)> = None;
        let flush = |span: &mut Option<(usize, usize)>, opened: &mut usize| {
            if let Some((sa, se)) = span.take()
                && protect(sa, se - sa, old)
            {
                *opened += se - sa;
            }
        };
        let mut u = (a & !(unit - 1)).max(start);
        while u < e {
            let next = ((u & !(unit - 1)) + unit).min(end);
            if s.opened.insert(u) {
                match &mut span {
                    Some((_, se)) if *se == u => *se = next,
                    _ => {
                        flush(&mut span, &mut opened);
                        span = Some((u, next));
                    }
                }
            }
            u = next;
        }
        flush(&mut span, &mut opened);
    }
    opened
}

/// The runtime mapped or unmapped `[at, at + len)`: a sample there no longer
/// holds it, and its protection is not ours to give back.
pub(crate) fn remapped(at: usize, len: usize) {
    if !SAMPLING.load(Relaxed) {
        return;
    }
    let end = at.saturating_add(len);
    let mut s = sample();
    let gone: Vec<usize> = s
        .runs
        .range(..end)
        .rev()
        .take_while(|(_, r)| r.end > at)
        .map(|(&a, _)| a)
        .collect();
    for a in gone {
        s.runs.remove(&a);
    }
}

/// Makes the private (write-watched) parts of `ranges` read-only.
///
/// No question to Windows before: a query walks the page tables to the
/// end of the pages that share the first one's state, a millisecond in the
/// title's big blocks. The runs are noted first (a write that faults finds
/// its run; the lock is held throughout, so it waits until each run is
/// settled), then protected, then checked: a run that was not read-write
/// private memory gets its protection back and is dropped. After the
/// change a query stops at the run's end, so it is cheap.
fn begin_sample(ranges: &[(usize, usize)], frame: u64) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
    };
    crate::watch::install();
    let started = std::time::Instant::now();
    let mut s = sample();
    s.runs.clear();
    s.opened.clear();
    s.faults = 0;
    s.bytes = 0;
    let wanted: Vec<(usize, usize)> = ranges
        .iter()
        .map(|&(a, e)| (a & !0xfff, e.next_multiple_of(0x1000)))
        .filter(|&(a, e)| a < e && crate::inplace::cover(a, e - a) == crate::inplace::Cover::None)
        .collect();
    for &(a, e) in &wanted {
        s.runs.insert(
            a,
            Run {
                end: e,
                old: PAGE_READWRITE,
                base: 0,
            },
        );
    }
    SAMPLING.store(true, Relaxed);
    let mut bytes = 0;
    for (a, e) in wanted {
        let mut old = 0;
        if crate::vram_home::touches(a, e - a) {
            continue;
        }
        // SAFETY: title memory; only its protection changes.
        let done = unsafe { VirtualProtect(a as *const _, e - a, PAGE_READONLY, &mut old) } != 0;
        if !done {
            // In place, uncommitted or freed: left alone.
            s.runs.remove(&a);
            continue;
        }
        let info = query(a).filter(|i| {
            old == PAGE_READWRITE
                && i.State == MEM_COMMIT
                && i.Type == MEM_PRIVATE
                && (i.BaseAddress as usize).saturating_add(i.RegionSize) >= e
        });
        let Some(info) = info else {
            protect(a, e - a, old);
            s.runs.remove(&a);
            continue;
        };
        if let Some(run) = s.runs.get_mut(&a) {
            run.base = info.AllocationBase as usize;
        }
        bytes += e - a;
    }
    s.bytes = bytes as u64;
    s.protect_us = started.elapsed().as_micros() as u64;
    s.began = Some(std::time::Instant::now());
    s.began_frame = frame;
}

/// Gives back what the sample still holds; returns (faults, bytes held,
/// microseconds protecting and giving back, the sample frame's ms).
fn end_sample() -> (u64, u64, u64, f64) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READONLY};
    let started = std::time::Instant::now();
    let mut s = sample();
    let ms = s.began.map_or(0.0, |b| b.elapsed().as_secs_f64() * 1e3);
    let runs = std::mem::take(&mut s.runs);
    for (a, run) in runs {
        // Only what is still the allocation we took and still read-only.
        let mut at = a;
        while at < run.end {
            let Some(info) = query(at) else { break };
            let region_end = (info.BaseAddress as usize)
                .saturating_add(info.RegionSize)
                .min(run.end);
            if region_end <= at {
                break;
            }
            if info.State == MEM_COMMIT
                && info.AllocationBase as usize == run.base
                && info.Protect == PAGE_READONLY
            {
                protect(at, region_end - at, run.old);
            }
            at = region_end;
        }
    }
    s.opened.clear();
    SAMPLING.store(false, Relaxed);
    let us = s.protect_us + started.elapsed().as_micros() as u64;
    (s.faults, s.bytes, us, ms)
}

// ---------------------------------------------------------------------------
// Costs per page.

/// Bytes per 64 KiB page since the last drain: copied into host copies
/// (preparing), compared after submissions (copying back).
static COSTS: Mutex<Option<HashMap<usize, [u64; 2]>>> = Mutex::new(None);
fn cost(from: usize, to: usize, which: usize) {
    if !on() || from >= to {
        return;
    }
    {
        let mut c = COSTS.lock().unwrap_or_else(|e| e.into_inner());
        let c = c.get_or_insert_with(HashMap::new);
        for page in from / PAGE..to.div_ceil(PAGE) {
            let bytes = ((page + 1) * PAGE).min(to) - (page * PAGE).max(from);
            c.entry(page).or_default()[which] += bytes as u64;
        }
    }
}

/// Title memory `[from, to)` was copied into its host copy.
pub(crate) fn copied(from: usize, to: usize) {
    cost(from, to, 0);
}

/// Title memory `[from, to)` was compared after a submission (its copy's
/// bytes against the snapshot).
pub(crate) fn compared(from: usize, to: usize) {
    cost(from, to, 1);
}

/// What to sample: the 64 KiB pages copied in `agg` that no title code
/// was seen writing (no writer, or only kernel writes: ours), outside the
/// runtime's views (guarded already), most bytes first, up to
/// `VICTORY_WRITE_SITES_MB` (512); joined into runs.
/// Pages of textures that changed with no known writer
/// (`crate::tex_by_write`): sampled first, every time, and their faults
/// kept (address, frames) to be logged at the next present.
static PREFERRED: Mutex<(BTreeSet<usize>, Vec<(usize, [usize; DEPTH])>)> =
    Mutex::new((BTreeSet::new(), Vec::new()));

/// `[from, to)` is a texture changed by a writer the known-write feed does
/// not know: its pages are sampled first.
pub(crate) fn prefer(from: usize, to: usize) {
    let mut p = PREFERRED.lock().unwrap_or_else(|e| e.into_inner());
    p.0.extend(from / PAGE..to.div_ceil(PAGE));
}

/// Logs the faults kept on preferred pages since the last call (from
/// [`frame`]), each with its instruction and callers.
fn log_preferred() {
    let taken = {
        let mut p = PREFERRED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut p.1)
    };
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for (at, frames) in taken {
        if SAID.fetch_add(1, Relaxed) >= 400 {
            return;
        }
        tracing::info!(
            at = format_args!("{at:#x}"),
            frames = ?frames.iter().map(|f| format!("{f:#x}")).collect::<Vec<_>>(),
            "texture by write: a texture with no known writer written here (sampled fault)"
        );
    }
}

fn unseen_pages(agg: &Agg) -> Vec<(usize, usize)> {
    let seen = |page: &usize| {
        agg.writers.get(page).is_some_and(|w| {
            w.keys().any(|site| {
                agg.sites
                    .get(site)
                    .is_some_and(|st| st.sources & !(1 << KERNEL) != 0)
            })
        })
    };
    let mut pages: Vec<(usize, u64)> = agg
        .cost
        .iter()
        .filter(|(p, c)| c[0] > 0 && !seen(p))
        .map(|(p, c)| (*p, c[0]))
        .filter(|&(p, _)| crate::inplace::cover(p * PAGE, PAGE) == crate::inplace::Cover::None)
        .collect();
    pages.sort_by_key(|&(p, b)| (std::cmp::Reverse(b), p));
    let most = (env_num("VICTORY_WRITE_SITES_MB", 512) << 20) as usize / PAGE;
    // Textures with no known writer first, every time
    // (`crate::tex_by_write`), outside memory held in place.
    let preferred: Vec<usize> = {
        let p = PREFERRED.lock().unwrap_or_else(|e| e.into_inner());
        p.0.iter()
            .copied()
            .filter(|&p| crate::inplace::cover(p * PAGE, PAGE) == crate::inplace::Cover::None)
            .collect()
    };
    let mut taken: Vec<usize> = preferred
        .iter()
        .copied()
        .chain(
            pages
                .into_iter()
                .map(|(p, _)| p)
                .filter(|p| !preferred.contains(p)),
        )
        .take(most)
        .collect();
    taken.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for p in taken {
        match runs.last_mut() {
            Some(r) if r.1 == p * PAGE => r.1 += PAGE,
            _ => runs.push((p * PAGE, (p + 1) * PAGE)),
        }
    }
    runs
}

// ---------------------------------------------------------------------------
// Aggregation.

/// Where a write landed, as `shadow.rs` names memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct Class {
    /// 0 a title buffer's copy, 1 a window outside buffers, 2 neither.
    kind: u8,
    /// 0 view, 1 private (write-watched or not), 2 other.
    memory: u8,
}

impl Class {
    fn name(self) -> String {
        let kind = ["buffer", "window", "untracked"][usize::from(self.kind.min(2))];
        let memory = ["view", "private", "other"][usize::from(self.memory.min(2))];
        format!("{kind}/{memory}")
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct Site {
    /// The writing instruction (kernel writes: our first frame).
    pc: usize,
    /// The first return address in a title image above `pc` (`pc` itself
    /// if it is in one), else the first return address.
    caller: usize,
    class: Class,
}

#[derive(Default, Clone)]
struct Stat {
    faults: u64,
    /// Bytes opened (units, view blocks, kernel writes' bytes).
    bytes: u64,
    /// 64 KiB pages written.
    pages: HashSet<usize>,
    frames: HashSet<u64>,
    threads: HashSet<u32>,
    sources: u8,
    /// The frames of the first note.
    chain: [usize; DEPTH],
    /// Host copies written into (start, length) and units in each.
    ranges: HashMap<(u64, u64), u64>,
}

impl Stat {
    fn merge(&mut self, o: &Stat) {
        if self.faults == 0 {
            self.chain = o.chain;
        }
        self.faults += o.faults;
        self.bytes += o.bytes;
        self.pages.extend(&o.pages);
        self.frames.extend(&o.frames);
        self.threads.extend(&o.threads);
        self.sources |= o.sources;
        for (k, v) in &o.ranges {
            *self.ranges.entry(*k).or_default() += v;
        }
    }
}

#[derive(Default, Clone)]
struct Agg {
    sites: HashMap<Site, Stat>,
    /// Per 64 KiB page: the sites that wrote it and bytes each opened.
    writers: HashMap<usize, HashMap<Site, u64>>,
    /// Per 64 KiB page: bytes copied, compared.
    cost: HashMap<usize, [u64; 2]>,
    frames: u64,
    sampled_frames: u64,
    by_source: [u64; 3],
    sample_ms: f64,
    other_ms: f64,
    sample_faults: u64,
    sample_bytes: u64,
    sample_us: u64,
    dropped: u64,
}

impl Agg {
    fn merge(&mut self, o: &Agg) {
        for (k, v) in &o.sites {
            self.sites.entry(*k).or_default().merge(v);
        }
        for (p, w) in &o.writers {
            let mine = self.writers.entry(*p).or_default();
            for (s, n) in w {
                *mine.entry(*s).or_default() += n;
            }
        }
        for (p, c) in &o.cost {
            let mine = self.cost.entry(*p).or_default();
            mine[0] += c[0];
            mine[1] += c[1];
        }
        self.frames += o.frames;
        self.sampled_frames += o.sampled_frames;
        for i in 0..3 {
            self.by_source[i] += o.by_source[i];
        }
        self.sample_ms += o.sample_ms;
        self.other_ms += o.other_ms;
        self.sample_faults += o.sample_faults;
        self.sample_bytes += o.sample_bytes;
        self.sample_us += o.sample_us;
        self.dropped += o.dropped;
    }

    /// Notes into the aggregate, classified by `classify` (per 64 KiB page)
    /// and with frames told apart by `in_title`.
    fn add(
        &mut self,
        recs: &[Rec],
        frame: u64,
        classify: &mut dyn FnMut(usize) -> (Class, Option<(u64, u64)>),
        in_title: &mut dyn FnMut(usize) -> bool,
    ) {
        for r in recs {
            self.by_source[usize::from(r.source.min(2))] += 1;
            let (class, range) = classify(r.at / PAGE);
            let pc = r.frames[0];
            let caller = r
                .frames
                .iter()
                .copied()
                .filter(|&f| f != 0)
                .find(|&f| in_title(f))
                .unwrap_or(r.frames[1]);
            let site = Site { pc, caller, class };
            let st = self.sites.entry(site).or_default();
            if st.faults == 0 {
                st.chain = r.frames;
            }
            st.faults += 1;
            st.bytes += r.len as u64;
            st.frames.insert(frame);
            st.threads.insert(r.thread);
            st.sources |= 1 << r.source;
            if let Some(range) = range {
                *st.ranges.entry(range).or_default() += r.len as u64;
            }
            let end = r.at.saturating_add(r.len.max(1));
            for page in (r.at / PAGE..end.div_ceil(PAGE)).take(4096) {
                st.pages.insert(page);
                let bytes = ((page + 1) * PAGE).min(end) - (page * PAGE).max(r.at);
                *self
                    .writers
                    .entry(page)
                    .or_default()
                    .entry(site)
                    .or_default() += bytes.max(1) as u64;
            }
        }
    }

    /// Per site: bytes copied and compared shared out to it, per frame;
    /// and the bytes of each no site wrote.
    fn attributed(&self) -> (HashMap<Site, [f64; 2]>, [f64; 2], [f64; 2]) {
        let frames = self.frames.max(1) as f64;
        let mut per: HashMap<Site, [f64; 2]> = HashMap::new();
        let (mut all, mut none) = ([0f64; 2], [0f64; 2]);
        for (page, c) in &self.cost {
            all[0] += c[0] as f64;
            all[1] += c[1] as f64;
            match self.writers.get(page) {
                Some(w) if !w.is_empty() => {
                    let total: u64 = w.values().sum();
                    for (s, n) in w {
                        let share = *n as f64 / total as f64;
                        let e = per.entry(*s).or_default();
                        e[0] += c[0] as f64 * share / frames;
                        e[1] += c[1] as f64 * share / frames;
                    }
                }
                _ => {
                    none[0] += c[0] as f64;
                    none[1] += c[1] as f64;
                }
            }
        }
        (per, all.map(|b| b / frames), none.map(|b| b / frames))
    }
}

// ---------------------------------------------------------------------------
// Names of code addresses.

#[derive(Clone)]
struct Module {
    start: usize,
    end: usize,
    name: String,
    /// A title image (not ours, not the system's or the driver's).
    title: bool,
    /// Our own executable.
    host: bool,
}

#[derive(Default)]
struct Modules {
    known: Vec<Module>,
    /// 64 KiB blocks of code found in no module.
    nowhere: HashSet<usize>,
}

impl Modules {
    fn find(&mut self, address: usize) -> Option<&Module> {
        if address == 0 {
            return None;
        }
        if let Some(i) = self
            .known
            .iter()
            .position(|m| m.start <= address && address < m.end)
        {
            return self.known.get(i);
        }
        if self.nowhere.contains(&(address >> 16)) {
            return None;
        }
        match module_at(address) {
            Some(m) => {
                self.known.push(m);
                self.known.last()
            }
            None => {
                self.nowhere.insert(address >> 16);
                None
            }
        }
    }

    fn in_title(&mut self, address: usize) -> bool {
        self.find(address).is_some_and(|m| m.title)
    }

    /// `module+rva` (`host` for our own executable), or the address.
    fn name(&mut self, address: usize) -> String {
        match self.find(address) {
            Some(m) if m.host => format!("host+{:#x}", address - m.start),
            Some(m) => format!("{}+{:#x}", m.name, address - m.start),
            None if address == 0 => "-".into(),
            None => format!("{address:#x}"),
        }
    }
}

/// The modules seen so far, for [`in_title_image`] and [`code_name`].
static NAMES: Mutex<Option<Modules>> = Mutex::new(None);

/// Whether `address` is in a title image.
pub(crate) fn in_title_image(address: usize) -> bool {
    NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Modules::default)
        .in_title(address)
}

/// `module+rva` of a code address.
pub(crate) fn code_name(address: usize) -> String {
    NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Modules::default)
        .name(address)
}

fn module_at(address: usize) -> Option<Module> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW,
    };
    use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut module = std::ptr::null_mut();
    // SAFETY: looks up the module holding `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut info = MODULEINFO {
        lpBaseOfDll: std::ptr::null_mut(),
        SizeOfImage: 0,
        EntryPoint: std::ptr::null_mut(),
    };
    // SAFETY: our process, a loaded module, a sized structure.
    unsafe {
        K32GetModuleInformation(
            GetCurrentProcess(),
            module,
            &mut info,
            size_of::<MODULEINFO>() as u32,
        )
    };
    let mut path = [0u16; 520];
    // SAFETY: a loaded module; the buffer's length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let lower = path.to_ascii_lowercase();
    let name = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned();
    // SAFETY: no arguments: our executable.
    let host = unsafe { GetModuleHandleW(std::ptr::null()) } == module;
    let system = lower.contains("\\windows\\")
        || lower.contains("driverstore")
        || lower.contains("\\nvidia");
    let start = module as usize;
    Some(Module {
        start,
        end: start + (info.SizeOfImage as usize).max(1),
        title: !host && !system,
        host,
        name,
    })
}

// ---------------------------------------------------------------------------
// The present path and the worker.
//
// The present path only takes the frame's notes and costs, ends or begins
// a sample, and hands the rest to a thread of its own: grouping, ranking
// and writing the files took about a second every ten seconds on the
// present path (runs 17 and 19: one 1.5 s frame per line).

/// What the present path hands the worker for each frame.
struct Taken {
    recs: Vec<Rec>,
    costs: Option<HashMap<usize, [u64; 2]>>,
    dropped: u64,
    frame_ms: f64,
    /// A sample ended at this present: faults, bytes held, microseconds
    /// protecting and giving back, the sample frame's ms.
    sample: Option<(u64, u64, u64, f64)>,
}

struct Present {
    frame: u64,
    last_present: std::time::Instant,
    last_sample: std::time::Instant,
    tx: std::sync::mpsc::Sender<Taken>,
    /// Note buffers the worker is done with.
    spare: std::sync::mpsc::Receiver<Vec<Rec>>,
}

static PRESENT: Mutex<Option<Present>> = Mutex::new(None);
/// The runs the worker chose for the next sample ([`unseen_pages`]).
static NEXT_SAMPLE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

struct State {
    frame: u64,
    last_log: std::time::Instant,
    interval: Agg,
    recent: VecDeque<Agg>,
    total: Agg,
    modules: Modules,
    own_us: u64,
}

/// Intervals of ~10 s kept for the "recent" file and line.
const RECENT: usize = 6;

fn out_dir() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("VICTORY_WRITE_SITES_DIR") {
        return dir.into();
    }
    if let Some(capture) = std::env::var_os("VICTORY_CAPTURE") {
        let capture = std::path::PathBuf::from(capture);
        if let Some(parent) = capture.parent() {
            return parent.to_path_buf();
        }
    }
    std::path::PathBuf::from(".")
}

/// A frame was presented: takes the notes, ends or begins a sample, and
/// hands the notes to the worker.
pub(crate) fn frame() {
    init();
    if !on() {
        return;
    }
    log_preferred();
    let mut guard = PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let p = guard.get_or_insert_with(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        let (back, spare) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new()
            .name("write sites".into())
            .spawn(move || worker(rx, back));
        Present {
            frame: 0,
            last_present: now,
            last_sample: now,
            tx,
            spare,
        }
    });
    let frame_ms = now.duration_since(p.last_present).as_secs_f64() * 1e3;
    p.last_present = now;
    p.frame += 1;
    let mut spare = p.spare.try_recv().unwrap_or_default();
    spare.clear();
    if spare.capacity() < CAPACITY {
        spare.reserve_exact(CAPACITY);
    }
    let recs = std::mem::replace(&mut *RECS.lock().unwrap_or_else(|e| e.into_inner()), spare);
    let costs = COSTS.lock().unwrap_or_else(|e| e.into_inner()).take();
    // A sample lasts one frame.
    let sample = SAMPLING.load(Relaxed).then(end_sample);
    let every = std::time::Duration::from_secs(env_num("VICTORY_WRITE_SITES_EVERY", 10));
    if MODE.load(Relaxed) == 2 && sample.is_none() && now.duration_since(p.last_sample) >= every {
        let ranges = std::mem::take(&mut *NEXT_SAMPLE.lock().unwrap_or_else(|e| e.into_inner()));
        if !ranges.is_empty() {
            p.last_sample = now;
            begin_sample(&ranges, p.frame);
        }
    }
    let _ = p.tx.send(Taken {
        recs,
        costs,
        dropped: DROPPED.swap(0, Relaxed),
        frame_ms,
        sample,
    });
}

/// Groups the notes, and every ~10 s logs the sites, writes the files and
/// chooses the next sample.
fn worker(rx: std::sync::mpsc::Receiver<Taken>, back: std::sync::mpsc::Sender<Vec<Rec>>) {
    let mut st = State {
        frame: 0,
        last_log: std::time::Instant::now(),
        interval: Agg::default(),
        recent: VecDeque::new(),
        total: Agg::default(),
        modules: Modules::default(),
        own_us: 0,
    };
    while let Ok(t) = rx.recv() {
        let started = std::time::Instant::now();
        st.frame += 1;
        let mut classes: HashMap<usize, (Class, Option<(u64, u64)>)> = HashMap::new();
        {
            let frame = st.frame;
            let State {
                interval, modules, ..
            } = &mut st;
            let mut class_of =
                |page: usize| *classes.entry(page).or_insert_with(|| classify(page * PAGE));
            let mut in_title = |a: usize| modules.in_title(a);
            interval.add(&t.recs, frame, &mut class_of, &mut in_title);
        }
        let _ = back.send(t.recs);
        if let Some(c) = t.costs {
            for (p, b) in c {
                let mine = st.interval.cost.entry(p).or_default();
                mine[0] += b[0];
                mine[1] += b[1];
            }
        }
        st.interval.frames += 1;
        st.interval.dropped += t.dropped;
        match t.sample {
            Some((faults, bytes, us, ms)) => {
                st.interval.sampled_frames += 1;
                st.interval.sample_faults += faults;
                st.interval.sample_bytes += bytes;
                st.interval.sample_us += us;
                st.interval.sample_ms += ms;
            }
            None => st.interval.other_ms += t.frame_ms,
        }
        let dump_file = out_dir().join("write-sites.dump");
        let dump = dump_file.exists();
        if st.last_log.elapsed() >= std::time::Duration::from_secs(10) || dump {
            st.last_log = std::time::Instant::now();
            let interval = std::mem::take(&mut st.interval);
            st.total.merge(&interval);
            st.recent.push_back(interval);
            while st.recent.len() > RECENT {
                st.recent.pop_front();
            }
            let mut recent = Agg::default();
            for a in &st.recent {
                recent.merge(a);
            }
            let own_ms = st.own_us as f64 / 1e3 / recent.frames.max(1) as f64;
            log(&recent, &mut st.modules, own_ms);
            let dir = out_dir();
            write_csv(&dir.join("write-sites.csv"), &recent, &mut st.modules);
            write_csv(
                &dir.join("write-sites-total.csv"),
                &st.total,
                &mut st.modules,
            );
            if dump {
                let _ = std::fs::remove_file(&dump_file);
            }
            if MODE.load(Relaxed) == 2 {
                *NEXT_SAMPLE.lock().unwrap_or_else(|e| e.into_inner()) = unseen_pages(&recent);
            }
            st.own_us = 0;
        }
        st.own_us += started.elapsed().as_micros() as u64;
    }
}

/// The class of the 64 KiB page at `at`, and the host copy holding it.
///
/// Views are known from the runtime's table, without asking Windows (a
/// query costs a millisecond in the title's big blocks).
fn classify(at: usize) -> (Class, Option<(u64, u64)>) {
    let memory = if crate::inplace::cover(at, 1) == crate::inplace::Cover::None {
        1
    } else {
        0
    };
    if let Some(range) = crate::shadow::extent(at as u64) {
        return (Class { kind: 0, memory }, Some(range));
    }
    if let Some(range) = crate::shadow::window_at(at as u64) {
        return (Class { kind: 1, memory }, Some(range));
    }
    (Class { kind: 2, memory }, None)
}

/// Sites, most bytes shared out first (copied and compared), then most
/// faults.
fn ranked(agg: &Agg) -> (Vec<(Site, [f64; 2])>, [f64; 2], [f64; 2]) {
    let (per, all, none) = agg.attributed();
    let mut sites: Vec<(Site, [f64; 2])> = agg
        .sites
        .keys()
        .map(|s| (*s, per.get(s).copied().unwrap_or_default()))
        .collect();
    sites.sort_by(|a, b| {
        let (x, y) = (a.1[0] + a.1[1], b.1[0] + b.1[1]);
        y.total_cmp(&x)
            .then_with(|| agg.sites[&b.0].faults.cmp(&agg.sites[&a.0].faults))
    });
    (sites, all, none)
}

/// Bytes copied and compared per frame on pages no writer was seen on,
/// by where they lie, most first.
fn unseen(agg: &Agg) -> Vec<((Class, Option<(u64, u64)>), [f64; 2])> {
    let frames = agg.frames.max(1) as f64;
    let mut by: HashMap<(Class, Option<(u64, u64)>), [f64; 2]> = HashMap::new();
    for (page, c) in &agg.cost {
        if agg.writers.get(page).is_some_and(|w| !w.is_empty()) {
            continue;
        }
        let e = by.entry(classify(page * PAGE)).or_default();
        e[0] += c[0] as f64 / frames;
        e[1] += c[1] as f64 / frames;
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by(|a, b| (b.1[0] + b.1[1]).total_cmp(&(a.1[0] + a.1[1])));
    by
}

fn range_text(range: Option<(u64, u64)>) -> String {
    range.map_or_else(|| "-".into(), |(s, l)| format!("{s:#x}+{l:#x}"))
}

fn sources(bits: u8) -> String {
    let names: Vec<&str> = (0..3)
        .filter(|i| bits & (1 << i) != 0)
        .map(|i| SOURCES[i])
        .collect();
    names.join("+")
}

fn log(agg: &Agg, modules: &mut Modules, own_ms: f64) {
    let frames = agg.frames.max(1) as f64;
    let (sites, all, none) = ranked(agg);
    let pct = |part: f64, of: f64| if of > 0.0 { 100.0 * part / of } else { 0.0 };
    let sample_frame = if agg.sampled_frames > 0 {
        agg.sample_ms / agg.sampled_frames as f64
    } else {
        0.0
    };
    let other_frames = agg.frames.saturating_sub(agg.sampled_frames).max(1) as f64;
    tracing::info!(
        "write sites (last {} frames, {} sampled): {:.1} guard faults/frame, {:.0} sampled faults per sample \
         ({:.0} MB held, {:.1} ms protecting), {:.1} kernel writes/frame; sample frames {:.0} ms against {:.0} ms \
         otherwise; the worker thread {:.2} ms/frame; {} notes dropped; copied {:.1} MB/frame ({:.0}% to a site), \
         compared {:.1} MB/frame ({:.0}% to a site); {} sites, the top follow",
        agg.frames,
        agg.sampled_frames,
        agg.by_source[0] as f64 / frames,
        agg.sample_faults as f64 / agg.sampled_frames.max(1) as f64,
        agg.sample_bytes as f64 / 1048576.0 / agg.sampled_frames.max(1) as f64,
        agg.sample_us as f64 / 1e3 / agg.sampled_frames.max(1) as f64,
        agg.by_source[2] as f64 / frames,
        sample_frame,
        agg.other_ms / other_frames,
        own_ms,
        agg.dropped,
        all[0] / 1e6,
        pct(all[0] - none[0], all[0]),
        all[1] / 1e6,
        pct(all[1] - none[1], all[1]),
        sites.len(),
    );
    let top = env_num("VICTORY_WRITE_SITES_TOP", 15) as usize;
    for (rank, (site, cost)) in sites.iter().take(top).enumerate() {
        let st = &agg.sites[site];
        tracing::info!(
            "  write site {}: {:.2} MB/frame copied, {:.2} MB/frame compared; {} faults ({}), {} pages, {} frames, \
             {} threads; at {} from {} into {}",
            rank + 1,
            cost[0] / 1e6,
            cost[1] / 1e6,
            st.faults,
            sources(st.sources),
            st.pages.len(),
            st.frames.len(),
            st.threads.len(),
            modules.name(site.pc),
            modules.name(site.caller),
            site.class.name(),
        );
    }
    let text: Vec<String> = unseen(agg)
        .iter()
        .take(8)
        .map(|((class, range), c)| {
            format!(
                "{} {}: {:.2}+{:.2} MB",
                class.name(),
                range_text(*range),
                c[0] / 1e6,
                c[1] / 1e6
            )
        })
        .collect();
    tracing::info!(
        "  no writer seen (copied+compared per frame), largest first: {}",
        text.join("; ")
    );
}

fn write_csv(path: &std::path::Path, agg: &Agg, modules: &mut Modules) {
    use std::fmt::Write;
    let frames = agg.frames.max(1) as f64;
    let (sites, all, _) = ranked(agg);
    let share = |c: f64, a: f64| if a > 0.0 { 100.0 * c / a } else { 0.0 };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "rank,pc,caller,class,sources,faults,faults_per_frame,bytes_opened_mb,pages_64k,frames_seen,threads,\
         copied_mb_per_frame,compared_mb_per_frame,copied_share_pct,compared_share_pct,chain,top_ranges,\
         window_frames,window_sampled_frames,window_copied_mb_per_frame,window_compared_mb_per_frame"
    );
    for (rank, (site, cost)) in sites.iter().enumerate() {
        let st = &agg.sites[site];
        let chain: Vec<String> = st
            .chain
            .iter()
            .filter(|&&f| f != 0)
            .map(|&f| modules.name(f))
            .collect();
        let mut ranges: Vec<(&(u64, u64), &u64)> = st.ranges.iter().collect();
        ranges.sort_by_key(|r| std::cmp::Reverse(*r.1));
        let ranges: Vec<String> = ranges
            .iter()
            .take(3)
            .map(|((s, l), b)| format!("{s:#x}+{l:#x}:{:.1}MB", **b as f64 / 1048576.0))
            .collect();
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{:.2},{:.2},{},{},{},{:.3},{:.3},{:.2},{:.2},{},{},{},{},{:.2},{:.2}",
            rank + 1,
            modules.name(site.pc),
            modules.name(site.caller),
            site.class.name(),
            sources(st.sources),
            st.faults,
            st.faults as f64 / frames,
            st.bytes as f64 / 1048576.0,
            st.pages.len(),
            st.frames.len(),
            st.threads.len(),
            cost[0] / 1e6,
            cost[1] / 1e6,
            share(cost[0], all[0]),
            share(cost[1], all[1]),
            chain.join(" < "),
            ranges.join(" "),
            agg.frames,
            agg.sampled_frames,
            all[0] / 1e6,
            all[1] / 1e6,
        );
    }
    for ((class, range), c) in unseen(agg) {
        let _ = writeln!(
            out,
            "-,(no writer seen),-,{},-,0,0,0,0,0,0,{:.3},{:.3},{:.2},{:.2},-,{},{},{},{:.2},{:.2}",
            class.name(),
            c[0] / 1e6,
            c[1] / 1e6,
            share(c[0], all[0]),
            share(c[1], all[1]),
            range_text(range),
            agg.frames,
            agg.sampled_frames,
            all[0] / 1e6,
            all[1] / 1e6,
        );
    }
    let tmp = path.with_extension("csv.tmp");
    if std::fs::write(&tmp, out).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// A sample of a write-watched allocation: the first write to a unit
    /// is noted with its instruction, write watching still sees it, and the
    /// rest is read-write again when the sample ends. Also: a write through
    /// the kernel opens its units first.
    #[test]
    fn a_sample_notes_the_first_write_per_unit_and_gives_everything_back() {
        MODE.store(2, Relaxed);
        RECS.lock().unwrap().reserve_exact(1024);
        sample().unit = 4096;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        // Clear the kernel's written bits.
        let _ = crate::watch::writes(p, p + 4 * PAGE, false);
        RECS.lock().unwrap().clear();
        begin_sample(&[(p, p + 2 * PAGE)], 1);
        assert_eq!(query(p).unwrap().Protect, PAGE_READONLY);
        assert_eq!(
            query(p + 2 * PAGE).unwrap().Protect,
            PAGE_READWRITE,
            "outside the sample"
        );
        #[inline(never)]
        fn write_twice(at: usize) {
            // SAFETY: our committed pages.
            unsafe {
                (at as *mut u32).write_volatile(7);
                ((at + 8) as *mut u32).write_volatile(8);
            }
        }
        write_twice(p + PAGE + 0x2010);
        // SAFETY: as above, another unit.
        unsafe { ((p + 0x10) as *mut u8).write_volatile(1) };
        kernel_writing(p + 0x5000, 0x2000, 0);
        let recs: Vec<Rec> = RECS.lock().unwrap().drain(..).collect();
        let faults: Vec<&Rec> = recs.iter().filter(|r| r.source == SAMPLE_FAULT).collect();
        assert_eq!(
            faults.len(),
            2,
            "one note per unit, the second write in a unit runs freely"
        );
        assert!(
            faults
                .iter()
                .any(|r| r.at == p + PAGE + 0x2000 && r.len == 4096)
        );
        let mut m = Modules::default();
        let own = m
            .find(write_twice as fn(usize) as usize)
            .map(|m| (m.start, m.end))
            .unwrap();
        assert!(
            faults
                .iter()
                .all(|r| own.0 <= r.frames[0] && r.frames[0] < own.1),
            "the instruction is in this test's image"
        );
        assert!(
            recs.iter().any(|r| r.source == KERNEL),
            "the kernel write is noted"
        );
        assert_eq!(
            query(p + 0x5000).unwrap().Protect,
            PAGE_READWRITE,
            "opened before the kernel writes"
        );
        let (n, bytes, _, _) = end_sample();
        assert_eq!(n, 2);
        assert_eq!(bytes as usize, 2 * PAGE);
        assert!(!SAMPLING.load(Relaxed));
        assert_eq!(query(p).unwrap().Protect, PAGE_READWRITE);
        assert_eq!(query(p + 0x3000).unwrap().Protect, PAGE_READWRITE);
        let (_, written) = crate::watch::writes(p, p + 4 * PAGE, false).unwrap();
        let pages: Vec<usize> = written.iter().map(|w| w.0).collect();
        assert!(
            pages.contains(&(p / PAGE)) && pages.contains(&(p / PAGE + 1)),
            "write watching saw the writes"
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        MODE.store(0, Relaxed);
    }

    /// A page's bytes go to its writers by the bytes each opened; pages
    /// nobody was seen writing are counted apart.
    #[test]
    fn costs_are_shared_out_by_the_writers_of_each_page() {
        let class = Class { kind: 0, memory: 1 };
        let rec = |pc: usize, at: usize, len: usize| Rec {
            frames: [pc, 0x99, 0, 0, 0, 0],
            at,
            len,
            thread: 1,
            source: 1,
        };
        let mut agg = Agg::default();
        let recs = [
            rec(1, 0, 4096),
            rec(1, 4096, 4096),
            rec(2, 8192, 4096),
            rec(2, PAGE, 4096),
        ];
        agg.add(
            &recs,
            1,
            &mut |_| (class, Some((0, 2 * PAGE as u64))),
            &mut |_| false,
        );
        agg.cost.insert(0, [300, 0]);
        agg.cost.insert(1, [100, 50]);
        agg.cost.insert(2, [40, 0]);
        agg.frames = 2;
        let (per, all, none) = agg.attributed();
        let site = |pc| Site {
            pc,
            caller: 0x99,
            class,
        };
        assert_eq!(per[&site(1)], [100.0, 0.0]);
        assert_eq!(per[&site(2)], [50.0 + 50.0, 25.0]);
        assert_eq!(all, [220.0, 25.0]);
        assert_eq!(none, [20.0, 0.0]);
        assert_eq!(agg.sites[&site(2)].pages.len(), 2);
        let (ranked, _, _) = ranked(&agg);
        assert_eq!(ranked[0].0, site(2));
    }
}
