//! `VICTORY_ALLOC_PROFILE=N` (off by default; reaudit 12-01, the user's
//! "have we done a memory profile?"): a sampled heap profile of the Rust
//! side, in release builds.
//!
//! Every block of [`BIG`] bytes or more is recorded, and about one in `N`
//! of the smaller ones (counted per thread, with jitter), weighted by `N`.
//! A record is the allocating call stack (its first [`DEPTH`] frames above
//! the allocator), kept per distinct stack ("site"): blocks and bytes made,
//! bytes still live, and the recorded blocks freed on the thread that made
//! them or on another. Every [`EVERY_S`] seconds a thread writes the sites
//! (deltas over the frames since the last report, and live bytes) to
//! `VICTORY_ALLOC_PROFILE_OUT` (default `alloc-profile.txt`), with the
//! process's memory counters and mimalloc's own; the addresses are raw, with
//! the exe's base, to be named offline with its PDB.
//!
//! Nothing here allocates on the allocating path: the tables are fixed
//! statics, updated with atomics; a thread that writes a report records
//! nothing of its own.

use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Blocks this big or bigger are all recorded (weight 1).
const BIG: usize = 64 << 10;
/// Frames kept per site.
const DEPTH: usize = 12;
/// Frames skipped: this module's and the allocator's.
const SKIP: u32 = 3;
const SITES: usize = 8192;
/// Recorded blocks followed until freed.
const LIVE: usize = 1 << 18;
const PROBES: usize = 16;
const EVERY_S: u64 = 10;

/// `u32::MAX`: not read yet; 0: off; else N.
static EVERY: AtomicU32 = AtomicU32::new(u32::MAX);

/// The sampling rate, or 0 when off. Read without allocating.
#[inline]
pub(crate) fn every() -> u32 {
    match EVERY.load(Relaxed) {
        u32::MAX => read(),
        e => e,
    }
}

#[cold]
fn read() -> u32 {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    const NAME: [u16; 22] = wide::<22>("VICTORY_ALLOC_PROFILE");
    let mut value = [0u16; 16];
    // SAFETY: NAME ends in a 0 and the buffer's length is the one passed.
    let n =
        unsafe { GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32) };
    let mut e: u32 = 0;
    if (1..16).contains(&n) {
        for &w in &value[..n as usize] {
            match w {
                0x30..=0x39 => e = e.saturating_mul(10).saturating_add(u32::from(w - 0x30)),
                _ => {
                    e = 0;
                    break;
                }
            }
        }
    }
    let e = e.min(1 << 20);
    let _ = EVERY.compare_exchange(u32::MAX, e, Relaxed, Relaxed);
    EVERY.load(Relaxed)
}

const fn wide<const N: usize>(name: &str) -> [u16; N] {
    let bytes = name.as_bytes();
    let mut out = [0u16; N];
    let mut i = 0;
    while i < bytes.len() {
        out[i] = bytes[i] as u16;
        i += 1;
    }
    out
}

struct Site {
    /// The stack's hash; 0 while free.
    key: AtomicU64,
    stack: [AtomicUsize; DEPTH],
    blocks: AtomicU64,
    bytes: AtomicU64,
    live: AtomicI64,
    /// Recorded blocks freed on the making thread, and on another.
    freed_here: AtomicU64,
    freed_away: AtomicU64,
}

impl Site {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            stack: [const { AtomicUsize::new(0) }; DEPTH],
            blocks: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            live: AtomicI64::new(0),
            freed_here: AtomicU64::new(0),
            freed_away: AtomicU64::new(0),
        }
    }
}

static TABLE: [Site; SITES] = [const { Site::new() }; SITES];
/// Recorded blocks: address; and site | weight | thread, and bytes x weight.
static LIVE_AT: [AtomicUsize; LIVE] = [const { AtomicUsize::new(0) }; LIVE];
static LIVE_META: [AtomicU64; LIVE] = [const { AtomicU64::new(0) }; LIVE];
static LIVE_BYTES: [AtomicU64; LIVE] = [const { AtomicU64::new(0) }; LIVE];
/// Blocks not recorded: no free site, no free live slot.
static MISSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// Blocks until this thread's next sample.
    static LEFT: Cell<u32> = const { Cell::new(0) };
    /// This thread is recording or reporting: nothing of its own is.
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static SEED: Cell<u32> = const { Cell::new(0) };
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

/// A block `at` of `size` bytes was made.
#[inline]
pub(crate) fn made(at: *mut u8, size: usize) {
    if at.is_null() {
        return;
    }
    let weight = if size >= BIG {
        1
    } else {
        let Ok(due) = LEFT.try_with(|l| {
            let left = l.get();
            if left > 1 {
                l.set(left - 1);
                false
            } else {
                true
            }
        }) else {
            return;
        };
        if !due {
            return;
        }
        let n = every();
        // Jitter: the next gap is n/2 .. 3n/2.
        let next = SEED.try_with(|s| {
            let mut x = s.get() ^ thread_id().wrapping_mul(0x9e37_79b9) | 1;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            s.set(x);
            n / 2 + x % n.max(1)
        });
        let _ = LEFT.try_with(|l| l.set(next.unwrap_or(n).max(1)));
        u64::from(n)
    };
    if BUSY.try_with(Cell::get).unwrap_or(true) {
        return;
    }
    let _ = BUSY.try_with(|b| b.set(true));
    record(at, size, weight);
    let _ = BUSY.try_with(|b| b.set(false));
}

#[cold]
fn record(at: *mut u8, size: usize, weight: u64) {
    let mut frames = [std::ptr::null_mut::<core::ffi::c_void>(); DEPTH];
    // SAFETY: the buffer holds DEPTH frames.
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            SKIP,
            DEPTH as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    } as usize;
    let mut h: u64 = 0x51_7cc1_b727_220a;
    for f in &frames[..n] {
        h = mix(h ^ *f as u64);
    }
    let h = h | 1;
    let start = (h as usize) % SITES;
    let mut site = None;
    for i in 0..PROBES {
        let at_i = (start + i) % SITES;
        let s = &TABLE[at_i];
        match s.key.load(Relaxed) {
            k if k == h => {
                site = Some(at_i);
                break;
            }
            0 => {
                if s.key.compare_exchange(0, h, Relaxed, Relaxed).is_ok() {
                    for (slot, f) in s.stack.iter().zip(&frames[..n]) {
                        slot.store(*f as usize, Relaxed);
                    }
                    site = Some(at_i);
                    break;
                }
                if s.key.load(Relaxed) == h {
                    site = Some(at_i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(site) = site else {
        MISSED[0].fetch_add(1, Relaxed);
        return;
    };
    let s = &TABLE[site];
    s.blocks.fetch_add(weight, Relaxed);
    s.bytes.fetch_add(size as u64 * weight, Relaxed);
    s.live.fetch_add((size as u64 * weight) as i64, Relaxed);
    let key = at as usize;
    let start = (mix(key as u64) as usize) % LIVE;
    for i in 0..PROBES {
        let slot = (start + i) % LIVE;
        if LIVE_AT[slot]
            .compare_exchange(0, key, Relaxed, Relaxed)
            .is_ok()
        {
            LIVE_META[slot].store(
                (site as u64) << 48 | (weight.min(0xffff)) << 32 | u64::from(thread_id()),
                Relaxed,
            );
            LIVE_BYTES[slot].store(size as u64 * weight, Relaxed);
            return;
        }
    }
    MISSED[1].fetch_add(1, Relaxed);
}

/// The block `at` is freed (or moved by a grow).
#[inline]
pub(crate) fn freed(at: *mut u8) {
    let key = at as usize;
    if key == 0 {
        return;
    }
    let start = (mix(key as u64) as usize) % LIVE;
    for i in 0..PROBES {
        let slot = (start + i) % LIVE;
        if LIVE_AT[slot].load(Relaxed) == key {
            let meta = LIVE_META[slot].load(Relaxed);
            let bytes = LIVE_BYTES[slot].load(Relaxed);
            LIVE_AT[slot].store(0, Relaxed);
            let s = &TABLE[(meta >> 48) as usize % SITES];
            let weight = (meta >> 32) & 0xffff;
            s.live.fetch_sub(bytes as i64, Relaxed);
            if meta as u32 == thread_id() {
                s.freed_here.fetch_add(weight, Relaxed);
            } else {
                s.freed_away.fetch_add(weight, Relaxed);
            }
            return;
        }
    }
}

#[allow(improper_ctypes)]
unsafe extern "C" {
    fn mi_stats_print_out(
        out: Option<unsafe extern "C" fn(*const core::ffi::c_char, *mut core::ffi::c_void)>,
        arg: *mut core::ffi::c_void,
    );
    fn mi_process_info(
        elapsed: *mut usize,
        user: *mut usize,
        system: *mut usize,
        rss: *mut usize,
        peak_rss: *mut usize,
        commit: *mut usize,
        peak_commit: *mut usize,
        faults: *mut usize,
    );
}

unsafe extern "C" fn into_string(text: *const core::ffi::c_char, arg: *mut core::ffi::c_void) {
    // SAFETY: mimalloc passes a C string, and `arg` is the String below.
    unsafe {
        let out = &mut *(arg as *mut String);
        out.push_str(&std::ffi::CStr::from_ptr(text).to_string_lossy());
    }
}

/// Starts the reporting thread when the switch is on (once).
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if every() == 0 {
        return;
    }
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-alloc-profile".into())
            .spawn(report_loop);
    });
}

#[derive(Clone, Copy, Default)]
struct Seen {
    blocks: u64,
    bytes: u64,
    here: u64,
    away: u64,
}

fn report_loop() {
    let _ = BUSY.try_with(|b| b.set(true));
    let path =
        std::env::var("VICTORY_ALLOC_PROFILE_OUT").unwrap_or_else(|_| "alloc-profile.txt".into());
    // SAFETY: a plain query.
    let base =
        unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) }
            as usize;
    let mut before = vec![Seen::default(); SITES];
    let mut frame_before = crate::frame::current();
    let mut started = std::time::Instant::now();
    let mut reports = 0u64;
    {
        use std::io::Write;
        if let Ok(mut f) = std::fs::File::create(&path) {
            let _ = writeln!(
                f,
                "# VICTORY_ALLOC_PROFILE={} base {base:#x}: blocks >= {BIG} all, else ~1 in N (weighted)",
                every()
            );
        }
    }
    tracing::info!(
        path,
        every = every(),
        "allocation profile on (VICTORY_ALLOC_PROFILE)"
    );
    loop {
        std::thread::sleep(std::time::Duration::from_secs(EVERY_S));
        reports += 1;
        let frame = crate::frame::current();
        let frames = frame.saturating_sub(frame_before).max(1) as f64;
        let secs = started.elapsed().as_secs_f64();
        frame_before = frame;
        started = std::time::Instant::now();
        let mut rows = Vec::with_capacity(SITES);
        for (i, s) in TABLE.iter().enumerate() {
            if s.key.load(Relaxed) == 0 {
                continue;
            }
            let now = Seen {
                blocks: s.blocks.load(Relaxed),
                bytes: s.bytes.load(Relaxed),
                here: s.freed_here.load(Relaxed),
                away: s.freed_away.load(Relaxed),
            };
            let was = before[i];
            before[i] = now;
            let live = s.live.load(Relaxed);
            let d = Seen {
                blocks: now.blocks - was.blocks,
                bytes: now.bytes - was.bytes,
                here: now.here - was.here,
                away: now.away - was.away,
            };
            if d.blocks == 0 && live < (64 << 10) {
                continue;
            }
            let stack: Vec<usize> = s
                .stack
                .iter()
                .map(|a| a.load(Relaxed))
                .take_while(|&a| a != 0)
                .collect();
            rows.push((i, d, live, stack));
        }
        let mut text = String::new();
        use std::fmt::Write as _;
        let (mut el, mut us, mut sy, mut rss, mut prss, mut com, mut pcom, mut pf) =
            (0, 0, 0, 0, 0, 0, 0, 0);
        // SAFETY: plain out-parameters.
        unsafe {
            mi_process_info(
                &mut el, &mut us, &mut sy, &mut rss, &mut prss, &mut com, &mut pcom, &mut pf,
            )
        };
        let (mut ws, mut private) = (0usize, 0usize);
        {
            use windows_sys::Win32::System::ProcessStatus::{
                K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
            };
            let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
            c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            // SAFETY: our process and a counters struct of the size given.
            if unsafe {
                K32GetProcessMemoryInfo(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                    c.cb,
                )
            } != 0
            {
                ws = c.WorkingSetSize;
                private = c.PrivateUsage;
            }
        }
        let total_live: i64 = rows.iter().map(|r| r.2).sum();
        let (tb, tbytes, th, ta) = rows.iter().fold((0, 0, 0, 0), |a, r| {
            (
                a.0 + r.1.blocks,
                a.1 + r.1.bytes,
                a.2 + r.1.here,
                a.3 + r.1.away,
            )
        });
        let _ = writeln!(
            text,
            "\n== report {reports}: frame {frame}, {frames} frames in {secs:.1} s; blocks {:.0}/f, {:.2} MB/f; freed here {:.0}/f, away {:.0}/f ({:.1}% away); live (recorded) {:.1} MB; process working set {:.1} MB, private {:.1} MB; mimalloc rss {:.1} MB, commit {:.1} MB (peak {:.1}), page faults {pf}; missed sites {}, live slots {}",
            tb as f64 / frames,
            tbytes as f64 / frames / 1e6,
            th as f64 / frames,
            ta as f64 / frames,
            100.0 * ta as f64 / (th + ta).max(1) as f64,
            total_live as f64 / 1e6,
            ws as f64 / 1e6,
            private as f64 / 1e6,
            rss as f64 / 1e6,
            com as f64 / 1e6,
            pcom as f64 / 1e6,
            MISSED[0].load(Relaxed),
            MISSED[1].load(Relaxed),
        );
        let line = |text: &mut String, tag: &str, r: &(usize, Seen, i64, Vec<usize>)| {
            let (i, d, live, stack) = r;
            let _ = write!(
                text,
                "{tag} site {i} blocks/f {:.1} bytes/f {:.0} here/f {:.1} away/f {:.1} live {} stack",
                d.blocks as f64 / frames,
                d.bytes as f64 / frames,
                d.here as f64 / frames,
                d.away as f64 / frames,
                live
            );
            for a in stack {
                let _ = write!(text, " {a:#x}");
            }
            text.push('\n');
        };
        rows.sort_by_key(|b| std::cmp::Reverse(b.1.blocks));
        for r in rows.iter().take(60) {
            line(&mut text, "B", r);
        }
        rows.sort_by_key(|b| std::cmp::Reverse(b.1.bytes));
        for r in rows.iter().take(40) {
            line(&mut text, "Y", r);
        }
        rows.sort_by_key(|b| std::cmp::Reverse(b.1.away));
        for r in rows.iter().take(40) {
            line(&mut text, "X", r);
        }
        rows.sort_by_key(|b| std::cmp::Reverse(b.2));
        for r in rows.iter().take(60) {
            line(&mut text, "L", r);
        }
        if reports % 6 == 1 {
            let mut stats = String::new();
            // SAFETY: the callback writes into `stats`, alive for the call.
            unsafe { mi_stats_print_out(Some(into_string), (&mut stats as *mut String).cast()) };
            text.push_str("-- mimalloc stats\n");
            text.push_str(&stats);
        }
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&path) {
            let _ = f.write_all(text.as_bytes());
        }
    }
}
