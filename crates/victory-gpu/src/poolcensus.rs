//! Diagnostics: U4 of the CPU redesign (`redesign-cpu-2026-11-30.md` §5,
//! `stage3-section-views-2026-11-30.md` §5): who writes the title's section
//! views on the CPU, from how many code sites, how many pages a frame, how
//! many are written by both sides in one frame (`VICTORY_POOL_CENSUS=1`).
//!
//! By class of the title's reservation bits: 0x801 (the page pool), 0x8404
//! (the ring), 0x2404 (64 KiB pages: views; class C is home and never
//! faults), other.
//!
//! - Every guard fault (`watch`'s handler, after it opened the block) is
//!   noted with the faulting instruction and the first return address in a
//!   title image (`crate::write_sites::frames_of`), and its 64 KiB page.
//! - Every shader write declared into such memory (`Shadow::gpu_writes`)
//!   notes its pages for the frame.
//! - Our own writers: DirectStorage's bytes through the section views
//!   (`xmem`, [`ours`] 0) and copy-back's (`Shadow::write_back`, 1).
//! - At each present the frame is counted: faults, pages, faults past a
//!   page's first, the hot set (pages faulting in at least 3 of the last 4
//!   frames), shader-declared pages, and pages in both.
//! - Every ~5 s a line per class: per-frame means, the hot set in MB, pages
//!   that faulted once in the span, and the sites: how many, how many cover
//!   90% and 99% of faults, the top 20.
//!
//! A guard fires for a page's first writer only, so a second site writing
//! the same page in the same guard cycle is not seen (the site counts are
//! a floor). xmem's own line has the mappings.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PAGE: usize = 64 << 10;
const CLASSES: usize = 4;
const NAMES: [&str; CLASSES] = ["0x801 pool", "0x8404 ring", "0x2404 views", "other"];

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_CENSUS").is_some_and(|v| v == "1"))
}

/// The class of the title's reservation bits at `at`.
pub fn class_of(protect: u32) -> usize {
    match protect {
        0x801 => 0,
        0x8404 => 1,
        0x2404 => 2,
        _ => 3,
    }
}

fn class(at: usize) -> usize {
    class_of(crate::writeback::protection_of(at))
}

#[derive(Default)]
struct State {
    /// This frame: CPU-faulted pages (faults each), shader-declared pages.
    cpu: HashMap<usize, u32>,
    gpu: HashSet<usize>,
    /// Per page: the frames it faulted in (bit 0 the last), and its faults
    /// in the span.
    history: HashMap<usize, (u8, u32, u8)>,
    /// Sites in the span: (class, instruction, title caller) -> faults.
    sites: HashMap<(usize, usize, usize), u64>,
    /// Per-frame sums in the span, by class: faults, pages, refaults, hot,
    /// declared, mixed.
    sums: [[u64; 6]; CLASSES],
    frames: u64,
    since: Option<std::time::Instant>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Our own writes into such memory, by [`ours`] kind and class: bytes.
static OURS: [[AtomicU64; CLASSES]; 2] = [const { [const { AtomicU64::new(0) }; CLASSES] }; 2];

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

/// `watch`'s handler opened the guarded block holding `at`, written by the
/// instruction of `context`.
pub(crate) fn fault(at: usize, context: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    if !on() {
        return;
    }
    let c = class(at);
    let frames = crate::write_sites::frames_of(context);
    let pc = frames[0];
    let caller = frames
        .iter()
        .copied()
        .find(|&f| f != 0 && crate::write_sites::in_title_image(f))
        .unwrap_or(frames[1]);
    with(|s| {
        *s.cpu.entry(at / PAGE).or_insert(0) += 1;
        *s.sites.entry((c, pc, caller)).or_insert(0) += 1;
    });
}

/// Shaders are declared to write `[at, at + len)`.
pub(crate) fn gpu_wrote(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    with(|s| {
        for p in at / PAGE..(at + len).div_ceil(PAGE) {
            s.gpu.insert(p);
        }
    });
}

/// Our own write of `len` bytes at `at`: 0 DirectStorage through the
/// section views, 1 copy-back.
pub fn ours(kind: usize, at: usize, len: usize) {
    if !on() {
        return;
    }
    OURS[kind][class(at)].fetch_add(len as u64, Relaxed);
}

/// A present: the frame is counted; every ~5 s, the line.
pub(crate) fn presented() {
    if !on() {
        return;
    }
    let line = with(|s| {
        let cpu = std::mem::take(&mut s.cpu);
        let gpu = std::mem::take(&mut s.gpu);
        s.frames += 1;
        let classes: HashMap<usize, usize> = cpu
            .keys()
            .chain(gpu.iter())
            .map(|&p| (p, class(p * PAGE)))
            .collect();
        for (&p, &n) in &cpu {
            let c = classes[&p];
            s.sums[c][0] += u64::from(n);
            s.sums[c][1] += 1;
            s.sums[c][2] += u64::from(n - 1);
            if gpu.contains(&p) {
                s.sums[c][5] += 1;
            }
        }
        for p in &gpu {
            s.sums[classes[p]][4] += 1;
        }
        // The history: shifted, this frame's faults in bit 0.
        for (p, h) in s.history.iter_mut() {
            h.0 <<= 1;
            if let Some(&n) = cpu.get(p) {
                h.0 |= 1;
                h.1 += n;
            }
        }
        for (&p, &n) in &cpu {
            s.history.entry(p).or_insert((1, n, classes[&p] as u8));
        }
        s.history.retain(|_, h| h.0 != 0 || h.1 != 0);
        for h in s.history.values() {
            if (h.0 & 0xf).count_ones() >= 3 {
                s.sums[usize::from(h.2)][3] += 1;
            }
        }
        let since = *s.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_secs_f64() < 5.0 {
            return None;
        }
        s.since = Some(std::time::Instant::now());
        let frames = s.frames.max(1) as f64;
        let mut once = [0u64; CLASSES];
        for h in s.history.values() {
            if h.1 == 1 {
                once[usize::from(h.2)] += 1;
            }
        }
        for h in s.history.values_mut() {
            h.1 = 0;
        }
        let mut rows = Vec::new();
        for c in 0..CLASSES {
            let mut sites: Vec<((usize, usize), u64)> = s
                .sites
                .iter()
                .filter(|(k, _)| k.0 == c)
                .map(|(k, &n)| ((k.1, k.2), n))
                .collect();
            let m = s.sums[c];
            if sites.is_empty() && m[4] == 0 {
                continue;
            }
            sites.sort_by(|a, b| b.1.cmp(&a.1));
            let total: u64 = sites.iter().map(|x| x.1).sum();
            let cover = |share: f64| {
                let mut acc = 0u64;
                sites
                    .iter()
                    .position(|x| {
                        acc += x.1;
                        acc as f64 >= share * total as f64
                    })
                    .map_or(0, |i| i + 1)
            };
            let top: Vec<String> = sites
                .iter()
                .take(20)
                .map(|((pc, caller), n)| {
                    format!(
                        "{} from {} {n}",
                        crate::write_sites::code_name(*pc),
                        crate::write_sites::code_name(*caller)
                    )
                })
                .collect();
            let [ds, back] = [0, 1].map(|k| OURS[k][c].swap(0, Relaxed) as f64 / frames / 1e6);
            rows.push(format!(
                "{}: {:.1} faults, {:.1} pages ({:.1} faults past a page's first), hot set {:.1} pages ({:.1} MB), {:.0} pages faulted once in the span, {:.1} pages declared written by shaders, {:.1} mixed (both in one frame); ours: DirectStorage {:.2} MB, copy-back {:.2} MB; sites {} ({} faults), {} cover 90%, {} cover 99%; top: {}",
                NAMES[c],
                m[0] as f64 / frames,
                m[1] as f64 / frames,
                m[2] as f64 / frames,
                m[3] as f64 / frames,
                m[3] as f64 / frames * PAGE as f64 / 1e6,
                once[c],
                m[4] as f64 / frames,
                m[5] as f64 / frames,
                ds,
                back,
                sites.len(),
                total,
                cover(0.9),
                cover(0.99),
                top.join("; ")
            ));
        }
        let frames_n = s.frames;
        s.sums = [[0; 6]; CLASSES];
        s.sites.clear();
        s.frames = 0;
        Some((frames_n, rows))
    });
    if let Some((frames, rows)) = line {
        for r in rows {
            tracing::info!("pool census (VICTORY_POOL_CENSUS) per frame over {frames} frames, {r}");
        }
    }
}
