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
const CLASSES: usize = 5;
const NAMES: [&str; CLASSES] = ["0x801 pool", "0x8404 ring", "0x2404 views", "0x4", "other"];
/// The class of everything else (its line splits it by protection).
const OTHER: usize = CLASSES - 1;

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
        // The guards' largest cost after stage 3 (run 837: 2,500-3,700
        // faults a second at the house).
        0x4 => 3,
        _ => 4,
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
    /// This frame: pages a refresh or a declared shader write named (what
    /// the card reads or writes), and the first faulting instruction of
    /// each CPU-written page.
    named: HashSet<usize>,
    first: HashMap<usize, usize>,
    /// In the span, by (class, instruction): first-written pages, and of
    /// them those the card named the same frame.
    named_by_site: HashMap<(usize, usize), (u64, u64)>,
    /// Per page: the frames it faulted in (bit 0 the last), and its faults
    /// in the span.
    history: HashMap<usize, (u8, u32, u8)>,
    /// Sites in the span: (class, instruction, title caller) -> faults.
    sites: HashMap<(usize, usize, usize), u64>,
    /// Per-frame sums in the span, by class: faults, pages, refaults, hot,
    /// declared, mixed.
    sums: [[u64; 6]; CLASSES],
    /// Of those, descriptor-heap pages: faults, pages, hot.
    heap: [[u64; 3]; CLASSES],
    /// "other": faults by the reservation's exact bits.
    bits: HashMap<u32, u64>,
    /// Blocks opened, by class, by `watch::opened` reason (low 4 bits) and
    /// whether through another address of the page.
    opened: [[[u64; 2]; 16]; CLASSES],
    /// Per instruction: the last address written, and the distances to the
    /// next by size (<= 32, <= 256, <= 4 KiB, <= 64 KiB, more).
    deltas: HashMap<usize, (usize, [u64; 5])>,
    frames: u64,
    /// [`rearm`]'s counts in the span: per page-frame, stores and
    /// instructions.
    rearm: Vec<(u32, usize)>,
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
    let bits = if c == OTHER {
        crate::writeback::protection_of(at)
    } else {
        0
    };
    with(|s| {
        *s.cpu.entry(at / PAGE).or_insert(0) += 1;
        s.first.entry(at / PAGE).or_insert(pc);
        *s.sites.entry((c, pc, caller)).or_insert(0) += 1;
        if c == OTHER {
            *s.bits.entry(bits).or_insert(0) += 1;
        }
        let d = s.deltas.entry(pc).or_insert((at, [0; 5]));
        let gap = at.abs_diff(d.0);
        if gap != 0 || d.1.iter().sum::<u64>() > 0 {
            let k = match gap {
                0..=32 => 0,
                33..=256 => 1,
                257..=4096 => 2,
                4097..=65536 => 3,
                _ => 4,
            };
            d.1[k] += 1;
        }
        d.0 = at;
    });
}

/// `watch` opened the block at `at` for `why` (`watch::opened`).
pub(crate) fn opened(at: usize, why: u8) {
    if !on() {
        return;
    }
    let c = class(at);
    with(|s| s.opened[c][usize::from(why & 0xf)][usize::from(why & 0x10 != 0)] += 1);
}

fn in_heaps(heaps: &[(usize, usize)], p: usize) -> bool {
    let at = p * PAGE;
    heaps.iter().any(|&(a, n)| at + PAGE > a && at < a + n)
}

/// Shaders are declared to write `[at, at + len)`.
pub(crate) fn gpu_wrote(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    with(|s| {
        for p in at / PAGE..(at + len).div_ceil(PAGE) {
            s.gpu.insert(p);
            s.named.insert(p);
        }
    });
}

/// A refresh asked for `[at, at + len)`: the card reads it.
pub(crate) fn referenced(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    with(|s| {
        for p in at / PAGE..(at + len).div_ceil(PAGE) {
            s.named.insert(p);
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

/// CPU writes per mixed page (`VICTORY_POOL_CENSUS_REARM=1`, with the
/// census; Mythos's ask for the written-pages design): on pages that were
/// both CPU-faulted and declared shader-written in the last frame, every
/// write is counted, not only the first. After the guard's fault opens the
/// page, the writing thread is single-stepped over the store, then the page
/// (at that address) is made read-only again by our hand; the next write
/// faults here before the guards' handler and is counted the same way. A
/// page the guards take back (guarded clean again) leaves our hands. At
/// each present our pages are given write access back, and per page the
/// stores and distinct instructions go to the line. After [`REARM_MOST`]
/// stores a page is left open for the frame (a bulk copy). Writes through
/// another address of the page are not counted (a floor).
pub(crate) mod rearm {
    use std::cell::Cell;
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_POINTERS};

    use super::PAGE;

    /// Stores counted on one page in a frame before it is left open.
    pub(crate) const REARM_MOST: u32 = 256;
    const TF: u32 = 0x100;
    const STATUS_SINGLE_STEP: i32 = 0x8000_0004_u32 as i32;
    const CONTINUE_EXECUTION: i32 = -1;

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            super::on() && std::env::var_os("VICTORY_POOL_CENSUS_REARM").is_some_and(|v| v == "1")
        })
    }

    #[derive(Default)]
    pub(crate) struct State {
        /// Pages to count this frame (mixed last frame).
        pub(crate) candidates: HashSet<usize>,
        /// Pages read-only by our hand now.
        pub(crate) ours: HashSet<usize>,
        /// This frame, per page: stores, instructions.
        pub(crate) counts: HashMap<usize, (u32, HashSet<usize>)>,
    }

    pub(crate) static STATE: Mutex<Option<State>> = Mutex::new(None);
    /// A quick look before the lock: how many candidates (0: nothing to do).
    pub(crate) static LIVE: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        /// The page this thread is stepping over a store to (0: none).
        static STEPPING: Cell<usize> = const { Cell::new(0) };
    }

    fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        f(s.get_or_insert_with(State::default))
    }

    fn protect(page: usize, readonly: bool) {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
        let mut old = 0;
        // SAFETY: a title view page we or the guards protect; only its
        // protection changes.
        unsafe {
            VirtualProtect(
                (page * PAGE) as *const _,
                PAGE,
                if readonly {
                    PAGE_READONLY
                } else {
                    PAGE_READWRITE
                },
                &mut old,
            );
        }
    }

    /// Counts a store at `at` from `pc`; true if the page is to be stepped
    /// over and taken back (under the cap).
    fn count(page: usize, pc: usize) -> bool {
        with(|s| {
            let e = s.counts.entry(page).or_default();
            e.0 += 1;
            e.1.insert(pc);
            e.0 < REARM_MOST
        })
    }

    /// Ahead of the guards' handler: a single step after a counted store
    /// (the page is taken back), or a write fault on a page of ours (counted
    /// and opened for the store). `Some` if handled here.
    ///
    /// # Safety
    /// `info` is the exception being dispatched.
    pub(crate) unsafe fn before(info: *mut EXCEPTION_POINTERS) -> Option<i32> {
        if LIVE.load(Relaxed) == 0 {
            return None;
        }
        // SAFETY: the system's exception record and context.
        let (r, c) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
        if r.ExceptionCode == STATUS_SINGLE_STEP {
            let page = STEPPING.with(Cell::take);
            if page == 0 {
                return None;
            }
            c.EFlags &= !TF;
            protect(page, true);
            with(|s| s.ours.insert(page));
            return Some(CONTINUE_EXECUTION);
        }
        if r.NumberParameters < 2 || r.ExceptionInformation[0] != 1 {
            return None;
        }
        let page = r.ExceptionInformation[1] / PAGE;
        if !with(|s| s.ours.contains(&page)) {
            return None;
        }
        // The guards took it back meanwhile: theirs, not ours.
        if crate::watch::clean(page) {
            with(|s| s.ours.remove(&page));
            return None;
        }
        with(|s| s.ours.remove(&page));
        protect(page, false);
        step(c, page);
        Some(CONTINUE_EXECUTION)
    }

    /// After the guards' handler opened the page at `at` for a write: the
    /// store is counted, and stepped over if the page is a candidate.
    pub(crate) fn after(at: usize, c: &mut CONTEXT) {
        if LIVE.load(Relaxed) == 0 {
            return;
        }
        let page = at / PAGE;
        if !with(|s| s.candidates.contains(&page)) {
            return;
        }
        step(c, page);
    }

    fn step(c: &mut CONTEXT, page: usize) {
        if count(page, c.Rip as usize) {
            STEPPING.with(|s| s.set(page));
            c.EFlags |= TF;
        }
    }

    /// At a present: our pages get write access back (unless the guards
    /// took them), the frame's counts out, and next frame's candidates in.
    pub(crate) fn presented(mixed: impl Iterator<Item = usize>) -> Vec<(u32, usize)> {
        let (ours, counts) = with(|s| {
            s.candidates = mixed.collect();
            LIVE.store(s.candidates.len() as u64, Relaxed);
            (std::mem::take(&mut s.ours), std::mem::take(&mut s.counts))
        });
        for page in ours {
            if !crate::watch::clean(page) {
                protect(page, false);
            }
        }
        counts
            .into_values()
            .map(|(n, pcs)| (n, pcs.len()))
            .collect()
    }
}

/// A present: the frame is counted; every ~5 s, the line.
pub(crate) fn presented() {
    if !on() {
        return;
    }
    // Every write to mixed pages ([`rearm`]): this frame's counts out, the
    // pages mixed this frame are counted next frame.
    if rearm::on() {
        let mixed: Vec<usize> = with(|s| {
            s.cpu
                .keys()
                .filter(|p| s.gpu.contains(p))
                .copied()
                .collect()
        });
        let done = rearm::presented(mixed.into_iter());
        with(|s| s.rearm.extend(done));
    }
    let heaps = crate::descriptor::shader_heap_ranges();
    let line = with(|s| {
        let cpu = std::mem::take(&mut s.cpu);
        let gpu = std::mem::take(&mut s.gpu);
        let named = std::mem::take(&mut s.named);
        let first = std::mem::take(&mut s.first);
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
            if in_heaps(&heaps, p) {
                s.heap[c][0] += u64::from(n);
                s.heap[c][1] += 1;
            }
            let site = first.get(&p).copied().unwrap_or(0);
            let e = s.named_by_site.entry((c, site)).or_insert((0, 0));
            e.0 += 1;
            if named.contains(&p) {
                e.1 += 1;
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
        for (&p, h) in &s.history {
            if (h.0 & 0xf).count_ones() >= 3 {
                s.sums[usize::from(h.2)][3] += 1;
                if in_heaps(&heaps, p) {
                    s.heap[usize::from(h.2)][2] += 1;
                }
            }
        }
        let since = *s.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_secs_f64() < 5.0 {
            return None;
        }
        s.since = Some(std::time::Instant::now());
        let frames = s.frames.max(1) as f64;
        // Hot pages grouped by their 64 MiB section, now.
        let mut sections: [HashSet<(usize, u64)>; CLASSES] = Default::default();
        for (&p, h) in &s.history {
            if (h.0 & 0xf).count_ones() >= 3
                && let Some((section, offset)) = crate::inplace::section_of(p * PAGE)
            {
                sections[usize::from(h.2)].insert((section, offset >> 26));
            }
        }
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
            let h = s.heap[c];
            let reasons: [&str; 16] = [
                "never-clean",
                "title-fault",
                "kernel-write",
                "ours",
                "section-write",
                "kernel-write-done",
                "write-back",
                "remap-absent",
                "remap",
                "unguarded",
                "?",
                "?",
                "?",
                "?",
                "?",
                "?",
            ];
            let opened: Vec<String> = (0..16)
                .flat_map(|w| [0, 1].map(|a| (w, a)))
                .filter(|&(w, a)| s.opened[c][w][a] > 0)
                .map(|(w, a)| {
                    format!(
                        "{}{} {:.1}",
                        if a == 1 { "alias:" } else { "" },
                        reasons[w],
                        s.opened[c][w][a] as f64 / frames
                    )
                })
                .collect();
            let mut bits: Vec<(u32, u64)> = if c == OTHER {
                s.bits.iter().map(|(k, v)| (*k, *v)).collect()
            } else {
                Vec::new()
            };
            bits.sort_by(|a, b| b.1.cmp(&a.1));
            let deltas: Vec<String> = sites
                .iter()
                .take(4)
                .filter_map(|((pc, _), _)| {
                    s.deltas
                        .get(pc)
                        .map(|d| format!("{} {:?}", crate::write_sites::code_name(*pc), d.1))
                })
                .collect();
            let bits_text = if bits.is_empty() {
                String::new()
            } else {
                let b: Vec<String> = bits
                    .iter()
                    .take(8)
                    .map(|(b, n)| format!("{b:#x} {n}"))
                    .collect();
                format!("; faults by the reservation's exact bits: {}", b.join(", "))
            };
            let mut by_site: Vec<(usize, (u64, u64))> = s
                .named_by_site
                .iter()
                .filter(|(k, _)| k.0 == c)
                .map(|(k, v)| (k.1, *v))
                .collect();
            by_site.sort_by(|a, b| b.1.0.cmp(&a.1.0));
            let (pages_all, named_all) = by_site
                .iter()
                .fold((0, 0), |acc, (_, v)| (acc.0 + v.0, acc.1 + v.1));
            let named_text: Vec<String> = by_site
                .iter()
                .take(8)
                .map(|(pc, (n, k))| {
                    format!(
                        "{} {n} pages, {k} named",
                        crate::write_sites::code_name(*pc)
                    )
                })
                .collect();
            let named_line = format!(
                "; first-written pages the card named the same frame (refreshed or declared): {named_all} of {pages_all}; by site: {}",
                named_text.join("; ")
            );
            let extra = format!(
                "; descriptor heap: {:.1} faults, {:.1} pages, hot {:.1}; hot pages in {} sections of 64 MiB; blocks opened a frame by why: {}{}; next-fault distance at the top sites (<=32, <=256, <=4K, <=64K, more): {}",
                h[0] as f64 / frames,
                h[1] as f64 / frames,
                h[2] as f64 / frames,
                sections[c].len(),
                opened.join(", "),
                bits_text,
                deltas.join("; ")
            ) + &named_line;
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
            ) + &extra);
        }
        let frames_n = s.frames;
        s.sums = [[0; 6]; CLASSES];
        s.heap = [[0; 3]; CLASSES];
        s.opened = [[[0; 2]; 16]; CLASSES];
        s.bits.clear();
        s.deltas.clear();
        s.named_by_site.clear();
        s.sites.clear();
        s.frames = 0;
        Some((frames_n, rows))
    });
    if let Some((frames, rows)) = line {
        for r in rows {
            tracing::info!("pool census (VICTORY_POOL_CENSUS) per frame over {frames} frames, {r}");
        }
        if rearm::on() {
            let pages = with(|s| std::mem::take(&mut s.rearm));
            let n = pages.len().max(1) as f64;
            let stores: u64 = pages.iter().map(|p| u64::from(p.0)).sum();
            let pcs: usize = pages.iter().map(|p| p.1).sum();
            let mut hist = [0u64; 6];
            for &(k, _) in &pages {
                hist[match k {
                    0..=1 => 0,
                    2..=4 => 1,
                    5..=16 => 2,
                    17..=64 => 3,
                    65..=255 => 4,
                    _ => 5,
                }] += 1;
            }
            let most = pages.iter().map(|p| p.0).max().unwrap_or(0);
            let most_pcs = pages.iter().map(|p| p.1).max().unwrap_or(0);
            tracing::info!(
                "pool census: CPU writes per mixed page (VICTORY_POOL_CENSUS_REARM) over {frames} frames: {} page-frames counted ({:.1} a frame), stores a page {:.1} on average (most {most}; {} reached the cap of {}), instructions a page {:.1} on average (most {most_pcs}); pages by stores (1, 2-4, 5-16, 17-64, 65-255, 256+): {:?}",
                pages.len(),
                pages.len() as f64 / frames.max(1) as f64,
                stores as f64 / n,
                hist[5],
                rearm::REARM_MOST,
                pcs as f64 / n,
                hist
            );
        }
    }
}
