//! Clamps of indirect draws gathered in a list of their own that runs just
//! before the host list that draws (`VICTORY_HOIST_CLAMPS`: 2 by default,
//! with list cuts; 1 without them; 0 off).
//!
//! Every indirect draw has its records clamped by a compute pass of ours
//! (`crate::indirect`). Recorded in the drawing list, each clamp stands
//! between two waits for every earlier shader write, so a run of draws
//! becomes draw, wait, clamp, wait, draw: in the gameplay frame some 4,300
//! draw clamps a frame at ~3.6 µs each on the card (18 ms with the
//! dispatches' own clamps, gpu-passes run 133), and every draw runs alone,
//! its latency exposed (bare cost: 2.1 µs a draw for the pass and its
//! waits, against 0.01 for draws with nothing between them).
//!
//! With the switch, a draw recorded while nothing in its host list has
//! written title buffers yet (no shader write declared, `Shadow::gpu_writes`)
//! has its records clamped in the list's **clamp prelude** instead, each
//! draw into a slot of its own in the list's argument buffers, with no
//! barrier between the clamps: one wait for earlier shader writes at the
//! prelude's start (what the lists submitted before wrote), one move of
//! the buffers to indirect arguments at its end. The draws then follow each
//! other with nothing of ours between them. The clamp reads what an inline
//! clamp at the draw would read: the copies are brought up to date before
//! any list of the submission runs, and no shader of the host list has
//! written before the draw. A draw recorded after such a write is clamped
//! inline, as before.
//!
//! The idea is Belobug's (`ccab973`, "Clamps of a run of indirect draws go
//! to a list before it", GPL-3.0 VIctory lineage). Their form cuts the
//! title list at each run of draws; ours keeps the host list whole and
//! uses the per-list prelude this tree already has for texture states.
//!
//! With `VICTORY_HOIST_BATCH=1` the prelude's clamps are not recorded
//! one by one (each its root signature, pipeline, constants and views and
//! a dispatch of one group, some 4,000 a frame, gpu-passes Nsight run 156):
//! each draw adds its rows to a table, and when the list closes the
//! prelude clamps them all in one dispatch per source and count buffer,
//! the pipeline bound once (`crate::indirect`'s `BATCH` clamp). A draw of
//! 64 records or fewer also has the clamp store its count, up to its last
//! record that runs anything, after its records, and the draw reads it as
//! its count buffer: a draw left with nothing to run (37% of the indirect
//! mesh draws in run 156 asked for 0 groups) is skipped by the command
//! processor instead of launched empty.
//! shortcut: the records of a batch charge the budget in table order, by
//! source buffer, not in the order the draws were recorded; that differs
//! only for lists past the budget, whose last records run empty.
//!
//! The prelude has a budget word of its own (2^27 vertex instances or
//! groups, as each list's): the clamps in it and those inline each have
//! theirs. shortcut: release builds do not read the budget's notes on mesh
//! records (largest group count asked for, groups asked) back for hoisted
//! clamps. Diagnostics builds do ([`Notes`]): each prelude copies its
//! budget's words, with its host list's mark serial after them, into a
//! buffer the processor reads; the totals go in the frame-rate lines, a
//! list that asked for more than [`MANY`] groups is named, and on a removal
//! every prelude's last words are (run 375: the frames slowed for ~10 s
//! before the MMU fault, while the indirect draws clamped in preludes rose
//! from ~1,200 to ~1,600 a frame, and nothing said how many groups they
//! asked for).

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{HostList, host, transition};

/// Bytes of one argument buffer of a list's clamp prelude.
const CHUNK: u64 = 256 << 10;

/// A prelude that asked for more groups than this in all (or charged its
/// budget past it) is named as its notes are read.
#[cfg(feature = "diagnostics")]
const MANY: u64 = 1 << 20;

/// A prelude's budget notes as its last run left them, in memory the
/// processor reads (diagnostics): the budget's five words (charged, the
/// largest mesh group count asked for, mesh groups asked in all, the widest
/// compute x, compute records over 65,535) copied there at the prelude's
/// end, then the host list's mark serial (`crate::hang_marks`) written
/// after the copy, so words with that serial are that run's.
#[cfg(feature = "diagnostics")]
pub(crate) struct Notes {
    buffer: ID3D12Resource,
    data: usize,
    /// The serial the run in flight will write ([`close`]); 0: none.
    serial: std::sync::atomic::AtomicU32,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// which the card writes and the processor only reads.
#[cfg(feature = "diagnostics")]
unsafe impl Send for Notes {}
#[cfg(feature = "diagnostics")]
unsafe impl Sync for Notes {}

/// Every prelude's [`Notes`], for the removal report.
#[cfg(feature = "diagnostics")]
static NOTES: Mutex<Vec<std::sync::Arc<Notes>>> = Mutex::new(Vec::new());

/// Since the last frame-rate line, from the preludes' notes: the largest
/// group count a mesh record asked for, mesh groups asked in all, budget
/// charged in all, preludes read, and preludes that asked for more than
/// [`MANY`].
#[cfg(feature = "diagnostics")]
pub(crate) static HOISTED: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Preludes named in this frame-rate line's time ([`MANY`]): at most 8.
#[cfg(feature = "diagnostics")]
static NAMED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(feature = "diagnostics")]
impl Notes {
    fn new() -> Option<Notes> {
        let (buffer, data) = host()?.shared_buffer(64)?;
        crate::host::name(&buffer, || "hoisted clamps' notes".to_owned());
        // SAFETY: the mapping is 64 bytes, ours.
        unsafe { std::ptr::write_bytes(data, 0, 64) };
        Some(Notes {
            buffer,
            data: data as usize,
            serial: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// The five words and the serial written after them.
    fn words(&self) -> ([u32; 5], u32) {
        // SAFETY: the mapping holds 16 words; the card writes them.
        let w = unsafe { std::slice::from_raw_parts(self.data as *const u32, 16) };
        // SAFETY: as above.
        let read = |i: usize| unsafe { std::ptr::read_volatile(&raw const w[i]) };
        ([read(0), read(1), read(2), read(3), read(4)], read(8))
    }
}

/// The notes of a prelude run that finished (its host list was reset):
/// into the frame-rate line's totals, and named if it asked for many.
#[cfg(feature = "diagnostics")]
fn take(notes: &Notes) {
    use std::sync::atomic::Ordering::Relaxed;
    let serial = notes.serial.load(Relaxed);
    let (w, written) = notes.words();
    if serial == 0 || written != serial {
        return;
    }
    let (charged, largest, all) = (u64::from(w[0]), u64::from(w[1]), u64::from(w[2]));
    HOISTED[0].fetch_max(largest, Relaxed);
    HOISTED[1].fetch_add(all, Relaxed);
    HOISTED[2].fetch_add(charged, Relaxed);
    HOISTED[3].fetch_add(1, Relaxed);
    if all > MANY || charged > MANY {
        HOISTED[4].fetch_add(1, Relaxed);
        if NAMED.fetch_add(1, Relaxed) < 8 {
            tracing::warn!(
                "a host list's clamp prelude asked for many: list {serial} (its hang mark), {all} mesh groups asked in all, the largest record {largest}, {charged} of its budget charged (of {}), compute x up to {}, {} compute records over 65,535",
                1u64 << 27,
                w[3],
                w[4]
            );
        }
    }
}

/// `VICTORY_HOIST_MIN_BURST` (4 by default; 1: every cut): a list is cut
/// for a dispatch's clamp only where the cut site's last prelude took at
/// least this many dispatch clamps. Run 561: of ~180 preludes a frame ~130
/// took 1-3 clamps and the 11 that took 32+ held ~70% of them; a cut costs
/// the submit thread more than 1-3 clamps save on the card.
fn min_burst() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_HOIST_MIN_BURST")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
    })
}

/// Cut sites (the pipeline of the dispatch that would cut): the dispatch
/// clamps the last prelude it made took, and the cuts passed over since.
static SITES: std::sync::Mutex<Option<std::collections::HashMap<usize, (u32, u32)>>> =
    std::sync::Mutex::new(None);

/// Whether a dispatch at cut site `site` is worth a cut: a site not seen
/// yet is cut once to be measured, one under [`min_burst`] is measured
/// again every 64th time (the title's work changes).
pub(crate) fn cut_pays(site: usize) -> bool {
    let min = min_burst();
    if min <= 1 {
        return true;
    }
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let map = sites.get_or_insert_with(Default::default);
    match map.get_mut(&site) {
        None => true,
        Some((last, _)) if *last >= min => true,
        Some((_, passed)) => {
            *passed += 1;
            *passed % 64 == 0
        }
    }
}

/// The host list `list` was cut at `site`.
pub(crate) fn cut_at(list: &HostList, site: usize) {
    lock(list).site = site;
}

fn burst(site: usize, clamps: u32) {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let map = sites.get_or_insert_with(Default::default);
    if map.len() > 4096 {
        map.clear();
    }
    let passed = map.get(&site).map_or(0, |e| e.1);
    map.insert(site, (clamps, passed));
}

/// Diagnostics: preludes closed by the dispatch clamps they took (0, 1,
/// 2-3, 4-7, 8-15, 16-31, 32+), then the clamps in all: the run lengths a
/// cut buys (a cut costs ~0.15 ms of CPU, a hoisted clamp saves ~6 us of
/// card, run 542).
#[cfg(feature = "diagnostics")]
static RUNS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The frame-rate line's text for the preludes' notes, its counts taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let runs = RUNS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "hoisted dispatch clamps per prelude, preludes per frame by clamps taken: none {:.1}, 1 {:.1}, 2-3 {:.1}, 4-7 {:.1}, 8-15 {:.1}, 16-31 {:.1}, 32+ {:.1}; {:.0} dispatch clamps hoisted per frame",
        runs[0],
        runs[1],
        runs[2],
        runs[3],
        runs[4],
        runs[5],
        runs[6],
        runs[7]
    );
    let [largest, all, charged, read, many] = HOISTED.each_ref().map(|c| c.swap(0, Relaxed));
    NAMED.store(0, Relaxed);
    format!(
        "indirect draws clamped in preludes (read back, diagnostics): the largest mesh group count asked for {largest}, {:.0} mesh groups asked and {:.0} budget charged per frame, {:.1} preludes read per frame, {many} of them over {MANY}",
        all as f64 / frames,
        charged as f64 / frames,
        read as f64 / frames,
    )
}

/// For the removal report: every prelude whose last words are its run's,
/// by serial (newest last), those over [`MANY`] or past 65,535 marked, the
/// newest 16 and every marked one.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let Ok(notes) = NOTES.try_lock() else {
        return "busy (their lock is held where the removal was found)".to_owned();
    };
    let mut rows: Vec<(u32, [u32; 5])> = Vec::new();
    let mut stale = 0;
    for n in notes.iter() {
        let serial = n.serial.load(Relaxed);
        if serial == 0 {
            continue;
        }
        let (w, written) = n.words();
        if written == serial {
            rows.push((serial, w));
        } else {
            stale += 1;
        }
    }
    rows.sort_by_key(|r| r.0);
    let marked = |w: &[u32; 5]| u64::from(w[2]) > MANY || u64::from(w[0]) > MANY || w[1] > 65_535;
    let mut text = format!(
        "{} preludes with their last run's words, {stale} closed and not finished (their words not written), {} asked for many",
        rows.len(),
        rows.iter().filter(|r| marked(&r.1)).count()
    );
    let newest = rows.len().saturating_sub(16);
    for (k, (serial, w)) in rows.iter().enumerate() {
        if k < newest && !marked(w) {
            continue;
        }
        text.push_str(&format!(
            "
  list {serial}: {} mesh groups asked, the largest record {}, {} of the budget charged, compute x up to {}, {} compute records over 65,535{}",
            w[2],
            w[1],
            w[0],
            w[3],
            w[4],
            if marked(w) { " <- many" } else { "" }
        ));
    }
    text
}

/// `VICTORY_HOIST_CLAMPS`: 2 (the default since gpu-passes run 149, card
/// busy 170 -> 72 ms a frame with small buffers on the card) hoists the
/// draw clamps and cuts a host list whose shaders wrote before its next
/// indirect draw; 1 hoists only while nothing in the host list wrote; 0
/// clamps every draw inline, as before.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_HOIST_CLAMPS").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    })
}

/// `VICTORY_HOIST_BATCH` (on by default; `=0` off): hoisted clamps go in
/// batches, and draws read their counts from the clamp (above). In-run A/Bs
/// 616 and 622 leaned better twice (wall -1.8 +-2.7, -1.3 +-1.6; ~45 batched
/// clamp dispatches a frame, GPU queued -1.3 in 616), no picture change.
///
/// Live-flippable (`crate::toggled!`), read per draw: a prelude may hold
/// batched rows and clamps recorded one by one side by side (dispatches
/// are always the latter), each draw reading the slot its own clamp
/// writes. Run 174/175 (base25) judged it on card time only (~1 ms); the
/// clamps recorded one by one also cost the recording threads (run 609:
/// `record_clamp_into` with its pipeline, root and dispatch calls ~7 ms a
/// frame summed), on the frame's narrow stretches in run 610.
fn batch() -> bool {
    crate::toggled!("VICTORY_HOIST_BATCH", on) && crate::indirect::batch_ready()
}

/// `VICTORY_HOIST_DISPATCH` (on by default since base30; `=0` off;
/// gpu-passes "fewer drains"): indirect dispatches' clamps are hoisted too,
/// with a list cut before the first after a write where the site's bursts
/// pay for it ([`cut_pays`]). A clamp just before its execution drains the
/// card's compute (trace 557: 763 x 15.4 us a frame in mission1); in the
/// prelude it does not. Run 565 (mission1, in-run A/B): GPU queued -13.4 ms
/// a frame, wall +0.1 +-1.2 ms. Read through `toggled!`, so an in-run A/B
/// can switch it.
pub(crate) fn dispatches() -> bool {
    on() && crate::toggled!("VICTORY_HOIST_DISPATCH", on)
}

/// Whether draw clamps are hoisted into the clamp prelude
/// (`VICTORY_HOIST_CLAMPS` 1 or 2, the default).
pub(crate) fn on() -> bool {
    mode() >= 1
}

/// A host list's clamp prelude: its allocator and list (made at its first
/// hoisted clamp), whether it is open for this recording, its argument
/// buffers, how many of them this recording uses and the bytes taken of
/// the last, and its budget word.
#[derive(Default)]
pub(crate) struct Hoist {
    made: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    open: bool,
    /// Closed with clamps in it: run before the host list.
    ready: bool,
    chunks: Vec<ID3D12Resource>,
    used: usize,
    at: u64,
    budget: Option<ID3D12Resource>,
    /// Shader writes to title buffers declared in the host list since its
    /// reset.
    written: bool,
    /// `VICTORY_HOIST_RANGES`: of those writes, the title ranges (start,
    /// end) known, and whether any write's range is not known.
    ranges: Vec<(u64, u64)>,
    unknown: bool,
    /// The open prelude's clamps bound their signature, pipeline and
    /// budget (`crate::once_per_list::clamp_bind`).
    bound: bool,
    /// Batches (`VICTORY_HOIST_BATCH`): the rows of this recording's
    /// clamps, each with its source, count and argument buffer
    /// addresses.
    rows: Vec<crate::indirect::BatchRow>,
    /// Where the budget's words are copied for the processor (diagnostics).
    #[cfg(feature = "diagnostics")]
    notes: Option<std::sync::Arc<Notes>>,
    /// A run of the prelude was submitted whose notes are not taken yet.
    #[cfg(feature = "diagnostics")]
    pending: bool,
    /// Diagnostics of dispatch clamps ([`note_dispatch`]): a shader write
    /// to title memory declared since the reset, and since the last
    /// indirect dispatch.
    #[cfg(feature = "diagnostics")]
    wrote: (bool, bool),
    /// Dispatch clamps this prelude took ([`RUNS`], [`cut_pays`]).
    dispatches: u32,
    /// The cut site that made this host list ([`cut_pays`]), 0 if none.
    site: usize,
}

/// What a host list keeps for its clamp prelude.
pub(crate) type State = Mutex<Hoist>;

fn lock(list: &HostList) -> std::sync::MutexGuard<'_, Hoist> {
    list.hoist().lock().unwrap_or_else(|e| e.into_inner())
}

/// The host list declared a shader write to title memory: draws recorded
/// from here on are clamped inline.
pub(crate) fn written(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    {
        lock(list).wrote = (true, true);
    }
    if on() {
        let mut h = lock(list);
        h.written = true;
        h.unknown = true;
    }
}

/// `VICTORY_HOIST_RANGES` (toggled!, on by default, `=0` off; run 869's
/// in-run A/B, house release: wall -2.7 +-0.6 ms, card queued -9.1): a draw's
/// clamp is hoisted after shader writes in its host list too, if none of
/// them can have written its records or count (title ranges). Without it,
/// any write ends the hoisting (run 753 on, after a2cf4dda0 declared the
/// writers a hoist cut's memo passes over: ~570 fewer dispatch clamps
/// hoisted a frame, house diag 759 -> 765; card queued +9.5 ms, 750 ->
/// 753).
pub(crate) fn ranges_on() -> bool {
    crate::toggled!("VICTORY_HOIST_RANGES", on)
}

/// Stage C0 (release too): indirect records by where their clamp ran,
/// draws then dispatches: hoisted to the prelude, a window's hit, gathered
/// in the prelude, in the list (a clamp between two waits); then hoist cuts.
static PLACES: [std::sync::atomic::AtomicU64; 9] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// An indirect record's clamp ran at `place` (0 hoisted, 1 window hit, 2
/// gathered, 3 in the list).
pub(crate) fn placed(dispatch: bool, place: usize) {
    PLACES[usize::from(dispatch) * 4 + place].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Stage C0: barriers made (host transitions, the clamps' UAV barriers),
/// the title's barrier calls, and the barriers they asked for.
static BARRIERS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn barrier_made(kind: usize) {
    BARRIERS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn barriers_asked(n: u32) {
    BARRIERS[3].fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
}

/// A hoist cut was made.
pub(crate) fn cut_made() {
    PLACES[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The frame line of [`PLACES`], its counts taken.
pub(crate) fn places_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let p = PLACES
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "indirect clamps by place per frame (VICTORY_HOIST_RANGES={}): draws hoisted {:.0}, window hits {:.0}, gathered {:.0}, in the list {:.0}; dispatches hoisted {:.0}, window hits {:.0}, gathered {:.0}, in the list {:.0}; hoist cuts {:.0}",
        u8::from(ranges_on()),
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        p[8]
    );
    let b = BARRIERS
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "barriers per frame: host transitions made {:.0}, clamp UAV barriers {:.0}; the title's barrier calls {:.0} asking {:.0}",
        b[0],
        b[1],
        b[2],
        b[3]
    );
}

/// Ranges a host list keeps; past them its writes count as unknown.
const RANGES_MOST: usize = 256;

/// The host list declared a shader write to title `[address, address +
/// len)`: [`written`], the range kept for [`hoists_reading`].
pub(crate) fn written_range(list: &HostList, address: u64, len: u64) {
    #[cfg(feature = "diagnostics")]
    {
        lock(list).wrote = (true, true);
    }
    if on() {
        let mut h = lock(list);
        h.written = true;
        if h.ranges.len() < RANGES_MOST {
            h.ranges.push((address, address.saturating_add(len)));
        } else {
            h.unknown = true;
        }
    }
}

/// Whether nothing the host list wrote can be in the title ranges `reads`
/// (start, end): with [`ranges_on`], no write of unknown range and none
/// overlapping; without, no write at all.
fn clear_of(h: &Hoist, reads: &[(u64, u64)]) -> bool {
    if !h.written {
        return true;
    }
    if h.unknown || !ranges_on() {
        return false;
    }
    !overlaps(&h.ranges, reads)
}

/// Whether any of `written` overlaps any of `reads` (half-open ranges; an
/// empty one overlaps nothing).
fn overlaps(written: &[(u64, u64)], reads: &[(u64, u64)]) -> bool {
    written
        .iter()
        .any(|&(a, b)| reads.iter().any(|&(c, d)| a < d && c < b))
}

#[cfg(test)]
mod range_tests {
    use super::overlaps;

    #[test]
    fn a_draw_hoists_past_writes_only_elsewhere() {
        let written = [(0x1000, 0x2000), (0x5000, 0x5010)];
        // Records after both, a count before: clear.
        assert!(!overlaps(&written, &[(0x2000, 0x2100), (0x0ff0, 0x0ff4)]));
        // Records inside the first write, or the count in the second.
        assert!(overlaps(&written, &[(0x1ff0, 0x2010), (0, 0)]));
        assert!(overlaps(&written, &[(0x9000, 0x9100), (0x500c, 0x5010)]));
        // No count: (0, 0) overlaps nothing.
        assert!(!overlaps(&[(0, 0x10)], &[(0x20, 0x30), (0, 0)]));
    }
}

/// Whether an indirect draw reading its records and count at the title
/// ranges `reads` has its clamp hoisted now ([`hoists`], by range with
/// `VICTORY_HOIST_RANGES`).
pub(crate) fn hoists_reading(list: &HostList, reads: &[(u64, u64)]) -> bool {
    on() && clear_of(&lock(list), reads)
}

/// Diagnostics, for hoisting dispatch clamps too (gpu-passes "fewer
/// drains"): an indirect dispatch recorded in `list` is counted as clamped
/// where a prelude could take it today (nothing written in the list yet),
/// as the first after a write (a list cut there would give a prelude its
/// own), or as following another with no write between (the same prelude
/// as the one before could take it).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch(list: &HostList) {
    use crate::copystat::{C, add};
    let mut h = lock(list);
    let (any, since) = h.wrote;
    add(
        if !any {
            C::DispatchClampFree
        } else if since {
            C::DispatchClampAfterWrite
        } else {
            C::DispatchClampFollows
        },
        1,
    );
    h.wrote.1 = false;
}

/// Whether a host list whose shaders wrote title memory is cut before its
/// next indirect draw, so that the draws after it are hoisted too
/// (`VICTORY_HOIST_CLAMPS=2`; `crate::list`).
pub(crate) fn cuts() -> bool {
    mode() == 2
}

/// Whether an indirect draw recorded now in `list` has its clamp hoisted
/// (the switch is on and nothing in `list` has written title buffers).
pub(crate) fn hoists(list: &HostList) -> bool {
    on() && !lock(list).written
}

/// The records of an indirect draw clamped in `list`'s clamp prelude, if
/// that can be done: the switch is on, nothing in `list` has written title
/// buffers yet, and the records fit a slot. The buffer and the offset the
/// draw reads its records at, as indirect arguments, and in batches the
/// offset in it of the draw's count, which the draw reads instead of the
/// title's count buffer.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    note: Option<(u64, u32)>,
    reads: &[(u64, u64)],
) -> Option<(ID3D12Resource, u64, Option<u64>)> {
    if !on() || records == 0 {
        return None;
    }
    // Dispatches (kind 2, or 3 split in parts: `crate::indirect_split`) are
    // clamped one by one: the batch clamp is the draws'.
    let dispatch = matches!(kind, 2 | 3);
    let batch = batch() && !dispatch;
    let word = batch && records <= 64;
    let bytes = if dispatch {
        crate::indirect::scratch_bytes(kind, stride, records).next_multiple_of(16)
    } else {
        u64::from(stride)
            .checked_mul(u64::from(records))?
            .next_multiple_of(16)
    } + if word { 16 } else { 0 };
    if bytes > CHUNK {
        return None;
    }
    let mut h = lock(list);
    if !clear_of(&h, reads) {
        return None;
    }
    let host = host()?;
    if !h.open {
        if h.made.is_none() {
            h.made = host.make_prelude();
        }
        if h.budget.is_none() {
            h.budget = host.uav_buffer(256);
            if let Some(b) = &h.budget {
                crate::host::name(b, || "hoisted clamps' budget".to_owned());
            }
        }
        let (Some((allocator, l)), Some(budget)) = (h.made.as_ref(), h.budget.as_ref()) else {
            return None;
        };
        let list2 = l.cast::<ID3D12GraphicsCommandList2>().ok()?;
        // SAFETY: the prelude is not executing: a host list's clamp
        // prelude is recorded only while the host list is, which is never
        // while a submission of it may run. The budget buffer is common
        // at the start of every recording.
        unsafe {
            allocator.Reset().ok()?;
            l.Reset(allocator, None).ok()?;
            let at = budget.GetGPUVirtualAddress();
            let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + offset,
                Value: 0,
            });
            // What lists submitted before wrote (the title's argument
            // passes) first.
            l.ResourceBarrier(&[
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                },
                transition(
                    budget,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            l.ResourceBarrier(&[transition(
                budget,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        h.open = true;
        h.bound = false;
        h.used = 0;
        h.at = 0;
        h.rows.clear();
    }
    // A slot: in the last buffer taken, or the next one (made if need be),
    // moved to unordered access.
    if h.used == 0 || h.at + bytes > CHUNK {
        if h.used == h.chunks.len() {
            let chunk = host.uav_buffer(CHUNK)?;
            crate::host::name(&chunk, || "hoisted indirect arguments".to_owned());
            h.chunks.push(chunk);
        }
        let (chunk, l) = (&h.chunks[h.used], &h.made.as_ref()?.1);
        // SAFETY: an open list; the buffer is common at the start of every
        // recording (the host list moves it back when it closes).
        unsafe {
            l.ResourceBarrier(&[transition(
                chunk,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )])
        };
        h.used += 1;
        h.at = 0;
    }
    let chunk = h.chunks[h.used - 1].clone();
    let at = h.at;
    if batch {
        // SAFETY: a live buffer.
        let dst_gpu = unsafe { chunk.GetGPUVirtualAddress() };
        let (rows, src_gpu, count_gpu) =
            crate::indirect::batch_rows(at as u32, src, count, (kind, stride, records), word)?;
        h.rows
            .extend(rows.into_iter().map(|r| ((src_gpu, count_gpu, dst_gpu), r)));
        h.at += bytes;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::IndirectHoisted, 1);
        let counted = word.then(|| crate::indirect::count_word_at(at as u32, stride, records));
        return Some((chunk, at, counted));
    }
    // SAFETY: live buffers.
    let (dst_gpu, budget) = unsafe {
        (
            chunk.GetGPUVirtualAddress() + at,
            h.budget.as_ref()?.GetGPUVirtualAddress(),
        )
    };
    let l = h.made.as_ref()?.1.clone();
    let mut bound = h.bound;
    let recorded = crate::indirect::record_clamp_into(
        &l,
        dst_gpu,
        budget,
        src,
        count,
        (kind, stride, records),
        note,
        &mut bound,
    );
    h.bound = bound;
    if !recorded {
        return None;
    }
    h.at += bytes;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectHoisted, 1);
    if dispatch {
        h.dispatches += 1;
    }
    Some((chunk, at, None))
}

/// The batches of an open clamp prelude `l`, when its host list closes
/// (`crate::indirect::record_batches`), the table in upload memory the
/// host list keeps until its reset. False if the table could not be had or
/// the clamp not recorded: the draws would read arguments nobody wrote.
fn record_batches(list: &HostList, h: &mut Hoist, l: &ID3D12GraphicsCommandList) -> bool {
    if h.rows.is_empty() {
        return true;
    }
    let (Some(table), Some(budget)) = (list.scratch(h.rows.len() as u64 * 32), h.budget.as_ref())
    else {
        return false;
    };
    // SAFETY: a live buffer.
    let budget = unsafe { budget.GetGPUVirtualAddress() };
    let Some(_dispatches) = crate::indirect::record_batches(l, &mut h.rows, table, budget) else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::IndirectHoistBatches,
        u64::from(_dispatches),
    );
    true
}

/// Before `list` closes: its clamp prelude, if open, makes the arguments
/// readable and closes; `list` itself moves them back to common at its end
/// (recorded here, in `list`, which is still open).
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    let mut h = lock(list);
    // The cut site's run: what its next cut is worth.
    let site = std::mem::take(&mut h.site);
    if site != 0 {
        burst(site, if h.open { h.dispatches } else { 0 });
    }
    if !h.open {
        return;
    }
    h.open = false;
    let _n = std::mem::take(&mut h.dispatches);
    #[cfg(feature = "diagnostics")]
    {
        let n = _n;
        let bucket = match n {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            8..=15 => 4,
            16..=31 => 5,
            _ => 6,
        };
        RUNS[bucket].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        RUNS[7].fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
    }
    let Some(l) = h.made.as_ref().map(|(_, l)| l.clone()) else {
        return;
    };
    if !record_batches(list, &mut h, &l) {
        crate::host::fail(format_args!(
            "a host list's batched clamps were not recorded"
        ));
    }
    h.rows.clear();
    let used = &h.chunks[..h.used];
    let readable: Vec<_> = used
        .iter()
        .map(|c| {
            transition(
                c,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )
        })
        .chain(h.budget.iter().map(|b| {
            transition(
                b,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
        }))
        .collect();
    let back: Vec<_> = used
        .iter()
        .map(|c| {
            transition(
                c,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COMMON,
            )
        })
        .collect();
    // SAFETY: both lists open; the buffers are the list's own.
    unsafe {
        l.ResourceBarrier(&readable);
        if !back.is_empty() {
            list.list.ResourceBarrier(&back);
        }
    }
    // The budget's words, for the processor, and the list's mark serial
    // after them once they are copied (diagnostics).
    #[cfg(feature = "diagnostics")]
    {
        if h.notes.is_none() {
            h.notes = Notes::new().map(std::sync::Arc::new);
            if let Some(n) = &h.notes {
                NOTES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(n.clone());
            }
        }
        let serial = list.mark.load(std::sync::atomic::Ordering::Relaxed) as u32;
        if let (Some(n), Some(budget), Ok(list2)) = (
            h.notes.clone(),
            h.budget.clone(),
            l.cast::<ID3D12GraphicsCommandList2>(),
        ) && serial != 0
            && serial != u32::MAX
        {
            n.serial.store(serial, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: an open list; the budget is common (promoted to a
            // copy source), the notes buffer ours (promoted to a copy
            // destination); the serial is written once the copy is done.
            unsafe {
                l.CopyBufferRegion(&n.buffer, 0, &budget, 0, 20);
                let at = n.buffer.GetGPUVirtualAddress() + 32;
                let parameter = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                    Dest: at,
                    Value: serial,
                };
                let mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
                list2.WriteBufferImmediate(1, &raw const parameter, Some(&raw const mode));
            }
            h.pending = true;
        }
    }
    // SAFETY: an open list.
    let closed = unsafe { l.Close() };
    match closed {
        Ok(()) => h.ready = true,
        Err(e) => crate::host::fail(format_args!(
            "a host list's clamp prelude did not close ({e})"
        )),
    }
}

/// At submission: the clamp prelude to run right before `list`, if this
/// recording has one.
pub(crate) fn prelude(list: &HostList) -> Option<ID3D12CommandList> {
    let h = lock(list);
    if !h.ready {
        return None;
    }
    h.made.as_ref()?.1.cast().ok()
}

/// The host list was reset: a new recording starts with no clamp prelude
/// and nothing written.
pub(crate) fn reset(list: &HostList) {
    let mut h = lock(list);
    // The last run is done: its notes are final.
    #[cfg(feature = "diagnostics")]
    if std::mem::take(&mut h.pending)
        && let Some(n) = &h.notes
    {
        take(n);
    }
    h.open = false;
    h.ready = false;
    h.used = 0;
    h.at = 0;
    h.written = false;
    h.ranges.clear();
    h.unknown = false;
    h.rows.clear();
    #[cfg(feature = "diagnostics")]
    {
        h.wrote = (false, false);
    }
}
