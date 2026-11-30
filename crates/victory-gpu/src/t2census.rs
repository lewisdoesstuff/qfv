//! T2's census (reaudit, main 11-30; `review-progress-2026-11-30.md` §7.2,
//! "fill at the write from the table hooks"): the facts T2 needs before it
//! is built, counted in a run. `VICTORY_T2_CENSUS=1` (launch time, off;
//! diagnostics builds only). Counters only: nothing is changed.
//!
//! 1. **Table bases and the 1M cap.** Every descriptor a draw's or
//!    dispatch's pipeline reads through a table (`State::tables`), by its
//!    title slot: the slots bound in a window, their highest index, how many
//!    lie at or past 1,000,000 (NVIDIA's shader-visible cap), the distinct
//!    table bases, and the slots ever bound.
//! 2. **Kinds.** The record at each such slot against what the pipeline
//!    declares there (constant, buffer or texture SRV, buffer or texture
//!    UAV, sampler): matching, empty (zeros), raw (no tag of ours), stale (a
//!    tag whose view is gone) and mismatched by pair. The ring is never
//!    cleared, so a slot the title did not write this lap holds last lap's
//!    view of whatever kind (run 384's hang read through such a view).
//! 3. **Writers.** A slot whose record changed since it was last bound, by
//!    who wrote it in between: a table hook (`crate::classhooks`: the
//!    fillers, the 128-byte copy, the memcpy copier), our create calls, our
//!    `CopyDescriptors`, or none of those (tagged: copied as bytes by a writer
//!    with no hook; raw: the title's own 16-byte descriptors).
//! 4. **Descriptors the card writes.** Shader writes declared over the
//!    shader-visible heaps' memory, and title buffer copies into it.

#![cfg(all(windows, feature = "diagnostics"))]

use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};

use victory_shader::native::ResourceType;

/// Whether the census runs (`VICTORY_T2_CENSUS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_T2_CENSUS").is_some_and(|v| v == "1"))
}

/// Who wrote a slot since it was last bound (bits).
pub(crate) const HOOK: u8 = 1;
pub(crate) const CREATE: u8 = 2;
pub(crate) const COPY: u8 = 4;

/// NVIDIA's cap on shader-visible view descriptors.
const CAP: u32 = 1_000_000;

struct PerHeap {
    start: u64,
    step: u64,
    count: u32,
    /// Per slot: a hash of the record when last bound (0: never).
    last: Box<[AtomicU64]>,
    /// Per slot: writers seen since it was last bound.
    noted: Box<[AtomicU8]>,
    /// Per slot: the frame it was last bound in (0: never).
    bound: Box<[AtomicU32]>,
}

static HEAPS: RwLock<Vec<&'static PerHeap>> = RwLock::new(Vec::new());

/// The census's arrays for the view heap holding `handle`, and the slot.
fn slot(handle: u64) -> Option<(&'static PerHeap, u32)> {
    {
        let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for h in heaps.iter() {
            if handle >= h.start && handle < h.start + h.step * u64::from(h.count) {
                return Some((h, ((handle - h.start) / h.step) as u32));
            }
        }
    }
    let (heap, index) = crate::descriptor::shader_slot(handle)?;
    if heap.samplers() {
        return None;
    }
    let count = heap.count();
    let start = heap.handle(0)?;
    let step = heap.handle(1).map_or(32, |h| h - start);
    let mut heaps = HEAPS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = heaps.iter().find(|h| h.start == start) {
        return Some((h, index));
    }
    let n = count as usize;
    let h: &'static PerHeap = Box::leak(Box::new(PerHeap {
        start,
        step,
        count,
        last: (0..n).map(|_| AtomicU64::new(0)).collect(),
        noted: (0..n).map(|_| AtomicU8::new(0)).collect(),
        bound: (0..n).map(|_| AtomicU32::new(0)).collect(),
    }));
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        "T2 census: a shader-visible view heap is counted (VICTORY_T2_CENSUS)"
    );
    heaps.push(h);
    Some((h, index))
}

/// `n` slots from `handle` were written by `who`.
pub(crate) fn noted(handle: u64, n: usize, who: u8) {
    if !on() {
        return;
    }
    let Some((h, first)) = slot(handle) else {
        return;
    };
    for i in first as usize..(first as usize + n).min(h.count as usize) {
        h.noted[i].fetch_or(who, Relaxed);
    }
}

/// What a record or a declaration is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Cbv,
    SrvBuffer,
    SrvTexture,
    UavBuffer,
    UavTexture,
    Sampler,
    Other,
}

const KIND_NAMES: [&str; 7] = [
    "cbv", "srv-buf", "srv-tex", "uav-buf", "uav-tex", "sampler", "other",
];

fn kind_index(k: Kind) -> usize {
    k as usize
}

fn declared(kind: ResourceType, dwords: u8) -> Kind {
    match kind {
        ResourceType::Cbv => Kind::Cbv,
        ResourceType::Sampler => Kind::Sampler,
        ResourceType::Srv if dwords >= 8 => Kind::SrvTexture,
        ResourceType::Srv => Kind::SrvBuffer,
        ResourceType::Uav if dwords >= 8 => Kind::UavTexture,
        ResourceType::Uav => Kind::UavBuffer,
        ResourceType::Other(_) => Kind::Other,
    }
}

fn recorded(view: &crate::descriptor::View) -> Kind {
    use crate::descriptor::View;
    let texture = crate::descriptor::host::is_texture_view(view);
    match view {
        View::Constant(..) => Kind::Cbv,
        View::Shader(..) => {
            if texture {
                Kind::SrvTexture
            } else {
                Kind::SrvBuffer
            }
        }
        View::Unordered(..) => {
            if texture {
                Kind::UavTexture
            } else {
                Kind::UavBuffer
            }
        }
        View::Placed(uav, ..) => match (uav, texture) {
            (true, true) => Kind::UavTexture,
            (true, false) => Kind::UavBuffer,
            (false, true) => Kind::SrvTexture,
            (false, false) => Kind::SrvBuffer,
        },
        View::Sampler(_) | View::ConsoleSampler(_) => Kind::Sampler,
    }
}

/// Counters since the last line.
/// 0 declared slots looked at, 1 slots bound first time this frame, 2 of
/// them at or past the cap, 3 table bases (distinct per frame, approx.),
/// 4 matching, 5 empty, 6 raw, 7 stale, 8 mismatched, 9 changed since last
/// bound, 10 by a hook, 11 by a create call, 12 by our copy, 13 by none
/// (tagged), 14 by none (raw), 15 first bind (no earlier record), 16
/// highest slot bound (max), 17 shader writes over a heap, 18 their bytes,
/// 19 title copies into a heap, 20 their bytes, 21 slots outside any
/// counted heap, 22 mismatched and written since last bound, 23 mismatched
/// and unwritten, 24 the unwritten ones' frames since last bound (sum).
static C: [AtomicU64; 25] = [const { AtomicU64::new(0) }; 25];
/// Mismatches by (declared, recorded).
static PAIRS: [[AtomicU64; 7]; 7] = [const { [const { AtomicU64::new(0) }; 7] }; 7];

fn hash(r: &[u32; 8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in r {
        h = (h ^ u64::from(*w)).wrapping_mul(0x0100_0000_01b3);
    }
    h | 1
}

/// A pipeline reads the descriptor at `handle` (declared `kind`, `dwords`
/// wide) through the table based at `base`.
pub(crate) fn bound(base: u64, handle: u64, kind: ResourceType, dwords: u8) {
    if !on() {
        return;
    }
    C[0].fetch_add(1, Relaxed);
    let Some((h, i)) = slot(handle) else {
        C[21].fetch_add(1, Relaxed);
        return;
    };
    let frame = (crate::queue::frames_presented() as u32).max(1);
    let i = i as usize;
    let before = h.bound[i].swap(frame, Relaxed);
    if before != frame {
        C[1].fetch_add(1, Relaxed);
        if i as u32 >= CAP {
            C[2].fetch_add(1, Relaxed);
        }
        C[16].fetch_max(i as u64, Relaxed);
    }
    if handle == base {
        C[3].fetch_add(1, Relaxed);
    }
    // SAFETY: a slot of a live shader-visible heap (title memory, 32 bytes).
    let r = unsafe { (handle as *const [u32; 8]).read_unaligned() };
    // Writers since the slot was last bound (read before the kind check so
    // a mismatch can say whether the title wrote the slot this lap).
    let who = h.noted[i].swap(0, Relaxed);
    // Kind.
    let want = declared(kind, dwords);
    if r == [0; 8] {
        C[5].fetch_add(1, Relaxed);
    } else if r[0] != crate::descriptor::VIEW_TAG {
        C[6].fetch_add(1, Relaxed);
    } else {
        match crate::descriptor::view(handle) {
            None => {
                C[7].fetch_add(1, Relaxed);
            }
            Some(v) => {
                let got = recorded(&v);
                if got == want {
                    C[4].fetch_add(1, Relaxed);
                } else {
                    C[8].fetch_add(1, Relaxed);
                    PAIRS[kind_index(want)][kind_index(got)].fetch_add(1, Relaxed);
                    // Written since last bound (the title put that kind
                    // there) or not (last lap's view, run 384's case);
                    // for the unwritten, frames since the slot was last
                    // bound (0 when bound earlier this frame).
                    if who != 0 {
                        C[22].fetch_add(1, Relaxed);
                    } else {
                        C[23].fetch_add(1, Relaxed);
                        if before != 0 {
                            C[24].fetch_add(u64::from(frame.saturating_sub(before)), Relaxed);
                        }
                    }
                }
            }
        }
    }
    // Writers.
    let now = hash(&r);
    let was = h.last[i].swap(now, Relaxed);
    if was == 0 {
        C[15].fetch_add(1, Relaxed);
    } else if was != now {
        C[9].fetch_add(1, Relaxed);
        if who & HOOK != 0 {
            C[10].fetch_add(1, Relaxed);
        } else if who & CREATE != 0 {
            C[11].fetch_add(1, Relaxed);
        } else if who & COPY != 0 {
            C[12].fetch_add(1, Relaxed);
        } else if r[0] == crate::descriptor::VIEW_TAG {
            C[13].fetch_add(1, Relaxed);
        } else {
            C[14].fetch_add(1, Relaxed);
        }
    }
    line();
}

/// Whether `[at, at + len)` touches a shader-visible heap's memory.
fn in_heap(at: usize, len: usize) -> bool {
    crate::descriptor::shader_heap_ranges()
        .iter()
        .any(|&(s, n)| at < s + n && s < at + len)
}

/// Shaders are declared to write `[at, at + len)` of title memory.
pub(crate) fn shader_write(at: usize, len: usize) {
    if on() && in_heap(at, len) {
        C[17].fetch_add(1, Relaxed);
        C[18].fetch_add(len as u64, Relaxed);
    }
}

/// A title buffer copy (at submission) writes `[at, at + len)`.
pub(crate) fn title_copy(at: usize, len: usize) {
    if on() && in_heap(at, len) {
        C[19].fetch_add(1, Relaxed);
        C[20].fetch_add(len as u64, Relaxed);
    }
}

static LINE_AT: std::sync::Mutex<Option<(std::time::Instant, u64)>> = std::sync::Mutex::new(None);

fn line() {
    let now = std::time::Instant::now();
    let frames = crate::queue::frames_presented();
    let n = {
        let Ok(mut at) = LINE_AT.try_lock() else {
            return;
        };
        let (then, f0) = *at.get_or_insert((now, frames));
        if now.duration_since(then).as_secs_f64() < 2.0 {
            return;
        }
        *at = Some((now, frames));
        frames.saturating_sub(f0).max(1) as f64
    };
    let v: Vec<u64> = C.iter().map(|a| a.swap(0, Relaxed)).collect();
    let per = |i: usize| v[i] as f64 / n;
    // Ever bound, and the highest slot ever, over every counted heap.
    let (mut ever, mut top) = (0u64, 0usize);
    for h in HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter() {
        for (i, b) in h.bound.iter().enumerate() {
            if b.load(Relaxed) != 0 {
                ever += 1;
                top = top.max(i);
            }
        }
    }
    let mut pairs = Vec::new();
    for (d, row) in PAIRS.iter().enumerate() {
        for (g, c) in row.iter().enumerate() {
            let c = c.swap(0, Relaxed);
            if c > 0 {
                pairs.push(format!(
                    "{}<-{} {:.1}",
                    KIND_NAMES[d],
                    KIND_NAMES[g],
                    c as f64 / n
                ));
            }
        }
    }
    tracing::info!(
        "T2 census per frame (VICTORY_T2_CENSUS): {:.0} table descriptors read; slots bound {:.0} ({:.0} at or past 1M; highest this window {}), table bases ~{:.0}; ever bound {} slots, highest {}; kinds: {:.0} match, {:.1} empty, {:.1} raw, {:.1} stale, {:.1} mismatched [{}] (written since last bound {:.1}, unwritten {:.1}, unwritten's mean frames since last bound {:.1}); changed since last bound {:.0}: hook {:.0}, create {:.0}, our copy {:.0}, none-tagged {:.1}, none-raw {:.1} (first binds {:.0}); card-written heap: shader writes {:.1} ({:.0} B), title copies {:.1} ({:.0} B); outside counted heaps {:.1}",
        per(0),
        per(1),
        per(2),
        v[16],
        per(3),
        ever,
        top,
        per(4),
        per(5),
        per(6),
        per(7),
        per(8),
        pairs.join(", "),
        per(22),
        per(23),
        v[24] as f64 / (v[23].max(1) as f64),
        per(9),
        per(10),
        per(11),
        per(12),
        per(13),
        per(14),
        per(15),
        per(17),
        per(18),
        per(19),
        per(20),
        per(21),
    );
}

/// Whether the heap-reader counts are on (`VICTORY_T2_READERS=1`, or with
/// the census; diagnostics builds, read once): cheap, a few loads a bound
/// shader stage, so they can ride on a run that must keep its timing.
pub(crate) fn readers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() || std::env::var_os("VICTORY_T2_READERS").is_some_and(|v| v != "0"))
}

static READERS_AT: std::sync::Mutex<Option<(std::time::Instant, u64)>> =
    std::sync::Mutex::new(None);

fn readers_line() {
    let now = std::time::Instant::now();
    let frames = crate::queue::frames_presented();
    let n = {
        let Ok(mut at) = READERS_AT.try_lock() else {
            return;
        };
        let (then, f0) = *at.get_or_insert((now, frames));
        if now.duration_since(then).as_secs_f64() < 2.0 {
            return;
        }
        *at = Some((now, frames));
        frames.saturating_sub(f0).max(1) as f64
    };
    let h: Vec<u64> = H.iter().map(|a| a.swap(0, Relaxed)).collect();
    let hp = |i: usize| h[i] as f64 / n;
    let pipelines = {
        let mut seen = HEAP_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
        let k = seen.len();
        seen.clear();
        k
    };
    tracing::info!(
        "T2 heap readers per frame (VICTORY_T2_READERS): {:.0} shader stages bound; {:.1} read the view heap at a computed index ({} pipelines this window), {:.1} pick buffers by a computed index (strides); tables read at their title slots {:.0} ({:.0} slots, largest {}), made afresh {:.0} ({:.0} slots, largest {})",
        hp(0),
        hp(1),
        pipelines,
        hp(2),
        hp(3),
        hp(4),
        LARGEST[0].swap(0, Relaxed),
        hp(5),
        hp(6),
        LARGEST[1].swap(0, Relaxed),
    );
    // The buffer-by-index sizing: which shaders, and the memory the heaps'
    // buffer slots reach.
    let taken = STRIDES.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some((shaders, pipelines)) = taken {
        let mut by: Vec<(&String, &(u64, bool))> = shaders.iter().collect();
        by.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        let storing = shaders.values().filter(|v| v.1).count();
        let top: Vec<String> = by
            .iter()
            .take(24)
            .map(|(h, (k, st))| {
                format!(
                    "{}{} {:.1}",
                    &h[..h.len().min(12)],
                    if *st { " (stores)" } else { "" },
                    *k as f64 / n
                )
            })
            .collect();
        let c = crate::descriptor::buffer_slots_classes();
        tracing::info!(
            "T2 buffers by computed index (VICTORY_T2_READERS): {} shaders ({} of them store) in {} pipelines this window; stages a frame by shader: {}; the heaps' buffer slots by their memory's host copy: in place {}, C4-table card copy {}, card copy {}, copy in the PC's memory {}, none found {}, not made {}",
            shaders.len(),
            storing,
            pipelines.len(),
            top.join(", "),
            c[0],
            c[2],
            c[4],
            c[6],
            c[8],
            c[10]
        );
    }
}

/// T2 step 1's question (cpath/t2-design-2026-11-30.md, revision): what
/// reads the host's 1:1 copy of the title heap outside the tables a draw
/// names. Per bound shader stage: whether it reads the view heap at an
/// index it computes (an SM 6.6 heap root) and whether it picks buffers so
/// (the strides root view); per table: read at its title slots or made
/// afresh, and its length in slots (what moving it to dynamic slots costs).
static H: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static LARGEST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HEAP_PIPELINES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// The buffer-by-index sizing (gpu/buffer-index-sizing-2026-11-30.md): per
/// translated shader that picks buffers by a computed index (strides), by
/// its hash, the stages bound this window and whether it stores (to memory
/// or through unordered views); and the pipelines they were bound in.
type Strides = (
    std::collections::HashMap<String, (u64, bool)>,
    std::collections::HashSet<usize>,
);
static STRIDES: std::sync::Mutex<Option<Strides>> = std::sync::Mutex::new(None);

/// A shader stage bound for a draw or dispatch (pipeline `pipeline`); with
/// strides, its shader's hash and whether it stores.
pub(crate) fn stage(heap_reads: bool, strides: bool, pipeline: usize, shader: &str, stores: bool) {
    H[0].fetch_add(1, Relaxed);
    if heap_reads {
        H[1].fetch_add(1, Relaxed);
        let mut seen = HEAP_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&pipeline) && seen.len() < 4096 {
            seen.push(pipeline);
        }
    }
    if strides {
        H[2].fetch_add(1, Relaxed);
        let mut s = STRIDES.lock().unwrap_or_else(|e| e.into_inner());
        let (shaders, pipelines) = s.get_or_insert_with(Default::default);
        shaders.entry(shader.to_string()).or_insert((0, stores)).0 += 1;
        if pipelines.len() < 1 << 16 {
            pipelines.insert(pipeline);
        }
    }
    readers_line();
}

/// A table bound at its title slots (`fresh` false) or made afresh, `n`
/// slots long.
pub(crate) fn table_bind(fresh: bool, n: u32) {
    let i = if fresh { 5 } else { 3 };
    H[i].fetch_add(1, Relaxed);
    H[i + 1].fetch_add(u64::from(n), Relaxed);
    LARGEST[usize::from(fresh)].fetch_max(u64::from(n), Relaxed);
}
