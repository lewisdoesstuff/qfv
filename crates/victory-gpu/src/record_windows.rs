//! Stage 2a's windows (`VICTORY_RECORD_BUFFERS=1`,
//! `victory_shader::emit::record_buffers_on`; cpath/stage2a-design.md): the
//! translated shaders read a table's buffers by the title address their
//! record holds, through raw views of title memory picked by that address:
//!
//! - [`RECORD_WINDOWS_TABLE`] windows over the C4 table (`crate::c4table`,
//!   title address `a` = byte `a mod 2^32` of part `a >> 32`), one every
//!   2^[`RECORD_WINDOW_STEP_LOG2`] bytes, each [`RECORD_WINDOW_BYTES`] long
//!   but a part's last two (`record_window_bytes`), so a view of at most
//!   2^28 - 64 bytes lies whole in the window it starts in;
//! - as many over VICTORY_VRAM_HOME's arena (its own buffer, title address
//!   minus the arena's = buffer byte): home memory is not in the table;
//! - the ring's (`VICTORY_RING_HOME`, reaudit's S1), when it exists.
//!
//! Each shader-visible view heap gets the run once, in dynamic slots it
//! keeps for its life (as `crate::memory`'s copies), and eight dwords of its
//! strides buffer: at `RECORD_WINDOWS_AT` the table's and the home arena's
//! first slots and the arena's first and end 64 KiB pages; 32 bytes before
//! it the ring's first slot and pages and the first dynamic slot (a table
//! at or past it is no title table). A record the windows do not serve
//! ([`windowed`]: the same rules as the shaders') is read at its slot,
//! which the host then makes. Without the table (or the arena) those
//! windows are views of nothing: reads give 0.

use victory_shader::emit::{
    RECORD_WINDOW_BYTES, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT, RECORD_WINDOWS_PER_PART,
    RECORD_WINDOWS_TABLE, record_window_bytes,
};

use crate::descriptor::host::HostHeap;

/// Whether shaders read table buffers by record (the translation's switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::record_buffers_on()
}

/// The windows over `len` bytes of a buffer: their count.
fn windows(len: u64) -> u32 {
    len.div_ceil(1 << RECORD_WINDOW_STEP_LOG2) as u32
}

/// `heap`'s eight window dwords, its windows made the first time.
pub(crate) fn ready(heap: &HostHeap) -> [u32; 8] {
    let cfg = *heap.record_windows.get_or_init(|| make(heap));
    // An arena placed after the windows were made has none: its buffers
    // fall to the table's rules (not held: at their slots). Not rebuilt (a
    // view the card may be reading would change under it); said once.
    if crate::vram_home::arenas_generation() != GENERATION_MADE.load(Relaxed)
        && !MOVED_SAID.swap(true, Relaxed)
    {
        tracing::warn!(
            "VICTORY_RECORD_BUFFERS: a home arena was placed after a view heap's windows were made; its buffers are read at their slots"
        );
    }
    cfg
}

/// The arenas' generation (`crate::vram_home::arenas_generation`) when
/// windows were last made, and whether a later one was said.
static GENERATION_MADE: AtomicU64 = AtomicU64::new(0);
static MOVED_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// S1's ring arena (`VICTORY_RING_HOME`): its buffer, title address and
/// bytes, if placed where records' 40-bit addresses reach.
fn ring_arena() -> Option<(ID3D12Resource, usize, usize)> {
    crate::vram_home::arenas_for_windows()
        .into_iter()
        .find(|a| a.3 == crate::vram_home::Kind::Ring && a.1 + a.2 <= 1 << 40)
        .map(|(buffer, at, len, _)| (buffer, at, len))
}

/// How shaders read the buffer view whose record at title slot `slot` of
/// `heap` is `words`: through a window, or at its slot (which the host must
/// then make), and why. A table window needs the view's first and last
/// pages held in the C4 table ([`held`]).
pub(crate) fn route(heap: &HostHeap, words: [u32; 8], slot: u32) -> RecordRoute {
    victory_shader::emit::record_buffer_route(words, slot, ready(heap), &held)
}

/// [`route`] for a record of title heap `title`, as the card will decide
/// it: the card reads the records from the heap's image on the card
/// (`Heap::records_gpu`, R1's push); without one it reads the stand-in of
/// zeros (`entries::records_standin`), finds no record and reads the slot,
/// so the walk routes it to its slot too, which it then makes (runs 798 to
/// 841 had no image: the card never read through a window, and read
/// slots the walk had not made: 820's missing head).
pub(crate) fn route_on_card(
    title: &crate::descriptor::Heap,
    heap: &HostHeap,
    words: [u32; 8],
    slot: u32,
) -> RecordRoute {
    let r = route(heap, words, slot);
    // (Tests: `draw::State::heap_records` copies a heap without an image.)
    if matches!(r, RecordRoute::Window { .. }) && title.records_gpu().is_none() && !cfg!(test) {
        WALK[W_NO_IMAGE].fetch_add(1, Relaxed);
        return RecordRoute::NoWindow;
    }
    r
}

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use victory_shader::emit::RecordRoute;

/// The held-pages bitmap (main, after run 798): a bit per 64 KiB title page
/// of the C4 table's 2^37 bytes, set while C4-3 (or S3.1) maps the page in
/// the table, the way the table will be at the next flush (the bits change
/// when C4-3 queues a change). The flush stages the changed dwords to the
/// card's copy (`crate::c4push::stage`), copied ahead of the submission,
/// after the table's own changes. Shaders read it before a table window: a
/// view whose first or last page the table does not hold (a copy C4-3 kept
/// off the table, memory with no copy on the card) is read at its slot,
/// which the walk then makes, not as the table's null tiles.
const HELD_DWORDS: usize = 1 << (37 - 16 - 5);

struct Held {
    bits: Vec<u32>,
    /// Dwords changed since the last flush: first, end.
    dirty: Option<(usize, usize)>,
}

static HELD: Mutex<Option<Held>> = Mutex::new(None);

/// The card's copy of the bitmap (zeros at first: nothing held).
struct HeldBuffer(ID3D12Resource);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for HeldBuffer {}
// SAFETY: as above.
unsafe impl Sync for HeldBuffer {}
static HELD_BUFFER: std::sync::OnceLock<Option<HeldBuffer>> = std::sync::OnceLock::new();

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

fn held_buffer() -> Option<&'static ID3D12Resource> {
    HELD_BUFFER
        .get_or_init(|| {
            let host = crate::host::host()?;
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer the card reads.
            let ok = unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: (HELD_DWORDS * 4) as u64,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
            };
            if let Err(e) = ok {
                tracing::warn!(%e, "VICTORY_RECORD_BUFFERS: no held-pages bitmap; table buffers are read at their slots");
            }
            made.map(HeldBuffer)
        })
        .as_ref()
        .map(|b| &b.0)
}

/// C4-3 queued title tiles `[first, first + n)` to map (`mapped`) or to
/// null in the table.
pub(crate) fn held_change(first: u32, n: u32, mapped: bool) {
    if !on() {
        return;
    }
    let end = (u64::from(first) + u64::from(n)).min((HELD_DWORDS * 32) as u64) as u32;
    if first >= end {
        return;
    }
    let mut g = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let h = g.get_or_insert_with(|| Held {
        bits: vec![0; HELD_DWORDS],
        dirty: None,
    });
    for t in first..end {
        let (w, b) = ((t >> 5) as usize, t & 31);
        if mapped {
            h.bits[w] |= 1 << b;
        } else {
            h.bits[w] &= !(1 << b);
        }
    }
    let (lo, hi) = ((first >> 5) as usize, ((end - 1) >> 5) as usize + 1);
    h.dirty = Some(h.dirty.map_or((lo, hi), |(a, z)| (a.min(lo), z.max(hi))));
    WALK[W_HELD_CHANGES].fetch_add(u64::from(end - first), Relaxed);
}

/// `VICTORY_RECORD_BUFFERS_TABLE=0` (on by default; main, after run 820):
/// no windows over the C4 table and nothing held (the shader's bitmap view
/// is null), so its buffers are read at their slots. Read once: the host's
/// rule and the windows made must agree for the run.
fn table_windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECORD_BUFFERS_TABLE").is_none_or(|v| v != "0"))
}

/// Whether the table holds title pages `first` and `last` (the bitmap as
/// the next flush leaves it).
pub(crate) fn held(first: u32, last: u32) -> bool {
    if !table_windows() {
        return false;
    }
    let g = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(h) = g.as_ref() else {
        return false;
    };
    let bit = |p: u32| {
        h.bits
            .get((p >> 5) as usize)
            .is_some_and(|w| w >> (p & 31) & 1 != 0)
    };
    bit(first) && bit(last)
}

/// victory-submit, after C4-3's flush and before R1's push (which copies
/// what this stages): the bitmap's changed dwords go to the card's copy.
pub(crate) fn held_flush(device: &ID3D12Device) {
    if !on() {
        return;
    }
    let Some(buffer) = held_buffer() else {
        return;
    };
    let mut g = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(h) = g.as_mut() else {
        return;
    };
    let Some((lo, hi)) = h.dirty.take() else {
        return;
    };
    let src = h.bits[lo..hi].as_ptr() as usize;
    let len = (hi - lo) * 4;
    if crate::c4push::stage(device, buffer, (lo * 4) as u64, src, len) {
        WALK[W_HELD_BYTES].fetch_add(len as u64, Relaxed);
    } else {
        // Not staged: again at the next flush.
        h.dirty = Some((lo, hi));
        tracing::warn!("VICTORY_RECORD_BUFFERS: the held-pages bitmap could not be staged");
    }
}

/// The slim walk's records since the last line, by [`WALK`]'s places.
static WALK: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
const W_TABLE: usize = 0;
const W_TABLE_PAST: usize = 1;
const W_ARENA: usize = 2;
const W_CHECK: usize = 3;
const W_NO_WINDOW: usize = 4;
const W_NOT_WHOLE: usize = 5;
const W_NOT_HELD: usize = 6;
const W_DYNAMIC: usize = 7;
const W_MADE: usize = 8;
const W_FILLED: usize = 9;
const W_PAST_CAP: usize = 10;
const W_HELD_CHANGES: usize = 11;
const W_HELD_BYTES: usize = 12;
const W_OTHER_COPY: usize = 13;
const W_SEEN: usize = 14;
const W_CHANGED: usize = 15;
const W_MOVED: usize = 16;
/// Of those not held, in a home arena (`vram_home::inside`: VRAM home's
/// class C or S1's ring; never in the table; diagnostics builds).
const W_NOT_HELD_HOME: usize = 17;
/// Routed through a window by the rules but to the slot: the card has no
/// records image of the heap ([`route_on_card`]).
const W_NO_IMAGE: usize = 18;
/// Of [`W_NOT_HELD_HOME`], in S1's ring arena (`vram_home::ring_inside`;
/// with ring windows, a ring record lands here only if not whole in one).
const W_NOT_HELD_RING: usize = 19;

/// A record the slim walk saw, read as `route` says.
pub(crate) fn note_route(words: &[u32; 8], route: RecordRoute) {
    let i = match route {
        RecordRoute::Window { table: true } => {
            let address = u64::from(words[5] & 0xFF) << 32 | u64::from(words[4]);
            if address >> 32 != 0 {
                WALK[W_TABLE_PAST].fetch_add(1, Relaxed);
            }
            W_TABLE
        }
        RecordRoute::Window { table: false } => W_ARENA,
        RecordRoute::CheckFailed => W_CHECK,
        RecordRoute::NoWindow => W_NO_WINDOW,
        RecordRoute::NotWhole => W_NOT_WHOLE,
        RecordRoute::NotHeld => {
            #[cfg(feature = "diagnostics")]
            {
                let address = u64::from(words[5] & 0xFF) << 32 | u64::from(words[4]);
                if crate::vram_home::inside(address as usize, words[6] as usize) {
                    WALK[W_NOT_HELD_HOME].fetch_add(1, Relaxed);
                    if crate::vram_home::ring_inside(address as usize, words[6] as usize) {
                        WALK[W_NOT_HELD_RING].fetch_add(1, Relaxed);
                    }
                }
            }
            W_NOT_HELD
        }
        RecordRoute::Dynamic => W_DYNAMIC,
    };
    WALK[i].fetch_add(1, Relaxed);
}

/// Records the walk routed through a window since the last flush (their
/// title slot's address and words), up to [`SEEN_MAX`]: the card reads a
/// record as the title heap is at the submission, the walk as it was at
/// the draw. Diagnostics (main, after run 816).
static SEEN: Mutex<Vec<(u64, [u32; 8])>> = Mutex::new(Vec::new());
const SEEN_MAX: usize = 1 << 14;

/// The walk routed the record at `handle` (`words`) through a window.
pub(crate) fn note_seen(handle: u64, words: [u32; 8]) {
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if s.len() < SEEN_MAX {
        s.push((handle, words));
    }
}

/// victory-submit, at the flush: of the records noted since the last,
/// those whose words are not what the walk read (the title wrote the slot
/// between the draw and the submission): counted, and of those, the ones
/// whose address or bytes changed.
pub(crate) fn seen_flush() {
    if !on() {
        return;
    }
    let seen = std::mem::take(&mut *SEEN.lock().unwrap_or_else(|e| e.into_inner()));
    if victory_shader::emit::record_buffers_verify_on() {
        verify::classify(&seen);
    }
    for (handle, then) in seen {
        WALK[W_SEEN].fetch_add(1, Relaxed);
        let mut now = [0u8; 32];
        if !crate::host::read_into(handle as *const u8, &mut now) {
            continue;
        }
        let now: [u32; 8] =
            std::array::from_fn(|k| u32::from_le_bytes(now[4 * k..4 * k + 4].try_into().unwrap()));
        if now != then {
            WALK[W_CHANGED].fetch_add(1, Relaxed);
            if now[4..7] != then[4..7] {
                WALK[W_MOVED].fetch_add(1, Relaxed);
            }
        }
    }
}

/// `VICTORY_RECORD_BUFFERS_VERIFY=1` (main, after run 822): the card
/// compares each read through a window with the view's own slot
/// (`victory_shader::emit::RECORD_BUFFERS_VERIFY_AT`) and logs the records
/// that differ; the host splits them by whether a refresh uploaded into the
/// record's bytes through its copy's own buffer in the submission that drew
/// it (no aliasing barrier lies between that and the window's reads).
pub(crate) mod verify {
    use super::Mutex;
    use std::collections::HashMap;

    /// Title ranges refreshes uploaded since the last flush (`[from, to)`).
    static UPLOADED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    const UPLOADED_MAX: usize = 1 << 16;
    /// The previous submission's, merged.
    static PREVIOUS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    /// Per record address drawn through a window since the last line:
    /// bit 0, in a submission that uploaded into its bytes; bit 1, in one
    /// whose previous did (and it not); bit 2, neither.
    static DRAWN: Mutex<Option<HashMap<u64, u8>>> = Mutex::new(None);
    const DRAWN_MAX: usize = 1 << 18;

    thread_local! {
        /// The pipeline being bound on this thread, and whether for an
        /// indirect execution.
        static AT: std::cell::RefCell<(String, bool)> =
            const { std::cell::RefCell::new((String::new(), false)) };
    }

    /// Records read through windows whose slot the walk did not make (past
    /// the host's cap, or no view made), by pipeline and whether at an
    /// indirect execution, since the last line; and those made.
    static UNMADE: Mutex<Option<HashMap<(String, bool), u64>>> = Mutex::new(None);
    static SLOTS: [std::sync::atomic::AtomicU64; 4] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 4];

    /// `bind` is binding pipeline `name` on this thread.
    pub(crate) fn at_pipeline(name: &str) {
        AT.with(|a| {
            let mut a = a.borrow_mut();
            if a.0 != name {
                a.0.clear();
                a.0.push_str(name);
            }
        });
    }

    /// An indirect execution's bind starts (`true`) or ends.
    pub(crate) fn indirect(on: bool) {
        AT.with(|a| a.borrow_mut().1 = on);
    }

    /// The pipeline that last drew each record address through a window
    /// since the last line (what the logged addresses are told by).
    static DREW: Mutex<Option<HashMap<u64, (String, bool)>>> = Mutex::new(None);

    /// The walk routed a record (`words`) through a window, at title slot
    /// `index`; `made`: its slot was made for it. The mark the shaders
    /// compare (`SLOT_RECORD_MARKS`): its check where made, else not.
    pub(crate) fn slot(index: u32, words: &[u32; 8], made: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if index >= 1 << 21 {
            return;
        }
        let check = words[7];
        let at = index;
        let store = crate::descriptor::host::record_views::mark_store;
        let key = AT.with(|a| a.borrow().clone());
        SLOTS[usize::from(made) * 2 + usize::from(key.1)].fetch_add(1, Relaxed);
        {
            let address = u64::from(words[5] & 0xFF) << 32 | u64::from(words[4]);
            let mut d = DREW.lock().unwrap_or_else(|e| e.into_inner());
            let d = d.get_or_insert_with(HashMap::new);
            if d.len() < 1 << 18 || d.contains_key(&address) {
                d.insert(address, key.clone());
            }
        }
        if made {
            store(at, check);
            return;
        }
        store(at, !check);
        let mut m = UNMADE.lock().unwrap_or_else(|e| e.into_inner());
        let m = m.get_or_insert_with(HashMap::new);
        if m.len() < 4096 || m.contains_key(&key) {
            *m.entry(key).or_default() += 1;
        }
    }

    /// A refresh brought `[from, to)` of a copy up to date (`copied` bytes).
    pub(crate) fn note_uploaded(from: usize, to: usize, copied: usize) {
        if copied == 0 || !victory_shader::emit::record_buffers_verify_on() {
            return;
        }
        let mut u = UPLOADED.lock().unwrap_or_else(|e| e.into_inner());
        if u.len() < UPLOADED_MAX {
            u.push((from, to));
        }
    }

    fn merged(mut v: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        v.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        out
    }

    fn overlaps(ranges: &[(usize, usize)], a: usize, b: usize) -> bool {
        // The last range starting below `b`.
        let k = ranges.partition_point(|r| r.0 < b);
        k > 0 && ranges[k - 1].1 > a
    }

    /// At the flush: the records drawn through windows since the last,
    /// each by whether this submission (or the one before) uploaded into it.
    pub(super) fn classify(seen: &[(u64, [u32; 8])]) {
        let now = merged(std::mem::take(
            &mut *UPLOADED.lock().unwrap_or_else(|e| e.into_inner()),
        ));
        let before = std::mem::replace(
            &mut *PREVIOUS.lock().unwrap_or_else(|e| e.into_inner()),
            now.clone(),
        );
        let mut drawn = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
        let drawn = drawn.get_or_insert_with(HashMap::new);
        for (_, w) in seen {
            let address = u64::from(w[5] & 0xFF) << 32 | u64::from(w[4]);
            let (a, b) = (address as usize, address as usize + w[6] as usize);
            let bit = if overlaps(&now, a, b) {
                1
            } else if overlaps(&before, a, b) {
                2
            } else {
                4
            };
            if drawn.len() < DRAWN_MAX || drawn.contains_key(&address) {
                *drawn.entry(address).or_default() |= bit;
            }
        }
    }

    /// Where the log was read to.
    static READ_TO: Mutex<Option<u32>> = Mutex::new(None);
    static LAST: Mutex<[u32; 7]> = Mutex::new([0; 7]);

    /// The frame line over `frames`.
    pub(crate) fn line(frames: f64) {
        use victory_shader::emit::{
            RECORD_BUFFERS_LOG, RECORD_BUFFERS_LOG_AT, RECORD_BUFFERS_VERIFY_AT,
        };
        if !victory_shader::emit::record_buffers_verify_on() || frames <= 0.0 {
            return;
        }
        let word = crate::descriptor::host::record_views::verify_word;
        // Compared, differing through a table window, through an arena's,
        // and read through a window with the slot not made for it.
        let Some(now) = [0, 1, 2, 6, 7, 8, 9]
            .into_iter()
            .map(|k| word(RECORD_BUFFERS_VERIFY_AT + k))
            .collect::<Option<Vec<u32>>>()
        else {
            return;
        };
        let Some(index) = word(RECORD_BUFFERS_VERIFY_AT + 3) else {
            return;
        };
        let d: [u32; 7] = {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            let d = std::array::from_fn(|k| now[k].wrapping_sub(last[k]));
            last.copy_from_slice(&now);
            d
        };
        // The log entries since the last line (the ring's latest when the
        // card wrote more than it holds).
        let from = {
            let mut r = READ_TO.lock().unwrap_or_else(|e| e.into_inner());
            let from = r.unwrap_or(0);
            *r = Some(index);
            from.max(index.saturating_sub(RECORD_BUFFERS_LOG))
        };
        let drawn = DRAWN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        // Distinct records logged, by class: refreshed in the submission
        // that drew them (ever, since the last line), else in the one before,
        // else not refreshed then, else not noted at the flush.
        let mut addresses: Vec<(u64, bool)> = Vec::new();
        for i in from..index {
            let at = RECORD_BUFFERS_LOG_AT + 2 * (i % RECORD_BUFFERS_LOG);
            let (Some(lo), Some(hi)) = (word(at), word(at + 1)) else {
                continue;
            };
            let address = u64::from(hi & 0xFF) << 32 | u64::from(lo);
            addresses.push((address, hi & 1 << 8 != 0));
        }
        addresses.sort_unstable();
        addresses.dedup();
        let drew = DREW
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        // Differing records by the pipeline that drew them (and whether at
        // an indirect execution).
        let mut by_pipeline: HashMap<(String, bool), u64> = HashMap::new();
        let mut class = [0u64; 4];
        let mut samples = Vec::new();
        for &(address, arena) in &addresses {
            let who = drew.get(&address).cloned().unwrap_or_default();
            *by_pipeline.entry(who.clone()).or_default() += 1;
            let bits = drawn.get(&address).copied().unwrap_or(0);
            let k = if bits & 1 != 0 {
                0
            } else if bits & 2 != 0 {
                1
            } else if bits & 4 != 0 {
                2
            } else {
                3
            };
            class[k] += 1;
            if samples.len() < 8 {
                samples.push(format!(
                    "{address:#x} {} {}{} {}",
                    if arena { "arena" } else { "table" },
                    who.0,
                    if who.1 { " (indirect)" } else { "" },
                    [
                        "refreshed same",
                        "refreshed previous",
                        "not refreshed",
                        "not noted"
                    ][k]
                ));
            }
        }
        let same_drawn = drawn.values().filter(|&&b| b & 1 != 0).count();
        let top = |m: HashMap<(String, bool), u64>| -> String {
            let mut v: Vec<_> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter()
                .take(8)
                .map(|((p, ei), n)| format!("{n} {p}{}", if *ei { " (indirect)" } else { "" }))
                .collect::<Vec<_>>()
                .join(", ")
        };
        if d[1] + d[2] > 0 {
            tracing::warn!(
                samples = samples.join(", "),
                by_pipeline = top(by_pipeline),
                "VICTORY_RECORD_BUFFERS_VERIFY: reads through windows differ from the views' own slots"
            );
        }
        // The walk's slots for windowed records: made / not, direct / at an
        // indirect execution; the pipelines of those not made.
        use std::sync::atomic::Ordering::Relaxed;
        let [unmade_direct, unmade_indirect, made_direct, made_indirect] =
            [0, 1, 2, 3].map(|k| SLOTS[k].swap(0, Relaxed) as f64 / frames);
        let unmade = UNMADE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        tracing::info!(
            "table buffers verify slots per frame (VICTORY_RECORD_BUFFERS_VERIFY=1): {:.0} windowed records' slots made at \
             direct draws, {:.0} at indirect executions; not made (the shader reads the null slot beside the window): \
             {:.1} direct, {:.1} indirect; the card read {:.0} through windows with the slot not made for the record; \
             not made by pipeline since the last line: {}",
            made_direct,
            made_indirect,
            unmade_direct,
            unmade_indirect,
            f64::from(d[3]) / frames,
            top(unmade),
        );
        // Of the reads the host routed through a window: the rules as the
        // card decided them (main, after run 841), and the dumps of reads
        // where the routes disagree, each said once.
        {
            use victory_shader::emit::{RECORD_BUFFERS_DUMP_AT, RECORD_BUFFERS_DUMPS};
            static RULES_LAST: Mutex<[u32; 9]> = Mutex::new([0; 9]);
            static DUMPS_SAID: Mutex<u32> = Mutex::new(0);
            let now: Vec<u32> = (10..19)
                .map(|k| word(RECORD_BUFFERS_VERIFY_AT + k).unwrap_or(0))
                .collect();
            let r: Vec<f64> = {
                let mut last = RULES_LAST.lock().unwrap_or_else(|e| e.into_inner());
                let r = (0..9)
                    .map(|k| f64::from(now[k].wrapping_sub(last[k])) / frames)
                    .collect();
                last.copy_from_slice(&now);
                r
            };
            tracing::info!(
                "table buffers verify rules per frame (VICTORY_RECORD_BUFFERS_VERIFY=1): of {:.0} reads the host routed \
                 through a window, the card found {:.0} tagged, {:.0} with the check right, {:.0} whole in a window, \
                 {:.0} held, {:.0} in the table, {:.0} placed, {:.0} not dynamic, {:.0} ok",
                r[8],
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
            );
            let dumps = word(RECORD_BUFFERS_VERIFY_AT + 19)
                .unwrap_or(0)
                .min(RECORD_BUFFERS_DUMPS);
            let mut said = DUMPS_SAID.lock().unwrap_or_else(|e| e.into_inner());
            for j in *said..dumps {
                let d: Vec<u32> = (0..32)
                    .map(|k| word(RECORD_BUFFERS_DUMP_AT + 32 * j + k).unwrap_or(0))
                    .collect();
                tracing::warn!(
                    "VICTORY_RECORD_BUFFERS_VERIFY dump {j} (the host routed the record through a window, the card did \
                     not): record dw0-7 {:08x?}; check {:08x}, mark {:08x}, title slot {}; strides: table0 {}, home0 {}, \
                     home pages [{:#x}, {:#x}), ring0 {}, ring pages [{:#x}, {:#x}), dynamic from {}; bitmap slot {}, \
                     words {:08x} {:08x} (pages {:#x}, {:#x}); window {}, base {:#x}, room {:#x}; slot {}, window slot \
                     {}; rules {:011b} (bit 0 tagged, 1 check, 2 whole, 3 held, 4 in table, 5 placed, 6 not dynamic, \
                     7 ok, 8 home, 9 ring, 10 dynamic); tag {:08x}, null {}",
                    &d[0..8],
                    d[8],
                    d[9],
                    d[10],
                    d[11],
                    d[12],
                    d[13],
                    d[14],
                    d[15],
                    d[16],
                    d[17],
                    d[18],
                    d[19],
                    d[20],
                    d[21],
                    d[22],
                    d[23],
                    d[24],
                    d[25],
                    d[26],
                    d[27],
                    d[28],
                    d[29],
                    d[30],
                    d[31],
                );
            }
            *said = (*said).max(dumps);
        }
        // The discriminator (main, after run 835): what the card decides,
        // against the host's route (the mark is the record's check exactly
        // where the walk routed it through a window).
        tracing::info!(
            "table buffers verify routes per frame (VICTORY_RECORD_BUFFERS_VERIFY=1): the card read {:.0} by record, {:.0} \
             of them through a window (before the bounds and the mark), and {:.0} at the slot where the host routed the \
             record through a window (the routes disagree); the walk routed {:.0} through windows",
            f64::from(d[6]) / frames,
            f64::from(d[4]) / frames,
            f64::from(d[5]) / frames,
            made_direct + made_indirect + unmade_direct + unmade_indirect,
        );
        tracing::info!(
            "table buffers verify per frame (VICTORY_RECORD_BUFFERS_VERIFY=1): {:.0} reads through windows compared with \
             the views' slots, {:.1} differ through a table window, {:.1} through an arena's; of {} distinct records \
             logged differing since the last line: {} refreshed (uploaded through the copy's own buffer) in the \
             submission that drew them, {} in the one before, {} not refreshed then, {} not noted at the flush; \
             {} of {} records drawn through windows since the last line were refreshed in their submission",
            f64::from(d[0]) / frames,
            f64::from(d[1]) / frames,
            f64::from(d[2]) / frames,
            addresses.len(),
            class[0],
            class[1],
            class[2],
            class[3],
            same_drawn,
            drawn.len(),
        );
    }
}

/// The GPU address a window reads title address `address` at: the C4
/// table's (`table`), else the first home arena's.
fn window_va(address: u64, table: bool) -> Option<u64> {
    if table {
        return crate::c4table::part_va(address);
    }
    static ARENA: std::sync::OnceLock<(u64, u64, u64)> = std::sync::OnceLock::new();
    let (at, len, va) = match ARENA.get() {
        Some(a) => *a,
        None => {
            let (buffer, at, len, _) = crate::vram_home::arena_for_windows()?;
            // SAFETY: a plain query of a live buffer.
            let va = unsafe { buffer.GetGPUVirtualAddress() };
            *ARENA.get_or_init(|| (at, len, va))
        }
    };
    (address >= at && address < at + len).then(|| va + (address - at))
}

/// A record read through a window whose buffer's copy (the one its slot
/// would show, and shaders write through) is at `copy_va`: counted when
/// that is not the memory the window reads (two copies of the same title
/// bytes: what the card wrote to one, the window does not see).
pub(crate) fn note_copy(words: &[u32; 8], table: bool, copy_va: u64) {
    let address = u64::from(words[5] & 0xFF) << 32 | u64::from(words[4]);
    if window_va(address, table) != Some(copy_va) {
        WALK[W_OTHER_COPY].fetch_add(1, Relaxed);
    }
}

/// Of the records read at their slot: no copy of the buffer yet (the walk
/// makes it: `made`), the slot made (`filled`), or past the host's cap
/// (read null).
pub(crate) fn note_slot(made: bool, filled: bool) {
    if made {
        WALK[W_MADE].fetch_add(1, Relaxed);
    }
    WALK[if filled { W_FILLED } else { W_PAST_CAP }].fetch_add(1, Relaxed);
}

/// Tests: the walk's counts so far, by name (not cleared).
#[cfg(test)]
pub(crate) fn walk_counts() -> Vec<(&'static str, u64)> {
    let names = [
        "table window",
        "of them past part 0",
        "arena window",
        "check failed",
        "no window",
        "not whole",
        "not held",
        "dynamic",
        "made",
        "slot filled",
        "past cap",
        "held pages changed",
        "bitmap bytes sent",
        "windowed, copy elsewhere",
        "seen at the flush",
        "changed by the flush",
        "address or bytes changed",
        "not held, in a home arena",
        "no records image on the card",
        "not held, in the ring's arena",
    ];
    names
        .iter()
        .zip(WALK.iter())
        .map(|(&n, a)| (n, a.load(Relaxed)))
        .filter(|&(_, v)| v != 0)
        .collect()
}

/// The frame line over `frames` (with the entries' line).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let v: Vec<f64> = WALK
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "table buffers read by record per frame (VICTORY_RECORD_BUFFERS): {:.0} through a table window ({:.0} of them past its first 4 GiB part), {:.0} through an arena's ({:.1} of the windowed with their copy elsewhere: the window may read bytes the card wrote to another copy); at their slot: {:.1} the check failed, {:.1} no window (above 2^37, not home; {:.1} of them for want of the heap's records image on the card, R1_PUSH), {:.1} not whole in a window, {:.1} not held in the table ({:.1} of them in a home arena, {:.1} of those the ring's, S1), {:.1} in a dynamic table; of those at their slot, {:.1} with no copy yet (made), {:.1} slots made (the table work the fallback keeps), {:.1} past the host's cap (read null); held pages {:.0} changed, {:.0} bitmap bytes sent; of {:.0} windowed records looked at again at the submission, {:.1} the title had rewritten since the draw, {:.1} with another address or bytes",
        v[W_TABLE],
        v[W_TABLE_PAST],
        v[W_ARENA],
        v[W_OTHER_COPY],
        v[W_CHECK],
        v[W_NO_WINDOW],
        v[W_NO_IMAGE],
        v[W_NOT_WHOLE],
        v[W_NOT_HELD],
        v[W_NOT_HELD_HOME],
        v[W_NOT_HELD_RING],
        v[W_DYNAMIC],
        v[W_MADE],
        v[W_FILLED],
        v[W_PAST_CAP],
        v[W_HELD_CHANGES],
        v[W_HELD_BYTES],
        v[W_SEEN],
        v[W_CHANGED],
        v[W_MOVED],
    );
}

fn make(heap: &HostHeap) -> [u32; 8] {
    // Until there are windows, every record is read at its slot.
    let none = [0, 0, 0, 0, 0, 0, 0, 1];
    let table = crate::host::host()
        .filter(|_| crate::c4table::on() && table_windows())
        .and_then(|h| crate::c4table::table_buffers(&h.device));
    // `VICTORY_RECORD_BUFFERS_HOME=0` (toggled!, on; main, after runs
    // 810/816): no windows over the home arena, so its buffers are read at
    // their slots (not held in the table) as without the switch: whether
    // the hangs are the arena windows'.
    let arena = crate::vram_home::arena_for_windows()
        .filter(|_| crate::toggled!("VICTORY_RECORD_BUFFERS_HOME", on));
    let home_windows = arena.as_ref().map_or(1, |a| windows(a.2).max(1));
    // S1's ring home (`VICTORY_RING_HOME`, system memory the card reads in
    // place; placed at boot, before the first heap's windows): its own
    // windows, after home's (main, 11-30: ~14.8k of the ~16k buffer
    // records a frame at the house are there). `VICTORY_RECORD_BUFFERS_RING=0`
    // (toggled!, on): none, its buffers read at their slots as before.
    let ring = ring_arena().filter(|_| crate::toggled!("VICTORY_RECORD_BUFFERS_RING", on));
    let ring_windows = ring.as_ref().map_or(0, |a| windows(a.2 as u64));
    GENERATION_MADE.store(crate::vram_home::arenas_generation(), Relaxed);
    // The bitmap's view first, then the table's windows: the shader reads
    // the bitmap at the slot before the table's run.
    let Some(bitmap_slot) = heap.dynamic(1 + RECORD_WINDOWS_TABLE + home_windows + ring_windows)
    else {
        tracing::warn!(
            "VICTORY_RECORD_BUFFERS: no dynamic slots for the windows; table buffers are read at their slots"
        );
        heap.strides_write(RECORD_WINDOWS_AT - 32, &none[4..]);
        return none;
    };
    heap.raw_srv_at(
        bitmap_slot,
        held_buffer().filter(|_| table.is_some()),
        0,
        (HELD_DWORDS * 4) as u64,
    );
    let run = bitmap_slot + 1;
    let step = 1u64 << RECORD_WINDOW_STEP_LOG2;
    // Window w is part w / 16's window w % 16 (the table is 32 reserved
    // buffers of 4 GiB): a buffer view must end below its resource's byte
    // 2^32 (the debug layer refuses CreateShaderResourceView past it, and
    // the device is removed), so a part's last two are short of 2^29
    // (`record_window_bytes`).
    for w in 0..RECORD_WINDOWS_TABLE {
        let part = (w / RECORD_WINDOWS_PER_PART) as usize;
        let start = u64::from(w % RECORD_WINDOWS_PER_PART) * step;
        let len = u64::from(record_window_bytes(w));
        debug_assert!(start + len < 1 << 32);
        heap.raw_srv_at(run + w, table.map(|t| &t[part]), start, len);
    }
    let home0 = run + RECORD_WINDOWS_TABLE;
    let (lo, end) = match &arena {
        Some((buffer, at, len, count)) => {
            if *count > 1 {
                tracing::warn!(
                    count,
                    "VICTORY_RECORD_BUFFERS: windows over the first VRAM home arena only; the others' buffers read 0"
                );
            }
            for w in 0..home_windows {
                let start = u64::from(w) * step;
                let bytes = u64::from(RECORD_WINDOW_BYTES).min(len - start);
                heap.raw_srv_at(home0 + w, Some(buffer), start, bytes);
            }
            ((at >> 16) as u32, ((at + len) >> 16) as u32)
        }
        None => {
            heap.raw_srv_at(home0, None, 0, 4);
            (0, 0)
        }
    };
    let ring0 = home0 + home_windows;
    let (ring_lo, ring_end) = match &ring {
        Some((buffer, at, len)) => {
            let (at, len) = (*at as u64, *len as u64);
            for w in 0..ring_windows {
                let start = u64::from(w) * step;
                let bytes = u64::from(RECORD_WINDOW_BYTES).min(len - start);
                heap.raw_srv_at(ring0 + w, Some(buffer), start, bytes);
            }
            ((at >> 16) as u32, ((at + len) >> 16) as u32)
        }
        None => (0, 0),
    };
    let cfg = [
        run,
        home0,
        lo,
        end,
        ring0,
        ring_lo,
        ring_end,
        heap.dynamic_from(),
    ];
    let written = heap.strides_write(RECORD_WINDOWS_AT, &cfg[..4])
        && heap.strides_write(RECORD_WINDOWS_AT - 32, &cfg[4..]);
    if !written {
        tracing::warn!("VICTORY_RECORD_BUFFERS: a view heap without a strides buffer");
        return none;
    }
    tracing::info!(
        run,
        table = table.is_some(),
        home_windows,
        home_pages = ?(lo, end),
        ring_windows,
        ring_pages = ?(ring_lo, ring_end),
        dynamic_from = cfg[7],
        "VICTORY_RECORD_BUFFERS: a view heap's windows made"
    );
    cfg
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    /// What the debug layer takes of a raw buffer view near byte 2^32 of a
    /// table part (2^32 + 64 KiB, reserved): views ending 64 and 4 bytes
    /// short of it, at it, and past it, one after another until one is
    /// refused (the device is then removed). Prints. Run alone, with the
    /// SDK layers installed (it enables the debug layer itself).
    #[test]
    #[ignore]
    fn gpu_a_views_end_near_a_parts_4_gib() {
        let mut debug: Option<ID3D12Debug> = None;
        // SAFETY: before any device is made in this process (run alone).
        unsafe {
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(d) = &debug
            {
                d.EnableDebugLayer();
            } else {
                println!("record windows probe: no debug layer; skipped");
                return;
            }
        }
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let device = gpu.device.clone();
        let Ok(q) = device.cast::<ID3D12InfoQueue>() else {
            println!("record windows probe: no info queue; skipped");
            return;
        };
        // SAFETY: plain settings of our queue.
        unsafe {
            let _ = q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, false);
            let _ = q.SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, false);
        }
        let mut part: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateReservedResource(
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: (1 << 32) + crate::c4table::GUARD,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut part,
                )
                .unwrap();
        }
        let part = part.unwrap();
        // SAFETY: plain creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 8,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .unwrap()
        };
        // SAFETY: plain queries.
        let (cpu, inc) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart(),
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            )
        };
        let errors = || -> Vec<String> {
            let mut out = Vec::new();
            // SAFETY: the queue's own messages, read into buffers we size.
            unsafe {
                for i in 0..q.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = q.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u64; len.div_ceil(8)];
                    let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if q.GetMessage(i, Some(m), &mut len).is_ok()
                        && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0
                    {
                        let text = std::ffi::CStr::from_ptr((*m).pDescription.cast());
                        out.push(text.to_string_lossy().into_owned());
                    }
                }
                q.ClearStoredMessages();
            }
            out
        };
        let _ = errors();
        let four = 1u64 << 32;
        for (k, (name, start, len)) in [
            ("window 14, 2^29 - 64", four - (1 << 29), (1u64 << 29) - 64),
            ("window 15, 2^28 - 64", four - (1 << 28), (1u64 << 28) - 64),
            ("window 15, 2^28 - 4", four - (1 << 28), (1u64 << 28) - 4),
            (
                "window 15, 2^28 (ends at 2^32)",
                four - (1 << 28),
                1u64 << 28,
            ),
            (
                "window 14, 2^29 (ends at 2^32)",
                four - (1 << 29),
                1u64 << 29,
            ),
            ("4 bytes past 2^32", four - (1 << 28), (1u64 << 28) + 4),
        ]
        .into_iter()
        .enumerate()
        {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: start / 4,
                        NumElements: (len / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + k * inc as usize,
            };
            // SAFETY: a slot of our heap and a live buffer.
            unsafe { device.CreateShaderResourceView(&part, Some(&desc), at) };
            let e = errors();
            // SAFETY: a plain query.
            let removed = unsafe { device.GetDeviceRemovedReason() };
            println!(
                "record windows probe: {name} (end {:#x}): {} errors {e:?}, device {removed:?}",
                start + len,
                e.len()
            );
            if removed.is_err() {
                break;
            }
        }
    }
}
