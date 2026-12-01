//! `VICTORY_HOMES` (toggled!, off; descriptor homes step 1, main 12-01;
//! rt's design, cpath/descriptor-homes-design-2026-12-01.md §2, §9.9, §10):
//! a table the title's filler writes is made in our shader-visible heap when
//! the filler returns, in a run of a ring of our own, and the bind finds it
//! there by the table's first title slot instead of filling dynamic slots
//! per bind.
//!
//! - **The hook** (`crate::classhooks`, `Kind::Filler`): the three calls of
//!   the fillers' thunks. When the filler returns, [`filled`] takes a run of
//!   `count` slots from the ring and fills it record by record: a texture or
//!   typed buffer view copied from its T1 entry, a buffer view from the
//!   thread's kept views (`table_views`), a constant viewed in place where
//!   `cbv_in_place::placed_at` says it can be. A table with an unordered
//!   view, a constant that cannot be read in place, or a record that could
//!   not be made gets no home (counted by reason) and is bound the old way.
//! - **The home word** (per title slot of a table's first record): the run's
//!   place in the ring and its segment's lap. The run keeps the table's
//!   records' hash and the constants' tokens.
//! - **The bind** (`State::tables`, a fresh table): [`bind`] holds the run's
//!   segment for the list (released with the list's dynamic slots), checks
//!   the lap, the length, the tokens and the records' hash against the
//!   table's memory now, and gives the run's first host slot. `table_again`
//!   then refreshes its constants and makes its entries readable for the
//!   list, as for a table found again in the list's cache.
//! - **The ring**: a stretch of the dynamic slots (`VICTORY_HOMES_RING`,
//!   131,072), in [`SEGMENTS`] segments, taken in order. A segment is taken
//!   again (its lap moved on) only when no list holds it; until then tables
//!   get no home ("no room"). The ring keeps a reference to what each of its
//!   slots shows until the slot is filled again (then retired).
//!
//! With the switch off the hook does nothing past the filler and the bind
//! does not look. The sites are patched only when the switch is named at
//! launch ([`launch_on`]).

use std::sync::atomic::{
    AtomicPtr, AtomicU64, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed, Ordering::Release,
};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{HostHeap, View, is_texture_view, make, null_view};

/// Whether tables are homed and found at their homes (in-run A/B).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_HOMES")
}

/// Whether the switch is named at launch (in the environment or as an A/B
/// bit): the fillers' calls are patched only then.
pub fn launch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let named = std::env::var_os("VICTORY_HOMES").is_some_and(|v| v != "0");
        #[cfg(windows)]
        let named = named || crate::ab::bit("VICTORY_HOMES").is_some();
        named
    })
}

/// The ring's segments.
const SEGMENTS: u32 = 64;

/// The ring's slots (`VICTORY_HOMES_RING`, a multiple of [`SEGMENTS`]).
fn ring_len() -> u32 {
    static LEN: OnceLock<u32> = OnceLock::new();
    *LEN.get_or_init(|| {
        let v: u32 = std::env::var("VICTORY_HOMES_RING")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(131_072);
        (v.clamp(SEGMENTS * 64, 230_000) / SEGMENTS) * SEGMENTS
    })
}

/// A run's table: its length, its records' hash (dwords 0-2 of each, as
/// the bind reads them) and the tokens of the constants viewed in place.
#[derive(Default)]
struct Run {
    count: u32,
    hash: u128,
    tokens: Vec<crate::cbv_in_place::Token>,
}

/// One view heap's homes.
pub(crate) struct Homes {
    /// The ring's first host slot (a dynamic slot).
    first: u32,
    /// Slots a segment.
    seg: u32,
    /// The segment being filled and the next free slot (ring-relative).
    alloc: Mutex<(u32, u32)>,
    /// Per segment: its lap (high half) and the lists holding it (low).
    state: Box<[AtomicU64]>,
    /// Per title slot: (lap + 1) << 32 | the run's first ring slot; 0 none.
    home: Box<[AtomicU64]>,
    /// Per ring slot: the resource it shows (a reference of ours).
    held: Box<[AtomicPtr<std::ffi::c_void>]>,
    /// Per ring slot that starts a run: the run.
    runs: Box<[Mutex<Run>]>,
}

/// The heaps' homes (each made once, kept for the process); `None`: the
/// ring could not be had.
static ALL: Mutex<Vec<(u64, Option<&'static Homes>)>> = Mutex::new(Vec::new());

thread_local! {
    /// The heap asked last: its id and homes.
    static LAST: std::cell::Cell<(u64, usize)> = const { std::cell::Cell::new((u64::MAX, 0)) };
}

/// `host`'s homes, made (its ring taken from the dynamic slots, a home word
/// for each of the title heap's `titles` slots) if `make` gives the count.
fn homes_of(host: &HostHeap, make: Option<u32>) -> Option<&'static Homes> {
    let (id, at) = LAST.get();
    if id == host.id && at != 0 {
        // SAFETY: a leaked `Homes`, kept for the process.
        return Some(unsafe { &*(at as *const Homes) });
    }
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let found = match all.iter().find(|(id, _)| *id == host.id) {
        Some((_, h)) => *h,
        None => {
            let titles = make?;
            let h = Homes::new(host, titles);
            all.push((host.id, h));
            h
        }
    };
    if let Some(h) = found {
        LAST.set((host.id, std::ptr::from_ref(h) as usize));
    }
    found
}

impl Homes {
    fn new(host: &HostHeap, titles: u32) -> Option<&'static Homes> {
        let len = ring_len().min(host.dynamic_slots() / 4 * 3) / SEGMENTS * SEGMENTS;
        let first = (len >= SEGMENTS)
            .then(|| host.dynamic_waiting(len, None))
            .flatten();
        let Some(first) = first else {
            tracing::warn!(
                len,
                "VICTORY_HOMES: no room in the dynamic slots for the ring; no homes"
            );
            return None;
        };
        let titles = titles as usize;
        tracing::info!(
            first,
            len,
            titles,
            "VICTORY_HOMES: descriptor homes' ring taken from the dynamic slots"
        );
        let seg = len / SEGMENTS;
        Some(Box::leak(Box::new(Homes {
            first,
            seg,
            alloc: Mutex::new((SEGMENTS - 1, len)),
            state: (0..SEGMENTS).map(|_| AtomicU64::new(0)).collect(),
            home: (0..titles).map(|_| AtomicU64::new(0)).collect(),
            held: (0..len)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            runs: (0..len).map(|_| Mutex::new(Run::default())).collect(),
        })))
    }

    /// A run of `n` slots: its first ring slot and its segment's lap.
    fn take(&self, n: u32) -> Option<(u32, u32)> {
        if n == 0 || n > self.seg {
            return None;
        }
        let mut a = self.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let (seg, at) = *a;
        if at + n <= (seg + 1) * self.seg {
            a.1 = at + n;
            let lap = (self.state[seg as usize].load(Acquire) >> 32) as u32;
            return Some((at, lap));
        }
        // The next segment: taken again only when no list holds it.
        let next = (seg + 1) % SEGMENTS;
        let st = self.state[next as usize].load(Acquire);
        if st as u32 != 0 {
            return None;
        }
        let lap = (st >> 32) + 1;
        if self.state[next as usize]
            .compare_exchange(st, lap << 32, AcqRel, Relaxed)
            .is_err()
        {
            return None;
        }
        LAPS.fetch_add(1, Relaxed);
        // What the segment's slots showed goes, all at once (no list holds
        // the segment; a running submission may still read it).
        let from = (next * self.seg) as usize;
        let gone: Vec<ID3D12Resource> = self.held[from..from + self.seg as usize]
            .iter()
            .filter_map(|p| {
                let old = p.swap(std::ptr::null_mut(), AcqRel);
                // SAFETY: the slot owned the reference it held.
                (!old.is_null())
                    .then(|| unsafe { <ID3D12Resource as windows::core::Interface>::from_raw(old) })
            })
            .collect();
        if !gone.is_empty() {
            crate::host::retire(gone);
        }
        *a = (next, next * self.seg + n);
        Some((next * self.seg, lap as u32))
    }

    /// The run of `n` at `first` was not used (its table got no home):
    /// taken back if it is still the last taken (else its slots wait for
    /// the segment's next lap). What its slots hold goes as they are filled
    /// again.
    fn give_back(&self, first: u32, n: u32) {
        let mut a = self.alloc.lock().unwrap_or_else(|e| e.into_inner());
        if a.1 == first + n {
            a.1 = first;
            GIVEN_BACK.fetch_add(1, Relaxed);
        }
    }

    /// Ring slot `i` now shows `resource`. (A slot is filled once a lap;
    /// its last lap's resource went when its segment was taken again.)
    fn hold(&self, i: u32, resource: Option<ID3D12Resource>) {
        let new = resource.map_or(std::ptr::null_mut(), windows::core::Interface::into_raw);
        let old = self.held[i as usize].swap(new, AcqRel);
        if !old.is_null() {
            // SAFETY: the slot owned the reference it held.
            crate::host::retire(unsafe {
                <ID3D12Resource as windows::core::Interface>::from_raw(old)
            });
        }
    }
}

/// Since the last line: filler calls; tables homed; slots homed; tables
/// given no home by reason ([`R_NAMES`]); slots by source ([`S_NAMES`]).
static FILLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NO_HOME: [AtomicU64; R_COUNT] = [const { AtomicU64::new(0) }; R_COUNT];
static SOURCES: [AtomicU64; S_COUNT] = [const { AtomicU64::new(0) }; S_COUNT];
/// Binds asked, found at their home, and not by reason ([`B_NAMES`]).
static BINDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static BIND_NOT: [AtomicU64; B_COUNT] = [const { AtomicU64::new(0) }; B_COUNT];
/// Segments taken again (laps of the ring), since the last line.
static LAPS: AtomicU64 = AtomicU64::new(0);
/// Runs given back by tables that got no home midway, since the last line.
static GIVEN_BACK: AtomicU64 = AtomicU64::new(0);
/// Binds not asked because a shader moves halves through the table
/// (`VICTORY_HALVES_AS_BITS`: it needs unsigned twins, the home holds the
/// title's formats), since the last line. Not among [`BINDS`].
static SKIPPED_HALVED: AtomicU64 = AtomicU64::new(0);

/// See [`SKIPPED_HALVED`].
pub(crate) fn skipped_halved() {
    SKIPPED_HALVED.fetch_add(1, Relaxed);
}

const R_NOT_HEAP: usize = 0;
const R_SAMPLER: usize = 1;
const R_MODE: usize = 2;
const R_SPAN: usize = 3;
const R_NO_RING: usize = 4;
const R_NO_ROOM: usize = 5;
const R_CBV: usize = 6;
const R_WRITE: usize = 7;
const R_TEXTURE: usize = 8;
const R_BUFFER: usize = 9;
const R_OTHER: usize = 10;
const R_COUNT: usize = 11;
const R_NAMES: [&str; R_COUNT] = [
    "not in a view heap",
    "sampler heap",
    "entries or renderer port 5",
    "past the host's slots",
    "no ring",
    "no room in the ring",
    "a constant not readable in place",
    "an unordered view",
    "a texture not made",
    "a buffer view not made",
    "another kind",
];

const S_ENTRY: usize = 0;
const S_KEPT: usize = 1;
const S_MADE: usize = 2;
const S_CBV: usize = 3;
const S_NULL: usize = 4;
const S_COUNT: usize = 5;
const S_NAMES: [&str; S_COUNT] = [
    "copied from a T1 entry",
    "copied from a kept view",
    "made",
    "constants viewed in place",
    "null",
];

const B_NONE: usize = 0;
const B_LAPPED: usize = 1;
const B_SHORT: usize = 2;
const B_TOKEN: usize = 3;
const B_CHANGED: usize = 4;
const B_COUNT: usize = 5;
const B_NAMES: [&str; B_COUNT] = [
    "no home",
    "its run lapped",
    "shorter than the bind",
    "a constant's copy let go",
    "the table changed since",
];

/// Sites patched: the loader's word.
pub(crate) fn site_said(done: bool) {
    static PATCHED: AtomicU64 = AtomicU64::new(0);
    if done {
        PATCHED.fetch_add(1, Relaxed);
    }
}

/// The hash of `n` records at `table`: dwords 0-2 of each.
fn records_hash(table: u64, n: u32) -> u128 {
    thread_local! {
        static WORDS: std::cell::RefCell<Vec<[u32; 3]>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    WORDS.with_borrow_mut(|words| records_hash_in(words, table, n))
}

fn records_hash_in(words: &mut Vec<[u32; 3]>, table: u64, n: u32) -> u128 {
    words.clear();
    // SAFETY: descriptor slots in title memory (the caller checked the
    // table lies in the heap).
    words.extend(
        (0..n)
            .map(|k| unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }),
    );
    // SAFETY: `[u32; 3]` has no padding.
    let bytes =
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 12) };
    crate::bytes::content_hash(bytes)
}

/// The filler just wrote the table at `table` by the layout at `layout`
/// (the title's thread): it is homed if it can be.
pub(crate) fn filled(layout: usize, table: usize) {
    if !on() || layout == 0 || table == 0 {
        return;
    }
    FILLS[0].fetch_add(1, Relaxed);
    // SAFETY: the filler's layout argument; its count at +8 (rt §9.3).
    let count = u32::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
    if count == 0 {
        return;
    }
    let no = |r: usize| {
        NO_HOME[r].fetch_add(1, Relaxed);
    };
    let table = table as u64;
    let Some((heap, title)) = crate::descriptor::shader_slot(table) else {
        return no(R_NOT_HEAP);
    };
    if heap.samplers() {
        return no(R_SAMPLER);
    }
    let Some(host) = heap.host() else {
        return no(R_NOT_HEAP);
    };
    // (`VICTORY_PORT_CBV=aligned` is served: its constants' rows are set
    // per ring slot in `fill_one`.)
    if host.has_entries() || crate::port_cbv::on() {
        return no(R_MODE);
    }
    // (Past the host's mirrored slots is no matter: the run is in our ring,
    // the home word by the title's slot.)
    if heap.index(table + u64::from(count - 1) * 32).is_none() {
        return no(R_SPAN);
    }
    let Some(homes) = homes_of(host, Some(heap.count())) else {
        return no(R_NO_RING);
    };
    // A bind from now finds no home until this table has its run.
    homes.home[title as usize].store(0, Release);
    let Some((first, lap)) = homes.take(count) else {
        return no(R_NO_ROOM);
    };
    let Some(device) = crate::host::host() else {
        return no(R_NO_RING);
    };
    host.home_views_ready();
    let mut tokens = Vec::new();
    let mut sources = [0u64; S_COUNT];
    for k in 0..count {
        let handle = table + u64::from(k) * 32;
        let index = homes.first + first + k;
        // `VICTORY_PORT_CBV=aligned`: no rows but a constant's (which sets
        // its own); the slot's last ones were another table's.
        host.set_cbv_rows(index, 0);
        match fill_one(
            host,
            &device.device,
            index,
            handle,
            &mut tokens,
            &mut sources,
        ) {
            Ok(resource) => homes.hold(first + k, resource),
            Err(r) => {
                homes.give_back(first, count);
                return no(r);
            }
        }
    }
    let hash = records_hash(table, count);
    *homes.runs[first as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Run {
        count,
        hash,
        tokens,
    };
    homes.home[title as usize].store((u64::from(lap) + 1) << 32 | u64::from(first), Release);
    FILLS[1].fetch_add(1, Relaxed);
    FILLS[2].fetch_add(u64::from(count), Relaxed);
    for (c, n) in SOURCES.iter().zip(sources) {
        if n > 0 {
            c.fetch_add(n, Relaxed);
        }
    }
}

/// One record of a table into its ring slot `at`: what the slot shows, or
/// why the table gets no home.
fn fill_one(
    host: &HostHeap,
    device: &ID3D12Device,
    index: u32,
    handle: u64,
    tokens: &mut Vec<crate::cbv_in_place::Token>,
    sources: &mut [u64; S_COUNT],
) -> Result<Option<ID3D12Resource>, usize> {
    let at = host.cpu(index);
    let copy = |src: D3D12_CPU_DESCRIPTOR_HANDLE| {
        // SAFETY: a slot of our shader-visible heap and a made view of a
        // processor-only heap of ours.
        unsafe { device.CopyDescriptorsSimple(1, at, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    };
    let Some(view) = crate::descriptor::view(handle) else {
        null_view(at);
        sources[S_NULL] += 1;
        return Ok(None);
    };
    match view {
        View::Constant(address, size) => {
            let Some((gpu, buffer, token)) = crate::cbv_in_place::placed_at(address, size) else {
                return Err(R_CBV);
            };
            // `VICTORY_PORT_CBV=aligned`: the view starts on 256 bytes below,
            // padded to take the bytes, and the shader adds the rows it
            // starts early by (as `HostHeap::constant_aligned`; `placed_at`
            // checked that the padded view fits).
            let (location, bytes) = if crate::port_cbv::aligned() {
                let early = gpu & 255;
                let Some(padded) = crate::port_cbv::padded(early, size) else {
                    return Err(R_CBV);
                };
                host.set_cbv_rows(index, (early / 16) as u32);
                (gpu - early, padded as u32)
            } else {
                (gpu, size.next_multiple_of(256).max(256))
            };
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: location,
                SizeInBytes: bytes,
            };
            // SAFETY: a slot of our heap; the view lies in the buffer
            // (`placed_at`), which the ring slot keeps (or the ring arena,
            // which lives as long as the process: no buffer given).
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            tokens.push(token);
            sources[S_CBV] += 1;
            Ok(buffer)
        }
        View::Unordered(..) | View::Placed(true, ..) => Err(R_WRITE),
        View::Sampler(_) | View::ConsoleSampler(_) => Err(R_OTHER),
        _ if is_texture_view(&view) => {
            if let Some((src, resource)) = super::fill_index::home_source(&view, handle) {
                copy(src);
                sources[S_ENTRY] += 1;
                return Ok(Some(resource));
            }
            match make(&view, at) {
                Some(kept) => {
                    sources[S_MADE] += 1;
                    Ok(kept)
                }
                None => Err(R_TEXTURE),
            }
        }
        _ => {
            if let Some((src, resource)) = host.home_kept(&view, handle) {
                copy(src);
                sources[S_KEPT] += 1;
                return Ok(resource);
            }
            match make(&view, at) {
                Some(kept) => {
                    sources[S_MADE] += 1;
                    Ok(kept)
                }
                None => Err(R_BUFFER),
            }
        }
    }
}

/// The lists' holds of the ring's segments: (homes, segment), released
/// when the list's dynamic slots are (`State::tables_done`) or dropped.
#[derive(Default)]
pub(crate) struct Held(Vec<(usize, u32)>);

impl Held {
    /// Lets every hold go.
    pub(crate) fn release(&mut self) {
        for (homes, seg) in self.0.drain(..) {
            // SAFETY: a leaked `Homes`, kept for the process.
            let homes = unsafe { &*(homes as *const Homes) };
            homes.state[seg as usize].fetch_sub(1, AcqRel);
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.release();
    }
}

/// A fresh table of `n` slots at `table` (title slot `title`) to be bound
/// in a list: the first host slot of its home if it has one that holds it
/// as the table stands (its segment then held for the list), else None.
pub(crate) fn bind(
    host: &HostHeap,
    table: u64,
    title: u32,
    n: u32,
    held: &mut Held,
) -> Option<u32> {
    BINDS[0].fetch_add(1, Relaxed);
    let not = |r: usize| {
        BIND_NOT[r].fetch_add(1, Relaxed);
        None
    };
    let Some(homes) = homes_of(host, None) else {
        return not(B_NONE);
    };
    let w = homes.home.get(title as usize)?.load(Acquire);
    if w == 0 {
        return not(B_NONE);
    }
    let (lap, first) = (((w >> 32) as u32).wrapping_sub(1), w as u32);
    let seg = first / homes.seg;
    let me = std::ptr::from_ref(homes) as usize;
    if held.0.iter().any(|&(h, s)| h == me && s == seg) {
        // Held already: its lap cannot have moved since.
        if (homes.state[seg as usize].load(Acquire) >> 32) as u32 != lap {
            return not(B_LAPPED);
        }
    } else {
        let st = &homes.state[seg as usize];
        let mut cur = st.load(Acquire);
        loop {
            if (cur >> 32) as u32 != lap {
                return not(B_LAPPED);
            }
            match st.compare_exchange_weak(cur, cur + 1, AcqRel, Acquire) {
                Ok(_) => break,
                Err(now) => cur = now,
            }
        }
        held.0.push((me, seg));
    }
    let run = homes.runs[first as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if run.count < n {
        return not(B_SHORT);
    }
    if !run.tokens.iter().all(crate::cbv_in_place::Token::still) {
        return not(B_TOKEN);
    }
    if records_hash(table, run.count) != run.hash {
        return not(B_CHANGED);
    }
    BINDS[1].fetch_add(1, Relaxed);
    Some(homes.first + first)
}

/// With the frame lines: what homes did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !launch_on() || frames <= 0.0 {
        return;
    }
    let f: [u64; 3] = std::array::from_fn(|i| FILLS[i].swap(0, Relaxed));
    let r: [u64; R_COUNT] = std::array::from_fn(|i| NO_HOME[i].swap(0, Relaxed));
    let s: [u64; S_COUNT] = std::array::from_fn(|i| SOURCES[i].swap(0, Relaxed));
    let b: [u64; 2] = std::array::from_fn(|i| BINDS[i].swap(0, Relaxed));
    let bn: [u64; B_COUNT] = std::array::from_fn(|i| BIND_NOT[i].swap(0, Relaxed));
    let laps = LAPS.swap(0, Relaxed);
    let given = GIVEN_BACK.swap(0, Relaxed);
    let halved = SKIPPED_HALVED.swap(0, Relaxed);
    let per = |v: u64| v as f64 / frames;
    if halved > 0 {
        tracing::info!(
            "  descriptor homes: {:.1} tables a frame not bound at their home because a shader moves halves through them (VICTORY_HALVES_AS_BITS; not counted as binds)",
            per(halved)
        );
    }
    let list = |names: &[&str], v: &[u64]| {
        names
            .iter()
            .zip(v)
            .filter(|(_, v)| **v > 0)
            .map(|(n, v)| format!("{n} {:.0}", per(*v)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    tracing::info!(
        "descriptor homes per frame (VICTORY_HOMES={}): {:.0} tables filled by the title, {:.0} homed ({:.0} slots: {}); no home: {}; binds of fresh tables {:.0}, at their home {:.0}, not: {}; ring segments taken again {:.1}, runs given back {:.0}",
        u8::from(on()),
        per(f[0]),
        per(f[1]),
        per(f[2]),
        list(&S_NAMES, &s),
        list(&R_NAMES, &r),
        per(b[0]),
        per(b[1]),
        list(&B_NAMES, &bn),
        laps as f64 / frames,
        per(given)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_is_a_whole_number_of_segments_within_its_bounds() {
        let len = ring_len();
        assert!(len.is_multiple_of(SEGMENTS));
        assert!((SEGMENTS * 64..=230_000).contains(&len));
    }
}
