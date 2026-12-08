//! Title memory the card reads: which (noted during discovery and the
//! window), its bytes at the window's start, and what each frame of the
//! window changed in it.
//!
//! **Which.** Every range a list names (`victory_vk::list::Recorder::
//! note_named`: vertex and index buffers, root views, copies, indirect
//! arguments), the sources of the textures used (`vk_tex::note_use`), the
//! buffers the live descriptors view, the ray-tracing builds' inputs, and
//! the ring. Rounded out to 64 KiB pages. The descriptor heaps are left out
//! (`desc` keeps them as views).
//!
//! **Bytes.** Read with `ReadProcessMemory` (no fault: a page the card owns
//! is no-access, and reading it would copy it back), 4 KiB at a time where
//! the 64 KiB read fails. At the window's start the pages the card owns are
//! fetched from the card (`fetch_page`): what shaders wrote before
//! the window (GPU-built lists, counts, history) is the start's too, and a
//! zero there sent the replay's first frames off the end of buffers (12-08,
//! device lost at frame 3 of a 48-frame trace). `VICTORY_TRACE_FETCH=0`
//! leaves them unread (zero), as before. All-zero pages are not written. A frame's changes
//! are found by a 128-bit hash of each 4 KiB block.
//!
//! **Size.** `VICTORY_TRACE_MAX_MB` (default 3072) bounds the snapshot:
//! past it textures' sources go first (largest first), then the rest is
//! cut, and both are said.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use super::capture::{send_packed, send_raw};
use super::format::{self, Enc, Kind};

const PAGE: u64 = 64 << 10;
pub(crate) const BLOCK: usize = 4 << 10;
const BLOCKS: usize = (PAGE as usize) / BLOCK;

static ON: AtomicBool = AtomicBool::new(false);
/// While on (the start's snapshot): pages the card owns are copied back
/// before they are read; `FETCHED` counts them.
static FETCH: AtomicBool = AtomicBool::new(false);
static FETCHED: AtomicUsize = AtomicUsize::new(0);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Ranges noted by one thread: `(start, len, class)`.
type Pending = Arc<Mutex<Vec<(u64, u64, u8)>>>;
static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
static TEXTURES: Mutex<Option<std::collections::HashSet<u32>>> = Mutex::new(None);

thread_local! {
    static MINE: RefCell<Option<Pending>> = const { RefCell::new(None) };
}

/// Where a range came from. Its class orders what the budget keeps (lower
/// first): what lists name, the ring and ray tracing's inputs, then
/// textures' sources, then the buffers descriptors view (often whole
/// heaps, of which shaders read little).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Why {
    Named = 0,
    Texture = 1,
    Descriptor = 2,
    Ring = 3,
    RayTracing = 4,
}

impl Why {
    fn class(self) -> u8 {
        match self {
            Why::Named | Why::Ring | Why::RayTracing => 0,
            Why::Texture => 1,
            Why::Descriptor => 2,
        }
    }

    /// The most one noting adds: a root view without a length is named to
    /// the end of its home; a raw buffer view may span a whole heap.
    fn most(self) -> u64 {
        match self {
            Why::Named => 4 << 20,
            Why::Descriptor => 1 << 20,
            Why::Ring => 1 << 30,
            Why::Texture | Why::RayTracing => 64 << 20,
        }
    }
}
static WHY_BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A range the card reads (any thread; one relaxed load when not noting).
#[inline]
pub(crate) fn note(start: u64, len: u64) {
    if !ON.load(Relaxed) || len == 0 || start == 0 {
        return;
    }
    note_why(start, len, Why::Named);
}

pub(crate) fn note_why(start: u64, len: u64, why: Why) {
    if len == 0 || start == 0 {
        return;
    }
    let len = len.min(why.most());
    WHY_BYTES[why as usize].fetch_add(len, Relaxed);
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        let p = m.get_or_insert_with(|| {
            let p: Pending = Arc::new(Mutex::new(Vec::with_capacity(4096)));
            lock(&PENDING).push(p.clone());
            p
        });
        lock(p).push((start, len, why.class()));
    });
}

/// A texture used (`vk_tex::note_use`): its source's pages are noted at the
/// frame's end.
#[inline]
pub(crate) fn note_texture(id: u32) {
    if !ON.load(Relaxed) {
        return;
    }
    lock(&TEXTURES)
        .get_or_insert_with(Default::default)
        .insert(id);
}

/// The pages noted so far, and their hashes once read.
#[derive(Default)]
struct Pages {
    /// Page and its class (the lowest of the ranges over it).
    set: BTreeMap<u64, u8>,
    hashes: HashMap<u64, [u128; BLOCKS]>,
    /// Pages whose snapshot is written.
    written: BTreeSet<u64>,
    /// Ranges left out (the descriptor heaps), sorted.
    heaps: Vec<(u64, u64)>,
    /// Pages left out past the budget (not noted again).
    dropped: BTreeSet<u64>,
    /// The budget in pages (0: none yet; set at the snapshot).
    budget: usize,
    over_budget: u64,
}

impl Pages {
    fn in_heap(&self, pg: u64) -> bool {
        let i = self.heaps.partition_point(|&(s, _)| s <= pg + PAGE - 1);
        i > 0 && {
            let (s, l) = self.heaps[i - 1];
            pg < s.saturating_add(l)
        }
    }
}

static PAGES: Mutex<Option<Pages>> = Mutex::new(None);

pub(crate) fn begin_discovery() {
    *lock(&PAGES) = Some(Pages::default());
    ON.store(true, Relaxed);
    victory_vk::trace_hook::set_named(Some(note));
}

/// The ranges noted since the last call (textures resolved), merged: each
/// page once, with the lowest class over it.
fn take_pending() -> Vec<(u64, u8)> {
    let mut ranges: Vec<(u64, u64, u8)> = Vec::new();
    for p in lock(&PENDING).iter() {
        ranges.append(&mut lock(p));
    }
    let ids: Vec<u32> = lock(&TEXTURES)
        .as_mut()
        .map(|t| t.drain().collect())
        .unwrap_or_default();
    for (start, len) in crate::vk_tex::trace_sources(&ids) {
        let len = len.min(Why::Texture.most());
        WHY_BYTES[Why::Texture as usize].fetch_add(len, Relaxed);
        ranges.push((start, len, Why::Texture.class()));
    }
    // Pages, per class: sort by start and merge, so a range named by every
    // draw is walked once.
    let mut out: BTreeMap<u64, u8> = BTreeMap::new();
    for class in 0..=2u8 {
        let mut r: Vec<(u64, u64)> = ranges
            .iter()
            .filter(|x| x.2 == class)
            .map(|&(s, l, _)| (s & !(PAGE - 1), s.saturating_add(l).next_multiple_of(PAGE)))
            .collect();
        r.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (s, e) in r {
            match merged.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        for (s, e) in merged {
            for pg in (s..e).step_by(PAGE as usize) {
                out.entry(pg).or_insert(class);
            }
        }
    }
    out.into_iter().collect()
}

/// What was noted joins the set; returns the pages new to it.
fn merge(p: &mut Pages) -> Vec<u64> {
    let mut new = Vec::new();
    for (pg, class) in take_pending() {
        if p.in_heap(pg) || p.dropped.contains(&pg) {
            continue;
        }
        match p.set.get_mut(&pg) {
            Some(c) => *c = (*c).min(class),
            None => {
                if p.budget != 0 && p.set.len() >= p.budget {
                    p.over_budget += 1;
                    continue;
                }
                p.set.insert(pg, class);
                new.push(pg);
            }
        }
    }
    new
}

/// At a present of discovery: what was noted joins the set.
pub(crate) fn frame_end_discovery() {
    if let Some(p) = lock(&PAGES).as_mut() {
        merge(p);
    }
}

/// The budget (`VICTORY_TRACE_MAX_MB`, default 3072).
fn budget_pages() -> usize {
    let mb: u64 = std::env::var("VICTORY_TRACE_MAX_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(3072);
    ((mb << 20) / PAGE) as usize
}

/// The snapshot at the window's start: every page noted (and the ring and
/// the descriptors' buffers), written; returns the bytes read.
pub(crate) fn snapshot() -> u64 {
    // The ring and what the live descriptors view.
    if let Some((s, e)) = crate::vram_home::vk_ring_bounds() {
        note_why(s as u64, (e - s) as u64, Why::Ring);
    }
    for (s, l) in super::desc::viewed_buffers() {
        note_why(s, l, Why::Descriptor);
    }
    let mut guard = lock(&PAGES);
    let Some(p) = guard.as_mut() else {
        return 0;
    };
    let mut heaps = super::desc::heap_ranges();
    heaps.sort_unstable();
    p.heaps = heaps;
    let heaps_now: Vec<u64> = p.set.keys().copied().filter(|&pg| p.in_heap(pg)).collect();
    for pg in heaps_now {
        p.set.remove(&pg);
    }
    merge(p);
    // The budget: the descriptors' buffers go first, then textures, then
    // the rest; the highest addresses first within a class.
    let budget = budget_pages();
    let mut left_out = [0usize; 3];
    for class in (0..=2u8).rev() {
        if p.set.len() <= budget {
            break;
        }
        let mut of: Vec<u64> = p
            .set
            .iter()
            .filter(|x| *x.1 == class)
            .map(|x| *x.0)
            .collect();
        while p.set.len() > budget {
            let Some(pg) = of.pop() else { break };
            p.set.remove(&pg);
            p.dropped.insert(pg);
            left_out[class as usize] += 1;
        }
    }
    p.budget = budget;
    if left_out.iter().sum::<usize>() > 0 {
        tracing::warn!(
            budget_mb = (budget as u64 * PAGE) >> 20,
            named_pages_left_out = left_out[0],
            texture_pages_left_out = left_out[1],
            descriptor_pages_left_out = left_out[2],
            "trace: the memory snapshot is over VICTORY_TRACE_MAX_MB; pages left out are zero in the replay"
        );
    }
    let classes = [0u8, 1, 2].map(|c| p.set.values().filter(|&&x| x == c).count());
    tracing::info!(
        named_pages = classes[0],
        texture_pages = classes[1],
        descriptor_pages = classes[2],
        "trace: title memory pages by what noted them first"
    );
    let pages: Vec<u64> = p.set.keys().copied().collect();
    FETCH.store(
        std::env::var("VICTORY_TRACE_FETCH").as_deref() != Ok("0"),
        Relaxed,
    );
    let t = std::time::Instant::now();
    let (hashes, bytes, zero) = read_and_send(&pages, None);
    FETCH.store(false, Relaxed);
    tracing::info!(
        fetched_pages = FETCHED.load(Relaxed),
        ms = t.elapsed().as_millis() as u64,
        "trace: pages the card owned at the window's start, fetched for the snapshot"
    );
    p.written.extend(pages.iter().copied());
    p.hashes.extend(hashes);
    let why = |w: Why| WHY_BYTES[w as usize].load(Relaxed) >> 20;
    tracing::info!(
        pages = pages.len(),
        mb = (pages.len() as u64 * PAGE) >> 20,
        zero_pages = zero,
        read_mb = bytes >> 20,
        named_mb = why(Why::Named),
        texture_mb = why(Why::Texture),
        descriptor_mb = why(Why::Descriptor),
        ring_mb = why(Why::Ring),
        rt_mb = why(Why::RayTracing),
        "trace: title memory snapshot (noted ranges summed before merging into pages)"
    );
    bytes
}

/// A present of the window ends frame `k`: pages noted for the first time
/// are written whole (as of now), then every page's changed blocks.
pub(crate) fn frame_end(k: u32) {
    let mut guard = lock(&PAGES);
    let Some(p) = guard.as_mut() else {
        return;
    };
    let new = merge(p);
    if !new.is_empty() {
        let (hashes, _, _) = read_and_send(&new, None);
        p.written.extend(new.iter().copied());
        p.hashes.extend(hashes);
    }
    let pages: Vec<u64> = p.set.keys().copied().collect();
    let (hashes, bytes, _) = read_and_send(&pages, Some((k, &p.hashes)));
    let changed = hashes.len();
    p.hashes.extend(hashes);
    tracing::info!(
        frame = k,
        new_pages = new.len(),
        changed_pages = changed,
        delta_kb = bytes >> 10,
        "trace: frame deltas"
    );
}

pub(crate) fn finish() {
    ON.store(false, Relaxed);
    victory_vk::trace_hook::set_named(None);
}

/// Reads `pages` on a few threads. Without `deltas`: writes each page that
/// isn't all zero (`Kind::Page`) and returns every page's hashes. With
/// `(frame, old hashes)`: writes the blocks whose hash changed
/// (`Kind::Delta`) and returns the changed pages' new hashes. Also returns
/// the bytes written and the count of all-zero pages.
fn read_and_send(
    pages: &[u64],
    deltas: Option<(u32, &HashMap<u64, [u128; BLOCKS]>)>,
) -> (Vec<(u64, [u128; BLOCKS])>, u64, usize) {
    const PER_CHUNK: usize = 96;
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<(u64, [u128; BLOCKS])>> = Mutex::new(Vec::new());
    let bytes = AtomicU64::new(0);
    let zero = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(2, 6);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut buf = vec![0u8; PAGE as usize];
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let first = i * PER_CHUNK;
                    if first >= pages.len() {
                        return;
                    }
                    let mut raw: Vec<u8> = Vec::with_capacity(PER_CHUNK * (PAGE as usize + 16));
                    let mut found = Vec::new();
                    for &pg in &pages[first..(first + PER_CHUNK).min(pages.len())] {
                        let mut ok = read_page(pg, &mut buf);
                        if ok != u32::MAX && deltas.is_none() && FETCH.load(Relaxed) {
                            ok = fetch_page(pg, &mut buf, ok);
                        }
                        let mut h = [0u128; BLOCKS];
                        for (b, block) in buf.chunks_exact(BLOCK).enumerate() {
                            h[b] = if ok & (1 << b) == 0 {
                                0
                            } else {
                                twox_hash::XxHash3_128::oneshot(block) | 1
                            };
                        }
                        match deltas {
                            None => {
                                if buf.iter().any(|&b| b != 0) {
                                    let mut e = Enc::with_capacity(PAGE as usize + 16);
                                    e.u64(pg).raw(&buf);
                                    format::put_record(&mut raw, Kind::Page, &e.0);
                                    bytes.fetch_add(PAGE, Relaxed);
                                } else {
                                    zero.fetch_add(1, Relaxed);
                                }
                                found.push((pg, h));
                            }
                            Some((frame, old)) => {
                                let was = old.get(&pg);
                                // A page the card owned (no access) at any
                                // read holds what shaders wrote, not the
                                // title: never a change of the title's (the
                                // replay's card writes it again). A zero
                                // hash marks it for good.
                                let unread = |x: &[u128; BLOCKS]| x.contains(&0);
                                if unread(&h) || was.is_some_and(unread) {
                                    if !was.is_some_and(unread) {
                                        found.push((pg, h));
                                    }
                                    continue;
                                }
                                let mut b = 0;
                                let mut any = false;
                                while b < BLOCKS {
                                    let differs =
                                        |b: usize| h[b] != 0 && was.is_none_or(|w| w[b] != h[b]);
                                    if !differs(b) {
                                        b += 1;
                                        continue;
                                    }
                                    let start = b;
                                    while b < BLOCKS && differs(b) {
                                        b += 1;
                                    }
                                    let mut e = Enc::new();
                                    e.u32(frame)
                                        .u64(pg + (start * BLOCK) as u64)
                                        .raw(&buf[start * BLOCK..b * BLOCK]);
                                    format::put_record(&mut raw, Kind::Delta, &e.0);
                                    bytes.fetch_add(((b - start) * BLOCK) as u64, Relaxed);
                                    any = true;
                                }
                                if any {
                                    found.push((pg, h));
                                }
                            }
                        }
                    }
                    if raw.len() > 1 << 20 {
                        send_packed(format::pack(&raw));
                    } else {
                        send_raw(raw);
                    }
                    lock(&out).extend(found);
                }
            });
        }
    });
    (
        out.into_inner().unwrap_or_else(|e| e.into_inner()),
        bytes.load(Relaxed),
        zero.load(Relaxed),
    )
}

/// Reads the 64 KiB page at `pg` into `buf` without faulting: the blocks
/// that could be read are set in the returned mask, the rest of `buf` is
/// zero.
/// A page `read_page` could not read whole at the window's start: the
/// card's bytes, fetched through the memory engine (a class B page the
/// card owns is no-access; `read_for_wait` copies it back as a title touch
/// would, then reads it). Returns the blocks now read.
fn fetch_page(pg: u64, buf: &mut [u8], ok: u32) -> u32 {
    #[cfg(feature = "vk")]
    if let Some(b) = crate::backend::vk() {
        let mut page = vec![0u8; buf.len()];
        if b.engine.read_for_wait(pg, &mut page) {
            buf.copy_from_slice(&page);
            FETCHED.fetch_add(1, Relaxed);
            return u32::MAX;
        }
    }
    let _ = (pg, &buf);
    ok
}

fn read_page(pg: u64, buf: &mut [u8]) -> u32 {
    if read(pg, buf) {
        return u32::MAX;
    }
    let mut ok = 0u32;
    for (b, block) in buf.chunks_exact_mut(BLOCK).enumerate() {
        if read(pg + (b * BLOCK) as u64, block) {
            ok |= 1 << b;
        } else {
            block.fill(0);
        }
    }
    ok
}

/// Reads title memory without faulting (a page the card holds reads as
/// not there): whether all of `buf` was read.
pub(crate) fn read_bytes(at: u64, buf: &mut [u8]) -> bool {
    read(at, buf)
}

fn read(at: u64, buf: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut n = 0usize;
    // SAFETY: our own process; the kernel checks the source range and
    // copies only readable bytes into `buf`, which holds `buf.len()`.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            buf.as_mut_ptr().cast(),
            buf.len(),
            &mut n,
        )
    };
    ok != 0 && n == buf.len()
}

/// The ranges ray-tracing builds read (their geometries and instances).
pub(crate) fn note_rt(op: &crate::vkrt::VkRtOp) {
    use crate::vkrt::{OwnedGeometry, VkRtOp};
    if !ON.load(Relaxed) {
        return;
    }
    if let VkRtOp::Build(builds) = op {
        for b in builds {
            if b.instance_descs_va != 0 {
                note_why(
                    b.instance_descs_va,
                    u64::from(b.num_descs) * 64,
                    Why::RayTracing,
                );
            }
            for g in &b.geometries {
                match *g {
                    OwnedGeometry::Triangles {
                        transform3x4,
                        index_format,
                        index_count,
                        vertex_count,
                        index_buffer,
                        vertex_buffer,
                        vertex_stride,
                        ..
                    } => {
                        let isize = if index_format == 42 { 4 } else { 2 };
                        note_why(
                            index_buffer,
                            u64::from(index_count) * isize,
                            Why::RayTracing,
                        );
                        note_why(
                            vertex_buffer,
                            u64::from(vertex_count) * vertex_stride.max(4),
                            Why::RayTracing,
                        );
                        note_why(transform3x4, 48, Why::RayTracing);
                    }
                    OwnedGeometry::Aabbs {
                        count,
                        start_address,
                        stride,
                        ..
                    } => note_why(start_address, count * stride.max(24), Why::RayTracing),
                }
            }
        }
    }
}
