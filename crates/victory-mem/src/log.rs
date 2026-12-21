//! The producer write log: the only way the card learns title bytes
//! changed. Producers name what they wrote. The submission drains the log
//! once and moves those bytes, nothing else: no "is it current?"
//! questions. Owner: vk-mem + Sonnet (WP-M2).
//!
//! **Record time** ([`WriteLog::record`], on the producer's thread):
//! - the write is cut at homes through the caller's [`RangeTable`]
//!   snapshot (a lookup, no lock);
//! - class B parts are resolved to **physical pages now**, through the
//!   lock-free [`PageTable::for_each_run`], because the title maps pages into
//!   the 0x801 range for a moment and unmaps them (274 maps, 289 unmaps a
//!   second): resolving at drain time would lose those writes (review A2);
//! - class A and C parts are kept as virtual ranges: their home is the
//!   title's bytes, so nothing moves, but textures over them are
//!   invalidated (review A4, re-2 C-new-1.1);
//! - parts with no home, or class B parts with no page mapped, are kept as
//!   homeless (reported, never guessed at).
//!
//! **Cost** (run 727 lost 30 ms of wall to one mutex): `record` appends to a
//! per-thread buffer (a thread-local slot; its lock is taken only by its
//! own thread and, briefly, by `drain`/`pending_on`) and takes one global
//! sequence number (`fetch_add`, on its own cache lines: the one contended
//! word). No global lock, no allocation in the steady state (buffers keep
//! their capacity across drains), no hashing. A store that overlaps or
//! touches the thread's previous entry (same page, same exactness) widens it
//! instead of adding one, so the log grows with the bytes written and a drain
//! can't fall behind a writer that never stops. A thread's first record to a
//! log takes the registry lock once; a thread that exits leaves its buffer in
//! the registry, so its writes are still drained (then the buffer is freed).
//!
//! **Drain** (submitting thread): swaps every thread's buffer, then
//! - class B runs on **backed** pages become pushes, deduped and coalesced
//!   by physical page (aliases are one page, so a write through any of them
//!   is pushed once), exact and inexact kept apart (`own::plan_push` filters
//!   them); runs on unbacked pages are dropped (a page backed later is
//!   filled from its current bytes);
//! - every part is looked up in the [`TextureIndex`] (class B: at each
//!   alias of its physical page) and the dirty bytes are reported per
//!   texture, merged;
//! - bytes moved are counted on the arena (`RangeTable::note_written`).

use std::cell::RefCell;

use crate::page::PageTable;
use crate::sync::atomic::{AtomicU64, Ordering};
use crate::sync::{Arc, Mutex, MutexGuard, thread_local};
use crate::table::{ArenaId, RangeTable};
use crate::texidx::TextureIndex;
use crate::{Class, PAGE, PhysPage, PhysRange, Range, TextureId};

/// Who wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Producer {
    /// A DirectStorage request completed into title memory.
    DirectStorage,
    /// xmem mapped physical pages at an address (their current bytes show there).
    XmemMap,
    /// xmem unmapped a momentary view: the page may have been written through it.
    XmemUnmap,
    /// `CopyPageMappings`-style remap, in queue order.
    XmemRemap,
    /// A write hook at a title write site (exact range).
    TitleHook(u16),
    /// A write guard fired on a title page (the whole guarded page may have
    /// been written; stage3's once-only guard). Inexact.
    Guard,
    /// Our own HLE code wrote title memory (exact range).
    Hle,
}

impl Producer {
    /// Whether the producer gives exact byte ranges (a write of an inexact
    /// producer never overwrites card-owned bytes; see `own`).
    pub const fn exact(self) -> bool {
        matches!(
            self,
            Producer::DirectStorage | Producer::TitleHook(_) | Producer::Hle
        )
    }
}

/// A drained batch, current up to `upto`.
///
/// `upto` is the sequence number read when the drain began: every write
/// numbered up to it is in this batch. Later writes may be in it too (a
/// thread takes its number and appends under its own buffer lock, so a
/// write is never half in).
#[derive(Debug, Default)]
pub struct Drained {
    /// Class B runs to push to card backing (backed pages only): the
    /// maximal runs of written bytes, per page and exactness (overlapping
    /// and touching writes merge; a gap is **never** bridged here, run 498:
    /// only `own::plan_push` may bridge, on CPU-owned pages). Sorted by
    /// page, then exact before inexact, then offset.
    pub pushes: Vec<(PhysRange, bool)>,
    /// Textures whose bytes a write touched (any class): title virtual
    /// ranges, per texture merged when they overlap or lie under 4 KiB
    /// apart, sorted by `TextureId` then address.
    pub dirty_textures: Vec<(TextureId, Range)>,
    /// Writes with no home, or class B writes with no page mapped.
    pub homeless: Vec<(Range, Producer)>,
    /// Every write with sequence number `<= upto` is in this batch.
    pub upto: u64,
}

/// Dirty parts of one texture closer than this are one report.
pub(crate) const TEXTURE_GAP: u64 = 4096;

thread_local! {
    /// This thread's buffer in each log it has recorded to (usually one),
    /// keyed by the log's token: a thread's cached buffers never mix two
    /// logs. The slot holds a clone of the token, so the token's address
    /// can't be reused by a new log while the slot lives; a slot whose log
    /// is gone (the token's only holder is the slot) is pruned when the
    /// thread registers with another log.
    static SLOTS: RefCell<Vec<(Arc<()>, Arc<Buffer>)>> = const { RefCell::new(Vec::new()) };
}

fn relock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing below leaves a buffer half edited when it panics (an entry is
    // pushed whole), so a poisoned lock is still good.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What one record logged.
#[derive(Clone, Copy, Debug)]
enum Body {
    /// A class B run on a physical page, resolved at record time. The arena
    /// is the home's, known to `record` and not to `record_phys`.
    Phys(PhysRange, Option<ArenaId>),
    /// A class A or C part: nothing moves, textures over it are dirtied.
    Virt(Range),
    /// No home, or class B with no page mapped.
    Homeless(Range),
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    seq: u64,
    producer: Producer,
    body: Body,
}

/// One thread's entries. The lock is the thread's own; `drain` and
/// `pending_on` take it briefly.
struct Buffer {
    entries: Mutex<Vec<Entry>>,
}

/// A class B run with the page it lies on, for grouping.
#[derive(Clone, Copy)]
struct Item {
    page: PhysPage,
    exact: bool,
    start: u64,
    end: u64,
    arena: Option<ArenaId>,
}

impl Item {
    fn new(run: PhysRange, producer: Producer, arena: Option<ArenaId>) -> Item {
        Item {
            page: run.page,
            exact: producer.exact(),
            start: u64::from(run.offset),
            end: u64::from(run.offset) + u64::from(run.len),
            arena,
        }
    }
}

/// Sorts items by page, exact before inexact, then offset: the order of
/// [`Drained::pushes`].
fn sort_items(items: &mut [Item]) {
    items.sort_unstable_by_key(|i| (i.page, !i.exact, i.start));
}

/// The maximal runs of `group` (one page, sorted by `sort_items`): runs of
/// one exactness that overlap or touch merge, a gap never does.
fn merge_group(group: &[Item], out: &mut Vec<(PhysRange, bool)>) {
    let mut cur: Option<Item> = None;
    let flush = |c: Item, out: &mut Vec<(PhysRange, bool)>| {
        out.push((
            PhysRange {
                page: c.page,
                offset: c.start as u32,
                len: (c.end - c.start) as u32,
            },
            c.exact,
        ));
    };
    for it in group {
        match &mut cur {
            Some(c) if c.exact == it.exact && it.start <= c.end => c.end = c.end.max(it.end),
            _ => {
                if let Some(c) = cur.replace(*it) {
                    flush(c, out);
                }
            }
        }
    }
    if let Some(c) = cur {
        flush(c, out);
    }
}

/// Sorts `v` by start and merges ranges that overlap or touch.
pub(crate) fn union_ranges(v: &mut Vec<Range>) {
    v.sort_unstable();
    let mut w = 0;
    for i in 0..v.len() {
        if w > 0 && v[i].start <= v[w - 1].end {
            v[w - 1].end = v[w - 1].end.max(v[i].end);
        } else {
            v[w] = v[i];
            w += 1;
        }
    }
    v.truncate(w);
}

/// A run of unresolved bytes being built (consecutive holes are one
/// homeless entry).
struct Hole(Option<Range>);

impl Hole {
    fn add(&mut self, out: &mut Vec<Entry>, seq: u64, producer: Producer, r: Range) {
        match &mut self.0 {
            Some(h) if h.end == r.start => h.end = r.end,
            _ => {
                self.flush(out, seq, producer);
                self.0 = Some(r);
            }
        }
    }

    fn flush(&mut self, out: &mut Vec<Entry>, seq: u64, producer: Producer) {
        if let Some(h) = self.0.take() {
            out.push(Entry {
                seq,
                producer,
                body: Body::Homeless(h),
            });
        }
    }
}

/// Appends a class B run, or widens the buffer's last entry when this run
/// overlaps or touches it (same page, same exactness, same arena): a stream
/// of neighbouring stores is one entry, so the log grows with the bytes
/// written, not with the stores, and a drain can't fall behind a writer.
fn push_phys(
    out: &mut Vec<Entry>,
    seq: u64,
    producer: Producer,
    run: PhysRange,
    arena: Option<ArenaId>,
) {
    if let Some(Entry {
        producer: last_producer,
        body: Body::Phys(l, l_arena),
        ..
    }) = out.last_mut()
    {
        let (ls, le) = (u64::from(l.offset), u64::from(l.offset) + u64::from(l.len));
        let (rs, re) = (
            u64::from(run.offset),
            u64::from(run.offset) + u64::from(run.len),
        );
        let same =
            l.page == run.page && *l_arena == arena && last_producer.exact() == producer.exact();
        if same && rs <= le && re >= ls {
            l.offset = ls.min(rs) as u32;
            l.len = (le.max(re) - ls.min(rs)) as u32;
            return;
        }
    }
    out.push(Entry {
        seq,
        producer,
        body: Body::Phys(run, arena),
    });
}

/// Appends a class A or C part, widening the last entry when this one
/// overlaps or touches it (see [`push_phys`]).
fn push_virt(out: &mut Vec<Entry>, seq: u64, producer: Producer, part: Range) {
    if let Some(Entry {
        body: Body::Virt(l),
        ..
    }) = out.last_mut()
    {
        let touches = part.start <= l.end && part.end >= l.start;
        if touches {
            l.start = l.start.min(part.start);
            l.end = l.end.max(part.end);
            return;
        }
    }
    out.push(Entry {
        seq,
        producer,
        body: Body::Virt(part),
    });
}

/// Cuts `range` at homes and appends its entries (no allocation unless
/// `out` grows, or a write has no home: the rare path).
fn resolve(
    out: &mut Vec<Entry>,
    seq: u64,
    producer: Producer,
    ranges: &RangeTable,
    pages: &PageTable,
    range: Range,
) {
    let mut at = range.start;
    while at < range.end {
        let Some((home_range, home)) = ranges.lookup(at) else {
            // No home at `at`: homeless up to the next home (or the end).
            let end = ranges
                .overlapping(Range {
                    start: at,
                    end: range.end,
                })
                .first()
                .map_or(range.end, |&(r, _)| r.start);
            out.push(Entry {
                seq,
                producer,
                body: Body::Homeless(Range { start: at, end }),
            });
            at = end;
            continue;
        };
        let part = Range {
            start: at,
            end: home_range.end.min(range.end),
        };
        at = part.end;
        if home.class != Class::Section {
            push_virt(out, seq, producer, part);
            continue;
        }
        // Class B: physical runs now. Pieces with no page mapped, and parts
        // the page table's window doesn't cover, are holes.
        let mut cursor = part.start;
        let mut hole = Hole(None);
        pages.for_each_run(part, |va, run| {
            let start = va.max(part.start);
            let end = (va + PAGE).min(part.end);
            if start > cursor {
                hole.add(
                    out,
                    seq,
                    producer,
                    Range {
                        start: cursor,
                        end: start,
                    },
                );
            }
            match run {
                Some(r) => {
                    hole.flush(out, seq, producer);
                    push_phys(out, seq, producer, r, Some(home.arena));
                }
                None => hole.add(out, seq, producer, Range { start, end }),
            }
            cursor = end;
        });
        if cursor < part.end {
            hole.add(
                out,
                seq,
                producer,
                Range {
                    start: cursor,
                    end: part.end,
                },
            );
        }
        hole.flush(out, seq, producer);
    }
}

/// Wave 23B: [`sort_items`]'s order by one packed key (`section`, `page`,
/// inexact after exact, `start`: an offset in a 64 KiB page, well under 63
/// bits).
fn sort_items_packed(items: &mut [Item]) {
    items.sort_unstable_by_key(|i| {
        (u128::from(i.page.section.0) << 96)
            | (u128::from(i.page.page) << 64)
            | (u128::from(!i.exact) << 63)
            | u128::from(i.start)
    });
}

/// Wave 23B's drain counters ([`crate::w23b::DRAIN`]): `n` = class B runs,
/// page groups, texture ranges; `t` = start, taken, grouped (now: done).
fn drain_counts(fast: bool, n: [usize; 3], t: [std::time::Instant; 3]) {
    use crate::w23b::{
        D_CALLS, D_GROUPS, D_RUNS, D_SORT_NS, D_TAKE_NS, D_TEX, D_TEX_NS, DRAIN, add, side,
    };
    let end = std::time::Instant::now();
    let k = &DRAIN[side(fast)];
    add(k, D_CALLS, 1);
    add(k, D_RUNS, n[0] as u64);
    add(k, D_GROUPS, n[1] as u64);
    add(k, D_TEX, n[2] as u64);
    add(k, D_TAKE_NS, (t[1] - t[0]).as_nanos() as u64);
    add(k, D_SORT_NS, (t[2] - t[1]).as_nanos() as u64);
    add(k, D_TEX_NS, (end - t[2]).as_nanos() as u64);
}

/// Pads its contents to their own cache lines (128 bytes: the spatial
/// prefetcher pairs lines).
#[repr(align(128))]
struct Padded<T>(T);

/// A multi-producer log. See the module doc for costs.
///
/// **Structure.** Each recording thread owns a buffer (`Arc<Buffer>`): the
/// log's `registry` holds one reference, the thread's `SLOTS` cache the
/// other. The registry is locked when a thread first records to this log and
/// by `drain`/`pending_on`; never on the record path after that. A thread
/// that exits drops its cache reference only, so its buffer stays in the
/// registry and is drained as usual; `drain` takes such a buffer one last
/// time (the registry holds the only reference: nothing can append again)
/// and forgets it.
///
/// **Lock order** (one way): `drain` state → registry → one buffer. `record`
/// takes one buffer and nothing else (its first call to a log takes the
/// registry, with no buffer held).
pub struct WriteLog {
    /// Names this log in the threads' caches (by address; see `SLOTS`).
    token: Arc<()>,
    /// The one contended word: every record bumps it. On its own cache
    /// lines, so reading `token` (every record) doesn't miss on a line the
    /// other threads keep taking.
    seq: Padded<AtomicU64>,
    registry: Mutex<Vec<Arc<Buffer>>>,
    /// Held for the length of a `drain`; the vector is what the drain swaps
    /// into a buffer in place of its entries, so a steady state reuses the
    /// capacity.
    drain: Mutex<Vec<Entry>>,
    /// Wave 23B's drain scratch ([`crate::w23b`]; taken only under `drain`,
    /// so never contended: a plain std mutex, out of loom's model).
    scratch: std::sync::Mutex<Scratch>,
}

/// The fast drain's vectors, kept with their capacity between drains.
#[derive(Default)]
struct Scratch {
    items: Vec<Item>,
    tex: Vec<Range>,
    groups: Vec<(u32, u32)>,
    group_pages: Vec<PhysPage>,
    need: Vec<bool>,
    backed: Vec<bool>,
    aliases: Vec<u64>,
    alias_ends: Vec<u32>,
    spans: Vec<Range>,
}

impl WriteLog {
    pub fn new() -> WriteLog {
        WriteLog {
            token: Arc::new(()),
            seq: Padded(AtomicU64::new(0)),
            registry: Mutex::new(Vec::new()),
            drain: Mutex::new(Vec::new()),
            scratch: std::sync::Mutex::new(Scratch::default()),
        }
    }

    /// A new buffer, registered with this log.
    fn register(&self) -> Arc<Buffer> {
        let b = Arc::new(Buffer {
            entries: Mutex::new(Vec::new()),
        });
        relock(&self.registry).push(b.clone());
        b
    }

    /// Runs `f` on the calling thread's buffer, registering one on the
    /// thread's first record to this log.
    fn with_buffer<R>(&self, f: impl FnOnce(&Buffer) -> R) -> R {
        let mut f = Some(f);
        let hit = SLOTS.try_with(|cell| {
            if let Some((_, b)) = cell
                .borrow()
                .iter()
                .find(|(t, _)| Arc::ptr_eq(t, &self.token))
            {
                return f.take().map(|f| f(b));
            }
            let b = self.register();
            {
                let mut slots = cell.borrow_mut();
                slots.retain(|(t, _)| Arc::strong_count(t) > 1);
                slots.push((self.token.clone(), b.clone()));
            }
            f.take().map(|f| f(&b))
        });
        match hit {
            Ok(Some(r)) => r,
            // Thread-local storage is gone (a record from a destructor at
            // thread exit): a buffer for this one call. `drain` takes it.
            _ => {
                let b = self.register();
                (f.take().expect("the closure runs once"))(&b)
            }
        }
    }

    fn append(&self, fill: impl FnOnce(&mut Vec<Entry>, u64)) -> u64 {
        self.with_buffer(|buf| {
            let mut g = relock(&buf.entries);
            // The number is taken under the buffer lock: a drain that has
            // read a number >= this one finds the entry once it gets the
            // lock (see `Drained::upto`).
            let seq = self.seq.0.fetch_add(1, Ordering::SeqCst) + 1;
            fill(&mut g, seq);
            seq
        })
    }

    /// Notes one write of title virtual `range` (any thread). Class B parts
    /// are resolved to physical pages now, through `pages`; `ranges` is the
    /// caller's current snapshot. Returns the write's sequence number.
    pub fn record(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        range: Range,
        producer: Producer,
    ) -> u64 {
        self.append(|out, seq| resolve(out, seq, producer, ranges, pages, range))
    }

    /// Notes a write already known by physical page (xmem knows the
    /// section page it is mapping or unmapping).
    pub fn record_phys(&self, runs: &[PhysRange], producer: Producer) -> u64 {
        self.append(|out, seq| {
            for &r in runs.iter().filter(|r| r.len > 0) {
                push_phys(out, seq, producer, r, None);
            }
        })
    }

    /// Takes every write so far (see the module doc). Wave 23B
    /// ([`crate::w23b::on`]): the fast path, the same batch.
    pub fn drain(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        textures: &TextureIndex,
    ) -> Drained {
        self.drain_as(ranges, pages, textures, crate::w23b::on())
    }

    /// Tests: the fast drain with Wave 28B's texture filter as asked.
    #[cfg(test)]
    pub(crate) fn drain_fast_as(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        textures: &TextureIndex,
        w28: bool,
    ) -> Drained {
        self.drain_fast(ranges, pages, textures, w28)
    }

    /// [`drain`](Self::drain) by the path asked for (`fast`: Wave 23B's).
    pub fn drain_as(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        textures: &TextureIndex,
        fast: bool,
    ) -> Drained {
        if fast {
            return self.drain_fast(ranges, pages, textures, crate::w28b::on());
        }
        // One drain at a time; the lock also holds the spare vector.
        let mut spare = relock(&self.drain);
        let t0 = std::time::Instant::now();
        // Read first, then swap: a write numbered <= `upto` took its number
        // under its buffer lock, so the swap below waits for it and finds it.
        let upto = self.seq.0.load(Ordering::SeqCst);

        let mut items: Vec<Item> = Vec::new();
        let mut tex: Vec<Range> = Vec::new();
        let mut homeless: Vec<(u64, Range, Producer)> = Vec::new();
        {
            let mut registry = relock(&self.registry);
            registry.retain_mut(|buf| {
                // Decide first whether the thread is gone: the registry
                // holds the only reference, so nothing can append again, and
                // `get_mut` (an acquire) makes everything the thread
                // appended visible. Checking after the swap would be wrong
                // (a thread can append and exit between the two; found by
                // loom). A gone buffer is taken one last time and dropped.
                let gone = Arc::get_mut(buf).is_some();
                // The buffer gets the spare (empty, with capacity) and we
                // read what it held: the thread's lock is held for a swap.
                std::mem::swap(&mut *relock(&buf.entries), &mut *spare);
                for e in spare.drain(..) {
                    match e.body {
                        Body::Phys(r, arena) => items.push(Item::new(r, e.producer, arena)),
                        Body::Virt(r) => tex.push(r),
                        Body::Homeless(r) => homeless.push((e.seq, r, e.producer)),
                    }
                }
                !gone
            });
        }
        let t1 = std::time::Instant::now();
        let n_items = items.len();

        sort_items(&mut items);
        let want_tex = !textures.is_empty();
        let mut pushes: Vec<(PhysRange, bool)> = Vec::new();
        let mut written: Vec<(ArenaId, u64)> = Vec::new();
        let mut spans: Vec<Range> = Vec::new();
        // Collect unique page groups first so we can query PageTable in ONE
        // batched lock instead of 2×N locks per submission.
        let mut groups: Vec<(usize, usize, PhysPage)> = Vec::new();
        let mut i = 0;
        while i < items.len() {
            let page = items[i].page;
            let n = items[i..].iter().take_while(|it| it.page == page).count();
            groups.push((i, i + n, page));
            i += n;
        }
        let group_pages: Vec<PhysPage> = groups.iter().map(|g| g.2).collect();
        let need_aliases: Vec<bool> = groups
            .iter()
            .map(|&(lo, hi, _)| want_tex || items[lo..hi].iter().all(|it| it.arena.is_none()))
            .collect();
        let page_info = pages.backed_and_aliases(&group_pages, &need_aliases);
        for (&(lo, hi, _page), (backed, list)) in groups.iter().zip(page_info.iter()) {
            let group = &items[lo..hi];
            if *backed {
                let first = pushes.len();
                merge_group(group, &mut pushes);
                let bytes: u64 = pushes[first..].iter().map(|(r, _)| u64::from(r.len)).sum();
                let mut arena = group.iter().find_map(|it| it.arena);
                if arena.is_none() {
                    arena = list
                        .iter()
                        .find_map(|&va| ranges.lookup(va).map(|(_, h)| h.arena));
                }
                if let Some(a) = arena {
                    match written.iter_mut().find(|(id, _)| *id == a) {
                        Some((_, b)) => *b += bytes,
                        None => written.push((a, bytes)),
                    }
                }
            }
            if want_tex && !list.is_empty() {
                // The bytes of the page written, by any producer, at every
                // alias of the page now.
                spans.clear();
                spans.extend(group.iter().map(|it| Range {
                    start: it.start,
                    end: it.end,
                }));
                union_ranges(&mut spans);
                for &va in list.iter() {
                    tex.extend(spans.iter().map(|s| Range {
                        start: va + s.start,
                        end: va + s.end,
                    }));
                }
            }
        }
        for (arena, bytes) in written {
            ranges.note_written(arena, bytes);
        }
        let t2 = std::time::Instant::now();
        let (n_groups, n_tex) = (groups.len(), tex.len());

        let mut dirty_textures: Vec<(TextureId, Range)> = Vec::new();
        if want_tex {
            // The written bytes themselves are united first (touching or
            // overlapping only), then looked up in ONE batched lock.
            union_ranges(&mut tex);
            let mut found = textures.over_many(&tex);
            found.sort_unstable_by_key(|(id, r)| (*id, r.start, r.end));
            for (id, r) in found {
                match dirty_textures.last_mut() {
                    Some((last_id, last)) if *last_id == id && r.start < last.end + TEXTURE_GAP => {
                        last.end = last.end.max(r.end);
                    }
                    _ => dirty_textures.push((id, r)),
                }
            }
        }

        homeless.sort_by_key(|h| h.0); // stable: record order
        drain_counts(false, [n_items, n_groups, n_tex], [t0, t1, t2]);
        Drained {
            pushes,
            dirty_textures,
            homeless: homeless.into_iter().map(|(_, r, p)| (r, p)).collect(),
            upto,
        }
    }

    /// Wave 23B's drain ([`crate::w23b`]): [`drain`](Self::drain)'s batch,
    /// exactly, with
    /// - the class B runs sorted by one packed key (the same order);
    /// - each page's backing and aliases read into flat vectors under the
    ///   page table's lock (no `Vec` a page);
    /// - the arena of a page with none logged looked up once per home (the
    ///   last home found is kept: neighbouring pages share one);
    /// - a page with one run giving its span as is (no sort);
    /// - the texture look-up keeping the last region's bucket;
    /// - the scratch vectors kept with their capacity between drains.
    ///
    /// `w28` (Wave 28B, [`crate::w28b`]): a page's written bytes are listed
    /// for the texture look-up only at the aliases whose 64 KiB region a
    /// watched texture touches ([`TextureIndex::any_at`]); the dirty
    /// textures are the same (the module doc of `w28b`).
    fn drain_fast(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        textures: &TextureIndex,
        w28: bool,
    ) -> Drained {
        let mut spare = relock(&self.drain);
        let t0 = std::time::Instant::now();
        // As `drain`: read first, then swap.
        let upto = self.seq.0.load(Ordering::SeqCst);
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let Scratch {
            items,
            tex,
            groups,
            group_pages,
            need,
            backed,
            aliases,
            alias_ends,
            spans,
        } = &mut *sc;
        items.clear();
        tex.clear();
        let mut homeless: Vec<(u64, Range, Producer)> = Vec::new();
        {
            let mut registry = relock(&self.registry);
            registry.retain_mut(|buf| {
                // As `drain` (the order of the two steps matters: loom).
                let gone = Arc::get_mut(buf).is_some();
                std::mem::swap(&mut *relock(&buf.entries), &mut *spare);
                for e in spare.drain(..) {
                    match e.body {
                        Body::Phys(r, arena) => items.push(Item::new(r, e.producer, arena)),
                        Body::Virt(r) => tex.push(r),
                        Body::Homeless(r) => homeless.push((e.seq, r, e.producer)),
                    }
                }
                !gone
            });
        }
        let t1 = std::time::Instant::now();
        let n_items = items.len();

        sort_items_packed(items);
        let want_tex = !textures.is_empty();
        groups.clear();
        group_pages.clear();
        need.clear();
        let mut i = 0;
        while i < items.len() {
            let page = items[i].page;
            let mut j = i + 1;
            while j < items.len() && items[j].page == page {
                j += 1;
            }
            groups.push((i as u32, j as u32));
            group_pages.push(page);
            need.push(want_tex || items[i..j].iter().all(|it| it.arena.is_none()));
            i = j;
        }
        pages.backed_and_aliases_flat(group_pages, need, backed, aliases, alias_ends);
        let mut pushes: Vec<(PhysRange, bool)> = Vec::with_capacity(items.len());
        let mut written: Vec<(ArenaId, u64)> = Vec::new();
        // The last home found: (its range, its arena).
        let mut home: Option<(Range, ArenaId)> = None;
        let mut arena_of = |va: u64| -> Option<ArenaId> {
            if let Some((r, a)) = home
                && r.contains(va)
            {
                return Some(a);
            }
            let (r, h) = ranges.lookup(va)?;
            home = Some((r, h.arena));
            Some(h.arena)
        };
        let mut alias_start = 0usize;
        let (mut tex_kept, mut tex_skipped) = (0u64, 0u64);
        // Wave 28B: an alias whose region no texture touches finds nothing.
        let wanted = |va: u64, kept: &mut u64, skipped: &mut u64| -> bool {
            if !w28 || textures.any_at(va) {
                *kept += 1;
                true
            } else {
                *skipped += 1;
                false
            }
        };
        for (k, &(lo, hi)) in groups.iter().enumerate() {
            let group = &items[lo as usize..hi as usize];
            let alias_end = alias_ends[k] as usize;
            let list = &aliases[alias_start..alias_end];
            alias_start = alias_end;
            if backed[k] {
                let first = pushes.len();
                merge_group(group, &mut pushes);
                let bytes: u64 = pushes[first..].iter().map(|(r, _)| u64::from(r.len)).sum();
                let mut arena = group.iter().find_map(|it| it.arena);
                if arena.is_none() {
                    arena = list.iter().find_map(|&va| arena_of(va));
                }
                if let Some(a) = arena {
                    match written.iter_mut().find(|(id, _)| *id == a) {
                        Some((_, b)) => *b += bytes,
                        None => written.push((a, bytes)),
                    }
                }
            }
            if want_tex && !list.is_empty() {
                // As `drain`: the page's written bytes at every alias.
                if let [it] = group {
                    for &va in list {
                        if !wanted(va, &mut tex_kept, &mut tex_skipped) {
                            continue;
                        }
                        tex.push(Range {
                            start: va + it.start,
                            end: va + it.end,
                        });
                    }
                } else if !w28 || list.iter().any(|&va| textures.any_at(va)) {
                    spans.clear();
                    spans.extend(group.iter().map(|it| Range {
                        start: it.start,
                        end: it.end,
                    }));
                    union_ranges(spans);
                    for &va in list {
                        if !wanted(va, &mut tex_kept, &mut tex_skipped) {
                            continue;
                        }
                        tex.extend(spans.iter().map(|s| Range {
                            start: va + s.start,
                            end: va + s.end,
                        }));
                    }
                } else {
                    tex_skipped += list.len() as u64;
                }
            }
        }
        for (arena, bytes) in written {
            ranges.note_written(arena, bytes);
        }
        let t2 = std::time::Instant::now();
        let (n_groups, n_tex) = (groups.len(), tex.len());

        let mut dirty_textures: Vec<(TextureId, Range)> = Vec::new();
        if want_tex {
            union_ranges(tex);
            let mut found = textures.over_many_sorted(tex);
            found.sort_unstable_by_key(|(id, r)| (*id, r.start, r.end));
            for (id, r) in found {
                match dirty_textures.last_mut() {
                    Some((last_id, last)) if *last_id == id && r.start < last.end + TEXTURE_GAP => {
                        last.end = last.end.max(r.end);
                    }
                    _ => dirty_textures.push((id, r)),
                }
            }
        }
        // Big batches give their memory back (a burst must not pin it).
        const KEEP: usize = 1 << 16;
        if items.capacity() > KEEP {
            *items = Vec::new();
        }
        if tex.capacity() > 4 * KEEP {
            *tex = Vec::new();
        }
        if aliases.capacity() > 4 * KEEP {
            *aliases = Vec::new();
        }
        drop(sc);

        homeless.sort_by_key(|h| h.0); // stable: record order
        {
            use crate::w28b::{C_DRAIN_SORT_NS, C_DRAIN_TEX_NS, C_TEX_KEPT, C_TEX_SKIPPED, add};
            add(w28, C_DRAIN_SORT_NS, (t2 - t1).as_nanos() as u64);
            add(w28, C_DRAIN_TEX_NS, t2.elapsed().as_nanos() as u64);
            add(w28, C_TEX_KEPT, tex_kept);
            add(w28, C_TEX_SKIPPED, tex_skipped);
        }
        drain_counts(true, [n_items, n_groups, n_tex], [t0, t1, t2]);
        Drained {
            pushes,
            dirty_textures,
            homeless: homeless.into_iter().map(|(_, r, p)| (r, p)).collect(),
            upto,
        }
    }

    /// The class B runs logged on `pages` and not yet drained, with
    /// exactness, without draining them (any thread; for
    /// `OwnershipTable::acquire_for_cpu`: they are pushed before a page's
    /// copy-back so the copy-back can't overwrite them). Cost: the logged
    /// entries, not the pages.
    pub fn pending_on(&self, pages: &[PhysPage]) -> Vec<(PhysRange, bool)> {
        if pages.is_empty() {
            return Vec::new();
        }
        let mut wanted = pages.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        let mut items: Vec<Item> = Vec::new();
        {
            let registry = relock(&self.registry);
            for buf in registry.iter() {
                let entries = relock(&buf.entries);
                items.extend(entries.iter().filter_map(|e| match e.body {
                    Body::Phys(r, arena) if wanted.binary_search(&r.page).is_ok() => {
                        Some(Item::new(r, e.producer, arena))
                    }
                    _ => None,
                }));
            }
        }
        sort_items(&mut items);
        let mut out = Vec::new();
        let mut i = 0;
        while i < items.len() {
            let page = items[i].page;
            let n = items[i..].iter().take_while(|it| it.page == page).count();
            merge_group(&items[i..i + n], &mut out);
            i += n;
        }
        out
    }

    /// The last sequence number handed out.
    pub fn seq(&self) -> u64 {
        self.seq.0.load(Ordering::SeqCst)
    }
}

impl Default for WriteLog {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Backing;
    use crate::{ArenaId, Class, Home, Kind, SectionId};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;
    const CLASS_A: Range = Range::new(0x1_0000_0000, 0x10_0000);
    const CLASS_C: Range = Range::new(0x2_0000_0000, 0x10_0000);

    fn ph(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    struct World {
        ranges: RangeTable,
        pages: PageTable,
        tex: TextureIndex,
    }

    /// Class A, class C and a class B placeholder over the whole pool
    /// window; phys page 0 mapped at A and A + 16 MiB (an alias) and backed;
    /// phys page 1 mapped at A + 64 KiB, not backed.
    fn world() -> World {
        let mut ranges = RangeTable::new();
        let h = |class, kind, arena| Home {
            class,
            kind,
            arena: ArenaId(arena),
            offset: 0,
        };
        ranges
            .insert(CLASS_A, h(Class::InPlace, Kind::PcCached, 1))
            .unwrap();
        ranges
            .insert(CLASS_C, h(Class::CardArena, Kind::CardMapped, 2))
            .unwrap();
        ranges
            .insert(POOL, h(Class::Section, Kind::CardOnly, 3))
            .unwrap();
        let pages = PageTable::new(POOL);
        pages.map(A, ph(0));
        pages.map(A + 0x100_0000, ph(0));
        pages.map(A + 0x1_0000, ph(1));
        pages.set_backing(ph(0), Backing { block: 0, page: 0 });
        pages.take_binds();
        World {
            ranges,
            pages,
            tex: TextureIndex::new(),
        }
    }

    impl World {
        fn rec(&self, log: &WriteLog, r: Range, p: Producer) -> u64 {
            log.record(&self.ranges, &self.pages, r, p)
        }
        fn drain(&self, log: &WriteLog) -> Drained {
            log.drain(&self.ranges, &self.pages, &self.tex)
        }
    }

    #[test]
    fn writes_through_two_aliases_push_one_page() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A, 0x100), Producer::Hle);
        w.rec(&log, Range::new(A + 0x100_0100, 0x100), Producer::Hle);
        let d = w.drain(&log);
        assert_eq!(
            d.pushes,
            vec![(
                PhysRange {
                    page: ph(0),
                    offset: 0,
                    len: 0x200
                },
                true
            )]
        );
        assert_eq!(d.upto, 2);
        assert_eq!(w.ranges.counters(ArenaId(3)).written, 0x200);
    }

    #[test]
    fn a_write_through_a_momentary_view_survives_its_unmap() {
        let log = WriteLog::new();
        let w = world();
        w.pages.map(A + 0x10_0000, ph(0));
        w.rec(
            &log,
            Range::new(A + 0x10_0000, 0x40),
            Producer::TitleHook(3),
        );
        w.pages.unmap(A + 0x10_0000);
        let d = w.drain(&log);
        assert_eq!(d.pushes.len(), 1);
        assert!(d.homeless.is_empty());
    }

    #[test]
    fn unbacked_pages_push_nothing_and_holes_are_homeless() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A + 0x1_0000, 0x40), Producer::Hle); // unbacked
        w.rec(&log, Range::new(A + 0x5_0000, 0x40), Producer::Hle); // unmapped
        w.rec(&log, Range::new(0x10, 0x40), Producer::DirectStorage); // no home
        let d = w.drain(&log);
        assert!(d.pushes.is_empty());
        assert_eq!(
            d.homeless,
            vec![
                (Range::new(A + 0x5_0000, 0x40), Producer::Hle),
                (Range::new(0x10, 0x40), Producer::DirectStorage),
            ]
        );
    }

    #[test]
    fn exact_and_inexact_runs_stay_apart() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A + 0x20, 0x10), Producer::TitleHook(1));
        w.rec(&log, Range::new(A, 0x1_0000), Producer::Guard);
        w.rec(&log, Range::new(A + 0x80, 0x10), Producer::Hle);
        let d = w.drain(&log);
        let run = |offset, len| PhysRange {
            page: ph(0),
            offset,
            len,
        };
        assert_eq!(
            d.pushes,
            vec![
                (run(0x20, 0x10), true), // the gap 0x30..0x80 is not bridged
                (run(0x80, 0x10), true),
                (run(0, 0x1_0000), false),
            ]
        );
    }

    #[test]
    fn class_a_and_c_writes_dirty_their_textures_and_push_nothing() {
        let log = WriteLog::new();
        let w = world();
        w.tex.watch(TextureId(1), Range::new(CLASS_A.start, 0x1000));
        w.tex
            .watch(TextureId(2), Range::new(CLASS_C.start + 0x8000, 0x1000));
        w.rec(&log, Range::new(CLASS_A.start + 0x10, 0x10), Producer::Hle);
        w.rec(&log, Range::new(CLASS_A.start + 0x30, 0x10), Producer::Hle);
        w.rec(
            &log,
            Range::new(CLASS_C.start + 0x7F00, 0x200),
            Producer::DirectStorage,
        );
        let d = w.drain(&log);
        assert!(d.pushes.is_empty());
        assert!(d.homeless.is_empty());
        assert_eq!(
            d.dirty_textures,
            vec![
                (TextureId(1), Range::new(CLASS_A.start + 0x10, 0x30)),
                (TextureId(2), Range::new(CLASS_C.start + 0x8000, 0x100)),
            ]
        );
    }

    #[test]
    fn a_class_b_write_through_any_alias_dirties_the_texture_at_another() {
        let log = WriteLog::new();
        let w = world();
        // The texture lies at the alias A + 16 MiB; the write goes through a
        // momentary view of the same physical page, already unmapped.
        w.tex
            .watch(TextureId(7), Range::new(A + 0x100_0000, 0x1_0000));
        w.pages.map(A + 0x20_0000, ph(0));
        w.rec(
            &log,
            Range::new(A + 0x20_0040, 0x20),
            Producer::DirectStorage,
        );
        w.pages.unmap(A + 0x20_0000);
        let d = w.drain(&log);
        assert_eq!(
            d.dirty_textures,
            vec![(TextureId(7), Range::new(A + 0x100_0040, 0x20))]
        );
    }

    #[test]
    fn pending_on_sees_undrained_runs_without_taking_them() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A + 0x10, 0x10), Producer::Hle);
        log.record_phys(
            &[PhysRange {
                page: ph(1),
                offset: 0,
                len: 0x1_0000,
            }],
            Producer::XmemUnmap,
        );
        let p = log.pending_on(&[ph(0)]);
        assert_eq!(
            p,
            vec![(
                PhysRange {
                    page: ph(0),
                    offset: 0x10,
                    len: 0x10
                },
                true
            )]
        );
        assert_eq!(w.drain(&log).pushes.len(), 1); // still there to drain
        assert!(log.pending_on(&[ph(0)]).is_empty());
    }

    #[test]
    fn record_from_many_threads_loses_nothing() {
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        let hs: Vec<_> = (0..8u64)
            .map(|i| {
                let (log, w) = (log.clone(), w.clone());
                std::thread::spawn(move || {
                    for j in 0..100u64 {
                        w.rec(
                            &log,
                            Range::new(A + (i * 100 + j) * 0x40, 0x40),
                            Producer::Hle,
                        );
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(log.seq(), 800);
        let d = w.drain(&log);
        assert_eq!(d.upto, 800);
        // 800 touching writes on one page: one run, nothing lost.
        assert_eq!(d.pushes.len(), 1);
        assert_eq!(d.pushes[0].0.offset, 0);
        assert_eq!(u64::from(d.pushes[0].0.len), 800 * 0x40);
    }

    #[test]
    fn records_during_a_drain_land_in_this_drain_or_the_next() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let writer = {
            let (log, w, stop) = (log.clone(), w.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    w.rec(&log, Range::new(A + (n % 512) * 0x80, 0x80), Producer::Hle);
                    n += 1;
                }
                n
            })
        };
        let mut upto = 0;
        for _ in 0..200 {
            let d = w.drain(&log);
            assert!(d.upto >= upto, "upto went back");
            upto = d.upto;
        }
        stop.store(true, Ordering::Relaxed);
        let n = writer.join().unwrap();
        let last = w.drain(&log);
        // Once the writer has stopped, one drain is current to its last write.
        assert_eq!(last.upto, n);
        assert!(w.drain(&log).pushes.is_empty());
    }

    fn run(page: PhysPage, offset: u32, len: u32) -> PhysRange {
        PhysRange { page, offset, len }
    }

    #[test]
    fn a_write_across_a_page_boundary_through_an_alias_pushes_both_pages() {
        let log = WriteLog::new();
        let w = world();
        // Page 2 shows right after the alias of page 0 (A + 16 MiB), and is
        // backed too.
        w.pages.map(A + 0x101_0000, ph(2));
        w.pages.set_backing(ph(2), Backing { block: 0, page: 2 });
        w.pages.take_binds();
        w.tex
            .watch(TextureId(5), Range::new(A + 0x100_0000, 0x2_0000));
        // 0x100 bytes either side of the boundary, written through the alias.
        w.rec(
            &log,
            Range::new(A + 0x100_FF00, 0x200),
            Producer::TitleHook(9),
        );
        let d = w.drain(&log);
        assert_eq!(
            d.pushes,
            vec![
                (run(ph(0), 0xFF00, 0x100), true),
                (run(ph(2), 0, 0x100), true)
            ]
        );
        // The texture lies at the alias of page 0 and at the (only) view of
        // page 2: the two pieces touch and are one report.
        assert_eq!(
            d.dirty_textures,
            vec![(TextureId(5), Range::new(A + 0x100_FF00, 0x200))]
        );
        assert!(d.homeless.is_empty());
        assert_eq!(w.ranges.counters(ArenaId(3)).written, 0x200);
    }

    #[test]
    fn a_write_from_class_a_into_class_b_is_cut_at_the_home_boundary() {
        let log = WriteLog::new();
        let mut w = world();
        // Class A ends where the class B window begins.
        let below = Range::new(A - 0x1000, 0x1000);
        w.ranges
            .insert(
                below,
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap();
        w.tex.watch(TextureId(1), below);
        w.tex.watch(TextureId(2), Range::new(A, 0x1000));
        w.rec(&log, Range::new(A - 0x100, 0x200), Producer::Hle);
        let d = w.drain(&log);
        assert_eq!(d.pushes, vec![(run(ph(0), 0, 0x100), true)]);
        assert_eq!(
            d.dirty_textures,
            vec![
                (TextureId(1), Range::new(A - 0x100, 0x100)),
                (TextureId(2), Range::new(A, 0x100)),
            ]
        );
        assert!(d.homeless.is_empty());
        // Only the class B part moved: class A's bytes are the title's own.
        assert_eq!(w.ranges.counters(ArenaId(3)).written, 0x100);
        assert_eq!(w.ranges.counters(ArenaId(1)).written, 0);
    }

    #[test]
    fn writes_of_a_thread_that_exited_before_the_drain_are_drained() {
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        {
            let (log, w) = (log.clone(), w.clone());
            std::thread::spawn(move || {
                w.rec(&log, Range::new(A + 0x40, 0x40), Producer::Hle);
                w.rec(&log, Range::new(CLASS_A.start, 0x10), Producer::Hle);
            })
            .join()
            .unwrap();
        }
        // The thread is gone; its writes are still pending and still drain.
        assert_eq!(
            log.pending_on(&[ph(0)]),
            vec![(run(ph(0), 0x40, 0x40), true)]
        );
        w.tex.watch(TextureId(4), Range::new(CLASS_A.start, 0x1000));
        let d = w.drain(&log);
        assert_eq!(d.upto, 2);
        assert_eq!(d.pushes, vec![(run(ph(0), 0x40, 0x40), true)]);
        assert_eq!(
            d.dirty_textures,
            vec![(TextureId(4), Range::new(CLASS_A.start, 0x10))]
        );
        // Its emptied buffer is forgotten (only this test's thread could
        // still hold one, and it has recorded nothing).
        assert_eq!(log.registry.lock().unwrap().len(), 0);
        assert!(w.drain(&log).pushes.is_empty());
    }

    #[test]
    fn neighbouring_stores_are_one_log_entry() {
        // The log grows with the bytes written, not with the stores: a
        // stream of touching stores is one entry, so a drain can't fall
        // behind a writer that never stops.
        let log = WriteLog::new();
        let w = world();
        for n in 0..512u64 {
            w.rec(&log, Range::new(A + n * 0x80, 0x80), Producer::Hle);
        }
        w.rec(&log, Range::new(A + 0x1_0000, 0x10), Producer::Hle); // another page
        let held: usize = log
            .registry
            .lock()
            .unwrap()
            .iter()
            .map(|b| b.entries.lock().unwrap().len())
            .sum();
        assert_eq!(held, 2);
        assert_eq!(log.seq(), 513);
        let d = w.drain(&log);
        assert_eq!(d.upto, 513);
        assert_eq!(d.pushes, vec![(run(ph(0), 0, 0x1_0000), true)]);
    }

    #[test]
    fn two_logs_on_one_thread_do_not_mix() {
        let (one, two) = (WriteLog::new(), WriteLog::new());
        let w = world();
        w.rec(&one, Range::new(A, 0x10), Producer::Hle);
        w.rec(&two, Range::new(A + 0x100, 0x10), Producer::Hle);
        w.rec(&one, Range::new(A + 0x10, 0x10), Producer::Hle);
        assert_eq!(w.drain(&one).pushes, vec![(run(ph(0), 0, 0x20), true)]);
        assert_eq!(w.drain(&two).pushes, vec![(run(ph(0), 0x100, 0x10), true)]);
        assert_eq!((one.seq(), two.seq()), (2, 1));
    }

    #[test]
    fn a_gap_before_a_home_is_homeless_up_to_the_home() {
        let log = WriteLog::new();
        let w = world();
        // 0x2000 bytes below the window (no home), then 0x40 inside it.
        let s = w.rec(&log, Range::new(A - 0x2000, 0x2040), Producer::Hle);
        assert_eq!(s, 1);
        // An empty write takes a number and logs nothing.
        assert_eq!(w.rec(&log, Range::new(A, 0), Producer::Hle), 2);
        let d = w.drain(&log);
        assert_eq!(d.upto, 2);
        assert_eq!(
            d.homeless,
            vec![(Range::new(A - 0x2000, 0x2000), Producer::Hle)]
        );
        assert_eq!(d.pushes, vec![(run(ph(0), 0, 0x40), true)]);
    }

    #[test]
    fn a_class_b_write_over_unmapped_pages_is_one_homeless_range() {
        let log = WriteLog::new();
        let w = world();
        // Pages 3..5 past the mapped ones: two unmapped pages, one report.
        w.rec(&log, Range::new(A + 0x3_FFF0, 0x1_0020), Producer::Hle);
        let d = w.drain(&log);
        assert!(d.pushes.is_empty());
        assert_eq!(
            d.homeless,
            vec![(Range::new(A + 0x3_FFF0, 0x1_0020), Producer::Hle)]
        );
    }

    /// 1M records from 8 threads; prints ns per record (numbers only count
    /// on Windows; WP-M2's bench).
    #[test]
    #[ignore = "WP-M2 bench: run by name"]
    fn bench_record_8_threads() {
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        let t0 = std::time::Instant::now();
        let hs: Vec<_> = (0..8u64)
            .map(|i| {
                let (log, w) = (log.clone(), w.clone());
                std::thread::spawn(move || {
                    for j in 0..125_000u64 {
                        let at = if j % 2 == 0 { A } else { CLASS_A.start };
                        w.rec(
                            &log,
                            Range::new(at + ((i + j) % 1024) * 0x40, 0x40),
                            Producer::Hle,
                        );
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        let ns = t0.elapsed().as_nanos() as f64 * 8.0 / 1e6;
        eprintln!("record: {ns:.1} thread-ns per record (8 threads, 1M)");
        assert_eq!(log.seq(), 1_000_000);
    }
}
