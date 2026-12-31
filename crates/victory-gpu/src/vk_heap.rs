//! Title-visible memory under the Vulkan backend:
//! package WP-M18 (vk-mem). Spec: victory-notes/vk/mem-M18-high-band.md.
//!
//! # Why
//!
//! Memory the title gets from `XMemAllocDefault` (and `Memory::new` for heaps,
//! `allocate_upload`) lay in the Rust heap, above 2^41, and nothing told the
//! arena glue about it, so a buffer there resolved to `Miss::Homeless` and the
//! card couldn't read it (run 1117: copy sources and descriptors at 0x201…).
//! Those addresses also break the 40-bit rule (research §2a).
//!
//! # What
//!
//! Under vk, those paths allocate from regions reserved once in
//! `[2^37, 2^40)` (above the class B window, below 2^40), one per
//! [`Purpose`], carved into slabs of [`SLAB`] bytes. Each slab is committed
//! whole and reported to the glue as one class A reservation
//! (`Arenas::on_reserved` + `on_committed`), so the glue's lazy `HostImport`
//! covers it once, with no growth churn. A block bigger than [`DEDICATED`]
//! gets a reservation of its own. Buffers and other memory live in separate
//! slabs, so naming a buffer never pins the texture bytes of another
//! allocation. A freed block returns to its slab's free list only once the
//! card has passed the epoch of the free ([`Later::after_latest`], over
//! `Retire::after`); a dedicated block's home goes at once and its import is
//! retired at that epoch.
//!
//! # The CPU's writes
//!
//! Nothing under vk fed the engine's write log with the CPU's writes to
//! class A memory (only DirectStorage and copy-back call `Engine::record`;
//! nothing else asks the write watch there), so a texture whose source bytes are
//! class A never learned they changed. The `Other` region (where textures
//! live) is reserved with `MEM_WRITE_WATCH`, and so is every reservation xmem
//! places for the title (WP-M20a: run 1120's intro-movie planes live in the
//! title's own class A reservations, which nothing read). [`harvest_writes`],
//! once per `ExecuteCommandLists` on the title thread, reads and resets the
//! watch over the **source ranges of the live textures** in those two kinds of
//! memory (`sources.rs`: merged at 4 KiB, never across a reservation; added at
//! a texture's create, removed at its Release) and tells the engine which
//! textures lie over the written pages (`Engine::mark_textures`). Memory with
//! no texture over it is never asked about, except the gaps inside a span.
//!
//! **Cost (WP-M20d, run 1123, measured on the real OS):** a `GetWriteWatch` call
//! costs ~0.75 µs per MiB it covers, whatever is written (491-576 µs over
//! 659 MiB, ~3 µs for a call over nothing), and the per-range version made 232
//! calls an Execute. So: one call per reservation span (`ranges.rs`), and the
//! per-Execute pass reads only the **hot** textures (new ones, and ones a read
//! found written in the last `VICTORY_VK_HARVEST_HOT` passes, default 120); a
//! background thread reads all of them every `VICTORY_VK_HARVEST_COLD_MS`
//! (default 50) and makes what it finds hot. A write to a cold texture is
//! seen one sweep late, never lost. Knobs: `VICTORY_VK_HARVEST_COLD_MS=0`
//! (no thread; every `VICTORY_VK_HARVEST_COLD_EVERY`-th pass reads all, 8 by
//! default, 1 = every pass, no tiers), `VICTORY_VK_HARVEST_GAP_MB` (the gap that
//! splits a span, 64). Nothing else reads these dirty bits (`crate::watch`
//! asks for one caller, `descriptor.rs`'s tracker of the title's placed
//! shader-visible descriptor heaps, which are class B placeholders, never a
//! texture's source; victory-mem's `written_pages` has test callers only), so
//! the reset is ours.
//!
//! Everything that needs the OS or the card goes through [`Space`] and
//! [`Later`], so the allocator runs on the CPU against fakes.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::vk_arenas::{Arenas, Held, POOL_END};

mod large;
mod prints;
mod ranges;
mod sources;
pub(crate) use large::{large_pool, large_pool_gone};
use ranges::SourceRanges;
use sources::BY_PAGE;
pub(crate) use sources::{GRAIN, SourceClass, WATCHED};

/// The regions are reserved inside `[REGION_LOWEST, REGION_HIGHEST)`: above
/// the class B pool window `[0, 2^37)`, below the 40-bit line.
pub(crate) const REGION_LOWEST: u64 = POOL_END;
pub(crate) const REGION_HIGHEST: u64 = 1 << 40;
/// Address space reserved once per region (`VICTORY_VK_HEAP_RESERVE_GB`).
pub(crate) const RESERVE: u64 = 32 << 30;
/// A slab: committed whole, one class A reservation (`VICTORY_VK_HEAP_SLAB_MB`).
pub(crate) const SLAB: u64 = 32 << 20;
/// A block over this gets its own reservation (`VICTORY_VK_HEAP_DEDICATED_MB`).
pub(crate) const DEDICATED: u64 = 8 << 20;
/// What the OS and the glue's reservations are made in.
const PAGE64: u64 = 64 << 10;
/// What a slab is reported to the glue as: committed class A (the title's
/// own bits for it).
const A_PROTECT: u32 = 0x2004;
const A_COMMIT: u32 = 0x3000;
/// Logged in full: the first this many events of a kind.
const LOGGED: u32 = 16;
/// A texture is hot for this many harvest passes after its creation or its last
/// find (`VICTORY_VK_HARVEST_HOT`), and, with no sweep thread, every this-many-th
/// pass reads every texture (`VICTORY_VK_HARVEST_COLD_EVERY`; 1: every pass, no
/// tiers). Run 1123's shape (361 textures, 659 MB) costs ~0.5 ms to read whole.
const HOT_PASSES: u64 = 120;
const COLD_EVERY: u64 = 8;
/// The sweep thread's period (`VICTORY_VK_HARVEST_COLD_MS`; 0: no thread).
const COLD_MS: u64 = 50;
/// The OS's `MEM_WRITE_WATCH` (a reservation allocation type) and
/// `WRITE_WATCH_FLAG_RESET` (`GetWriteWatch`: clear what was read).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// What a block is for. The card names `Buffer` memory (and imports its
/// slab); `Other` (textures, unknown callers) is never named as a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Purpose {
    Buffer,
    Other,
}

impl Purpose {
    fn index(self) -> usize {
        match self {
            Purpose::Buffer => 0,
            Purpose::Other => 1,
        }
    }
}

/// A block handed out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub at: u64,
    /// Bytes: the size asked, rounded up to the alignment asked (at least 16).
    pub len: u64,
    /// The pages were never used before, so they are zero: the caller may
    /// skip zeroing. A reused block is not fresh.
    pub fresh: bool,
}

/// Address space and commit, the OS side (a fake in tests).
pub(crate) trait Space: Send + Sync + 'static {
    /// Reserves `len` bytes (64 KiB aligned) inside `[lowest, highest)`;
    /// `watch`: with write watching (`MEM_WRITE_WATCH`).
    fn reserve(&self, len: u64, lowest: u64, highest: u64, watch: bool) -> Option<u64>;
    /// Commits `[at, at + len)` of what `reserve` gave; `false` on failure.
    fn commit(&self, at: u64, len: u64) -> bool;
    /// Decommits `[at, at + len)`.
    fn decommit(&self, at: u64, len: u64);
    /// The runs of pages written inside `[at, at + len)` (inside one watched
    /// reservation) since the last call, appended to `out` as `(start,
    /// bytes)`, adjacent pages merged; the watch is reset over the range.
    /// `false`: the OS refused (the range is not write-watched memory); what
    /// was read before the refusal is in `out` all the same.
    fn take_dirty(&self, at: u64, len: u64, out: &mut Vec<(u64, u64)>) -> bool;
    /// Whether the kernel write-watches the page at `at` (one `GetWriteWatch`
    /// call that resets nothing): `MEM_WRITE_WATCH` was in the reservation's
    /// allocation type. xmem sets it only for a reservation it places at an
    /// address of its own choosing.
    fn is_watched(&self, at: u64) -> bool;
    /// Whether the page at `at` is one of the host's 2 MiB pages (always
    /// committed and locked).
    fn is_large(&self, _at: u64) -> bool {
        false
    }
    /// A hash of the 4 KiB at `at`, in memory [`Space::is_large`] holds for.
    fn print(&self, _at: u64) -> u128 {
        0
    }
    /// The hashes of the 4 KiB pages that hold `[start, end)`, in order, with
    /// no lock of the caller's; `false`: the memory is no longer the title's.
    fn prints(&self, start: u64, end: u64, out: &mut Vec<u128>) -> bool {
        out.extend(
            (start / GRAIN * GRAIN..end)
                .step_by(GRAIN as usize)
                .map(|p| self.print(p)),
        );
        true
    }
}

/// "After the card is past everything submitted so far", the card side.
pub(crate) trait Later: Send + Sync + 'static {
    /// Runs `f` once the epoch that is the latest submitted now has passed.
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>);
}

/// Live counters (what is held now) and all-time ones (`allocs`, `frees`,
/// `refused`, `foreign_frees`, `fresh`, `harvest_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapCounters {
    pub allocs: u64,
    pub frees: u64,
    /// Bytes of blocks not freed (a freed block leaves this at once, before
    /// it is reusable).
    pub live_bytes: u64,
    /// Slabs and their bytes.
    pub slabs: u64,
    pub slab_bytes: u64,
    /// Dedicated reservations held, and their bytes.
    pub dedicated: u64,
    pub dedicated_bytes: u64,
    /// Frees waiting for the card.
    pub pending_frees: u64,
    /// Allocations refused for want of room (the caller used the Rust heap).
    pub refused: u64,
    /// `free` calls for an address inside a region that isn't a live block.
    pub foreign_frees: u64,
    /// Allocations whose pages were fresh (zeroing skipped).
    pub fresh: u64,
    /// `harvest_writes` calls that found written pages, the runs and pages.
    pub harvest_calls: u64,
    pub harvest_runs: u64,
    pub harvest_pages: u64,
}

/// Where a title allocation gets its memory ([`route`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// From the region, for this purpose.
    Region(Purpose),
    /// As before (the Rust heap, or `XMemVirtualAlloc`).
    Rust,
}

/// The memory type of XMem allocation attributes: bits 29-32 (`xmem.h`,
/// `XALLOC_ATTRIBUTES`: object type 0-13, page size 14-15, allocator id
/// 16-23, alignment 24-28, memory type 29-32, 32-bit mapping 33).
pub(crate) fn memory_type(attributes: u64) -> u32 {
    (attributes >> 29 & 0xf) as u32
}

/// Whether a memory type is a graphics type (`XALLOC_MEMTYPE_GRAPHICS_*`:
/// 1 to 6 and 0xA to 0xC): memory the card may be handed. Not the cacheable
/// CPU heap (0) and not physical memory (7 to 9).
pub(crate) fn is_graphics_type(memory_type: u32) -> bool {
    matches!(memory_type, 1..=6 | 0xa..=0xc)
}

/// Bit 33 of the attributes: a 32-bit address (an `XMemVirtualAlloc`).
const ADDRESS_32BIT: u64 = 1 << 33;

/// Where an `XMemAllocDefault` (the general path) with these `attributes`
/// goes; `purpose`: what a caller set on this thread ([`with_purpose`]:
/// `for_resource` around the title's hook). Only memory the card can name uses
/// the region: most of this path is the title's CPU heap, which the card never
/// sees, so it takes a caller that says what it is for, or attributes that
/// name a graphics memory type (then `Other`: written by the CPU, perhaps
/// textures'). All the rest stays in the Rust heap.
pub(crate) fn route(attributes: u64, purpose: Option<Purpose>) -> Route {
    match purpose {
        _ if attributes & ADDRESS_32BIT != 0 => Route::Rust,
        Some(p) => Route::Region(p),
        None if is_graphics_type(memory_type(attributes)) => Route::Region(Purpose::Other),
        None => Route::Rust,
    }
}

/// Sizes and limits; the defaults are the constants, the global heap reads
/// the environment.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub reserve: u64,
    pub slab: u64,
    pub dedicated: u64,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            reserve: RESERVE,
            slab: SLAB,
            dedicated: DEDICATED,
        }
    }
}

impl Config {
    fn from_env() -> Config {
        fn knob(name: &str, unit: u64, default: u64) -> u64 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&v| v > 0)
                .map_or(default, |v| v.saturating_mul(unit))
        }
        let d = Config::default();
        let slab = knob("VICTORY_VK_HEAP_SLAB_MB", 1 << 20, d.slab).next_multiple_of(PAGE64);
        Config {
            reserve: knob("VICTORY_VK_HEAP_RESERVE_GB", 1 << 30, d.reserve)
                .next_multiple_of(PAGE64),
            slab,
            dedicated: knob("VICTORY_VK_HEAP_DEDICATED_MB", 1 << 20, d.dedicated).min(slab),
        }
    }
}

/// Adds `[start, start + len)` to a map of disjoint free ranges, merging
/// what touches it.
fn insert_free(free: &mut BTreeMap<u64, u64>, start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let (mut start, mut end) = (start, start + len);
    if let Some((&s, &l)) = free.range(..=start).next_back()
        && s + l >= start
    {
        free.remove(&s);
        start = s;
        end = end.max(s + l);
    }
    while let Some((&s, &l)) = free.range(start..).next()
        && s <= end
    {
        free.remove(&s);
        end = end.max(s + l);
    }
    free.insert(start, end - start);
}

/// The first place in `free` for `len` bytes aligned to `align`: taken out of
/// it, the rest left. The aligned address.
fn take_free(free: &mut BTreeMap<u64, u64>, len: u64, align: u64) -> Option<u64> {
    let (s, l, a) = free.iter().find_map(|(&s, &l)| {
        let a = s.next_multiple_of(align);
        (a + len <= s + l).then_some((s, l, a))
    })?;
    free.remove(&s);
    if a > s {
        free.insert(s, a - s);
    }
    if a + len < s + l {
        free.insert(a + len, s + l - a - len);
    }
    Some(a)
}

/// One address-space region (a purpose's): reserved once, carved from `cursor`.
struct Region {
    base: u64,
    len: u64,
    /// The first address never carved.
    cursor: u64,
    /// Ranges carved and given back (freed dedicated blocks), merged.
    free: BTreeMap<u64, u64>,
}

struct Slab {
    at: u64,
    purpose: Purpose,
    /// Free ranges inside the slab (freed blocks the card is past, and gaps).
    free: BTreeMap<u64, u64>,
    /// The first byte never handed out: `[bump, at + slab)` is fresh.
    bump: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Slab(usize),
    Dedicated,
}

#[derive(Clone, Copy)]
struct Live {
    len: u64,
    /// The reservation's bytes (dedicated).
    res: u64,
    kind: Kind,
    purpose: Purpose,
}

#[derive(Default)]
struct State {
    regions: [Option<Region>; 2],
    slabs: Vec<Slab>,
    live: HashMap<u64, Live>,
    counters: HeapCounters,
    refused_logged: u32,
}

impl State {
    fn region_of(&self, at: u64) -> bool {
        self.regions
            .iter()
            .flatten()
            .any(|r| at >= r.base && at < r.base + r.len)
    }

    /// `len` bytes aligned to `align` from a slab of `purpose`: the free
    /// lists first (any slab), then a slab's fresh end.
    fn take_from_slabs(
        &mut self,
        purpose: Purpose,
        len: u64,
        align: u64,
        slab: u64,
    ) -> Option<Block> {
        let mut found = self
            .slabs
            .iter_mut()
            .enumerate()
            .filter(|(_, s)| s.purpose == purpose)
            .find_map(|(i, s)| take_free(&mut s.free, len, align).map(|at| (i, at, false)));
        if found.is_none() {
            found = self
                .slabs
                .iter_mut()
                .enumerate()
                .filter(|(_, s)| s.purpose == purpose)
                .find_map(|(i, s)| {
                    let a = s.bump.next_multiple_of(align);
                    (a + len <= s.at + slab).then(|| {
                        if a > s.bump {
                            insert_free(&mut s.free, s.bump, a - s.bump);
                        }
                        s.bump = a + len;
                        (i, a, true)
                    })
                });
        }
        let (i, at, fresh) = found?;
        self.live.insert(
            at,
            Live {
                len,
                res: 0,
                kind: Kind::Slab(i),
                purpose,
            },
        );
        self.counters.allocs += 1;
        self.counters.live_bytes += len;
        self.counters.fresh += u64::from(fresh);
        Some(Block { at, len, fresh })
    }

    /// A range of `len` bytes aligned to `align` from `purpose`'s region.
    fn carve(&mut self, purpose: Purpose, len: u64, align: u64) -> Option<u64> {
        let r = self.regions[purpose.index()].as_mut()?;
        if let Some(at) = take_free(&mut r.free, len, align) {
            return Some(at);
        }
        let a = r.cursor.next_multiple_of(align);
        if a.checked_add(len)? > r.base + r.len {
            return None;
        }
        if a > r.cursor {
            insert_free(&mut r.free, r.cursor, a - r.cursor);
        }
        r.cursor = a + len;
        Some(a)
    }

    fn give_back(&mut self, purpose: Purpose, at: u64, len: u64) {
        if let Some(r) = self.regions[purpose.index()].as_mut() {
            insert_free(&mut r.free, at, len);
        }
    }
}

struct Inner {
    glue: Arc<Arenas>,
    space: Arc<dyn Space>,
    later: Arc<dyn Later>,
    cfg: Config,
    state: Mutex<State>,
    /// Each region's `[base, end)`, `[0, 0)` until it is reserved: the
    /// lock-free "is this ours?" every free asks first (a free of the title's
    /// CPU memory takes no lock here).
    bounds: [(AtomicU64, AtomicU64); 2],
    /// WP-M20a: the texture source ranges the harvest reads, and what each
    /// watched class's harvest has cost (slot order: [`WATCHED`]).
    sources: SourceRanges,
    harvests: Mutex<[ClassHarvest; WATCHED.len()]>,
    /// The bytes of the texture sources in 2 MiB pages, as last seen.
    prints: prints::Prints,
    /// Large pages (by number) a hot pass found written: the sweep has yet
    /// to look at the other textures there.
    later_large: large::Later,
    refused_logged: AtomicU32,
    /// Harvest passes so far (the sequence number heat is counted in).
    seq: AtomicU64,
    /// Passes a texture stays hot after its creation or last find
    /// ([`Heap::set_tiers`]), and how often a pass reads every texture (0:
    /// never, the sweep does).
    hot_len: AtomicU64,
    cold_every: AtomicU64,
    /// Held by a pass or a sweep while it asks the kernel: the title thread's
    /// per-Execute pass `try_lock`s it and is skipped when the sweep reads.
    pass_lock: Mutex<()>,
    skipped: AtomicU64,
    /// Whether the kernel write-watches a class A reservation `(base, len)`,
    /// asked once (`Space::is_watched`) at the first texture over it.
    verdicts: Mutex<HashMap<(u64, u64), bool>>,
}

/// What one watched class's harvest has done so far (all-time).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClassHarvest {
    /// Harvests that had at least one range to ask about.
    pub calls: u64,
    /// Ranges asked about (one `GetWriteWatch` call each, or more for a
    /// range over 1024 written pages), and their bytes.
    pub asked: u64,
    pub scanned_bytes: u64,
    /// Runs of written pages found inside texture ranges, and the pages.
    pub runs: u64,
    pub pages: u64,
    /// Written pages the calls returned that lie in no texture range (between
    /// textures of a span): reset by the call, not marked, dropped.
    pub outside_pages: u64,
    /// Ranges the OS refused (a reservation that is not write-watched).
    pub refused: u64,
    /// Time the **title thread** spent in the class's per-Execute passes, in
    /// µs: total and longest (what the minute line bounds).
    pub total_us: u64,
    pub max_us: u64,
    /// Cold sweeps (the background thread's full passes, or [`Heap::sweep_cold`]
    /// called by hand) and their time, in µs: total and longest. `calls`,
    /// `asked`, `scanned_bytes`, `runs`, `pages` above count both kinds.
    pub sweeps: u64,
    pub sweep_total_us: u64,
    pub sweep_max_us: u64,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// An allocation refused: counted, the first few logged.
    fn refuse(&self, why: &str, size: u64, purpose: Purpose) -> Option<Block> {
        let mut st = self.lock();
        st.counters.refused += 1;
        if st.refused_logged < LOGGED {
            st.refused_logged += 1;
            tracing::error!(
                size,
                ?purpose,
                "vk heap: an allocation was refused ({why}); it comes from the Rust heap and the card can't name it"
            );
        }
        None
    }

    /// `purpose`'s region, reserved on first use.
    fn ensure_region(&self, purpose: Purpose) -> bool {
        let mut st = self.lock();
        if st.regions[purpose.index()].is_some() {
            return true;
        }
        let watch = purpose == Purpose::Other;
        let Some(base) = self
            .space
            .reserve(self.cfg.reserve, REGION_LOWEST, REGION_HIGHEST, watch)
        else {
            return false;
        };
        tracing::info!(
            base = format_args!("{base:#x}"),
            gib = self.cfg.reserve >> 30,
            ?purpose,
            watch,
            "vk heap: a region reserved below 2^40"
        );
        st.regions[purpose.index()] = Some(Region {
            base,
            len: self.cfg.reserve,
            cursor: base,
            free: BTreeMap::new(),
        });
        let (lo, hi) = &self.bounds[purpose.index()];
        lo.store(base, Relaxed);
        hi.store(base + self.cfg.reserve, Relaxed);
        // `VICTORY_TRACE_OUT`: the replay makes the region here again.
        crate::trace::capture::heap_event(
            crate::trace::capture::HEAP_REGION,
            purpose.index() as u8,
            base,
            self.cfg.reserve,
            watch,
        );
        true
    }

    /// Reports `[at, at + len)` to the glue as one committed class A
    /// reservation.
    fn report(&self, at: u64, len: u64) {
        self.glue
            .on_reserved(at as usize, len as usize, A_PROTECT, A_COMMIT);
        self.glue.on_committed(at as usize, len as usize);
    }

    /// A range of the region, committed and reported; `None` when there is
    /// no room or the commit failed (nothing is held then).
    fn make(&self, purpose: Purpose, len: u64, align: u64) -> Option<u64> {
        if !self.ensure_region(purpose) {
            return None;
        }
        let at = self.lock().carve(purpose, len, align)?;
        if !self.space.commit(at, len) {
            self.lock().give_back(purpose, at, len);
            return None;
        }
        self.report(at, len);
        crate::trace::capture::heap_event(
            crate::trace::capture::HEAP_PIECE,
            purpose.index() as u8,
            at,
            len,
            false,
        );
        Some(at)
    }

    fn alloc_slab(&self, len: u64, align: u64, purpose: Purpose) -> Option<Block> {
        for _ in 0..2 {
            if let Some(b) = self
                .lock()
                .take_from_slabs(purpose, len, align, self.cfg.slab)
            {
                return Some(b);
            }
            let Some(at) = self.make(purpose, self.cfg.slab, PAGE64) else {
                return self.refuse("no room for a slab", len, purpose);
            };
            let mut st = self.lock();
            st.slabs.push(Slab {
                at,
                purpose,
                free: BTreeMap::new(),
                bump: at,
            });
            st.counters.slabs += 1;
            st.counters.slab_bytes += self.cfg.slab;
        }
        self.refuse("a fresh slab did not fit the block", len, purpose)
    }

    fn alloc_dedicated(&self, len: u64, align: u64, purpose: Purpose) -> Option<Block> {
        let res = len.next_multiple_of(PAGE64);
        let Some(at) = self.make(purpose, res, align.max(PAGE64)) else {
            return self.refuse("no room for a dedicated block", len, purpose);
        };
        let mut st = self.lock();
        st.live.insert(
            at,
            Live {
                len,
                res,
                kind: Kind::Dedicated,
                purpose,
            },
        );
        st.counters.allocs += 1;
        st.counters.live_bytes += len;
        st.counters.dedicated += 1;
        st.counters.dedicated_bytes += res;
        st.counters.fresh += 1;
        Some(Block {
            at,
            len,
            fresh: true,
        })
    }
}

/// The allocator. One process-global instance serves the call sites
/// ([`alloc`], [`free`]); tests build their own.
pub(crate) struct Heap {
    inner: Arc<Inner>,
}

impl Heap {
    pub(crate) fn new(glue: Arc<Arenas>, space: Arc<dyn Space>, later: Arc<dyn Later>) -> Heap {
        Heap::with_config(glue, space, later, Config::default())
    }

    pub(crate) fn with_config(
        glue: Arc<Arenas>,
        space: Arc<dyn Space>,
        later: Arc<dyn Later>,
        cfg: Config,
    ) -> Heap {
        Heap {
            inner: Arc::new(Inner {
                glue,
                space,
                later,
                cfg,
                state: Mutex::new(State::default()),
                bounds: [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 2],
                sources: SourceRanges::with_gap(
                    std::env::var("VICTORY_VK_HARVEST_GAP_MB")
                        .ok()
                        .and_then(|v| v.trim().parse::<u64>().ok())
                        .map_or(ranges::SPAN_GAP, |mb| mb << 20),
                ),
                harvests: Mutex::new([ClassHarvest::default(); WATCHED.len()]),
                prints: prints::Prints::default(),
                later_large: Mutex::default(),
                refused_logged: AtomicU32::new(0),
                seq: AtomicU64::new(0),
                hot_len: AtomicU64::new(HOT_PASSES),
                cold_every: AtomicU64::new(COLD_EVERY),
                pass_lock: Mutex::new(()),
                skipped: AtomicU64::new(0),
                verdicts: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// `size` bytes aligned to `align` (a power of two), or `None` (counted
    /// as `refused`, logged): no room in the region or a failed commit.
    pub(crate) fn alloc(&self, size: u64, align: u64, purpose: Purpose) -> Option<Block> {
        let i = &*self.inner;
        let align = align.max(16);
        let len = align
            .is_power_of_two()
            .then(|| size.max(1).checked_next_multiple_of(align))
            .flatten();
        let Some(len) = len else {
            return i.refuse("a size or alignment out of range", size, purpose);
        };
        // A block that is big, or needs more alignment than a slab can give
        // without waste, has a reservation of its own.
        if len > i.cfg.dedicated || align > i.cfg.slab / 4 {
            i.alloc_dedicated(len, align, purpose)
        } else {
            i.alloc_slab(len, align, purpose)
        }
    }

    /// Frees the block at `at`. `false`: not a live block of ours, nothing
    /// done (counted as `foreign_frees` if it lies inside a region).
    pub(crate) fn free(&self, at: u64) -> bool {
        let i = &self.inner;
        // The title's CPU memory, freed here too: no lock for it.
        if !self.owns(at) {
            return false;
        }
        let live = {
            let mut st = i.lock();
            let Some(live) = st.live.remove(&at) else {
                if st.region_of(at) {
                    st.counters.foreign_frees += 1;
                }
                return false;
            };
            st.counters.frees += 1;
            st.counters.live_bytes -= live.len;
            st.counters.pending_frees += 1;
            live
        };
        let purpose = live.purpose;
        let inner = self.inner.clone();
        match live.kind {
            Kind::Slab(s) => i.later.after_latest(Box::new(move || {
                let mut st = inner.lock();
                insert_free(&mut st.slabs[s].free, at, live.len);
                st.counters.pending_frees -= 1;
            })),
            Kind::Dedicated => {
                // The home goes now (no recorder is handed it again); its
                // import is retired at the latest epoch, then the pages go.
                i.glue.on_released(at, live.res);
                crate::trace::capture::heap_event(
                    crate::trace::capture::HEAP_GONE,
                    purpose.index() as u8,
                    at,
                    live.res,
                    false,
                );
                i.later.after_latest(Box::new(move || {
                    inner.space.decommit(at, live.res);
                    let mut st = inner.lock();
                    st.give_back(purpose, at, live.res);
                    st.counters.dedicated -= 1;
                    st.counters.dedicated_bytes -= live.res;
                    st.counters.pending_frees -= 1;
                }));
            }
        }
        true
    }

    /// Whether `at` lies in a region (a block of ours, live or not).
    pub(crate) fn owns(&self, at: u64) -> bool {
        self.purpose_of(at).is_some()
    }

    /// The region `at` lies in, if any (lock-free): the `Buffer` region is
    /// not write-watched, the `Other` one is.
    pub(crate) fn purpose_of(&self, at: u64) -> Option<Purpose> {
        [Purpose::Buffer, Purpose::Other].into_iter().find(|p| {
            let (lo, hi) = &self.inner.bounds[p.index()];
            at >= lo.load(Relaxed) && at < hi.load(Relaxed)
        })
    }

    pub(crate) fn counters(&self) -> HeapCounters {
        self.inner.lock().counters
    }

    /// The CPU's writes, the per-`ExecuteCommandLists` pass (title thread):
    /// reads and resets the write watch over the **hot** textures' source
    /// ranges in the `Other` region and in the title's class A reservations
    /// (and over nothing else), one call per reservation span, and marks the
    /// textures over the written pages dirty (the engine reports them at the
    /// next submission). A texture is hot from its creation and for
    /// `VICTORY_VK_HARVEST_HOT` passes after each find. Every `cold_every`-th
    /// pass reads all textures instead (0: never; the background sweep,
    /// [`Heap::sweep_cold`], does that). If the sweep is reading, this pass
    /// is skipped (counted): it would wait for the sweep's call. Returns the
    /// pages found inside textures. Costs nothing while no such texture exists.
    pub(crate) fn harvest_writes(&self) -> u64 {
        let i = &*self.inner;
        let seq = i.seq.fetch_add(1, Relaxed) + 1;
        let every = i.cold_every.load(Relaxed);
        let cold = every != 0 && seq % every == 0;
        let _pass = if cold {
            i.pass_lock.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            match i.pass_lock.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    i.skipped.fetch_add(1, Relaxed);
                    return 0;
                }
            }
        };
        let found: u64 = BY_PAGE
            .iter()
            .map(|&c| self.harvest_class(c, seq, cold, true))
            .sum();
        found + self.look_at(&self.large_pieces(seq, cold), seq, true)
    }

    /// The cold sweep: reads and resets the write watch over **every**
    /// texture's source range (one call per reservation span), marking what
    /// was written and making those textures hot. Run by the global heap's
    /// background thread every `VICTORY_VK_HARVEST_COLD_MS` (default 50), so a
    /// 659 MiB pass (~0.5 ms) is not paid by the title thread. Returns the
    /// pages found inside textures.
    pub(crate) fn sweep_cold(&self) -> u64 {
        let i = &*self.inner;
        let pass = i.pass_lock.lock().unwrap_or_else(|e| e.into_inner());
        let seq = i.seq.load(Relaxed);
        let found: u64 = BY_PAGE
            .iter()
            .map(|&c| self.harvest_class(c, seq, true, false))
            .sum();
        let pieces = self.large_pieces(seq, true);
        drop(pass);
        found + self.look_at(&pieces, seq, false)
    }

    /// Sets the heat: a texture stays hot for `hot` passes after its creation
    /// or its last find; every `cold_every`-th pass reads all (0: never).
    pub(crate) fn set_tiers(&self, hot: u64, cold_every: u64) {
        self.inner.hot_len.store(hot, Relaxed);
        self.inner.cold_every.store(cold_every, Relaxed);
    }

    /// Passes skipped because the sweep was reading.
    pub(crate) fn skipped_passes(&self) -> u64 {
        self.inner.skipped.load(Relaxed)
    }

    /// A write of ours (`write`) into the write-watched title memory
    /// `[at, at + len)` (`crate::vk_texback`: a texture readback landing in
    /// its class A source) that the harvest must not take for the title's:
    /// it would mark the texture, and the release hook would upload the
    /// landed bytes back over what the card has written since (the
    /// re-upload loop). With the pass lock held (no harvest or sweep reads in
    /// between), `write` runs, then the watch over the pages that hold the
    /// range is read and reset: what lies inside the range is dropped (the
    /// landing wrote all of it, so a title store before it is gone from
    /// title memory as well), what lies outside it (a neighbour sharing an
    /// edge page) is marked as the harvest marks it. A title store into the
    /// range while `write` runs is dropped too (the textures this serves are
    /// ones the card writes and the title only reads). Returns `write`'s
    /// result and the pages of ours dropped. (Tests; the landings use
    /// [`Heap::own_writes`].)
    #[cfg(test)]
    pub(crate) fn own_write<R>(&self, at: u64, len: u64, write: impl FnOnce() -> R) -> (R, u64) {
        let (out, w) = self.own_writes(&[(at, len)], write);
        (out, w.pages)
    }

    /// `write` over several ranges at once (a list's landings,
    /// `crate::vk_texback`): one hold of the pass lock, `write` writes them
    /// all, then the pages that hold any of them are read and reset once
    /// each. What lies inside any range is dropped; only what lies outside
    /// all of them is marked (two landings sharing an edge page do not mark
    /// each other).
    pub(crate) fn own_writes<R>(
        &self,
        ranges: &[(u64, u64)],
        write: impl FnOnce() -> R,
    ) -> (R, OwnWrites) {
        let i = &*self.inner;
        let _pass = i.pass_lock.lock().unwrap_or_else(|e| e.into_inner());
        // The sweep looks at large pages by content without the pass lock:
        // it must not see a half of what `write` stores.
        let mut held = (ranges.iter())
            .any(|&(at, len)| len != 0 && i.space.is_large(at))
            .then(|| i.prints.lock());
        let out = write();
        let t0 = std::time::Instant::now();
        // The ranges, sorted and merged.
        let mut rs: Vec<(u64, u64)> = ranges
            .iter()
            .filter(|&&(_, len)| len != 0)
            .map(|&(at, len)| (at, at.saturating_add(len)))
            .collect();
        rs.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(rs.len());
        for (a, b) in rs {
            match merged.last_mut() {
                Some((_, e)) if a <= *e => *e = (*e).max(b),
                _ => merged.push((a, b)),
            }
        }
        // The pages that hold them, each span once.
        let mut spans: Vec<(u64, u64)> = Vec::with_capacity(merged.len());
        for &(a, b) in &merged {
            let (lo, hi) = (a / GRAIN * GRAIN, b.div_ceil(GRAIN) * GRAIN);
            match spans.last_mut() {
                Some((_, e)) if lo <= *e => *e = (*e).max(hi),
                _ => spans.push((lo, hi)),
            }
        }
        let mut found = Vec::new();
        for &(lo, hi) in &spans {
            if hi > lo {
                if let Some(held) = held.as_mut().filter(|_| i.space.is_large(lo)) {
                    // Looked at by content: the new bytes are taken as seen.
                    prints::Prints::changed_in(
                        &mut held.pages,
                        (lo, hi),
                        |p| i.space.print(p),
                        &mut found,
                    );
                } else {
                    // A range the OS does not watch reads nothing: nothing to
                    // undo.
                    let _ = i.space.take_dirty(lo, hi - lo, &mut found);
                }
            }
        }
        drop(held);
        let mut ours = 0;
        for (start, bytes) in found {
            let stop = start + bytes;
            let mut cursor = start;
            for &(a, b) in &merged {
                if b <= cursor || a >= stop {
                    continue;
                }
                // Before this range: a neighbour's, as the harvest would
                // mark it.
                if cursor < a {
                    i.glue.mark_textures(cursor, a - cursor);
                }
                let (x, y) = (cursor.max(a), stop.min(b));
                if x < y {
                    ours += (y.div_ceil(GRAIN) * GRAIN - x / GRAIN * GRAIN) / GRAIN;
                }
                cursor = cursor.max(b);
                if cursor >= stop {
                    break;
                }
            }
            if cursor < stop {
                i.glue.mark_textures(cursor, stop - cursor);
            }
        }
        (
            out,
            OwnWrites {
                pages: ours,
                reset_ns: t0.elapsed().as_nanos() as u64,
            },
        )
    }

    /// One watched class's pass at sequence number `seq`: `GetWriteWatch`
    /// (reset) over each span of the class's plan (the hot one, or all of
    /// them if `cold`), cut to the texture runs: pages inside a run are
    /// marked (`mark_textures`) and heat the textures over them; pages in the
    /// gaps are reset with the call and dropped (counted). A reservation the
    /// OS refuses to watch is dropped, logged and counted, and its other
    /// spans are not asked this time. `title`: the pass runs on the title
    /// thread (its time is what the minute line bounds).
    fn harvest_class(&self, class: SourceClass, seq: u64, cold: bool, title: bool) -> u64 {
        let i = &*self.inner;
        let plan = if cold {
            i.sources.plan(class)
        } else {
            i.sources.hot_plan(class, seq)
        };
        if plan.spans.is_empty() {
            return 0;
        }
        let began = Instant::now();
        let hot_until = seq + i.hot_len.load(Relaxed);
        let mut got = HarvestStep::default();
        let mut refused: Vec<(u64, u64)> = Vec::new();
        let mut found = Vec::new();
        for span in &plan.spans {
            if refused.contains(&(span.res, span.res_len)) {
                continue;
            }
            found.clear();
            got.asked += 1;
            got.scanned += span.end - span.start;
            if !i
                .space
                .take_dirty(span.start, span.end - span.start, &mut found)
            {
                refused.push((span.res, span.res_len));
            }
            // (The OS answers in ascending order; a fake may not.)
            found.sort_unstable();
            // Cut each written run to the texture runs of the span (both
            // ascending): what lies in a texture is marked, the rest dropped.
            let runs = plan.runs_of(span);
            let mut k = 0;
            for &(at, bytes) in &found {
                let end = at + bytes;
                while k < runs.len() && runs[k].end <= at {
                    k += 1;
                }
                let mut inside = 0;
                let mut j = k;
                while j < runs.len() && runs[j].start < end {
                    let (a, b) = (at.max(runs[j].start), end.min(runs[j].end));
                    if a < b {
                        got.runs += 1;
                        inside += b - a;
                        i.glue.mark_textures(a, b - a);
                        i.sources.heat_over(class, span.res, a, b, seq, hot_until);
                    }
                    j += 1;
                }
                got.pages += inside / GRAIN;
                got.outside += (bytes - inside) / GRAIN;
            }
        }
        for &(res, len) in &refused {
            let dropped = i.sources.refuse(res, len);
            if i.refused_logged.load(Relaxed) < LOGGED
                && i.refused_logged.fetch_add(1, Relaxed) < LOGGED
            {
                tracing::warn!(
                    class = class.name(),
                    reservation = format_args!("{res:#x}"),
                    len = format_args!("{len:#x}"),
                    textures = dropped,
                    "vk heap: the OS refused to write-watch a reservation that holds textures: the CPU's writes to them are not seen"
                );
            }
        }
        self.count_harvest(class, &got, refused.len() as u64, began, title);
        if class == SourceClass::HeapOther && got.pages > 0 {
            let mut st = i.lock();
            st.counters.harvest_calls += 1;
            st.counters.harvest_runs += got.runs;
            st.counters.harvest_pages += got.pages;
        }
        got.pages
    }

    /// Adds one pass of `class` to its figures.
    fn count_harvest(
        &self,
        class: SourceClass,
        got: &HarvestStep,
        refused: u64,
        began: Instant,
        title: bool,
    ) {
        let us = began.elapsed().as_micros() as u64;
        {
            let mut k = self
                .inner
                .harvests
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let k = &mut k[class.watched().expect("a watched class")];
            k.calls += 1;
            k.asked += got.asked;
            k.scanned_bytes += got.scanned;
            k.runs += got.runs;
            k.pages += got.pages;
            k.outside_pages += got.outside;
            k.refused += refused;
            if title {
                k.total_us += us;
                k.max_us = k.max_us.max(us);
            } else {
                k.sweeps += 1;
                k.sweep_total_us += us;
                k.sweep_max_us = k.sweep_max_us.max(us);
            }
        }
    }

    /// WP-M20a: a texture `id` was made whose source starts at `at` and
    /// covers `bytes`: which kind of memory that is, and, for the watched
    /// kinds (a write-watched class A reservation, the `Other` region), its
    /// range joins the set the harvest reads.
    #[cfg(test)]
    pub(crate) fn register_texture(&self, id: u64, at: u64, bytes: u64) -> SourceClass {
        self.register_texture_with_opts(id, at, bytes, false)
    }

    /// Like [`Heap::register_texture`], but when `skip_large` is `true` and
    /// the source classifies as [`SourceClass::TitleLarge`], classifies it
    /// without adding its range or prints to the `TitleLarge` content-print
    /// harvest.
    pub(crate) fn register_texture_with_opts(
        &self,
        id: u64,
        at: u64,
        bytes: u64,
        skip_large: bool,
    ) -> SourceClass {
        let i = &*self.inner;
        let (class, res) = match self.purpose_of(at) {
            Some(Purpose::Other) => {
                let (lo, hi) = &i.bounds[Purpose::Other.index()];
                let (lo, hi) = (lo.load(Relaxed), hi.load(Relaxed));
                (SourceClass::HeapOther, (lo, hi - lo))
            }
            Some(Purpose::Buffer) => (SourceClass::HeapBuffer, (0, 0)),
            None => match i.glue.locate(at) {
                Some((Held::TitleA, base, len)) if i.space.is_large(at) => {
                    (SourceClass::TitleLarge, (base, len))
                }
                Some((Held::TitleA, base, len)) => {
                    // One probe per reservation, at its first texture.
                    let known = i
                        .verdicts
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&(base, len))
                        .copied();
                    let watched = known.unwrap_or_else(|| {
                        let w = i.space.is_watched(at);
                        i.verdicts
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert((base, len), w);
                        w
                    });
                    if watched {
                        (SourceClass::TitleWatched, (base, len))
                    } else {
                        (SourceClass::TitleUnwatched, (0, 0))
                    }
                }
                Some((Held::ClassB, ..)) => (SourceClass::ClassB, (0, 0)),
                Some((Held::ClassC, ..)) => (SourceClass::ClassC, (0, 0)),
                None => (SourceClass::Unhomed, (0, 0)),
            },
        };
        // Hot from the start: the title fills a texture soon after making it.
        let hot_until = i.seq.load(Relaxed) + i.hot_len.load(Relaxed);
        if class == SourceClass::TitleLarge {
            let mut held = i.prints.lock();
            self.forget_prints(&mut held.pages, id);
            if !skip_large
                && i.sources.add(id, class, res, at, bytes, hot_until)
                && let Some(range) = i.sources.range_of(id, class)
            {
                prints::Prints::begin(&mut held.pages, range, |p| i.space.print(p));
            }
        } else {
            self.forget_texture(id);
            i.sources.add(id, class, res, at, bytes, hot_until);
        }
        class
    }

    /// Takes texture `id` out of `TitleLarge` content-print watching only
    /// (leaving other classes untouched).
    pub(crate) fn forget_large_texture(&self, id: u64) {
        let i = &*self.inner;
        if i.sources.range_of(id, SourceClass::TitleLarge).is_some() {
            self.forget_prints(&mut i.prints.lock().pages, id);
        }
    }

    /// Takes texture `id` out of the ranges, with the prints only it needed.
    fn forget_prints(&self, held: &mut HashMap<u64, u128>, id: u64) {
        let i = &*self.inner;
        let was = i.sources.range_of(id, SourceClass::TitleLarge);
        i.sources.remove(id);
        if let Some(range) = was {
            let plan = i.sources.plan(SourceClass::TitleLarge);
            prints::Prints::end(held, range, |p| {
                let k = plan.runs.partition_point(|r| r.end <= p);
                plan.runs.get(k).is_some_and(|r| r.start <= p)
            });
        }
    }

    /// WP-M20a: texture `id` is released (or gone): its range leaves the set.
    pub(crate) fn forget_texture(&self, id: u64) {
        let i = &*self.inner;
        if i.sources.range_of(id, SourceClass::TitleLarge).is_some() {
            self.forget_prints(&mut i.prints.lock().pages, id);
        } else {
            i.sources.remove(id);
        }
    }

    /// WP-M20a: what the harvest of a watched class has done, and the runs of
    /// texture ranges it holds now (merged).
    pub(crate) fn class_harvest(&self, class: SourceClass) -> (ClassHarvest, usize) {
        let Some(slot) = class.watched() else {
            return (ClassHarvest::default(), 0);
        };
        let k = self
            .inner
            .harvests
            .lock()
            .unwrap_or_else(|e| e.into_inner())[slot];
        (k, self.inner.sources.plan(class).runs.len())
    }
}

/// What one class's harvest found, before it is added to the all-time figures.
#[derive(Default)]
struct HarvestStep {
    asked: u64,
    scanned: u64,
    runs: u64,
    pages: u64,
    outside: u64,
}

// ---- the process-global instance ----------------------------------------------------------

thread_local! {
    /// The purpose the next [`alloc`] on this thread is for.
    static PURPOSE: Cell<Option<Purpose>> = const { Cell::new(None) };
    /// The last block this thread got that was fresh (zero): `(at, len)`.
    static FRESH: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
}

/// The purpose the next [`alloc`] on this thread is for (`for_resource`
/// around the title's hook call): runs `f` with it set.
pub(crate) fn with_purpose<R>(purpose: Purpose, f: impl FnOnce() -> R) -> R {
    // "Fresh" counts only for a block allocated during this call: the title's
    // hook may hand out a piece of a block it got earlier, with old bytes.
    FRESH.with(|f| f.set(None));
    let before = PURPOSE.with(|p| p.replace(Some(purpose)));
    let r = f();
    PURPOSE.with(|p| p.set(before));
    r
}

/// The purpose set for this thread, if any (`Other` is the default).
pub(crate) fn purpose_now() -> Option<Purpose> {
    PURPOSE.with(Cell::get)
}

/// Whether `[at, at + len)` lies in the last block this thread allocated
/// that was fresh: its bytes are zero, so a caller may skip zeroing them.
pub(crate) fn fresh_covers(at: u64, len: u64) -> bool {
    FRESH
        .with(Cell::get)
        .is_some_and(|(a, l)| at >= a && at + len <= a + l)
}

pub(crate) struct WinSpace;

impl Space for WinSpace {
    fn reserve(&self, len: u64, lowest: u64, highest: u64, watch: bool) -> Option<u64> {
        use windows_sys::Win32::System::Memory as mem;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lowest as *mut std::ffi::c_void,
            HighestEndingAddress: (highest - 1) as *mut std::ffi::c_void,
            Alignment: 0,
        };
        let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        let kind = mem::MEM_RESERVE | if watch { MEM_WRITE_WATCH } else { 0 };
        // SAFETY: a reservation at an address of the OS's choice inside the
        // window; the parameter points at `requirements`, which outlives it.
        let at = unsafe {
            mem::VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len as usize,
                kind,
                mem::PAGE_READWRITE,
                &mut parameter,
                1,
            )
        };
        (!at.is_null()).then_some(at as u64)
    }

    fn commit(&self, at: u64, len: u64) -> bool {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: inside a range `reserve` returned.
        let p = unsafe {
            mem::VirtualAlloc(
                at as *const std::ffi::c_void,
                len as usize,
                mem::MEM_COMMIT,
                mem::PAGE_READWRITE,
            )
        };
        // W43: the title heap's blocks are class A texture sources; known
        // committed for their uploads (`victory_mem::committed`).
        if !p.is_null() {
            victory_mem::committed::note_committed(at, len, mem::PAGE_READWRITE);
        }
        !p.is_null()
    }

    fn decommit(&self, at: u64, len: u64) {
        use windows_sys::Win32::System::Memory as mem;
        // W43: out of the table before it goes (H32: bracketed until it has).
        let going = victory_mem::committed::going(at, len);
        // SAFETY: inside a range `reserve` returned; nothing uses it (the
        // card is past the free).
        unsafe { mem::VirtualFree(at as *mut std::ffi::c_void, len as usize, mem::MEM_DECOMMIT) };
        drop(going);
    }

    fn is_watched(&self, at: u64) -> bool {
        use windows_sys::Win32::System::Memory as mem;
        let (mut found, mut count, mut granularity) = ([0usize; 1], 1usize, 0u32);
        // SAFETY: one page, flags 0 (nothing is reset); the array has `count`
        // entries. The OS fails the call (ERROR_INVALID_PARAMETER) for memory
        // that was not reserved with `MEM_WRITE_WATCH`.
        let status = unsafe {
            mem::GetWriteWatch(
                0,
                (at & !(GRAIN - 1)) as *const std::ffi::c_void,
                GRAIN as usize,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        status == 0
    }

    fn is_large(&self, at: u64) -> bool {
        large::holds(at)
    }

    fn print(&self, at: u64) -> u128 {
        // SAFETY: asked only for pages `is_large` held for, under the lock
        // of the prints: the host lets no part of such a pool be protected or
        // decommitted, and before all of it goes [`large_pool_gone`] drops
        // its prints under that lock.
        unsafe { prints::print_of(at) }
    }

    fn prints(&self, start: u64, end: u64, out: &mut Vec<u128>) -> bool {
        large::reading(start, || {
            for p in (start / GRAIN * GRAIN..end).step_by(GRAIN as usize) {
                // SAFETY: a piece lies in one pool, which stays for the call
                // (`reading`); no part of it can be decommitted.
                out.push(unsafe { prints::print_of(p) });
            }
        })
    }

    fn take_dirty(&self, at: u64, len: u64, out: &mut Vec<(u64, u64)>) -> bool {
        use windows_sys::Win32::System::Memory as mem;
        let end = at + len;
        let mut start = at;
        let mut found = [0usize; 1024];
        while start < end {
            let (mut count, mut granularity) = (found.len(), 0u32);
            // SAFETY: a range inside one reservation (the OS refuses one
            // that isn't write-watched, or that spans two); the array has
            // `count` entries.
            let status = unsafe {
                mem::GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    start as *const std::ffi::c_void,
                    (end - start) as usize,
                    found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            };
            if status != 0 {
                return false;
            }
            let page = u64::from(granularity.max(4096));
            for &p in &found[..count] {
                let p = p as u64;
                match out.last_mut() {
                    Some((s, l)) if *s + *l == p => *l += page,
                    _ => out.push((p, page)),
                }
            }
            if count < found.len() {
                return true;
            }
            start = found[count - 1] as u64 + page;
        }
        true
    }
}

struct GlobalLater;

impl Later for GlobalLater {
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>) {
        crate::vk_arenas::global().after_latest(f);
    }
}

static GLOBAL: OnceLock<Heap> = OnceLock::new();

/// The global heap's counters now; zeros if it was never made (it is not
/// made by asking, `vk_hostmem`'s minute line).
pub(crate) fn counters_now() -> HeapCounters {
    GLOBAL.get().map(Heap::counters).unwrap_or_default()
}

/// The process-global heap, over the real address space and the backend's
/// `Retire`. Made on first use (a region is reserved on its first block).
pub(crate) fn global() -> &'static Heap {
    GLOBAL.get_or_init(|| {
        crate::vk_arenas::register();
        let heap = Heap::with_config(
            crate::vk_arenas::global().clone(),
            Arc::new(WinSpace),
            Arc::new(GlobalLater),
            Config::from_env(),
        );
        // WP-M20d: how hot a texture stays, and who reads all of them.
        let env = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let hot = env("VICTORY_VK_HARVEST_HOT", HOT_PASSES);
        let cold_ms = env("VICTORY_VK_HARVEST_COLD_MS", COLD_MS);
        if cold_ms > 0 {
            // A background thread reads every texture's range now and then
            // (the title thread's pass reads the hot ones only).
            heap.set_tiers(hot, 0);
            let spawned = std::thread::Builder::new()
                .name("vk-heap-sweep".into())
                .spawn(move || {
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(cold_ms));
                        if let Some(h) = GLOBAL.get() {
                            h.sweep_cold();
                        }
                    }
                });
            if spawned.is_err() {
                // No thread: the title thread sweeps every few passes.
                heap.set_tiers(hot, COLD_EVERY);
            }
        } else {
            heap.set_tiers(hot, env("VICTORY_VK_HARVEST_COLD_EVERY", COLD_EVERY));
        }
        heap
    })
}

/// Call site (`XMemAllocDefault`, `create_heap`, `allocate_upload`): under
/// vk only. The purpose is the argument.
pub(crate) fn alloc(size: u64, align: u64, purpose: Purpose) -> Option<Block> {
    // The replay (`crate::trace`): the block the capture got, at its address
    // (its piece made again from the trace; the allocator is not asked).
    if crate::trace::replaying()
        && let Some(at) = crate::trace::replay::take_forced()
    {
        FRESH.with(|f| f.set(None));
        return Some(Block {
            at,
            len: size,
            fresh: false,
        });
    }
    let b = global().alloc(size, align, purpose);
    FRESH.with(|f| f.set(b.filter(|b| b.fresh).map(|b| (b.at, b.len))));
    b
}

/// The replay (`crate::trace`): a region or piece of the capture made again
/// at its address: a region reserved (nothing carved from it here: every
/// block the replay hands out is forced), a piece committed and reported to
/// the glue as the capture's was, or a dedicated piece let go.
pub(crate) fn replay_event(kind: u8, purpose: u8, at: u64, len: u64, watch: bool) {
    use windows_sys::Win32::System::Memory as mem;
    let h = global();
    let i = &h.inner;
    let purpose = if purpose == 1 {
        Purpose::Other
    } else {
        Purpose::Buffer
    };
    match kind {
        crate::trace::capture::HEAP_REGION => {
            let flags = mem::MEM_RESERVE | if watch { MEM_WRITE_WATCH } else { 0 };
            // SAFETY: a reservation at the capture's address, kept free by
            // the replay's guard (let go just before).
            let got = unsafe {
                mem::VirtualAlloc(
                    at as *const std::ffi::c_void,
                    len as usize,
                    flags,
                    mem::PAGE_READWRITE,
                )
            };
            if got as u64 != at {
                tracing::error!(
                    at = format_args!("{at:#x}"),
                    ?purpose,
                    "replay: a vk heap region could not be made at the capture's address"
                );
                return;
            }
            let mut st = i.lock();
            st.regions[purpose.index()] = Some(Region {
                base: at,
                len,
                cursor: at + len,
                free: BTreeMap::new(),
            });
            let (lo, hi) = &i.bounds[purpose.index()];
            lo.store(at, Relaxed);
            hi.store(at + len, Relaxed);
        }
        crate::trace::capture::HEAP_PIECE => {
            if !i.space.commit(at, len) {
                tracing::error!(
                    at = format_args!("{at:#x}"),
                    len,
                    "replay: a vk heap piece could not be committed"
                );
                return;
            }
            i.report(at, len);
        }
        _ => {
            i.glue.on_released(at, len);
            i.space.decommit(at, len);
        }
    }
}

/// Call site (`XMemFreeDefault`, `Upload::drop`): `true` if the block was
/// ours (and is freed).
pub(crate) fn free(at: u64) -> bool {
    GLOBAL.get().is_some_and(|h| h.free(at))
}

/// What [`Heap::own_writes`] dropped, and how long its watch reads and
/// resets took (with the pass lock held).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OwnWrites {
    pub(crate) pages: u64,
    pub(crate) reset_ns: u64,
}

/// [`Heap::own_writes`] on the global heap (without one: just `write`, no
/// page dropped).
pub(crate) fn own_writes<R>(ranges: &[(u64, u64)], write: impl FnOnce() -> R) -> (R, OwnWrites) {
    match GLOBAL.get() {
        Some(h) => h.own_writes(ranges, write),
        None => (write(), OwnWrites::default()),
    }
}

/// Whether `at` lies in the title heap's regions (the probe).
pub(crate) fn owns(at: u64) -> bool {
    GLOBAL.get().is_some_and(|h| h.owns(at))
}

/// Call site (`ExecuteCommandLists`, with `vk_tex::title_entry`): the CPU's
/// writes to the `Other` region, to the engine's texture index. Cheap when
/// nothing was written.
pub(crate) fn harvest_writes() {
    let start = Instant::now();
    if let Some(h) = GLOBAL.get() {
        h.harvest_writes();
    }
    HARVEST.record(start.elapsed().as_micros() as u64);
    tick();
}

/// Time spent in [`harvest_writes`]: calls, total and longest, in µs (the
/// per-minute line; what the write watch costs the title thread).
pub(crate) struct HarvestTimes {
    calls: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
}

impl HarvestTimes {
    pub(crate) const fn new() -> HarvestTimes {
        HarvestTimes {
            calls: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }

    pub(crate) fn record(&self, us: u64) {
        self.calls.fetch_add(1, Relaxed);
        self.total_us.fetch_add(us, Relaxed);
        self.max_us.fetch_max(us, Relaxed);
    }

    /// `(calls, total µs, longest µs)`.
    pub(crate) fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.calls.load(Relaxed),
            self.total_us.load(Relaxed),
            self.max_us.load(Relaxed),
        )
    }
}

static HARVEST: HarvestTimes = HarvestTimes::new();

/// Textures created over memory the write watch doesn't cover (WP-M18b): the
/// title heap's `Buffer` region (`create_heap` memory, a `for_resource`
/// buffer block). A CPU write to such a texture's source bytes is never seen,
/// so it would read stale: counted, and the first 16 logged.
pub(crate) struct UnwatchedTextures {
    count: AtomicU64,
    bytes: AtomicU64,
    logged: AtomicU32,
}

impl UnwatchedTextures {
    pub(crate) const fn new() -> UnwatchedTextures {
        UnwatchedTextures {
            count: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            logged: AtomicU32::new(0),
        }
    }

    /// A texture of `size` bytes in console `format` was made over `at`:
    /// counted if `at` lies in `heap`'s `Buffer` region. Whether it was.
    pub(crate) fn note(&self, heap: &Heap, at: u64, size: u64, format: u32) -> bool {
        if heap.purpose_of(at) != Some(Purpose::Buffer) {
            return false;
        }
        self.count.fetch_add(1, Relaxed);
        self.bytes.fetch_add(size, Relaxed);
        if self.logged.load(Relaxed) < LOGGED && self.logged.fetch_add(1, Relaxed) < LOGGED {
            tracing::info!(
                at = format_args!("{at:#x}"),
                size,
                format,
                "vk heap: a texture over unwatched title-heap memory (the Buffer region): the CPU's writes to it are not seen"
            );
        }
        true
    }

    /// `(textures, bytes)`.
    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (self.count.load(Relaxed), self.bytes.load(Relaxed))
    }
}

static UNWATCHED: UnwatchedTextures = UnwatchedTextures::new();

/// `VICTORY_VK_LARGE_SKIP_TEXBACK` (default ON, `=0` off): exempt `vk_texback`
/// GPU-written textures from `TitleLarge` content-print harvesting so the
/// background sweep doesn't repeatedly hash readback targets (e.g. the 10
/// `256x256` `RT|UAV` water buoyancy maps in `slot0`), while ordinary Class-A
/// textures stay watched.
pub(crate) fn large_skip_texback_on() -> bool {
    crate::toggled!("VICTORY_VK_LARGE_SKIP_TEXBACK", on)
}

/// Call site (vk_tex's real card, at a texture's create): the texture `id`
/// has its source at `at`, `bytes` long. Which kind of memory that is.
pub(crate) fn register_texture(id: u64, at: u64, bytes: u64, skip_large: bool) -> SourceClass {
    global().register_texture_with_opts(id, at, bytes, skip_large)
}

/// Call site (vk_texback, when readback attaches to a `TitleLarge` texture):
/// removes `id` from `TitleLarge` content-print watching only (idempotent).
pub(crate) fn forget_large_texture(id: u64) {
    if let Some(h) = GLOBAL.get() {
        h.forget_large_texture(id);
    }
}

/// Call site (vk_tex's real card, at Release and when a dropped texture is
/// retired): the texture `id`'s source range leaves the harvest.
pub(crate) fn forget_texture(id: u64) {
    if let Some(h) = GLOBAL.get() {
        h.forget_texture(id);
    }
}

/// Call site (vk_tex: a texture was made whose source starts at `at`).
pub(crate) fn note_texture(at: u64, size: u64, format: u32) -> bool {
    GLOBAL
        .get()
        .is_some_and(|h| UNWATCHED.note(h, at, size, format))
}

/// `(textures, bytes)` made over unwatched title-heap memory so far.
pub(crate) fn unwatched_textures() -> (u64, u64) {
    UNWATCHED.snapshot()
}

/// The global instance's harvest times.
pub(crate) fn harvest_times() -> (u64, u64, u64) {
    HARVEST.snapshot()
}

// ---- diagnostics (the probe) ----------------------------------------------------------------

/// A path memory comes through, for the probe.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Probe {
    /// `XMemAllocDefault` answered from the region (a caller set a purpose,
    /// or the attributes name a graphics memory type).
    XMemRegion,
    /// `XMemAllocDefault` the route sent to the Rust heap: the title's CPU
    /// heap, as before. The probe shows what stays out of the region.
    XMemRust,
    /// `XMemAllocDefault` the route sent to the region and the heap refused.
    XMemRefused,
    /// What `for_resource` got back from the title's hook.
    ForResource,
    /// `create_heap`.
    CreateHeap,
    /// `allocate_upload`.
    AllocateUpload,
}

const PROBES: [&str; 6] = [
    "XMemAllocDefault to the region",
    "XMemAllocDefault to the Rust heap",
    "XMemAllocDefault refused by the region",
    "for_resource",
    "create_heap",
    "allocate_upload",
];

/// `XMemAllocDefault` calls by memory type (bits 29-32) and where they went:
/// the region, the Rust heap, refused.
static TYPES: [[AtomicU64; 3]; 16] =
    [const { [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)] }; 16];

#[derive(Default)]
struct PathStat {
    calls: AtomicU64,
    bytes: AtomicU64,
    /// Of those, answered from the region.
    region_calls: AtomicU64,
    region_bytes: AtomicU64,
    /// At or above 2^40 (the Rust heap's band).
    high_calls: AtomicU64,
    logged: AtomicU32,
}

static STATS: [PathStat; 6] = [const {
    PathStat {
        calls: AtomicU64::new(0),
        bytes: AtomicU64::new(0),
        region_calls: AtomicU64::new(0),
        region_bytes: AtomicU64::new(0),
        high_calls: AtomicU64::new(0),
        logged: AtomicU32::new(0),
    }
}; 6];

/// `(calls, bytes)` noted for `path` so far (tests, the minute line).
pub(crate) fn probe_counts(path: Probe) -> (u64, u64) {
    let s = &STATS[path as usize];
    (s.calls.load(Relaxed), s.bytes.load(Relaxed))
}

/// Notes one allocation that came through `path`: `size` bytes at `at` with
/// the title's `attributes` (0 where there are none); `region` if the heap
/// answered. The first 16 per path are logged in full. Under vk only.
pub(crate) fn note(path: Probe, size: u64, at: u64, attributes: u64, region: bool) {
    let p = path as usize;
    let s = &STATS[p];
    s.calls.fetch_add(1, Relaxed);
    s.bytes.fetch_add(size, Relaxed);
    if region {
        s.region_calls.fetch_add(1, Relaxed);
        s.region_bytes.fetch_add(size, Relaxed);
    }
    if at >= REGION_HIGHEST {
        s.high_calls.fetch_add(1, Relaxed);
    }
    if let Some(i) = match path {
        Probe::XMemRegion => Some(0),
        Probe::XMemRust => Some(1),
        Probe::XMemRefused => Some(2),
        _ => None,
    } {
        TYPES[memory_type(attributes) as usize][i].fetch_add(1, Relaxed);
    }
    // (A load first: after the first 16 a hot path pays no more contended adds.)
    if s.logged.load(Relaxed) < LOGGED && s.logged.fetch_add(1, Relaxed) < LOGGED {
        tracing::info!(
            size,
            attributes = format_args!("{attributes:#x}"),
            memory_type = memory_type(attributes),
            at = format_args!("{at:#x}"),
            band = format_args!("{:#x}", at >> 32),
            region,
            in_resource = purpose_now().is_some(),
            reservation = crate::vk_arenas::global().covers(at),
            "vk heap probe: {}",
            PROBES[p]
        );
    }
}

/// Once a minute, from the title's `ExecuteCommandLists`: the per-path
/// counters, the heap's and the glue's.
fn tick() {
    static START: OnceLock<Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now < last + 60 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let paths: Vec<String> = STATS
        .iter()
        .enumerate()
        .map(|(i, s)| {
            format!(
                "{}: {} calls {} MB, {} from the region ({} MB), {} at or above 2^40",
                PROBES[i],
                s.calls.load(Relaxed),
                s.bytes.load(Relaxed) >> 20,
                s.region_calls.load(Relaxed),
                s.region_bytes.load(Relaxed) >> 20,
                s.high_calls.load(Relaxed),
            )
        })
        .collect();
    let heap = GLOBAL.get().map(Heap::counters).unwrap_or_default();
    let glue = crate::vk_arenas::counters();
    let types: Vec<String> = TYPES
        .iter()
        .enumerate()
        .filter(|(_, t)| t.iter().any(|c| c.load(Relaxed) > 0))
        .map(|(i, t)| {
            format!(
                "type {i}: {}/{}/{}",
                t[0].load(Relaxed),
                t[1].load(Relaxed),
                t[2].load(Relaxed)
            )
        })
        .collect();
    let (calls, total, max) = harvest_times();
    let (unwatched, unwatched_bytes) = unwatched_textures();
    let tex = crate::vk_tex::counters();
    let dropped = tex.storage_dropped_depth;
    let skipped = GLOBAL.get().map_or(0, Heap::skipped_passes);
    // WP-M20a: textures by where their source bytes are (count, MB; subresource
    // uploads, first and again), and what each watched class's harvest costs.
    let classes: Vec<String> = SourceClass::ALL
        .iter()
        .map(|c| {
            let i = c.index();
            format!(
                "{}: {} ({} MB; uploads {} first + {} again)",
                c.name(),
                tex.class_created[i],
                tex.class_bytes[i] >> 20,
                tex.class_uploads[i],
                tex.class_reuploads[i],
            )
        })
        .collect();
    let harvests: Vec<String> = WATCHED
        .iter()
        .map(|&c| {
            let (k, held) = GLOBAL
                .get()
                .map(|h| h.class_harvest(c))
                .unwrap_or_default();
            format!(
                "{}: {} passes, {} kernel calls ({} MB read), {} pages in {} runs (+{} pages between textures dropped), title thread {} us total / {} us longest, background sweeps {} ({} us total / {} us longest), {} reservations refused, {held} runs held",
                c.name(),
                k.calls,
                k.asked,
                k.scanned_bytes >> 20,
                k.pages,
                k.runs,
                k.outside_pages,
                k.total_us,
                k.max_us,
                k.sweeps,
                k.sweep_total_us,
                k.sweep_max_us,
                k.refused,
            )
        })
        .collect();
    tracing::info!(
        "vk heap (per minute): {} | XMemAllocDefault by memory type (region/Rust/refused): {} | harvest: {calls} calls, {total} us total, {max} us longest | harvest by class: {} (title-thread passes skipped while a sweep read: {skipped}) | textures by source class: {} | textures over unwatched memory (Buffer region): {unwatched} ({} MB) | depth textures whose UAV flag was dropped: {dropped} | heap {heap:?} | glue imports {} ({} MB held)",
        paths.join("; "),
        types.join(", "),
        harvests.join("; "),
        classes.join("; "),
        unwatched_bytes >> 20,
        glue.host_imports,
        glue.host_import_bytes >> 20,
    );
}

/// A fake address space for other modules' CPU tests (vk_tex's): no regions
/// are ever made, `take_dirty` hands out what a test pushed, and the ranges it
/// was asked about are kept.
#[cfg(test)]
pub(crate) mod testing {
    use super::{Later, Space};
    use std::sync::Mutex;

    #[derive(Default)]
    pub(crate) struct DirtySpace {
        /// Pages the "CPU wrote", `(start, bytes)`.
        pub dirty: Mutex<Vec<(u64, u64)>>,
        /// Every `take_dirty` range asked.
        pub asked: Mutex<Vec<(u64, u64)>>,
        /// Reservations `(base, len)` that are not write-watched: a range
        /// inside one is refused.
        pub unwatched: Mutex<Vec<(u64, u64)>>,
        /// The next synthetic address `reserve` hands out.
        next: Mutex<u64>,
    }

    impl Space for DirtySpace {
        fn reserve(&self, len: u64, lowest: u64, highest: u64, _watch: bool) -> Option<u64> {
            let mut next = self.next.lock().unwrap();
            let base = (*next).max(lowest).next_multiple_of(64 << 10);
            if base.checked_add(len)? > highest {
                return None;
            }
            *next = base + len;
            Some(base)
        }
        fn commit(&self, _at: u64, _len: u64) -> bool {
            true
        }
        fn decommit(&self, _at: u64, _len: u64) {}
        fn is_watched(&self, at: u64) -> bool {
            !self
                .unwatched
                .lock()
                .unwrap()
                .iter()
                .any(|&(b, l)| at >= b && at < b + l)
        }
        fn take_dirty(&self, at: u64, len: u64, out: &mut Vec<(u64, u64)>) -> bool {
            self.asked.lock().unwrap().push((at, len));
            if self
                .unwatched
                .lock()
                .unwrap()
                .iter()
                .any(|&(b, l)| at >= b && at < b + l)
            {
                return false;
            }
            let mut d = self.dirty.lock().unwrap();
            let (mine, rest): (Vec<_>, Vec<_>) = d
                .drain(..)
                .partition(|&(s, l)| s >= at && s + l <= at + len);
            *d = rest;
            out.extend(mine);
            true
        }
    }

    /// "After the card" never comes.
    pub(crate) struct NeverLater;

    impl Later for NeverLater {
        fn after_latest(&self, _f: Box<dyn FnOnce() + Send>) {}
    }
}
