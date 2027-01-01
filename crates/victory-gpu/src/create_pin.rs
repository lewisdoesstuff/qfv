//! Arch A Step 2 (12-15): Class B buffer views pinned once, at the title's
//! `Create*View`, instead of at every slot write and slot copy of the
//! descriptor sync (`VICTORY_VK_CREATE_TIME_PIN`, on under vk unless `=0` /
//! `off`; read once, at the first descriptor call: it never flips in a run).
//!
//! **Why.** The sync's per-slot refcounting (`vkdesc::put_buffer_core`, the
//! slot copies of `vkdesc::copy_views`, the texture and null writes that let
//! go of a slot's title range) made ~166M-250M page pin/unpin operations
//! every 10 s to hold 1,275-1,346 MB of Class B pages (run 2414's
//! `VICTORY_VK_PIN_CENSUS`: refs 130-237x the pages). The census's
//! `create_all` shadow, pinning once per Class B view at its handle (any
//! heap, CPU-only ones too, followed through CPU-to-CPU `CopyDescriptors*`)
//! and letting go when the handle is written over or its heap goes, held the
//! same physical pages to the tenth of a MB (1,274.8 vs 1,274.8 MB) over ~59
//! Class B creates a frame (99.57% of creates are no Class B view).
//!
//! **The model** (the census's `create_all`, exactly):
//! - A `Create*View` of a Class B buffer view at `handle` pins its title
//!   range (as the sync would pin it: `vkdesc::plan`, the engine's home
//!   class). Any create at `handle` lets go of what the handle held.
//! - A copy into a heap that is not shader-visible moves the source handle's
//!   range to the destination handle (pinned again for it). Copies into a
//!   shader-visible heap (the API's and the title's own record stores) take
//!   no pin: the source handle still holds its range.
//! - A descriptor heap's release lets go of every handle in it; so does the
//!   title freeing a static slot ([`slot_freed`], `crate::desc_freelist`).
//! - With the switch on, the sync's title slots pin and unpin nothing
//!   (`vkdesc::slot_pin` / `slot_unpin`); page-table maps, `CopyPageMappings`
//!   and xmem's remaps keep their pinned-page handling unchanged.
//!
//! **Lets go late.** A handle's old range is unpinned only when the frame
//! clock is [`defer_frames`] past the overwrite and the card then reached
//! every submission made by that time ([`tick`]). So a staging handle
//! written over mid-frame never unpins a page a submitted draw (or one of
//! the next frames' lists, recorded from a shader-visible copy made before
//! the overwrite) still reads.
//!
//! **What it does not cover** (the census found it held the same pages; the
//! verifier is the check): a shader-visible copy that outlives its source
//! handle by more than the deferral (a staging slot reused while a static
//! table's copy of it lives on). `VICTORY_VK_CREATE_TIME_PIN_VERIFY=1`
//! (default off) asks every Class B range a sync slot write or slot copy
//! puts in a title slot whether its pages are pinned now, and counts (and
//! logs the first) that are not: `verify_unpinned` must stay 0.
//!
//! **Cost.** Creates that are no Class B view (10 million in 10 s, all but
//! some thousands): the plan of the view, its home's class, and one or two
//! counter loads ([`may_hold`]: no handle that could hold a Class B view is
//! in that page, or hashes there), no lock. Class B creates, overwrites of such a
//! handle, CPU-to-CPU copies of one: a shard's lock, a map entry, a pin.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, MutexGuard, OnceLock};

use victory_mem::Range;
use victory_vk::backend::Backend;

use crate::descriptor::View;
use crate::sharded::Sharded;
use crate::vkdesc::Plan;

/// The switch.
const NAME: &str = "VICTORY_VK_CREATE_TIME_PIN";
/// The verifier's switch (default off).
const VERIFY: &str = "VICTORY_VK_CREATE_TIME_PIN_VERIFY";
/// Frames an unpin waits before its epoch is taken (default 3).
const DEFER: &str = "VICTORY_VK_CREATE_TIME_PIN_DEFER";

/// 0: not read yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

fn env_on(name: &str, default: bool) -> bool {
    std::env::var(name).map_or(default, |v| {
        let v = v.trim();
        !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
    })
}

/// Whether create-time pinning is on (one relaxed load after the first
/// call; the first reads the switch and the backend).
#[inline(always)]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
#[inline(never)]
fn init() -> bool {
    let want = env_on(NAME, true) && crate::vkdesc::selected();
    match STATE.compare_exchange(0, if want { 2 } else { 1 }, AcqRel, Acquire) {
        Ok(_) => {
            if want {
                tracing::info!(
                    verify = verify_on(),
                    defer_frames = defer_frames(),
                    "vk create-pin: Class B views pinned at Create*, the sync's slot pins skipped \
                     ({NAME}; {VERIFY}=1 checks the sync's slots)"
                );
                start_lines();
            } else {
                tracing::info!("vk create-pin: off, the sync pins per slot ({NAME}=0 or not vk)");
            }
            want
        }
        Err(now) => now == 2,
    }
}

/// Whether the verifier is on.
#[inline]
pub(crate) fn verify_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_on(VERIFY, false))
}

/// Frames an overwritten handle's range stays pinned before its epoch is
/// taken.
fn defer_frames() -> u64 {
    static F: OnceLock<u64> = OnceLock::new();
    *F.get_or_init(|| {
        std::env::var(DEFER)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3)
    })
}

// ---- counters -------------------------------------------------------------

/// Pins and unpins made here (page ranges, not pages), creates and copies
/// that took a Class B view, creates that were none, heap releases and
/// freed slots that let a handle go, the verifier's asks and misses.
static PINS: AtomicU64 = AtomicU64::new(0);
static UNPINS: AtomicU64 = AtomicU64::new(0);
static SAME_PAGES: AtomicU64 = AtomicU64::new(0);
static CREATES_B: Sharded = Sharded::new();
/// (Batched per thread: at most 255 a thread short.)
static CREATES_NOT_B: AtomicU64 = AtomicU64::new(0);
static COPIES_B: AtomicU64 = AtomicU64::new(0);
static HEAP_DROPS: AtomicU64 = AtomicU64::new(0);
static FREED: AtomicU64 = AtomicU64::new(0);
static VERIFY_CHECKED: AtomicU64 = AtomicU64::new(0);
static VERIFY_UNPINNED: AtomicU64 = AtomicU64::new(0);
/// Handles that hold a Class B range now.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// Slot pins and unpins the sync skipped (each thread's sum, flushed every
/// 1024).
static SKIPPED: AtomicU64 = AtomicU64::new(0);

std::thread_local! {
    static SKIPPED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The sync skipped `n` slot pins or unpins (thread-local count).
#[inline]
pub(crate) fn skipped(n: u32) {
    let _ = SKIPPED_HERE.try_with(|c| {
        let v = c.get() + n;
        if v >= 1024 {
            SKIPPED.fetch_add(u64::from(v), Relaxed);
            c.set(0);
        } else {
            c.set(v);
        }
    });
}

/// The verifier: the sync puts title range `title` in a title slot; its
/// pages must be pinned already. Only called with [`verify_on`].
#[cold]
pub(crate) fn verify(b: &Backend, title: Range) {
    VERIFY_CHECKED.fetch_add(1, Relaxed);
    if b.engine.all_pinned(title) {
        return;
    }
    let n = VERIFY_UNPINNED.fetch_add(1, Relaxed);
    if n < 16 || n.is_power_of_two() {
        tracing::warn!(
            start = format_args!("{:#x}", title.start),
            len = title.end - title.start,
            frame = crate::frame::current(),
            unpinned_so_far = n + 1,
            "vk create-pin verify: a title slot names Class B pages no create-time pin holds"
        );
    }
}

// ---- the handles ------------------------------------------------------------

/// Shards by 4 KiB of handle address, so a heap's or a slot's range is a
/// few shards; each a map, for range removals.
const SHARDS: usize = 256;
const SHARD_SHIFT: u32 = 12;
/// Counters by handle hash: 0 says no handle that hashes here holds a
/// Class B range (the creates' lock-free reject).
const BLOOM_BITS: u32 = 18;
/// Counters by 4 KiB page of handles, asked before those. The views a frame
/// makes go to a few pages that hold no Class B view, one next to the other;
/// with 90,000 handles held, the hashed counters alone let three in ten of
/// them through to the lock.
const PAGES: usize = 1 << 16;

struct Table {
    shards: [Mutex<BTreeMap<u64, Range>>; SHARDS],
    bloom: Box<[AtomicU32]>,
    pages: Box<[AtomicU32]>,
}

impl Table {
    /// `handle` holds a range from now (under its shard's lock).
    fn holds(&self, handle: u64) {
        self.pages[page_of(handle)].fetch_add(1, AcqRel);
        self.bloom[bloom_of(handle)].fetch_add(1, AcqRel);
        LIVE.fetch_add(1, Relaxed);
    }

    /// `handle` holds nothing any more (under its shard's lock).
    fn lets_go(&self, handle: u64) {
        self.pages[page_of(handle)].fetch_sub(1, AcqRel);
        self.bloom[bloom_of(handle)].fetch_sub(1, AcqRel);
        LIVE.fetch_sub(1, Relaxed);
    }
}

#[inline(always)]
fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| Table {
        shards: std::array::from_fn(|_| Mutex::new(BTreeMap::new())),
        bloom: (0..1usize << BLOOM_BITS)
            .map(|_| AtomicU32::new(0))
            .collect(),
        pages: (0..PAGES).map(|_| AtomicU32::new(0)).collect(),
    })
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn shard_of(handle: u64) -> usize {
    (handle >> SHARD_SHIFT) as usize % SHARDS
}

#[inline]
fn page_of(handle: u64) -> usize {
    (handle >> SHARD_SHIFT) as usize % PAGES
}

#[inline]
fn bloom_of(handle: u64) -> usize {
    ((handle >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - BLOOM_BITS)) as usize
}

/// Whether `handle` may hold a Class B range (false: it surely does not).
#[inline]
fn may_hold(t: &Table, handle: u64) -> bool {
    t.pages[page_of(handle)].load(Acquire) != 0 && t.bloom[bloom_of(handle)].load(Acquire) != 0
}

/// Whether two ranges pin the same 64 KiB pages (no pin or unpin needed).
fn same_pages(a: Range, b: Range) -> bool {
    !a.is_empty()
        && !b.is_empty()
        && (a.start >> 16) == (b.start >> 16)
        && ((a.end - 1) >> 16) == ((b.end - 1) >> 16)
}

/// `handle` holds `new` from now (None: nothing): pins `new` before the
/// entry changes, lets go of the old range late.
fn set(b: &Backend, t: &Table, handle: u64, new: Option<Range>) {
    if new.is_none() && !may_hold(t, handle) {
        return;
    }
    let _up = crate::descriptor::lock_ceiling();
    let pages_differ = |old: Option<Range>| match (old, new) {
        (Some(o), Some(n)) => !same_pages(o, n),
        _ => true,
    };
    // Pin first: the record the caller stores next may reach a slot at once.
    // The previous range is read under the lock; pinning it again in the
    // rare case its pages are the same is undone right below.
    if let Some(n) = new {
        b.engine.pin(n);
        PINS.fetch_add(1, Relaxed);
    }
    let old = {
        let mut m = lock(&t.shards[shard_of(handle)]);
        match new {
            Some(n) => {
                let old = m.insert(handle, n);
                if old.is_none() {
                    t.holds(handle);
                }
                old
            }
            None => {
                let old = m.remove(&handle);
                if old.is_some() {
                    t.lets_go(handle);
                }
                old
            }
        }
    };
    if let Some(o) = old {
        if pages_differ(old) {
            defer_unpin(o);
        } else {
            // The same pages: the pin just made stands for the old one.
            SAME_PAGES.fetch_add(1, Relaxed);
            b.engine.unpin(o);
            UNPINS.fetch_add(1, Relaxed);
        }
    }
}

/// The Class B title range `view` makes a descriptor of, as the sync pins
/// it (`vkdesc::write_view_out`: the plan's address and length, class B by
/// the engine's home class).
fn class_b_range(b: &Backend, view: &View) -> Option<Range> {
    let base =
        |r: usize| crate::resource::buffer_bytes(r as crate::object::This).map(|(a, _)| a as u64);
    let r = match crate::vkdesc::plan(view, base) {
        Plan::Cbv { address, size } if size > 0 => Range::new(address, u64::from(size)),
        Plan::Buffer { address, len, .. } if len > 0 => Range::new(address, len),
        _ => return None,
    };
    (b.engine.home_class(r.start) == Some(victory_mem::Class::Section)).then_some(r)
}

/// The vk backend, if this process runs on it (made by the device and queue
/// calls before any view is; a unit test's views never make it: `gate`).
#[inline]
fn backend() -> Option<&'static Backend> {
    if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    }
}

/// The title makes `view` at `handle` (called before its record is
/// stored). Only with [`on`].
pub(crate) fn created(handle: u64, view: &View) {
    if handle == 0 {
        return;
    }
    let Some(b) = backend() else { return };
    let t = table();
    let new = class_b_range(b, view);
    if new.is_some() {
        CREATES_B.add(1);
    } else {
        crate::hot_count::add(&CREATES_NOT_B, 1);
    }
    set(b, t, handle, new);
}

/// Known non-Class-B view creation at `handle`: clears any previous Class B
/// pin on `handle` without constructing a `View` or zeroing descriptor arrays.
/// Only with [`on`].
#[inline(always)]
pub(crate) fn clear_not_b(handle: u64) {
    if handle == 0 {
        return;
    }
    crate::hot_count::add(&CREATES_NOT_B, 1);
    let t = table();
    if t.pages[page_of(handle)].load(Acquire) == 0 {
        return;
    }
    clear_not_b_slow(t, handle);
}

#[cold]
#[inline(never)]
fn clear_not_b_slow(t: &Table, handle: u64) {
    if t.bloom[bloom_of(handle)].load(Acquire) == 0 {
        return;
    }
    let _up = crate::descriptor::lock_ceiling();
    if let Some(b) = backend() {
        set(b, t, handle, None);
    }
}

/// A placed view (`create_placed_srv` / `_uav`): a texture's only lets go of
/// what the handle held, without building the view. Only with [`on`].
pub(crate) fn created_placed(handle: u64, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) {
    const BUFFER: u32 = 1;
    if handle == 0 {
        return;
    }
    if resource[0] != BUFFER {
        clear_not_b(handle);
        return;
    }
    created(handle, &View::Placed(unordered, *resource, *desc));
}

/// `count` view descriptors of `step` bytes copied from `src` to `dst`, a
/// heap that is not shader-visible: each destination handle takes its
/// source's range (or lets go of its own). Only with [`on`].
pub(crate) fn copied(dst: u64, src: u64, count: u32, step: u64) {
    if step == 0 || dst == 0 || src == 0 {
        return;
    }
    let t = table();
    let mut b = None;
    for i in copy_order(dst, src, count, step) {
        let (from, to) = (src + i * step, dst + i * step);
        let got = if may_hold(t, from) {
            lock(&t.shards[shard_of(from)]).get(&from).copied()
        } else {
            None
        };
        if got.is_none() && !may_hold(t, to) {
            continue;
        }
        let Some(b) = *b.get_or_insert_with(backend) else {
            return;
        };
        if got.is_some() {
            COPIES_B.fetch_add(1, Relaxed);
        }
        set(b, t, to, got);
    }
}

/// The order in which [`copied`] takes a copy's slots. The bytes move as
/// `memmove` does: a destination above an overlapping source is filled from
/// its end, so no source entry is read after its own handle took another's.
fn copy_order(dst: u64, src: u64, count: u32, step: u64) -> impl Iterator<Item = u64> {
    let count = u64::from(count);
    let backwards = dst > src && dst < src.saturating_add(count * step);
    (0..count).map(move |k| if backwards { count - 1 - k } else { k })
}

/// Every handle in `[start, end)` lets go of its range (late).
fn drop_range(start: u64, end: u64) -> usize {
    if end <= start {
        return 0;
    }
    let t = table();
    let mut gone: Vec<Range> = Vec::new();
    let first = start >> SHARD_SHIFT;
    let last = (end - 1) >> SHARD_SHIFT;
    let mut take = |s: usize| {
        let mut m = lock(&t.shards[s]);
        let keys: Vec<u64> = m.range(start..end).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(r) = m.remove(&k) {
                t.lets_go(k);
                gone.push(r);
            }
        }
    };
    if last - first + 1 >= SHARDS as u64 {
        (0..SHARDS).for_each(&mut take);
    } else {
        let mut seen = [false; SHARDS];
        for p in first..=last {
            let s = p as usize % SHARDS;
            if !std::mem::replace(&mut seen[s], true) {
                take(s);
            }
        }
    }
    let n = gone.len();
    for r in gone {
        defer_unpin(r);
    }
    n
}

/// A view descriptor heap of `[start, start + len)` is released: its
/// handles hold nothing. Only with [`on`].
pub(crate) fn heap_gone(start: u64, len: u64) {
    let n = drop_range(start, start.saturating_add(len));
    HEAP_DROPS.fetch_add(n as u64, Relaxed);
}

/// The title freed its static descriptor slot of `[va, va + len)`
/// (`crate::desc_freelist`'s push): the handles in it let go (late).
pub(crate) fn slot_freed(va: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    // The title frees a texture's slots on its streaming thread, below the job
    // threads, whose view creations take the same locks.
    let _up = victory_mem::ceiling::raise();
    let n = drop_range(va, va.saturating_add(len));
    FREED.fetch_add(n as u64, Relaxed);
}

// ---- late unpins --------------------------------------------------------------

static LATE: crate::late::Queue<Range> = crate::late::Queue::new();

fn defer_unpin(range: Range) {
    LATE.push(range, crate::frame::current());
}

/// Unpins what waited long enough (the sync's start, and the 10 s line's
/// thread): one load when nothing waits; never blocks on another tick.
pub(crate) fn tick() {
    if LATE.len() == 0 {
        return;
    }
    let Some(b) = backend() else { return };
    // (`vk-create-pin` comes here at normal priority, and the unpin log is the
    // whole engine's.)
    let _up = crate::descriptor::lock_ceiling();
    let ready = LATE.take_done(
        crate::frame::current(),
        defer_frames(),
        || b.submit.handle().submitted(),
        || b.submit.retire().done(),
    );
    for r in &ready {
        b.engine.unpin(*r);
    }
    UNPINS.fetch_add(ready.len() as u64, Relaxed);
}

// ---- the line -----------------------------------------------------------------

fn start_lines() {
    let spawned = std::thread::Builder::new()
        .name("vk-create-pin".into())
        .spawn(|| {
            loop {
                for _ in 0..10 {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    tick();
                }
                log_line();
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(%e, "vk create-pin: no thread for its line");
    }
}

/// The verifier's sweep: every title slot that names a Class B range now,
/// and those whose pages are not all pinned (`unpinned_in_live_slot`). Cold:
/// two loads a slot and a load a page of each range.
fn sweep() -> (u64, u64, f64) {
    let Some(b) = backend() else {
        return (0, 0, 0.0);
    };
    let t0 = std::time::Instant::now();
    let (mut slots, mut unpinned) = (0u64, 0u64);
    let mut first: Option<Range> = None;
    crate::vkdesc::title_slot_ranges(|r| {
        slots += 1;
        if !b.engine.all_pinned(r) {
            unpinned += 1;
            first.get_or_insert(r);
        }
    });
    if let Some(r) = first {
        tracing::warn!(
            unpinned,
            first = format_args!("{:#x}+{:#x}", r.start, r.end - r.start),
            "vk create-pin verify: live title slots name Class B pages no create-time pin holds"
        );
    }
    (slots, unpinned, t0.elapsed().as_secs_f64() * 1e3)
}

fn log_line() {
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let unpinned_total = VERIFY_UNPINNED.load(Relaxed);
    let unpinned = unpinned_total - VERIFY_UNPINNED_10S.swap(unpinned_total, Relaxed);
    if verify_on() {
        let (slots, live_unpinned, ms) = sweep();
        tracing::info!(
            "vk create-pin verify sweep: b_slots={slots} unpinned_in_live_slot={live_unpinned} sweep_ms={ms:.1}"
        );
    }
    tracing::info!(
        frame = crate::frame::current(),
        "vk create-pin (10 s): live_views={} pinned_ops={} unpin_ops={} same_pages={} deferred={} \
         skipped_slot_pins={} verify_checked={} verify_unpinned={} creates_b={} creates_not_b={} \
         copies_b={} heap_drops={} freed_slots={} (verify_unpinned since start: {})",
        LIVE.load(Relaxed),
        take(&PINS),
        take(&UNPINS),
        take(&SAME_PAGES),
        LATE.len(),
        take(&SKIPPED),
        take(&VERIFY_CHECKED),
        unpinned,
        CREATES_B.take(),
        take(&CREATES_NOT_B),
        take(&COPIES_B),
        take(&HEAP_DROPS),
        take(&FREED),
        unpinned_total,
    );
}

/// [`VERIFY_UNPINNED`] at the last line (for the 10 s difference).
static VERIFY_UNPINNED_10S: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_pages_is_the_64k_page_span() {
        let r = |s: u64, l: u64| Range::new(s, l);
        assert!(same_pages(r(0x1_0000, 16), r(0x1_0100, 0x100)));
        assert!(!same_pages(r(0x1_0000, 16), r(0x2_0000, 16)));
        assert!(!same_pages(r(0x1_0000, 0x1_0000), r(0x1_0000, 0x1_0001)));
        assert!(!same_pages(r(0x1_0000, 0), r(0x1_0000, 1)));
    }

    #[test]
    fn bloom_and_shards_spread_neighbouring_handles() {
        // Neighbouring 32-byte descriptors land in different bloom counters
        // and, 4 KiB apart, in different shards.
        let h = 0x2_0000_0000u64;
        assert_ne!(bloom_of(h), bloom_of(h + 32));
        assert_ne!(shard_of(h), shard_of(h + 4096));
        assert_eq!(shard_of(h), shard_of(h + 32));
        assert!(bloom_of(u64::MAX) < 1 << BLOOM_BITS);
    }

    /// A page of handles with none held is passed by its own counter, however
    /// full the hashed ones are; a held handle never is.
    #[test]
    fn only_pages_with_a_held_handle_are_looked_into() {
        // Pages no other test uses.
        const BASE: u64 = 0x6a00_0abc_0000;
        let t = table();
        let pages = |handle| t.pages[page_of(handle)].load(Acquire);
        let (a, b, elsewhere) = (BASE, BASE + 32, BASE + (1 << SHARD_SHIFT));
        t.bloom[bloom_of(elsewhere)].fetch_add(1, AcqRel);
        t.holds(a);
        t.holds(b);
        assert!(may_hold(t, a) && may_hold(t, b));
        assert!(!may_hold(t, elsewhere));
        t.lets_go(a);
        assert!(may_hold(t, b));
        t.lets_go(b);
        assert_eq!(pages(a), 0);
        assert!(!may_hold(t, a) && !may_hold(t, b));
        t.bloom[bloom_of(elsewhere)].fetch_sub(1, AcqRel);
    }

    /// Handle entries taken one at a time in [`copy_order`] end up where
    /// `memmove` puts the records, whatever the two runs share.
    #[test]
    fn copied_entries_follow_the_bytes_of_an_overlapping_copy() {
        const STEP: u64 = 32;
        const BASE: u64 = 0x10_0000;
        for count in [0usize, 1, 2, 3, 7, 16] {
            for src in 0..24usize {
                for dst in 0..24usize {
                    let mut bytes: Vec<u32> = (0..48).collect();
                    let mut entries = bytes.clone();
                    bytes.copy_within(src..src + count, dst);
                    let (d, s) = (BASE + dst as u64 * STEP, BASE + src as u64 * STEP);
                    for i in copy_order(d, s, count as u32, STEP) {
                        entries[dst + i as usize] = entries[src + i as usize];
                    }
                    assert_eq!(entries, bytes, "{count} from {src} to {dst}");
                }
            }
        }
    }

    /// The handles of a range, and no other, let go of what they hold: each
    /// range goes to the late unpins once, and the counters that say "holds
    /// nothing" without a lock follow.
    #[test]
    fn dropping_a_range_lets_go_of_its_handles_only() {
        // Handles no other test uses, over more pages than there are shards.
        const BASE: u64 = 0x6b00_0000_0000;
        const PAGE: u64 = 1 << SHARD_SHIFT;
        let t = table();
        let hold = |handle: u64, range: Range| {
            assert!(
                lock(&t.shards[shard_of(handle)])
                    .insert(handle, range)
                    .is_none()
            );
            t.holds(handle);
        };
        let held = |handle: u64| lock(&t.shards[shard_of(handle)]).contains_key(&handle);
        // What this test's handles left to unpin later, taken out again (no
        // engine ever pinned it).
        let late = || -> Vec<u64> {
            let ours = |r: &Range| r.start >= BASE && r.end <= BASE + (1 << 40);
            let mut mine: Vec<u64> = LATE.take_if(ours).iter().map(|r| r.start).collect();
            mine.sort_unstable();
            mine
        };
        for (from, to, pages) in [
            (0, PAGE, 3),
            (PAGE - 32, PAGE + 32, 3),
            (32, 32, 2),
            (PAGE / 2, (SHARDS as u64 + 2) * PAGE, SHARDS as u64 + 4),
        ] {
            let handles: Vec<u64> = (0..pages)
                .flat_map(|p| [0, 32, PAGE / 2, PAGE - 32].map(|o| BASE + p * PAGE + o))
                .collect();
            for &h in &handles {
                hold(h, Range::new(h, 64));
                assert!(may_hold(t, h));
            }
            let (from, to) = (BASE + from, BASE + to);
            let gone: Vec<u64> = handles
                .iter()
                .copied()
                .filter(|h| (from..to).contains(h))
                .collect();
            assert_eq!(drop_range(from, to), gone.len());
            for &h in &handles {
                assert_eq!(held(h), !gone.contains(&h), "{h:#x}");
                assert!(!held(h) || may_hold(t, h));
            }
            assert_eq!(late(), gone, "each once");
            // Nothing left to let go of there.
            assert_eq!(drop_range(from, to), 0);
            drop_range(BASE, BASE + pages * PAGE);
            assert!(handles.iter().all(|&h| !held(h)));
            assert_eq!(late().len(), handles.len() - gone.len());
        }
    }
}
