//! `VICTORY_VK_SPARSE_SHRINK` (on; `=0` / `off`): the sparse pool gives card
//! memory back when the card is short of it.
//!
//! # Why
//! The budget's reclaim (`reclaim_cold`) keeps the pool's free list filled:
//! it runs only while that holds less than its reserve (128 MiB) and refills
//! it to twice that. It bounds the pool's growth and never makes it smaller.
//! In a 50-minute city session the pool went from 2,150 MB to 3,540 MB in the
//! cutscenes and stayed there with the card 600 MB over its budget: 8 blocks
//! were freed in 10 s, since the free backings lay about in blocks that other
//! pages kept, and with 128 MiB of those the reclaim never looked further.
//! (`VICTORY_VK_RECLAIM_PRESSURE_DRAIN` looks further, on cards of up to
//! 13 GiB alone.)
//!
//! # How
//! When the reclaim has nothing to do and the card is over the high mark, the
//! pool is scanned by block (`PageTable::shrink_scan`): blocks whose every
//! page is cold are reclaimed whole and go back to the driver at the release's
//! epoch (`SparsePool::reclaim_and_free`). From 95 % of the budget the cold
//! pages of blocks with few pages in use go too: `SparsePool::back` hands out
//! the fullest block's backings first, so what comes back leaves the thin
//! block, which then empties.
//!
//! The pages go through the reclaim's own path ([`Engine::reclaim_pages`]):
//! cold, unpinned, the CPU's, each checked again under the page table's lock,
//! zero-bound in this release and freed at its epoch.
//!
//! What it cannot take: a block held by a page that is pinned, the card's, or
//! named every frame. The 10 s line counts those by cause (`held=`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use victory_mem::page::shrink::{ShrinkBlocks, ShrinkRule};
use victory_mem::{Backing, Engine, PAGE, PhysPage, Watermarks};

use crate::device::Device;
use crate::mem::VramPressure;

/// Pages a frame (8 MiB): their zero binds are ~0.4 ms.
const CHUNK: usize = 128;
/// Frames a scan's pages are good for.
const SCAN_FRAMES: u32 = 120;
/// Frames a chunk waits for a release that remaps anyway (`reclaim_chunk`).
const RIDE_FRAMES: u32 = 8;
/// Thinning stops when the free list holds this much.
const FREE_MAX: u64 = 512 << 20;
/// Most a scan takes.
const SCAN_MAX: u64 = 512 << 20;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SPARSE_SHRINK").map_or(true, |v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

/// How full the card is: usage per mille of the budget, and the bytes over
/// the low mark once it is over the high one (else 0).
fn card(dev: &Device, marks: &Watermarks) -> (u64, u64) {
    #[cfg(test)]
    if let Some(c) = *tests::CARD.lock().unwrap_or_else(PoisonError::into_inner) {
        return c;
    }
    let b = crate::mem::budget_fast(dev);
    (crate::mem::fill_permille(&b), b.headroom(marks).pressure)
}

/// What a scan may take with the card at `fill` per mille of its budget and
/// `over` bytes to give back; `cold`: the reclaim's own cold age. `None`: the
/// card has room.
fn rule(fill: u64, over: u64, pool_free: u64, cold: u32) -> Option<ShrinkRule> {
    if over == 0 {
        return None;
    }
    let pressure = VramPressure::from_permille(fill);
    // Pages just taken that come back cost a fill and a bind each; a card
    // over its budget costs every frame far more.
    let (frames, thin) = match pressure {
        VramPressure::Normal => (cold.max(600), 0),
        VramPressure::High => (cold.max(120), 8),
        VramPressure::Over => (cold, 16),
    };
    Some(ShrinkRule {
        frames,
        limit: over.min(SCAN_MAX).div_ceil(PAGE) as usize,
        thin,
        thin_limit: (FREE_MAX.saturating_sub(pool_free) / PAGE) as usize,
        spare_recalled: pressure < VramPressure::Over,
    })
}

/// The last scan's pages not taken yet.
struct Scan {
    pages: VecDeque<PhysPage>,
    /// The scan's frame and its cold age.
    frame: u32,
    frames: u32,
    /// The frame of the last chunk.
    chunk: u32,
}

static SCAN: Mutex<Scan> = Mutex::new(Scan {
    pages: VecDeque::new(),
    frame: 0,
    frames: 0,
    chunk: 0,
});

/// Since the last report: `[scans, pages found, pages freed]`.
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The last scan's blocks.
static BLOCKS: Mutex<Option<ShrinkBlocks>> = Mutex::new(None);

/// `on= scans= found= freed= blocks= pages= cold= held=<by pins>/<by the
/// card>/<by names>` for the 10 s line.
pub(super) fn take_report() -> String {
    let s: [u64; 3] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    let b = BLOCKS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .unwrap_or_default();
    format!(
        "on={} scans={} found={} freed={} blocks={} pages={} cold={} held={}/{}/{}",
        u8::from(on()),
        s[0],
        s[1],
        s[2],
        b.blocks,
        b.pages,
        b.cold,
        b.by_pin,
        b.by_card,
        b.by_name
    )
}

/// One release's part (under the submitter's lock): a chunk of the last
/// scan's pages, or a new scan. Returns the backings to free.
pub(super) fn step(
    engine: &Engine,
    dev: &Device,
    frame: u32,
    pool_free: u64,
    marks: &Watermarks,
    cold: u32,
) -> Vec<(PhysPage, Backing)> {
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);
    if !on() {
        return Vec::new();
    }
    let mut scan = SCAN.lock().unwrap_or_else(PoisonError::into_inner);
    if scan.pages.is_empty() {
        let now = crate::mem::grow_reserve::now_ms();
        if now < NEXT_MS.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let (fill, over) = card(dev, marks);
        let found = rule(fill, over, pool_free, cold).is_some_and(|r| scan.look(engine, frame, r));
        NEXT_MS.store(now + if found { 250 } else { 1000 }, Ordering::Relaxed);
    }
    scan.take(engine, frame)
}

impl Scan {
    /// Scans the pool by `rule`; whether it found a page to take.
    fn look(&mut self, engine: &Engine, frame: u32, rule: ShrinkRule) -> bool {
        let (pages, blocks) = engine.shrink_scan(frame, rule);
        *BLOCKS.lock().unwrap_or_else(PoisonError::into_inner) = Some(blocks);
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(pages.len() as u64, Ordering::Relaxed);
        self.pages = pages.into();
        self.frame = frame;
        self.frames = rule.frames;
        !self.pages.is_empty()
    }

    /// The next chunk, at most one a frame, with a release whose binds wait
    /// for the card's readers anyway or after [`RIDE_FRAMES`].
    fn take(&mut self, engine: &Engine, frame: u32) -> Vec<(PhysPage, Backing)> {
        if frame.wrapping_sub(self.frame) > SCAN_FRAMES {
            self.pages.clear();
        }
        let since = frame.wrapping_sub(self.chunk);
        if self.pages.is_empty() || since == 0 || (since < RIDE_FRAMES && !engine.remap_queued()) {
            return Vec::new();
        }
        self.chunk = frame;
        let n = CHUNK.min(self.pages.len());
        let pages: Vec<PhysPage> = self.pages.drain(..n).collect();
        let (freed, _) = engine.reclaim_pages(frame, self.frames, &pages);
        STATS[2].fetch_add(freed.len() as u64, Ordering::Relaxed);
        freed
    }
}

#[cfg(test)]
mod tests;
