//! The card's bytes of CPU-owned pages at their claim (main 12-03, run
//! 1248). A copy-back writes only the 64-byte blocks the card changed since
//! the claim. Their hashes used to come from the title's bytes at the claim.
//! When the card's copy of a CPU-owned page was stale (a write the log never
//! saw, an alias's bytes), every block hashed different, and the copy-back
//! carried stale card bytes over live title pointers: the +0x4e9b54a crash.
//!
//! The release reads each such page's card bytes after its pushes and before
//! its lists ([`CardBase`], recorded with the release), and the hashes come
//! from those bytes: once the release's epoch passes (the retire), or at a
//! copy-back that comes first (it waits for the claim's epoch, which is
//! later). `VICTORY_VK_CARD_BASE=0` turns it off.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use victory_mem::{PAGE, PhysPage};

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CARD_BASE").map_or(true, |v| v != "0"))
}

/// All time: pages read, hashed at the retire, hashed at a copy-back, and
/// releases whose buffer could not be made.
pub static COUNTS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// One release's read of the card's bytes: `pages[i]` at `buf`'s `i * PAGE`.
pub(crate) struct CardBase {
    pub buf: crate::device::Buf,
    /// (page, its pool offset), sorted by page.
    pub pages: Vec<(PhysPage, u64)>,
    pub device: ash::Device,
    /// Where the card is with `buf` ([`Life`]): a buffer goes back to the
    /// stock, or is freed, only when the card never had it or is done.
    life: Life,
}

// SAFETY: the mapping is plain host memory, read only after the epoch passed.
unsafe impl Send for CardBase {}
// SAFETY: as above; shared use reads the mapping and the handles only.
unsafe impl Sync for CardBase {}

/// A card base buffer's state for the card (vk-tic-rt-alloc-opt, 12-10).
/// The buffer used to go back to the stock, or be freed, whenever the last
/// `Arc` dropped. In the normal path that is the release's retire closure,
/// after its epoch. But a merged pump's lead release (`submit.rs`, `lead`) is
/// dropped without `after` when a later batch of the pump fails, and its
/// prelude, with the card-base copy, was already given to Vulkan. The copy
/// could then land in a buffer another release had taken from the stock (or
/// in freed memory). Now:
/// - [`CardBase::record`] marks the buffer recorded (from then on a command
///   buffer may write it);
/// - the retire closure (`MemRelease::after`, after the release's epoch)
///   marks it retired;
/// - at the drop, a buffer that was recorded but never retired is neither
///   stocked nor freed. It is left alone and counted (`STOCK_COUNTS[3]`):
///   that only happens when a submission failed, and a leak is safe there.
#[derive(Default)]
struct Life {
    recorded: std::sync::atomic::AtomicBool,
    retired: std::sync::atomic::AtomicBool,
}

impl Life {
    fn mark_recorded(&self) {
        self.recorded.store(true, Ordering::Release);
    }

    fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
    }

    fn recorded(&self) -> bool {
        self.recorded.load(Ordering::Acquire)
    }

    /// Whether the buffer may be reused or freed at the drop: the card
    /// never had it, or its epoch passed.
    fn done_with(&self) -> bool {
        !self.recorded.load(Ordering::Acquire) || self.retired.load(Ordering::Acquire)
    }
}

impl Drop for CardBase {
    fn drop(&mut self) {
        if !self.life.done_with() {
            // Recorded, never retired: a command buffer the card may still
            // run writes it. Leave it (see `Life`).
            if STOCK_COUNTS[3].fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    bytes = self.buf.size,
                    "vk: a card base dropped before its release retired (a failed submission?): its buffer is left, not reused"
                );
            }
            return;
        }
        let b = crate::device::Buf {
            buffer: self.buf.buffer,
            memory: self.buf.memory,
            mapped: self.buf.mapped,
            address: self.buf.address,
            size: self.buf.size,
        };
        if let Some(b) = keep(&self.device, b) {
            free_buf(&self.device, &b);
        }
    }
}

/// Frees a card-base buffer (no stock).
fn free_buf(device: &ash::Device, b: &crate::device::Buf) {
    // The host-buffer books (`Device::free` keeps them; this frees
    // directly). Main 12-04: without it "other mapped host buffers" read
    // as a 6 GB leak (runs 1300-1305).
    if !b.mapped.is_null() {
        crate::mem::hostmem::host_buf(b.size, false);
        crate::mem::hostmem::host_buf_site(b.buffer, b.size, None);
    }
    crate::vram::sys_freed(b.memory);
    // SAFETY: the card is done with it (a retired or stocked buffer).
    unsafe {
        device.destroy_buffer(b.buffer, None);
        device.free_memory(b.memory, None);
    }
}

/// `VICTORY_VK_CARD_BASE_STOCK` (on by default since vk-tic-rt-alloc-opt;
/// `=0` off). It was off from run 1876, whose first lap with the stock on
/// (and `RES_CALM`) ended in a title crash at a site no other run has (a
/// null read). The suspicion was that a base buffer could be reused while a
/// dropped, uncommitted release's copy still wrote it, giving wrong hashes.
/// The audit (12-10) found one such path: a merged pump's lead release,
/// dropped when a later batch failed. [`Life`] now keeps a buffer out of the
/// stock unless the card never had it or its release retired. Stocked
/// buffers are kept per device. Every page slot that is hashed is written
/// whole by the release's own copy ([`copy_regions`]), so a previous
/// release's bytes are never read. Frame pacing
/// (WPR of run 1866): each release with claims made its card base with
/// `vkAllocateMemory` and freed it at the retire, ~36 a second in a still
/// scene. Each was a paging packet, a page-table update and a commitment
/// change in VidMm, beside the submit worker's and the present's
/// submissions. The stock keeps finished buffers (power-of-two sizes, at
/// most [`STOCK_MAX`] of them and [`STOCK_BYTES`]) for the next releases.
/// victory-gpu sets it every frame (the in-run A/B flips it); unset, the
/// environment's.
static STOCK_ON: AtomicU8 = AtomicU8::new(2);

/// Sets the card-base stock (see [`STOCK_ON`]).
pub fn set_stock(on: bool) {
    STOCK_ON.store(u8::from(on), Ordering::Relaxed);
}

fn stock_on() -> bool {
    match STOCK_ON.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("VICTORY_VK_CARD_BASE_STOCK").map_or(true, |v| v != "0");
            STOCK_ON.store(u8::from(on), Ordering::Relaxed);
            on
        }
    }
}

/// Kept buffers at most.
const STOCK_MAX: usize = 8;
/// Kept bytes at most; a buffer above half of it is never kept.
const STOCK_BYTES: u64 = 64 << 20;
/// The smallest stocked size.
const STOCK_MIN: u64 = 256 << 10;

/// Kept buffers and the device (`vk::Device` handle) each belongs to: tests
/// make several devices in one process.
static STOCK: Mutex<Vec<(vk::Device, crate::device::Buf)>> = Mutex::new(Vec::new());
/// All time: buffers taken from the stock, kept, made, and left because
/// they were dropped before their release retired ([`Life`]).
pub static STOCK_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The size a stocked buffer for `need` bytes is made with: the next power
/// of two (at least [`STOCK_MIN`]), or `need` itself when too big to keep.
fn stock_size(need: u64) -> u64 {
    let r = need.next_power_of_two().max(STOCK_MIN);
    if r > STOCK_BYTES / 2 { need } else { r }
}

/// The index of the smallest of `sizes` at least `need`, and at most four
/// times its stocked size (a big buffer stays for a big release). One
/// device's ([`stock_pick_of`]).
#[cfg(test)]
fn stock_pick(sizes: impl Iterator<Item = u64>, need: u64) -> Option<usize> {
    stock_pick_of(sizes.map(|s| ((), s)), (), need)
}

/// Whether a buffer of `size` joins a stock holding `held` (count, bytes).
fn stock_takes(held: (usize, u64), size: u64) -> bool {
    size <= STOCK_BYTES / 2 && held.0 < STOCK_MAX && held.1 + size <= STOCK_BYTES
}

/// A kept buffer of `device`'s of at least `need` bytes.
fn take(device: &ash::Device, need: u64) -> Option<crate::device::Buf> {
    let mut g = STOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let d = device.handle();
    let i = stock_pick_of(g.iter().map(|(o, b)| (*o, b.size)), d, need)?;
    STOCK_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    Some(g.swap_remove(i).1)
}

/// [`stock_pick`] among the buffers of device `d` (`(device, size)` each).
fn stock_pick_of<D: PartialEq>(
    held: impl Iterator<Item = (D, u64)>,
    d: D,
    need: u64,
) -> Option<usize> {
    let most = stock_size(need).saturating_mul(4);
    held.enumerate()
        .filter(|(_, (o, s))| *o == d && *s >= need && *s <= most)
        .min_by_key(|(_, (_, s))| *s)
        .map(|(i, _)| i)
}

/// Keeps `b` (the card is done with it) when the stock is on and has room;
/// otherwise hands it back to be freed.
fn keep(device: &ash::Device, b: crate::device::Buf) -> Option<crate::device::Buf> {
    if !stock_on() {
        return Some(b);
    }
    let mut g = STOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let held = (g.len(), g.iter().map(|(_, b)| b.size).sum::<u64>());
    if !stock_takes(held, b.size) {
        return Some(b);
    }
    STOCK_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    g.push((device.handle(), b));
    None
}

/// With the stock off (the in-run A/B), or at the device's end: frees what
/// it kept of `device`'s.
pub(crate) fn drain_stock(device: &ash::Device) {
    let d = device.handle();
    let mine: Vec<crate::device::Buf> = {
        let mut g = STOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *g)
            .into_iter()
            .partition(|(o, _)| *o == d);
        *g = rest;
        mine.into_iter().map(|(_, b)| b).collect()
    };
    for b in &mine {
        free_buf(device, b);
    }
}

impl CardBase {
    /// The read's copies, to record after the pushes and before the lists.
    pub(crate) fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer, pool: vk::Buffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let regions = copy_regions(&self.pages);
        // From here a command buffer writes `buf`: it is reused or freed only
        // after the release's retire (`Life`).
        self.life.mark_recorded();
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: recording; the pool lives for good and `buf` until the
        // release's epoch passes (`Drop` after the retire).
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            dev.cmd_copy_buffer(cb, pool, self.buf.buffer, &regions);
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&host));
        }
    }

    fn hashes(&self, i: usize) -> Box<[u32]> {
        // SAFETY: `buf` is host-visible, coherent and mapped for
        // `pages.len() * PAGE` bytes; callers run after the epoch passed.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.buf.mapped.add(i * PAGE as usize), PAGE as usize)
        };
        victory_mem::engine::page_block_hashes(bytes)
    }

    /// Whether [`record`](Self::record) put the read into a command buffer.
    pub(crate) fn recorded(&self) -> bool {
        self.life.recorded()
    }

    /// The release's epoch passed (its retire closure): the card is done with
    /// the buffer, which may go back to the stock at the last drop.
    pub(crate) fn mark_retired(&self) {
        self.life.mark_retired();
    }
}

/// The read's copies: page `i` (its pool offset) to bytes `i * PAGE ..
/// (i + 1) * PAGE` of the buffer. Every slot [`CardBase::hashes`] reads is
/// written whole, so a stocked buffer's earlier bytes are never read.
fn copy_regions(pages: &[(PhysPage, u64)]) -> Vec<vk::BufferCopy> {
    pages
        .iter()
        .enumerate()
        .map(|(i, &(_, o))| vk::BufferCopy {
            src_offset: o,
            dst_offset: i as u64 * PAGE,
            size: PAGE,
        })
        .collect()
}

type Pending = HashMap<PhysPage, (Arc<CardBase>, usize)>;
static PENDING: Mutex<Option<Pending>> = Mutex::new(None);

/// Makes the read for `pages` (pool offsets known), or `None`.
pub(crate) fn make(
    dev: &crate::device::Device,
    mut pages: Vec<(PhysPage, u64)>,
) -> Option<Arc<CardBase>> {
    if pages.is_empty() {
        return None;
    }
    pages.sort_unstable_by_key(|p| p.0);
    pages.dedup_by_key(|p| p.0);
    let need = pages.len() as u64 * PAGE;
    let stocked = if stock_on() {
        take(&dev.device, need)
    } else {
        drain_stock(&dev.device);
        None
    };
    let buf = match stocked {
        Some(b) => Ok(b),
        None => {
            let size = if stock_on() { stock_size(need) } else { need };
            let usage = vk::BufferUsageFlags::TRANSFER_DST;
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            STOCK_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            dev.buffer(size, usage, host | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|_| dev.buffer(size, usage, host))
        }
    };
    let Ok(buf) = buf else {
        COUNTS[3].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    COUNTS[0].fetch_add(pages.len() as u64, Ordering::Relaxed);
    Some(Arc::new(CardBase {
        buf,
        pages,
        device: dev.device.clone(),
        life: Life::default(),
    }))
}

/// The base's pages wait for their hashes (after the claim, before the
/// retire that hashes them all).
pub(crate) fn register(b: &Arc<CardBase>) {
    let mut g = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    let m = g.get_or_insert_with(Default::default);
    for (i, &(p, _)) in b.pages.iter().enumerate() {
        m.insert(p, (b.clone(), i));
    }
}

/// The retire (the release's epoch passed): hashes every page still waiting
/// on this base.
pub(crate) fn settle(engine: &victory_mem::Engine, b: &Arc<CardBase>) {
    let mut g = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(m) = g.as_mut() else { return };
    for (i, &(p, _)) in b.pages.iter().enumerate() {
        if m.get(&p).is_some_and(|(o, _)| Arc::ptr_eq(o, b)) {
            m.remove(&p);
            keep_bytes(b, i, p);
            engine.set_block_hashes(p, b.hashes(i));
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A copy-back of `pages` (after the claim's epoch): their hashes first.
pub(crate) fn settle_pages(engine: &victory_mem::Engine, pages: &[PhysPage]) {
    let mut g = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(m) = g.as_mut() else { return };
    for p in pages {
        if let Some((b, i)) = m.remove(p) {
            keep_bytes(&b, i, *p);
            engine.set_block_hashes(*p, b.hashes(i));
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `VICTORY_VK_CB_WORDS=1` (main 12-04, runs 1328/1331): the card's base
/// bytes are kept per page, and a copy-back writes only the 8-byte words
/// that differ from them inside a changed block, not the whole 64-byte block.
pub(crate) fn words_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CB_WORDS").is_ok_and(|v| v != "0"))
}

static BYTES: Mutex<Option<HashMap<PhysPage, Box<[u8]>>>> = Mutex::new(None);

fn keep_bytes(b: &CardBase, i: usize, p: PhysPage) {
    if !words_on() {
        return;
    }
    // SAFETY: as `hashes`.
    let bytes =
        unsafe { std::slice::from_raw_parts(b.buf.mapped.add(i * PAGE as usize), PAGE as usize) };
    let mut g = BYTES.lock().unwrap_or_else(PoisonError::into_inner);
    g.get_or_insert_with(Default::default)
        .insert(p, bytes.into());
}

/// The card's bytes of `p` at its last claim, if kept (`words_on`).
pub(crate) fn base_bytes(p: PhysPage) -> Option<Box<[u8]>> {
    let g = BYTES.lock().unwrap_or_else(PoisonError::into_inner);
    g.as_ref()?.get(&p).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_card_base_stock_sizes_round_up_and_big_ones_stay_exact() {
        assert_eq!(stock_size(PAGE), STOCK_MIN);
        assert_eq!(stock_size(5 * PAGE), 512 << 10);
        assert_eq!(stock_size(STOCK_BYTES / 2), STOCK_BYTES / 2);
        let big = STOCK_BYTES / 2 + PAGE;
        assert_eq!(stock_size(big), big);
    }

    #[test]
    fn vk_cpu_card_base_stock_picks_the_smallest_fit_not_a_far_bigger_one() {
        let sizes = [1 << 20, 256 << 10, 8 << 20, 512 << 10];
        assert_eq!(stock_pick(sizes.into_iter(), 300 << 10), Some(3));
        assert_eq!(stock_pick(sizes.into_iter(), PAGE), Some(1));
        assert_eq!(stock_pick(sizes.into_iter(), 2 << 20), Some(2));
        assert_eq!(stock_pick(sizes.into_iter(), 9 << 20), None);
        // 8 MB is more than four times 1 MB's stocked size.
        assert_eq!(stock_pick([8u64 << 20].into_iter(), 1 << 20), None);
    }

    /// vk-tic-rt-alloc-opt: a base buffer goes back to the stock (or is
    /// freed) only when the card never had it or its release retired. One
    /// that was recorded and then dropped without a retire (the failed pump's
    /// lead release) never does.
    #[test]
    fn vk_cpu_card_base_reuse_is_epoch_gated() {
        // Made, never recorded (an error before `record`): no command buffer
        // names it, so it may be reused.
        let l = Life::default();
        assert!(l.done_with(), "never recorded");
        // Recorded and dropped before `after` (or before its retire ran): a
        // command buffer that may be on the card writes it.
        let l = Life::default();
        l.mark_recorded();
        assert!(l.recorded());
        assert!(!l.done_with(), "recorded, not retired: never reused");
        // The normal path: recorded, submitted, retired after the epoch.
        l.mark_retired();
        assert!(l.done_with(), "retired: reused");
        // A retire is the only way back: marking recorded again (a second
        // record) does not undo it, and order of the stores does not matter.
        l.mark_recorded();
        assert!(l.done_with());
        let l = Life::default();
        l.mark_retired();
        l.mark_recorded();
        assert!(l.done_with());
    }

    /// The same invariant across threads: the retire closure runs on the
    /// retire thread, the last drop on any. A drop that sees the buffer as
    /// done with must also see the retire.
    #[test]
    fn vk_cpu_card_base_retire_on_another_thread_is_seen_at_the_drop() {
        for _ in 0..200 {
            let l = Arc::new(Life::default());
            l.mark_recorded();
            let r = l.clone();
            let t = std::thread::spawn(move || r.mark_retired());
            // Before the join the drop may see either; after it, done with.
            let _ = l.done_with();
            t.join().unwrap();
            assert!(l.done_with());
        }
    }

    /// Every page slot `hashes` reads (`i * PAGE`, `PAGE` bytes for `i` in
    /// `0..pages.len()`) is written whole by the read's own copy, so a stocked
    /// buffer's bytes from an earlier release are never hashed.
    #[test]
    fn vk_cpu_card_base_copies_cover_every_hashed_slot() {
        let pages: Vec<(PhysPage, u64)> = (0..37u32)
            .map(|i| {
                let p = PhysPage {
                    section: victory_mem::SectionId(2),
                    page: i * 3 + 1,
                };
                (p, (100 + u64::from(i) * 7) * PAGE)
            })
            .collect();
        let regions = copy_regions(&pages);
        assert_eq!(regions.len(), pages.len());
        let mut covered = vec![false; pages.len()];
        for r in &regions {
            assert_eq!(r.size, PAGE, "a whole page");
            assert_eq!(r.dst_offset % PAGE, 0);
            let i = (r.dst_offset / PAGE) as usize;
            assert!(!covered[i], "one copy a slot");
            covered[i] = true;
            assert_eq!(r.src_offset, pages[i].1, "slot i holds page i");
        }
        assert!(covered.iter().all(|&c| c), "every slot written");
        // The buffer holds them all, whatever the stock rounded it to.
        let need = pages.len() as u64 * PAGE;
        assert!(stock_size(need) >= need);
    }

    /// Stocked buffers are kept per device: one device never takes another's.
    #[test]
    fn vk_cpu_card_base_stock_is_per_device() {
        let held = [(1u8, 512u64 << 10), (2, 256 << 10), (1, 1 << 20)];
        assert_eq!(stock_pick_of(held.into_iter(), 1, PAGE), Some(0));
        assert_eq!(stock_pick_of(held.into_iter(), 2, PAGE), Some(1));
        assert_eq!(stock_pick_of(held.into_iter(), 2, 300 << 10), None);
        assert_eq!(stock_pick_of(held.into_iter(), 3, PAGE), None);
    }

    #[test]
    fn vk_cpu_card_base_stock_holds_at_most_its_count_and_bytes() {
        assert!(stock_takes((0, 0), 1 << 20));
        assert!(!stock_takes((STOCK_MAX, 0), 1 << 20));
        assert!(!stock_takes((1, STOCK_BYTES - (1 << 20) + 1), 1 << 20));
        assert!(!stock_takes((0, 0), STOCK_BYTES / 2 + 1));
    }
}
