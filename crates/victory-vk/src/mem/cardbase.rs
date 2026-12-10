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
}

// SAFETY: the mapping is plain host memory, read only after the epoch passed.
unsafe impl Send for CardBase {}
// SAFETY: as above; shared use reads the mapping and the handles only.
unsafe impl Sync for CardBase {}

impl Drop for CardBase {
    fn drop(&mut self) {
        // The last holder is the release's retire closure, which runs after
        // its epoch (see `register`), so the card is done with the buffer:
        // it may go back to the stock for the next release.
        let b = crate::device::Buf {
            buffer: self.buf.buffer,
            memory: self.buf.memory,
            mapped: self.buf.mapped,
            address: self.buf.address,
            size: self.buf.size,
        };
        if let Some(b) = keep(b) {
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

/// `VICTORY_VK_CARD_BASE_STOCK` (off by default; `=1` on). Off since run
/// 1876: its first lap with the stock on ended in a title crash at a site no
/// other run has (a null read); a base buffer reused while a dropped,
/// uncommitted release's copy might still write it would give wrong hashes,
/// and the stock had no frame-time gain (run 1873). Frame pacing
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
            let on = std::env::var("VICTORY_VK_CARD_BASE_STOCK").is_ok_and(|v| v != "0");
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

static STOCK: Mutex<Vec<crate::device::Buf>> = Mutex::new(Vec::new());
/// All time: buffers taken from the stock, kept, and made.
pub static STOCK_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The size a stocked buffer for `need` bytes is made with: the next power
/// of two (at least [`STOCK_MIN`]), or `need` itself when too big to keep.
fn stock_size(need: u64) -> u64 {
    let r = need.next_power_of_two().max(STOCK_MIN);
    if r > STOCK_BYTES / 2 { need } else { r }
}

/// The index of the smallest of `sizes` at least `need`, and at most four
/// times its stocked size (a big buffer stays for a big release).
fn stock_pick(sizes: impl Iterator<Item = u64>, need: u64) -> Option<usize> {
    let most = stock_size(need).saturating_mul(4);
    sizes
        .enumerate()
        .filter(|&(_, s)| s >= need && s <= most)
        .min_by_key(|&(_, s)| s)
        .map(|(i, _)| i)
}

/// Whether a buffer of `size` joins a stock holding `held` (count, bytes).
fn stock_takes(held: (usize, u64), size: u64) -> bool {
    size <= STOCK_BYTES / 2 && held.0 < STOCK_MAX && held.1 + size <= STOCK_BYTES
}

/// A kept buffer of at least `need` bytes.
fn take(need: u64) -> Option<crate::device::Buf> {
    let mut g = STOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let i = stock_pick(g.iter().map(|b| b.size), need)?;
    STOCK_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    Some(g.swap_remove(i))
}

/// Keeps `b` when the stock is on and has room; otherwise hands it back to
/// be freed.
fn keep(b: crate::device::Buf) -> Option<crate::device::Buf> {
    if !stock_on() {
        return Some(b);
    }
    let mut g = STOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let held = (g.len(), g.iter().map(|b| b.size).sum::<u64>());
    if !stock_takes(held, b.size) {
        return Some(b);
    }
    STOCK_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    g.push(b);
    None
}

/// With the stock off (the in-run A/B): frees what it kept.
fn drain_stock(device: &ash::Device) {
    let all = std::mem::take(&mut *STOCK.lock().unwrap_or_else(PoisonError::into_inner));
    for b in &all {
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
        let regions: Vec<vk::BufferCopy> = self
            .pages
            .iter()
            .enumerate()
            .map(|(i, &(_, o))| vk::BufferCopy {
                src_offset: o,
                dst_offset: i as u64 * PAGE,
                size: PAGE,
            })
            .collect();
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
        take(need)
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

    #[test]
    fn vk_cpu_card_base_stock_holds_at_most_its_count_and_bytes() {
        assert!(stock_takes((0, 0), 1 << 20));
        assert!(!stock_takes((STOCK_MAX, 0), 1 << 20));
        assert!(!stock_takes((1, STOCK_BYTES - (1 << 20) + 1), 1 << 20));
        assert!(!stock_takes((0, 0), STOCK_BYTES / 2 + 1));
    }
}
