//! DirectStorage's BCPack decode on the card (B2 Phase 2a/2b): the bridge
//! from victory-hle's dstorage to victory-vk's `bcpack_gpu::BcpackGpu` on
//! the vk backend's device. The card makes a batch of streams' lane records
//! (`bcpack::decode_lanes`), and either hands them back for dstorage to turn
//! into BC blocks on its workers (`bcpack::unpack_records`, Phase 2a), or
//! unpacks them itself, in the same workgroups as the lanes, and hands back
//! the BC blocks (Phase 2b).
//!
//! The decoder is made on first use once the vk backend exists (never
//! making the backend), for the one table set dstorage parses. A batch runs
//! on the device's background queue (`Queues::background`) and signals the
//! decoder's own timeline: never through the submitter (`run_item_ex`),
//! whose items share the title's compute or transfer queue and timeline, so
//! a batch of ~10-25 ms there held up the title's compute work and the
//! sparse binds chained behind it, and raced the alias binds on the
//! transfer queue (run 1603's hang). Without the `vk` feature, under D3D12,
//! without a fourth queue in the family, or once the card failed a batch,
//! nothing is taken and dstorage decodes on the CPU.
//!
//! # GPU BCPack v2 (T2.5): lanes, no decoder lock
//!
//! The decoder is a pool of `VICTORY_VK_GPU_BCPACK_LANES` lanes (default
//! [`DEFAULT_LANES`]; `bcpack_gpu::Lane`: a batch's input, output and
//! command buffer) on one timeline semaphore. [`bcpack_gpu_submit`] stages
//! a batch into a free lane and submits it, blocking only while every lane
//! is in flight, and hands back a [`BcpackInFlight`]; its
//! [`BcpackInFlight::finish`] waits for the batch's value, copies its
//! results out and gives the lane back. No lock is held across a card
//! wait: v1 held one decoder mutex over the whole batch, fence wait
//! included, so one batch was in flight in the process. Each batch writes
//! its own span of one slab ring ([`Ring`]: a span the card may still be
//! writing is waited for before it is used again), 128 MiB with lanes
//! (`VICTORY_VK_GPU_BCPACK_SLAB_MB`). With more than one lane the inputs
//! are device-local and host-visible (resizable BAR,
//! `VICTORY_VK_GPU_BCPACK_INPUT_BAR`): no copy, so no barrier keeps one
//! lane's dispatches behind the previous lane's.
//!
//! The 10 s line ([`bcpack_produced_line`]) has the pool's figures: lanes
//! busy at a submit (mean, most), batches and streams a batch, ms staging
//! and submitting, ms waiting for a lane and for the card, MB/s of blocks.
//!
//! # Direct to the textures (`VICTORY_VK_GPU_BCPACK_DIRECT`, Stage 2)
//!
//! With the card unpacking ([`bcpack_gpu_lanes_slots`] with `blocks`), each
//! batch claims its span in victory-vk's `produced` registry first, and
//! waits (at most [`imp`]'s `LEASE_WAIT`) for the texture uploads still
//! reading that span; past that the batch goes to the CPU. Each stream
//! comes back with its [`BcpackSlot`]; once dstorage has written the blocks
//! into a plain destination and told the GPU side, it hands the slot on
//! ([`bcpack_produced`]), and the upload that follows reads the raw tiled
//! bytes from the slab instead of title memory (victory-vk `produced`),
//! waiting on the decoder's timeline for the slot's batch.
//!
//! # Early completion (`VICTORY_VK_DS_EARLY`, part 3) and raw reads
//! (`VICTORY_VK_DS_RAW_VRAM`, part 4)
//!
//! [`bcpack_produced_early`] inserts a slot whose bytes title memory does
//! not hold (invariant DS-1, victory-vk `produced`); this module is the
//! materialiser that copies them back when needed (a slab read on a free
//! lane, then dstorage's title writer, [`bcpack_set_title_writer`]).
//! [`bcpack_gpu_raw_submit`] copies an uncompressed read's bytes into the
//! slab. Both stay off until `produced::early_live`.

use victory_formats::bcpack::Tables;

/// Lanes (batches in flight) unless `VICTORY_VK_GPU_BCPACK_LANES` says.
pub const DEFAULT_LANES: usize = 4;

/// `VICTORY_VK_GPU_BCPACK_LANES`'s value: lanes, 1 to 16 (default
/// [`DEFAULT_LANES`]).
#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
pub(crate) fn lanes_from(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (1..=16).contains(n))
        .unwrap_or(DEFAULT_LANES)
}

/// The slab's bytes: `VICTORY_VK_GPU_BCPACK_SLAB_MB` (MiB), else 128 MiB
/// with more than one lane and `one` with one; never less than `one` (a
/// lane's output).
#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
pub(crate) fn slab_from(v: Option<&str>, lanes: usize, one: u64) -> u64 {
    let asked = v
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|mb| (1..=4096).contains(mb))
        .map(|mb| mb << 20);
    asked
        .unwrap_or(if lanes > 1 { 128 << 20 } else { one })
        .max(one)
}

/// One stream: its BC format (1, 3, 4, 5, 6 or 7), bytes (after zlib, if
/// any), and the blocks its destination holds.
pub struct BcpackStream<'a> {
    pub bc: u8,
    pub src: &'a [u8],
    pub blocks: usize,
}

/// Where a stream's BC blocks are in the decoder's slab
/// (`VICTORY_VK_GPU_BCPACK_DIRECT`): for [`bcpack_produced`] once its
/// destination is written. Opaque; stale once a later batch reuses the
/// span (then refused). `ready` is its batch's value on the decoder's
/// timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BcpackSlot {
    seq: u64,
    offset: u64,
    len: u64,
    ready: u64,
}

impl BcpackSlot {
    /// Bytes `[at, at + len)` of the stream's blocks, as a slot of their
    /// own (a destination shown at several title spans offers each);
    /// `None` outside the stream or empty.
    pub fn sub(&self, at: usize, len: usize) -> Option<BcpackSlot> {
        let (at, len) = (at as u64, len as u64);
        (len != 0 && at.checked_add(len)? <= self.len).then_some(BcpackSlot {
            seq: self.seq,
            offset: self.offset + at,
            len,
            ready: self.ready,
        })
    }

    /// Whether title address `va` may show this slot's first byte: the
    /// detile reads the slab in 4-byte words at the texture's own
    /// alignment, so both must agree modulo 4.
    pub fn aligned_for(&self, va: usize) -> bool {
        (va as u64).wrapping_sub(self.offset) % 4 == 0
    }

    /// The bytes it holds.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// `VICTORY_VK_GPU_BCPACK_DIRECT=1` under the vk backend's build: the
/// batches keep their blocks in the slab for the texture uploads.
pub fn bcpack_gpu_direct() -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        victory_vk::produced::direct_on()
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        false
    }
}

/// `VICTORY_VK_DS_EARLY=1` and live (victory-vk `produced::early_live`):
/// a request may complete at its batch's submit, its destination held by
/// the slab until something needs title memory.
pub fn bcpack_gpu_early() -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        victory_vk::produced::early_live()
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        false
    }
}

/// `VICTORY_VK_DS_RAW_VRAM=1` and live: uncompressed reads go to the slab
/// ([`bcpack_gpu_raw_submit`]) and complete early.
pub fn bcpack_gpu_raw_vram() -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        victory_vk::produced::raw_vram_live()
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        false
    }
}

/// dstorage's way of writing a destination's bytes into title memory, for
/// the copy-back of an early destination (`VICTORY_VK_DS_EARLY`). Set
/// once.
pub fn bcpack_set_title_writer(f: fn(usize, &[u8]) -> bool) {
    let _ = TITLE_WRITER.set(f);
}

static TITLE_WRITER: std::sync::OnceLock<fn(usize, &[u8]) -> bool> = std::sync::OnceLock::new();

/// Title memory `[guest_va, guest_va + len)` now holds `slot`'s blocks
/// (written and told): the next texture upload there may read them from
/// the slab. `false` if the slot is stale or the length differs (the
/// upload reads title memory, as before).
pub fn bcpack_produced(guest_va: usize, len: usize, slot: BcpackSlot) -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::produced(guest_va, len, slot, false)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (guest_va, len, slot);
        false
    }
}

/// Early completion: `[guest_va, guest_va + len)` is to hold `slot`'s
/// bytes (BC format `bc`, 0 for a raw read), which title memory does not
/// (it is not written). Only for a shape the census allowlist names
/// (written, never read on the CPU: victory-vk `produced::Census`).
/// `false`: not kept (off, not allowed, or a stale slot): the caller
/// writes title memory itself, as without.
pub fn bcpack_produced_early(guest_va: usize, len: usize, slot: BcpackSlot, bc: u8) -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        let shape = victory_vk::produced::Shape {
            format: u32::from(bc),
            bytes: len as u32,
            site: 0,
        };
        bcpack_gpu_early()
            && victory_vk::produced::census_allowlist().contains(&shape)
            && imp::produced(guest_va, len, slot, true)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (guest_va, len, slot, bc);
        false
    }
}

/// `VICTORY_DS_READ_CENSUS`: a DirectStorage write of a destination of BC
/// format `bc` (0: none) and `len` bytes at `guest_va`.
pub fn bcpack_census_note_write(guest_va: usize, len: usize, bc: u8) {
    #[cfg(all(windows, feature = "vk"))]
    if victory_vk::produced::census_on() {
        victory_vk::produced::census().note_write(
            guest_va as u64,
            len as u64,
            victory_vk::produced::Shape {
                format: u32::from(bc),
                bytes: len as u32,
                site: 0,
            },
        );
    }
    #[cfg(not(all(windows, feature = "vk")))]
    let _ = (guest_va, len, bc);
}

/// `VICTORY_DS_READ_CENSUS`: the census written to its file, and its
/// figures for the 10 s line (empty when off).
pub fn bcpack_census_save() -> String {
    #[cfg(all(windows, feature = "vk"))]
    if victory_vk::produced::census_on()
        && let Some((writes, reads, stray, allowed)) = victory_vk::produced::census_save()
    {
        return format!(
            " ds_census_writes={writes} ds_census_reads={reads} ds_census_stray={stray} ds_census_allowed={allowed}"
        );
    }
    String::new()
}

/// The pool's figures since the last line, then the `produced` registry's
/// since the start (empty unless [`bcpack_gpu_direct`]): entries inserted,
/// refused, invalidated, reclaimed; uploads served from the slab (and their
/// MB), lookups missed; claims that waited for leases, and were given up;
/// early entries and their copy-backs.
pub fn bcpack_produced_line() -> String {
    #[cfg(all(windows, feature = "vk"))]
    {
        let mut line = imp::pool_line();
        if bcpack_gpu_direct() {
            let (c, bytes) = victory_vk::produced::counts();
            line += &format!(
                " slab_in={} slab_refused={} slab_invalid={} slab_reclaimed={} slab_served={} slab_served_mb={:.0} slab_missed={} slab_waits={} slab_given_up={} slab_ready_leases={}",
                c.inserted,
                c.refused,
                c.invalidated,
                c.reclaimed,
                c.served,
                bytes as f64 / 1e6,
                c.missed,
                c.waited,
                c.unclaimed,
                c.ready_leases
            );
            if victory_vk::produced::early_asked() {
                line += &format!(
                    " early={} early_on_evict={} early_on_fault={} early_on_write={} early_on_replace={} early_failed={} early_pinned={}",
                    c.early, c.on_evict, c.on_fault, c.on_write, c.on_replace, c.failed, c.pinned
                );
            }
        }
        line
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        String::new()
    }
}

/// Whether the card takes a stream of format `bc`, `src_len` bytes, for a
/// destination of `dest_len` bytes, with `tables`: the vk backend is up,
/// the decoder made, and the stream fits a batch alone. Never blocks on a
/// running batch.
pub fn bcpack_gpu_takes(tables: &'static Tables, bc: u8, src_len: usize, dest_len: usize) -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::takes(tables, bc, src_len, dest_len)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (tables, bc, src_len, dest_len);
        false
    }
}

/// The stream bytes a lane's batch holds (0: no decoder yet): the
/// batcher sends a batch once it has gathered most of this.
pub fn bcpack_gpu_lane_input_bytes() -> usize {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::lane_input_bytes()
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        0
    }
}

/// `streams` decoded on the card in as few batches as fit: with `blocks`,
/// each stream's BC blocks (`blocks * Layout::block` bytes, the destination
/// whole: both stages); without, its lane records (`blocks *
/// Layout::stride()` bytes, for `bcpack::unpack_records`). `None` for a
/// stream the card found corrupt or could not take (decode it on the CPU),
/// and `None` for the whole batch if the card is not available. Blocks
/// until done.
pub fn bcpack_gpu_lanes(
    tables: &'static Tables,
    streams: &[BcpackStream],
    blocks: bool,
) -> Option<Vec<Option<Vec<u8>>>> {
    bcpack_gpu_lanes_slots(tables, streams, blocks)
        .map(|v| v.into_iter().map(|m| m.map(|(b, _)| b)).collect())
}

/// [`bcpack_gpu_lanes`], each stream's bytes with its slot in the slab when
/// [`bcpack_gpu_direct`] and `blocks`: [`bcpack_gpu_submit`] then
/// [`BcpackInFlight::finish`].
pub fn bcpack_gpu_lanes_slots(
    tables: &'static Tables,
    streams: &[BcpackStream],
    blocks: bool,
) -> Option<Vec<Option<(Vec<u8>, Option<BcpackSlot>)>>> {
    bcpack_gpu_submit(tables, streams, blocks).map(BcpackInFlight::finish)
}

/// Batches on the card (GPU BCPack v2): what [`bcpack_gpu_submit`] sent.
/// [`BcpackInFlight::finish`] (on any thread) waits for them and hands
/// back each stream's result, in the order given.
pub struct BcpackInFlight {
    #[cfg(all(windows, feature = "vk"))]
    inner: imp::InFlight,
    #[cfg(not(all(windows, feature = "vk")))]
    _none: (),
}

impl BcpackInFlight {
    /// Each stream's result: its blocks or records with its slot (`None`:
    /// decode it on the CPU). Blocks until the card is done.
    pub fn finish(self) -> Vec<Option<(Vec<u8>, Option<BcpackSlot>)>> {
        #[cfg(all(windows, feature = "vk"))]
        {
            self.inner.finish()
        }
        #[cfg(not(all(windows, feature = "vk")))]
        {
            let _ = self._none;
            Vec::new()
        }
    }

    /// Each stream's slot as submitted (`VICTORY_VK_GPU_BCPACK_DIRECT` and
    /// blocks; `None` for a stream that goes to the CPU), for early
    /// completion: valid at once, its bytes ready at its `ready` value.
    pub fn slots(&self) -> Vec<Option<BcpackSlot>> {
        #[cfg(all(windows, feature = "vk"))]
        {
            self.inner.slots()
        }
        #[cfg(not(all(windows, feature = "vk")))]
        {
            Vec::new()
        }
    }
}

/// `streams` staged and submitted to the card's lanes (see the module
/// doc), blocking only while every lane is in flight: `None` if the card
/// is not available.
pub fn bcpack_gpu_submit(
    tables: &'static Tables,
    streams: &[BcpackStream],
    blocks: bool,
) -> Option<BcpackInFlight> {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::submit(tables, streams, blocks).map(|inner| BcpackInFlight { inner })
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (tables, streams, blocks);
        None
    }
}

/// `VICTORY_VK_DS_RAW_VRAM`: `bytes` copied into the slab on a lane, with
/// a slot ([`BcpackInFlight::slots`]) for [`bcpack_produced_early`].
/// `None` if the card or the room is not there.
pub fn bcpack_gpu_raw_submit(bytes: &[u8]) -> Option<BcpackInFlight> {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::raw_submit(bytes).map(|inner| BcpackInFlight { inner })
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = bytes;
        None
    }
}

/// The ring's next batch start (`VICTORY_VK_GPU_BCPACK_DIRECT`): after
/// `end`, aligned, or the slab's start when that is past `size`.
#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
pub(crate) fn next_cursor(end: u64, size: u64) -> u64 {
    let at = end.next_multiple_of(256);
    if at >= size { 0 } else { at }
}

#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The slab ring (v2): where the next batch's span starts, and the spans
/// of batches submitted and not yet finished, oldest first, with their
/// timeline values.
#[derive(Debug)]
#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
pub(crate) struct Ring {
    pub(crate) cursor: u64,
    size: u64,
    inflight: std::collections::VecDeque<(u64, u64, u64)>,
}

#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
impl Ring {
    pub(crate) fn new(size: u64) -> Ring {
        Ring {
            cursor: 0,
            size,
            inflight: Default::default(),
        }
    }

    /// The value to wait for before a batch may write `[start, end)`: the
    /// newest batch in flight over it (0: none).
    pub(crate) fn wait_for(&self, start: u64, end: u64) -> u64 {
        self.inflight
            .iter()
            .filter(|r| overlaps((r.0, r.1), (start, end)))
            .map(|r| r.2)
            .max()
            .unwrap_or(0)
    }

    /// A batch at `[start, end)` was submitted with `value`: the cursor
    /// moves past it.
    pub(crate) fn sent(&mut self, start: u64, end: u64, value: u64) {
        self.inflight.push_back((start, end, value));
        self.cursor = next_cursor(end, self.size);
    }

    /// The card has reached `value` (values pass in submission order):
    /// those batches are no longer in flight.
    pub(crate) fn reached(&mut self, value: u64) {
        self.inflight.retain(|r| r.2 > value);
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.inflight.len()
    }
}

/// A pool of `T` (lanes): taken by one thread at a time, given back by
/// any; a take blocks while none is free.
#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
pub(crate) struct Pool<T> {
    free: std::sync::Mutex<Vec<T>>,
    freed: std::sync::Condvar,
    total: usize,
}

#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
impl<T> Pool<T> {
    pub(crate) fn new(items: Vec<T>) -> Pool<T> {
        Pool {
            total: items.len(),
            free: std::sync::Mutex::new(items),
            freed: std::sync::Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<T>> {
        self.free
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A free one, if any: (it, how many others were busy as it was taken).
    pub(crate) fn try_take(&self) -> Option<(T, usize)> {
        let mut free = self.lock();
        let t = free.pop()?;
        Some((t, self.total - free.len() - 1))
    }

    /// A free one, waiting for it: (it, how many others were busy as it
    /// was taken, how long it waited).
    pub(crate) fn take(&self) -> (T, usize, std::time::Duration) {
        let since = std::time::Instant::now();
        let mut free = self.lock();
        loop {
            if let Some(t) = free.pop() {
                let busy = self.total - free.len() - 1;
                return (t, busy, since.elapsed());
            }
            free = self
                .freed
                .wait(free)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    pub(crate) fn give(&self, t: T) {
        self.lock().push(t);
        self.freed.notify_one();
    }

    pub(crate) fn busy(&self) -> usize {
        self.total - self.lock().len()
    }

    pub(crate) fn total(&self) -> usize {
        self.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    #[test]
    fn sub_slots_stay_inside_and_keep_alignment() {
        let s = BcpackSlot {
            seq: 3,
            offset: 0x100,
            len: 0x2_0000,
            ready: 17,
        };
        let t = s.sub(0x1_0000, 0x1_0000).unwrap();
        assert_eq!(
            (t.seq, t.offset, t.len, t.ready),
            (3, 0x1_0100, 0x1_0000, 17)
        );
        assert_eq!(s.sub(0x1_0000, 0x1_0001), None);
        assert_eq!(s.sub(0, 0), None);
        assert_eq!(s.sub(usize::MAX, 2), None);
        assert!(s.aligned_for(0x7000_0000));
        assert!(t.aligned_for(0x7000_0004));
        assert!(!t.aligned_for(0x7000_0002));
    }

    #[test]
    fn the_ring_cursor_aligns_and_wraps() {
        assert_eq!(next_cursor(0, 1 << 20), 0);
        assert_eq!(next_cursor(1, 1 << 20), 256);
        assert_eq!(next_cursor(256, 1 << 20), 256);
        assert_eq!(next_cursor((1 << 20) - 1, 1 << 20), 0);
        assert_eq!(next_cursor(1 << 20, 1 << 20), 0);
    }

    #[test]
    fn lanes_and_slab_from_the_environment() {
        assert_eq!(lanes_from(None), DEFAULT_LANES);
        assert_eq!(lanes_from(Some(" 2 ")), 2);
        assert_eq!(lanes_from(Some("0")), DEFAULT_LANES);
        assert_eq!(lanes_from(Some("17")), DEFAULT_LANES);
        assert_eq!(lanes_from(Some("x")), DEFAULT_LANES);
        let one = 32 << 20;
        assert_eq!(slab_from(None, 4, one), 128 << 20);
        assert_eq!(slab_from(None, 1, one), one);
        assert_eq!(slab_from(Some("256"), 4, one), 256 << 20);
        // Never under a lane's output.
        assert_eq!(slab_from(Some("8"), 4, one), one);
    }

    /// A span is never handed to a batch while an earlier batch over it is
    /// still on the card: the ring names the value to wait for, and once
    /// it passed, nothing.
    #[test]
    fn the_ring_waits_for_batches_in_flight_over_a_span() {
        let mut r = Ring::new(1 << 20);
        r.sent(0, 0x4_0000, 1);
        r.sent(0x4_0000, 0x8_0000, 2);
        assert_eq!(r.cursor, 0x8_0000);
        assert_eq!(r.wait_for(0x8_0000, 0x10_0000), 0);
        assert_eq!(r.wait_for(0x3_ff00, 0x4_0100), 2);
        assert_eq!(r.wait_for(0, 0x100), 1);
        r.sent(0x8_0000, 0x10_0000, 3);
        // Wrapped.
        assert_eq!(r.cursor, 0);
        assert_eq!(r.wait_for(0, 0x10_0000), 3);
        r.reached(2);
        assert_eq!(r.in_flight(), 1);
        assert_eq!(r.wait_for(0, 0x8_0000), 0);
        assert_eq!(r.wait_for(0, 0x8_0001), 3);
        r.reached(3);
        assert_eq!(r.wait_for(0, 1 << 20), 0);
    }

    /// The v2 schedule without a card: submitters take lanes (never more
    /// than there are), signal timeline values in submission order under
    /// one lock, and a completer finishes them in FIFO order, giving the
    /// lanes back. Every batch's span is waited for before reuse.
    #[test]
    fn lanes_bound_the_batches_in_flight_and_finish_in_order() {
        const LANES: usize = 4;
        const BATCHES: u64 = 400;
        let pool = Arc::new(Pool::new((0..LANES).collect::<Vec<usize>>()));
        let ring = Arc::new(std::sync::Mutex::new(Ring::new(64 << 10)));
        // The "card": the value it has reached.
        let reached = Arc::new(AtomicU64::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let submitted = Arc::new(std::sync::Mutex::new(0u64));
        let (tx, rx) = std::sync::mpsc::channel::<(usize, u64, (u64, u64))>();
        let completer = {
            let (pool, ring, reached, in_flight) = (
                pool.clone(),
                ring.clone(),
                reached.clone(),
                in_flight.clone(),
            );
            std::thread::spawn(move || {
                let mut last = 0;
                for (lane, value, _span) in rx {
                    // FIFO: values come in submission order.
                    assert!(value > last, "finished {value} after {last}");
                    last = value;
                    // The card finishes it.
                    reached.fetch_max(value, Ordering::SeqCst);
                    ring.lock().unwrap().reached(value);
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    pool.give(lane);
                }
                last
            })
        };
        let mut seed = 0x9e37_79b9_u64;
        for _ in 0..BATCHES {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let len = 0x400 + (seed >> 40) % 0x3000;
            let (lane, busy, _) = pool.take();
            assert!(busy < LANES);
            let n = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            assert!(n <= LANES);
            most.fetch_max(n, Ordering::SeqCst);
            let (start, wait) = {
                let r = ring.lock().unwrap();
                let start = if r.cursor + len > (64 << 10) {
                    0
                } else {
                    r.cursor
                };
                (start, r.wait_for(start, start + len))
            };
            // Wait until the card passed whatever is still over the span.
            while reached.load(Ordering::SeqCst) < wait {
                std::thread::yield_now();
            }
            assert_eq!(
                ring.lock().unwrap().wait_for(start, start + len),
                0,
                "a span reused while a batch over it is in flight"
            );
            let value = {
                let mut s = submitted.lock().unwrap();
                *s += 1;
                ring.lock().unwrap().sent(start, start + len, *s);
                *s
            };
            tx.send((lane, value, (start, start + len))).unwrap();
        }
        drop(tx);
        assert_eq!(completer.join().unwrap(), BATCHES);
        assert_eq!(pool.busy(), 0);
        assert_eq!(pool.total(), LANES);
        assert!(most.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn a_pool_take_waits_for_a_give() {
        let pool = Arc::new(Pool::new(vec![1u8]));
        let (one, busy) = pool.try_take().unwrap();
        assert_eq!((one, busy), (1, 0));
        assert!(pool.try_take().is_none());
        let p = pool.clone();
        let t = std::thread::spawn(move || p.take());
        std::thread::sleep(std::time::Duration::from_millis(20));
        // Nothing to take yet: still waiting (or not even started).
        assert!(!t.is_finished());
        pool.give(one);
        let (got, busy, _) = t.join().unwrap();
        // No other lane: none busy beside it.
        assert_eq!((got, busy), (1, 0));
        assert_eq!(pool.busy(), 1);
    }

    #[test]
    fn without_the_card_nothing_is_produced() {
        #[cfg(not(all(windows, feature = "vk")))]
        {
            assert!(!bcpack_gpu_direct());
            assert!(!bcpack_gpu_early());
            let slot = BcpackSlot {
                seq: 1,
                offset: 0,
                len: 16,
                ready: 0,
            };
            assert!(!bcpack_produced(0x1000, 16, slot));
            assert!(!bcpack_produced_early(0x1000, 16, slot, 7));
            assert!(bcpack_gpu_raw_submit(&[1, 2, 3]).is_none());
            assert_eq!(bcpack_gpu_lane_input_bytes(), 0);
        }
    }
}

#[cfg(all(windows, feature = "vk"))]
mod imp {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock, PoisonError};
    use std::time::{Duration, Instant};

    use victory_formats::bcpack::{Layout, Tables};
    use victory_vk::bcpack_gpu::{BcpackGpu, Lane, Staged, Stream, Want, fits_alone};
    use victory_vk::produced;

    use super::{BcpackSlot, BcpackStream, Pool, Ring};

    /// Stream bytes (input) and records or blocks (output: its slab span)
    /// a lane's batch holds at most. A 64 KiB request's stream is ~80-110
    /// KiB and its records 96-128 KiB.
    const INPUT_BYTES: u64 = 16 << 20;
    const OUTPUT_BYTES: u64 = 32 << 20;
    /// A batch the card has not finished in this long is given up, and the
    /// card with it (its buffers may still be written).
    const TIMEOUT_NS: u64 = 2_000_000_000;
    /// `VICTORY_VK_GPU_BCPACK_DIRECT`: how long a batch waits for the
    /// texture uploads still reading its slab span (or a copy-back of an
    /// early entry there) before it goes to the CPU instead.
    const LEASE_WAIT: Duration = Duration::from_millis(20);

    struct Decoder {
        gpu: BcpackGpu,
        /// The tables it holds (dstorage parses one set for the process).
        tables: usize,
        lanes: Pool<Lane>,
        ring: Mutex<Ring>,
    }

    static DECODER: OnceLock<Option<Decoder>> = OnceLock::new();
    /// A batch failed or timed out: the card takes nothing more.
    static BROKEN: AtomicBool = AtomicBool::new(false);

    fn env(name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    fn decoder(tables: &'static Tables) -> Option<&'static Decoder> {
        if BROKEN.load(Ordering::Relaxed) {
            return None;
        }
        let b = crate::backend::vk_if_made()?;
        DECODER
            .get_or_init(|| make(&b.dev, tables))
            .as_ref()
            .filter(|d| d.tables == std::ptr::from_ref(tables) as usize)
    }

    fn made() -> Option<&'static Decoder> {
        if BROKEN.load(Ordering::Relaxed) {
            return None;
        }
        DECODER.get()?.as_ref()
    }

    fn make(dev: &victory_vk::device::Device, tables: &'static Tables) -> Option<Decoder> {
        let want = super::lanes_from(env("VICTORY_VK_GPU_BCPACK_LANES").as_deref());
        let slab = super::slab_from(
            env("VICTORY_VK_GPU_BCPACK_SLAB_MB").as_deref(),
            want,
            OUTPUT_BYTES,
        );
        let on_card = env("VICTORY_VK_GPU_BCPACK_INPUT_BAR").map_or(want > 1, |v| v.trim() == "1");
        let gpu = match BcpackGpu::new_shared(dev, tables, slab) {
            Ok(gpu) => gpu,
            Err(e) => {
                tracing::warn!("dstorage: no BCPack decoder on the card ({e}); the CPU decodes");
                return None;
            }
        };
        let mut lanes = Vec::with_capacity(want);
        for _ in 0..want {
            match gpu.new_lane(dev, INPUT_BYTES, OUTPUT_BYTES, on_card) {
                Ok(l) => lanes.push(l),
                Err(e) => {
                    tracing::warn!(made = lanes.len(), "dstorage: a BCPack lane failed ({e})");
                    break;
                }
            }
        }
        if lanes.is_empty() {
            // SAFETY: nothing was submitted.
            unsafe { gpu.destroy(dev) };
            tracing::warn!("dstorage: no BCPack lane on the card; the CPU decodes");
            return None;
        }
        tracing::info!(
            lanes = lanes.len(),
            input_on_card = lanes[0].input_on_card(),
            slab_mb = slab >> 20,
            input_mb = INPUT_BYTES >> 20,
            output_mb = OUTPUT_BYTES >> 20,
            "dstorage: BCPack runs on the card, GPU BCPack v2 (VICTORY_VK_GPU_BCPACK, _LANES)"
        );
        if produced::direct_on() {
            let (buffer, address, _) = gpu.slab();
            let mut g = produced::global();
            g.set_slab(buffer, address);
            g.set_timeline(gpu.timeline());
            drop(g);
            produced::set_materializer(Box::new(Materialize));
            tracing::info!(
                "dstorage: BCPack blocks stay on the card for the texture uploads (VICTORY_VK_GPU_BCPACK_DIRECT)"
            );
        }
        Some(Decoder {
            gpu,
            tables: std::ptr::from_ref(tables) as usize,
            ring: Mutex::new(Ring::new(slab)),
            lanes: Pool::new(lanes),
        })
    }

    pub(super) fn lane_input_bytes() -> usize {
        made().map_or(0, |_| INPUT_BYTES as usize)
    }

    pub(super) fn takes(tables: &'static Tables, bc: u8, src_len: usize, dest_len: usize) -> bool {
        let Some(layout) = Layout::of(bc) else {
            return false;
        };
        let Ok(blocks) = layout.blocks(dest_len) else {
            return false;
        };
        fits_alone(src_len, blocks * layout.stride(), INPUT_BYTES, OUTPUT_BYTES)
            && decoder(tables).is_some()
    }

    // -------------------------------------------------------------------
    // Telemetry (since the last 10 s line).
    // -------------------------------------------------------------------

    /// batches, streams, input bytes, output bytes, ns staging and
    /// submitting, ns waiting for a lane, ns waiting for the card in
    /// `finish`, lanes busy at a submit (summed), most busy, (spare), spans
    /// waited for in the ring, claims given up, copy-backs before reuse.
    static POOL10: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
    static SPAN_START: Mutex<Option<Instant>> = Mutex::new(None);

    fn add(i: usize, v: u64) {
        POOL10[i].fetch_add(v, Ordering::Relaxed);
    }

    pub(super) fn pool_line() -> String {
        let Some(d) = made() else {
            return String::new();
        };
        let g: Vec<u64> = POOL10
            .iter()
            .map(|n| n.swap(0, Ordering::Relaxed))
            .collect();
        let secs = SPAN_START
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(Instant::now())
            .map_or(0.0, |s| s.elapsed().as_secs_f64());
        let batches = g[0].max(1) as f64;
        format!(
            " v2_lanes={} v2_busy_now={} v2_ring_in_flight={} v2_busy_mean={:.2} v2_busy_most={} v2_batches={} v2_streams_per_batch={:.1} v2_in_mb={:.1} v2_out_mb={:.1} v2_submit_ms={:.2} v2_lane_wait_ms={:.1} v2_card_wait_ms={:.1} v2_mb_s={:.0} v2_ring_waits={} v2_given_up={} v2_evict_copybacks={}",
            d.lanes.total(),
            d.lanes.busy(),
            d.ring
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .in_flight(),
            g[7] as f64 / batches,
            g[8],
            g[0],
            g[1] as f64 / batches,
            g[2] as f64 / 1e6,
            g[3] as f64 / 1e6,
            g[4] as f64 / 1e6 / batches,
            g[5] as f64 / 1e6,
            g[6] as f64 / 1e6,
            if secs > 0.0 {
                g[3] as f64 / 1e6 / secs
            } else {
                0.0
            },
            g[10],
            g[11],
            g[12]
        )
    }

    // -------------------------------------------------------------------
    // Batches in flight.
    // -------------------------------------------------------------------

    /// One lane's batch: its lane (until finished), what it staged, its
    /// value, the region it claimed (direct), and its results once read.
    struct Part {
        lane: Option<Lane>,
        staged: Staged,
        value: u64,
        seq: Option<u64>,
        results: Option<Vec<Option<(Vec<u8>, Option<BcpackSlot>)>>>,
    }

    /// What [`submit`] sent: the parts, and where each stream's result is
    /// (`None`: the CPU decodes it).
    pub(super) struct InFlight {
        parts: Vec<Part>,
        map: Vec<Option<(usize, usize)>>,
    }

    impl Part {
        fn slot(&self, i: usize) -> Option<BcpackSlot> {
            self.seq.map(|seq| {
                let (offset, len) = BcpackGpu::slot(&self.staged, i);
                BcpackSlot {
                    seq,
                    offset,
                    len,
                    ready: self.value,
                }
            })
        }
    }

    /// Waits for `part`, reads its results and gives its lane back (or,
    /// past the timeout, breaks the card and keeps the lane: the batch may
    /// still write it).
    fn finish_part(d: &Decoder, part: &mut Part) -> Option<Lane> {
        let lane = part.lane.take()?;
        let Some(b) = crate::backend::vk_if_made() else {
            part.results = Some(Vec::new());
            let _ = lane; // intentionally not returned to d.lanes
            return None;
        };
        let t = Instant::now();
        let done = d.gpu.wait(&b.dev, part.value, TIMEOUT_NS);
        add(6, t.elapsed().as_nanos() as u64);
        if !matches!(done, Ok(true)) {
            BROKEN.store(true, Ordering::Relaxed);
            tracing::warn!(
                ?done,
                streams = part.staged.streams,
                "dstorage: a BCPack batch failed on the card; the CPU decodes from now on"
            );
            part.results = Some(Vec::new());
            // The lane's buffers may still be written: never used again
            // (nor freed).
            let _ = lane; // intentionally not returned to d.lanes
            return None;
        }
        d.ring
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reached(part.value);
        let n = part.staged.streams;
        let results = (0..n)
            .map(|i| {
                match part.staged.want() {
                    Want::Blocks => d.gpu.lane_blocks(&lane, &part.staged, i),
                    Want::Records => d.gpu.lane_records(&lane, &part.staged, i),
                    Want::Raw => d.gpu.lane_raw(&lane, &part.staged),
                }
                .map(|bytes| (bytes.to_vec(), part.slot(i)))
            })
            .collect();
        part.results = Some(results);
        Some(lane)
    }

    impl InFlight {
        /// The oldest part still holding its lane, finished: its lane.
        fn reclaim(&mut self, d: &Decoder) -> Option<Lane> {
            let part = self.parts.iter_mut().find(|p| p.lane.is_some())?;
            finish_part(d, part)
        }

        pub(super) fn slots(&self) -> Vec<Option<BcpackSlot>> {
            self.map
                .iter()
                .map(|m| m.and_then(|(p, i)| self.parts[p].slot(i)))
                .collect()
        }

        pub(super) fn finish(mut self) -> Vec<Option<(Vec<u8>, Option<BcpackSlot>)>> {
            let Some(d) = DECODER.get().and_then(Option::as_ref) else {
                return vec![None; self.map.len()];
            };
            for part in &mut self.parts {
                if let Some(lane) = finish_part(d, part) {
                    d.lanes.give(lane);
                }
            }
            let map = std::mem::take(&mut self.map);
            map.into_iter()
                .map(|m| {
                    let (p, i) = m?;
                    self.parts[p].results.as_mut()?.get_mut(i)?.take()
                })
                .collect()
        }
    }

    impl Drop for InFlight {
        fn drop(&mut self) {
            // Not finished (a panic on the way): the lanes are waited for
            // and given back, so the pool does not shrink.
            if let Some(d) = DECODER.get().and_then(Option::as_ref) {
                for part in &mut self.parts {
                    if let Some(lane) = finish_part(d, part) {
                        d.lanes.give(lane);
                    }
                }
            }
        }
    }

    /// A lane for the next part: a free one, else (if this submit holds
    /// one already) the oldest of its own parts finished early, else the
    /// next given back.
    fn lane_for(d: &Decoder, f: &mut InFlight) -> Option<(Lane, usize)> {
        if let Some((lane, busy)) = d.lanes.try_take() {
            return Some((lane, busy));
        }
        if f.parts.iter().any(|p| p.lane.is_some()) {
            // Every other lane was busy.
            return f.reclaim(d).map(|l| (l, d.lanes.total() - 1));
        }
        let (lane, busy, waited) = d.lanes.take();
        add(5, waited.as_nanos() as u64);
        Some((lane, busy))
    }

    /// Claims slab bytes `[start, end)` for a batch (copying back the early
    /// entries there first, on `lane`) and waits (at most [`LEASE_WAIT`])
    /// until no texture upload holds a lease on them: the region's number,
    /// or `None` (the batch goes to the CPU; its claim is dropped and the
    /// leases are waited for again next time).
    fn claim(
        d: &Decoder,
        dev: &victory_vk::device::Device,
        ring: &victory_vk::mem::staging::StagingRing,
        lane: &mut Lane,
        start: u64,
        end: u64,
    ) -> Option<u64> {
        let since = Instant::now();
        loop {
            let c = {
                let mut g = produced::global();
                let c = g.claim(start, end);
                produced::publish(&g);
                c
            };
            // Early entries there: copied back before the card writes the
            // span (DS-1), on this lane (idle until this batch submits).
            if !c.materialize.is_empty() {
                add(12, c.materialize.len() as u64);
                let results: Vec<(u64, bool)> = c
                    .materialize
                    .iter()
                    .map(|job| (job.id, materialize_on(d, dev, lane, job)))
                    .collect();
                let mut g = produced::global();
                for (id, ok) in results {
                    g.done(id, ok);
                }
                produced::publish(&g);
            }
            if c.pinned {
                produced::global().unclaim(c.seq);
                if since.elapsed() >= LEASE_WAIT {
                    return None;
                }
                std::thread::sleep(Duration::from_micros(100));
                continue;
            }
            if c.wait.is_empty() {
                return Some(c.seq);
            }
            // The ring frees a lease once its submission's epoch has
            // passed (`recycle`, on the title's threads): polled, never
            // under a lock of ours.
            while ring.held(&c.wait) {
                if since.elapsed() >= LEASE_WAIT {
                    produced::global().unclaim(c.seq);
                    tracing::debug!(
                        start,
                        end,
                        leases = c.wait.len(),
                        "dstorage: a BCPack batch's slab span is still read by texture uploads; the CPU decodes it"
                    );
                    return None;
                }
                std::thread::sleep(Duration::from_micros(100));
            }
            produced::global().forget(&c.wait);
            return Some(c.seq);
        }
    }

    /// Runs a copy-back job with `lane` (idle) for the slab read.
    fn materialize_on(
        d: &Decoder,
        dev: &victory_vk::device::Device,
        lane: &mut Lane,
        job: &produced::Job,
    ) -> bool {
        struct OnLane<'a> {
            d: &'a Decoder,
            dev: &'a victory_vk::device::Device,
            lane: std::cell::RefCell<&'a mut Lane>,
        }
        // SAFETY: used on this thread only (`run_job` is synchronous).
        unsafe impl Sync for OnLane<'_> {}
        // SAFETY: as above.
        unsafe impl Send for OnLane<'_> {}
        impl produced::Materializer for OnLane<'_> {
            fn read_slab(&self, offset: u64, ready: u64, out: &mut [u8]) -> bool {
                read_slab_with(
                    self.d,
                    self.dev,
                    &mut self.lane.borrow_mut(),
                    offset,
                    ready,
                    out,
                )
            }
            fn write_title(&self, va: u64, bytes: &[u8]) -> bool {
                write_title(va, bytes)
            }
        }
        let m = OnLane {
            d,
            dev,
            lane: std::cell::RefCell::new(lane),
        };
        produced::run_job(&m, job)
    }

    fn read_slab_with(
        d: &Decoder,
        dev: &victory_vk::device::Device,
        lane: &mut Lane,
        offset: u64,
        ready: u64,
        out: &mut [u8],
    ) -> bool {
        if ready != 0 && !matches!(d.gpu.wait(dev, ready, TIMEOUT_NS), Ok(true)) {
            BROKEN.store(true, Ordering::Relaxed);
            return false;
        }
        match d
            .gpu
            .copy_out(dev, lane, offset, out.len() as u64, TIMEOUT_NS)
        {
            Ok(Some(bytes)) => {
                out.copy_from_slice(&bytes);
                true
            }
            // Longer than a lane's output: nothing was submitted.
            Ok(None) if out.len() as u64 > lane.output_bytes() => false,
            // A timeout or a failure: the lane may still be written.
            _ => {
                BROKEN.store(true, Ordering::Relaxed);
                false
            }
        }
    }

    fn write_title(va: u64, bytes: &[u8]) -> bool {
        super::TITLE_WRITER
            .get()
            .is_some_and(|w| w(va as usize, bytes))
    }

    /// The process's materialiser (a CPU touch, a title write): a slab read
    /// on a free lane, then dstorage's title writer.
    struct Materialize;

    impl produced::Materializer for Materialize {
        fn read_slab(&self, offset: u64, ready: u64, out: &mut [u8]) -> bool {
            let (Some(d), Some(b)) = (made(), crate::backend::vk_if_made()) else {
                return false;
            };
            let (mut lane, _, _) = d.lanes.take();
            let ok = read_slab_with(d, &b.dev, &mut lane, offset, ready, out);
            if ok || !BROKEN.load(Ordering::Relaxed) {
                d.lanes.give(lane);
            } else {
                // The card may still write it: never used again.
                let _ = lane; // intentionally not returned to d.lanes
            }
            ok
        }

        fn write_title(&self, va: u64, bytes: &[u8]) -> bool {
            write_title(va, bytes)
        }
    }

    /// Picks the span of a batch of `run` on `lane` (from the ring's
    /// cursor, or the slab's start when the rest is short), waits for
    /// batches still on the card there, and stages it.
    fn place(
        d: &Decoder,
        dev: &victory_vk::device::Device,
        lane: &mut Lane,
        run: &[Stream],
        want: Want,
    ) -> Option<Staged> {
        let mut ring = d.ring.lock().unwrap_or_else(PoisonError::into_inner);
        let base = ring.cursor;
        let mut staged = d.gpu.stage_lane(lane, run, want, base);
        if base != 0 && staged.streams < run.len() {
            // The rest of the ring is short: from its start.
            let again = d.gpu.stage_lane(lane, run, want, 0);
            if again.streams >= staged.streams {
                staged = again;
            }
        }
        let (start, end) = BcpackGpu::span(&staged);
        let wait = ring.wait_for(start, end);
        if wait != 0 {
            add(10, 1);
            if !matches!(d.gpu.wait(dev, wait, TIMEOUT_NS), Ok(true)) {
                BROKEN.store(true, Ordering::Relaxed);
                return None;
            }
            ring.reached(wait);
        }
        Some(staged)
    }

    /// Submits `staged` on `lane` and books it: `None` (the card broken)
    /// if the submit failed.
    fn send(
        d: &Decoder,
        dev: &victory_vk::device::Device,
        lane: &mut Lane,
        staged: &Staged,
    ) -> Option<u64> {
        let mut ring = d.ring.lock().unwrap_or_else(PoisonError::into_inner);
        match d.gpu.submit(dev, lane, staged) {
            Ok(value) => {
                let (start, end) = BcpackGpu::span(staged);
                ring.sent(start, end, value);
                Some(value)
            }
            Err(e) => {
                BROKEN.store(true, Ordering::Relaxed);
                tracing::warn!(
                    "dstorage: a BCPack batch could not be submitted ({e}); the CPU decodes from now on"
                );
                None
            }
        }
    }

    pub(super) fn submit(
        tables: &'static Tables,
        streams: &[BcpackStream],
        blocks: bool,
    ) -> Option<InFlight> {
        let want = if blocks { Want::Blocks } else { Want::Records };
        let direct = blocks && produced::direct_on();
        let b = crate::backend::vk_if_made()?;
        let d = decoder(tables)?;
        SPAN_START
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_with(Instant::now);
        let mine: Vec<Option<Stream>> = streams
            .iter()
            .map(|s| {
                Layout::of(s.bc).map(|layout| Stream {
                    bc: s.bc,
                    layout,
                    src: s.src,
                    blocks: s.blocks,
                })
            })
            .collect();
        let mut f = InFlight {
            parts: Vec::new(),
            map: vec![None; streams.len()],
        };
        let mut at = 0;
        while at < mine.len() {
            // Streams with no layout, or too big alone, go to the CPU.
            let Some(first) = mine[at] else {
                at += 1;
                continue;
            };
            if BROKEN.load(Ordering::Relaxed) {
                break;
            }
            let Some((mut lane, busy)) = lane_for(d, &mut f) else {
                break;
            };
            let t_lane = Instant::now();
            add(7, busy as u64 + 1);
            POOL10[8].fetch_max(busy as u64 + 1, Ordering::Relaxed);
            if !d.gpu.fits_lane(&lane, &first) {
                d.lanes.give(lane);
                at += 1;
                continue;
            }
            let run: Vec<Stream> = mine[at..].iter().map_while(|s| *s).collect();
            let Some(staged) = place(d, &b.dev, &mut lane, &run, want) else {
                d.lanes.give(lane);
                break;
            };
            // The slab span this batch writes: the uploads reading it are
            // waited for first, or the batch goes to the CPU.
            let mut seq = None;
            if direct {
                let (start, end) = BcpackGpu::span(&staged);
                match claim(d, &b.dev, &b.staging, &mut lane, start, end) {
                    Some(s) => seq = Some(s),
                    None if BROKEN.load(Ordering::Relaxed) => {
                        let _ = lane; // intentionally not returned to d.lanes
                        break;
                    }
                    None => {
                        add(11, 1);
                        d.lanes.give(lane);
                        at += staged.streams;
                        continue;
                    }
                }
                if BROKEN.load(Ordering::Relaxed) {
                    // A copy-back on this lane failed: it may still be
                    // written.
                    let _ = lane; // intentionally not returned to d.lanes
                    break;
                }
            }
            // On the device's background queue: never in a title queue's
            // order, never under the submitter's lock (run 1603).
            let Some(value) = send(d, &b.dev, &mut lane, &staged) else {
                let _ = lane; // intentionally not returned to d.lanes
                break;
            };
            add(0, 1);
            add(1, staged.streams as u64);
            add(
                2,
                run[..staged.streams]
                    .iter()
                    .map(|s| s.src.len() as u64)
                    .sum(),
            );
            add(3, BcpackGpu::span(&staged).1 - BcpackGpu::span(&staged).0);
            add(4, t_lane.elapsed().as_nanos() as u64);
            let p = f.parts.len();
            for i in 0..staged.streams {
                f.map[at + i] = Some((p, i));
            }
            at += staged.streams;
            f.parts.push(Part {
                lane: Some(lane),
                staged,
                value,
                seq,
                results: None,
            });
        }
        Some(f)
    }

    pub(super) fn raw_submit(bytes: &[u8]) -> Option<InFlight> {
        let b = crate::backend::vk_if_made()?;
        let d = made()?;
        let (mut lane, busy, waited) = d.lanes.take();
        add(5, waited.as_nanos() as u64);
        add(7, busy as u64 + 1);
        let staged = {
            let mut ring = d.ring.lock().unwrap_or_else(PoisonError::into_inner);
            let mut s = d.gpu.stage_raw(&mut lane, bytes, ring.cursor);
            if s.is_none() {
                s = d.gpu.stage_raw(&mut lane, bytes, 0);
            }
            let Some(s) = s else {
                drop(ring);
                d.lanes.give(lane);
                return None;
            };
            let (start, end) = BcpackGpu::span(&s);
            let wait = ring.wait_for(start, end);
            if wait != 0 && !matches!(d.gpu.wait(&b.dev, wait, TIMEOUT_NS), Ok(true)) {
                BROKEN.store(true, Ordering::Relaxed);
                drop(ring);
                let _ = lane; // intentionally not returned to d.lanes
                return None;
            }
            ring.reached(wait);
            s
        };
        let (start, end) = BcpackGpu::span(&staged);
        let Some(seq) = claim(d, &b.dev, &b.staging, &mut lane, start, end) else {
            d.lanes.give(lane);
            return None;
        };
        let Some(value) = send(d, &b.dev, &mut lane, &staged) else {
            let _ = lane; // intentionally not returned to d.lanes
            return None;
        };
        Some(InFlight {
            parts: vec![Part {
                lane: Some(lane),
                staged,
                value,
                seq: Some(seq),
                results: None,
            }],
            map: vec![Some((0, 0))],
        })
    }

    /// Inserts a slot into the registry (`early`: title memory does not
    /// hold it), and runs the copy-backs that made.
    pub(super) fn produced(guest_va: usize, len: usize, slot: BcpackSlot, early: bool) -> bool {
        let s = produced::Slot {
            seq: slot.seq,
            offset: slot.offset,
            len: slot.len,
            ready: slot.ready,
        };
        let (kept, jobs) = {
            let mut g = produced::global();
            let kept = if early {
                g.insert_early(guest_va as u64, len as u64, s)
            } else {
                g.insert(guest_va as u64, len as u64, s)
            };
            let jobs = g.take_jobs();
            produced::publish(&g);
            (kept, jobs)
        };
        produced::run_jobs(jobs);
        kept
    }
}
