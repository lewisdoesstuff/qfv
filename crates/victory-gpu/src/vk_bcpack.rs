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
//! on the device's background queue (`Queues::background`) with the
//! decoder's own fence, and is waited for: never through the submitter
//! (`run_item_ex`), whose items share the title's compute or transfer queue
//! and timeline, so a batch of ~10-25 ms there held up the title's compute
//! work and the sparse binds chained behind it, and raced the alias binds on
//! the transfer queue (run 1603's hang). Without the `vk` feature, under
//! D3D12, without a fourth queue in the family, or once the card failed a
//! batch, nothing is taken and dstorage decodes on the CPU.
//!
//! # Direct to the textures (`VICTORY_VK_GPU_BCPACK_DIRECT`, Stage 2)
//!
//! With the card unpacking ([`bcpack_gpu_lanes_slots`] with `blocks`), the
//! slab becomes a ring: each batch writes after the last one (wrapping to
//! the start), claims its span in victory-vk's `produced` registry first,
//! and waits (at most [`imp`]'s `LEASE_WAIT`) for the texture uploads still
//! reading that span; past that the batch goes to the CPU. Each stream
//! comes back with its [`BcpackSlot`]; once dstorage has written the blocks
//! into a plain destination and told the GPU side, it hands the slot on
//! ([`bcpack_produced`]), and the upload that follows reads the raw tiled
//! bytes from the slab instead of title memory (victory-vk `produced`).

use victory_formats::bcpack::Tables;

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
/// span (then refused).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BcpackSlot {
    seq: u64,
    offset: u64,
    len: u64,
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
        })
    }

    /// Whether title address `va` may show this slot's first byte: the
    /// detile reads the slab in 4-byte words at the texture's own
    /// alignment, so both must agree modulo 4.
    pub fn aligned_for(&self, va: usize) -> bool {
        (va as u64).wrapping_sub(self.offset) % 4 == 0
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

/// Title memory `[guest_va, guest_va + len)` now holds `slot`'s blocks
/// (written and told): the next texture upload there may read them from
/// the slab. `false` if the slot is stale or the length differs (the
/// upload reads title memory, as before).
pub fn bcpack_produced(guest_va: usize, len: usize, slot: BcpackSlot) -> bool {
    #[cfg(all(windows, feature = "vk"))]
    {
        let mut g = victory_vk::produced::global();
        let kept = g.insert(
            guest_va as u64,
            len as u64,
            victory_vk::produced::Slot {
                seq: slot.seq,
                offset: slot.offset,
                len: slot.len,
            },
        );
        victory_vk::produced::publish(&g);
        kept
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (guest_va, len, slot);
        false
    }
}

/// The `produced` registry's figures since the start, for dstorage's 10 s
/// line (empty unless [`bcpack_gpu_direct`]): entries inserted, refused,
/// invalidated, reclaimed; uploads served from the slab (and their MB),
/// lookups missed; claims that waited for leases, and were given up.
pub fn bcpack_produced_line() -> String {
    #[cfg(all(windows, feature = "vk"))]
    if bcpack_gpu_direct() {
        let (c, bytes) = victory_vk::produced::counts();
        let subs = victory_vk::tex::GPU_DETILE_SLAB_SUBS.load(std::sync::atomic::Ordering::Relaxed);
        return format!(
            " slab_in={} slab_refused={} slab_invalid={} slab_reclaimed={} slab_served={} slab_served_mb={:.0} slab_detiles={} slab_missed={} slab_waits={} slab_given_up={}",
            c.inserted,
            c.refused,
            c.invalidated,
            c.reclaimed,
            c.served,
            bytes as f64 / 1e6,
            subs,
            c.missed,
            c.waited,
            c.unclaimed
        );
    }
    String::new()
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
/// [`bcpack_gpu_direct`] and `blocks`.
pub fn bcpack_gpu_lanes_slots(
    tables: &'static Tables,
    streams: &[BcpackStream],
    blocks: bool,
) -> Option<Vec<Option<(Vec<u8>, Option<BcpackSlot>)>>> {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::lanes(tables, streams, blocks)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (tables, streams, blocks);
        None
    }
}

/// The ring's next batch start (`VICTORY_VK_GPU_BCPACK_DIRECT`): after
/// `end`, aligned, or the slab's start when that is past `size`.
pub(crate) fn next_cursor(end: u64, size: u64) -> u64 {
    let at = end.next_multiple_of(256);
    if at >= size { 0 } else { at }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_slots_stay_inside_and_keep_alignment() {
        let s = BcpackSlot {
            seq: 3,
            offset: 0x100,
            len: 0x2_0000,
        };
        let t = s.sub(0x1_0000, 0x1_0000).unwrap();
        assert_eq!((t.seq, t.offset, t.len), (3, 0x1_0100, 0x1_0000));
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
    fn without_the_card_nothing_is_produced() {
        #[cfg(not(all(windows, feature = "vk")))]
        {
            assert!(!bcpack_gpu_direct());
            let slot = BcpackSlot {
                seq: 1,
                offset: 0,
                len: 16,
            };
            assert!(!bcpack_produced(0x1000, 16, slot));
        }
    }
}

#[cfg(all(windows, feature = "vk"))]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    use victory_formats::bcpack::{Layout, Tables};
    use victory_vk::bcpack_gpu::{BcpackGpu, Stream, Want, fits_alone};
    use victory_vk::produced;

    use super::{BcpackSlot, BcpackStream, next_cursor};

    /// Stream bytes (input) and records or blocks (output) one batch holds
    /// at most: 48 MiB of the card's memory (the input's copy and the
    /// slab), and as much host memory (the input and the output). A
    /// 64 KiB request's stream is ~80-110 KiB and its records 96-128 KiB.
    const INPUT_BYTES: u64 = 16 << 20;
    const OUTPUT_BYTES: u64 = 32 << 20;
    /// A batch the card has not finished in this long is given up, and the
    /// card with it (its buffers may still be written).
    const TIMEOUT_NS: u64 = 2_000_000_000;
    /// `VICTORY_VK_GPU_BCPACK_DIRECT`: how long a batch waits for the
    /// texture uploads still reading its slab span before it goes to the
    /// CPU instead.
    const LEASE_WAIT: std::time::Duration = std::time::Duration::from_millis(20);

    struct Decoder {
        gpu: BcpackGpu,
        /// The tables it holds (dstorage parses one set for the process).
        tables: usize,
        /// `VICTORY_VK_GPU_BCPACK_DIRECT`: where the next batch starts in
        /// the slab.
        cursor: u64,
    }

    static DECODER: OnceLock<Option<Mutex<Decoder>>> = OnceLock::new();
    /// A batch failed or timed out: the card takes nothing more.
    static BROKEN: AtomicBool = AtomicBool::new(false);

    fn decoder(tables: &'static Tables) -> Option<&'static Mutex<Decoder>> {
        if BROKEN.load(Ordering::Relaxed) {
            return None;
        }
        let b = crate::backend::vk_if_made()?;
        let d = DECODER
            .get_or_init(
                || match BcpackGpu::new(&b.dev, tables, INPUT_BYTES, OUTPUT_BYTES) {
                    Ok(gpu) => {
                        tracing::info!(
                            input_mb = INPUT_BYTES >> 20,
                            output_mb = OUTPUT_BYTES >> 20,
                            "dstorage: BCPack runs on the card (VICTORY_VK_GPU_BCPACK)"
                        );
                        if produced::direct_on() {
                            let (buffer, address, _) = gpu.slab();
                            produced::global().set_slab(buffer, address);
                            tracing::info!(
                                "dstorage: BCPack blocks stay on the card for the texture uploads (VICTORY_VK_GPU_BCPACK_DIRECT)"
                            );
                        }
                        Some(Mutex::new(Decoder {
                            gpu,
                            tables: std::ptr::from_ref(tables) as usize,
                            cursor: 0,
                        }))
                    }
                    Err(e) => {
                        tracing::warn!(
                            "dstorage: no BCPack decoder on the card ({e}); the CPU decodes"
                        );
                        None
                    }
                },
            )
            .as_ref()?;
        Some(d)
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

    pub(super) fn lanes(
        tables: &'static Tables,
        streams: &[BcpackStream],
        blocks: bool,
    ) -> Option<Vec<Option<(Vec<u8>, Option<BcpackSlot>)>>> {
        let want = if blocks { Want::Blocks } else { Want::Records };
        let direct = blocks && produced::direct_on();
        let b = crate::backend::vk_if_made()?;
        let mut d = decoder(tables)?.lock().unwrap_or_else(|e| e.into_inner());
        if d.tables != std::ptr::from_ref(tables) as usize {
            return None;
        }
        let mut out: Vec<Option<(Vec<u8>, Option<BcpackSlot>)>> = Vec::with_capacity(streams.len());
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
        let mut at = 0;
        while at < mine.len() {
            // Streams with no layout, or too big alone, go to the CPU.
            let Some(first) = mine[at] else {
                out.push(None);
                at += 1;
                continue;
            };
            if !d.gpu.fits(&first) {
                out.push(None);
                at += 1;
                continue;
            }
            let run: Vec<Stream> = mine[at..].iter().map_while(|s| *s).collect();
            let base = if direct { d.cursor } else { 0 };
            let mut staged = d.gpu.stage_at(&run, want, base);
            if base != 0 && staged.streams < run.len() {
                // The rest of the ring is short: from its start.
                staged = d.gpu.stage_at(&run, want, 0);
            }
            // The slab span this batch writes: the uploads reading it are
            // waited for first, or the batch goes to the CPU.
            let mut seq = None;
            if direct {
                let (start, end) = BcpackGpu::span(&staged);
                match claim(&b.staging, start, end) {
                    Some(s) => seq = Some(s),
                    None => {
                        out.extend((0..staged.streams).map(|_| None));
                        at += staged.streams;
                        continue;
                    }
                }
            }
            // On the device's background queue: never in a title queue's
            // order, never under the submitter's lock (run 1603).
            let done = d.gpu.run(&b.dev, &staged, TIMEOUT_NS);
            let gpu = &d.gpu;
            if !matches!(done, Ok(true)) {
                BROKEN.store(true, Ordering::Relaxed);
                tracing::warn!(
                    ?done,
                    streams = staged.streams,
                    "dstorage: a BCPack batch failed on the card; the CPU decodes from now on"
                );
                // The decoder's buffers may still be written: it is never
                // used again (nor freed).
                out.resize(streams.len(), None);
                return Some(out);
            }
            out.extend((0..staged.streams).map(|i| {
                match want {
                    Want::Blocks => gpu.blocks(&staged, i),
                    Want::Records => gpu.records(&staged, i),
                }
                .map(|bytes| {
                    let slot = seq.map(|seq| {
                        let (offset, len) = BcpackGpu::slot(&staged, i);
                        BcpackSlot { seq, offset, len }
                    });
                    (bytes.to_vec(), slot)
                })
            }));
            at += staged.streams;
            if direct {
                let (_, end) = BcpackGpu::span(&staged);
                d.cursor = next_cursor(end, d.gpu.slab().2);
            }
        }
        Some(out)
    }

    /// Claims slab bytes `[start, end)` for a batch and waits (at most
    /// [`LEASE_WAIT`]) until no texture upload holds a lease on them: the
    /// region's number, or `None` (the batch goes to the CPU; its claim is
    /// dropped and the leases are waited for again next time).
    fn claim(ring: &victory_vk::mem::staging::StagingRing, start: u64, end: u64) -> Option<u64> {
        let c = {
            let mut g = produced::global();
            let c = g.claim(start, end);
            produced::publish(&g);
            c
        };
        if c.wait.is_empty() {
            return Some(c.seq);
        }
        let since = std::time::Instant::now();
        // The ring frees a lease once its submission's epoch has passed
        // (`recycle`, on the title's threads): polled, never under a lock of
        // ours.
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
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        produced::global().forget(&c.wait);
        Some(c.seq)
    }
}
