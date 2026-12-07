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

use victory_formats::bcpack::Tables;

/// One stream: its BC format (1, 3, 4, 5, 6 or 7), bytes (after zlib, if
/// any), and the blocks its destination holds.
pub struct BcpackStream<'a> {
    pub bc: u8,
    pub src: &'a [u8],
    pub blocks: usize,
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

#[cfg(all(windows, feature = "vk"))]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    use victory_formats::bcpack::{Layout, Tables};
    use victory_vk::bcpack_gpu::{BcpackGpu, Stream, Want, fits_alone};

    use super::BcpackStream;

    /// Stream bytes (input) and records or blocks (output) one batch holds
    /// at most: 48 MiB of the card's memory (the input's copy and the
    /// slab), and as much host memory (the input and the output). A
    /// 64 KiB request's stream is ~80-110 KiB and its records 96-128 KiB.
    const INPUT_BYTES: u64 = 16 << 20;
    const OUTPUT_BYTES: u64 = 32 << 20;
    /// A batch the card has not finished in this long is given up, and the
    /// card with it (its buffers may still be written).
    const TIMEOUT_NS: u64 = 2_000_000_000;

    struct Decoder {
        gpu: BcpackGpu,
        /// The tables it holds (dstorage parses one set for the process).
        tables: usize,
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
                        Some(Mutex::new(Decoder {
                            gpu,
                            tables: std::ptr::from_ref(tables) as usize,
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
    ) -> Option<Vec<Option<Vec<u8>>>> {
        let want = if blocks { Want::Blocks } else { Want::Records };
        let b = crate::backend::vk_if_made()?;
        let mut d = decoder(tables)?.lock().unwrap_or_else(|e| e.into_inner());
        if d.tables != std::ptr::from_ref(tables) as usize {
            return None;
        }
        let mut out: Vec<Option<Vec<u8>>> = Vec::with_capacity(streams.len());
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
            let staged = d.gpu.stage(&run, want);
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
                .map(<[u8]>::to_vec)
            }));
            at += staged.streams;
        }
        Some(out)
    }
}
