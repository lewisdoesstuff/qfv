//! DirectStorage's BCPack entropy stage on the card (B2 Phase 2a): the
//! bridge from victory-hle's dstorage to victory-vk's
//! `bcpack_gpu::BcpackGpu` on the vk backend's device. The card makes a
//! batch of streams' lane records (`bcpack::decode_lanes`); dstorage turns
//! them into BC blocks (`bcpack::unpack_records`) on its workers.
//!
//! The decoder is made on first use once the vk backend exists (never
//! making the backend), for the one table set dstorage parses; a batch runs
//! as one compute item (`SubmitHandle::run_item_ex`, outside the title's
//! order) and is waited for. Without the `vk` feature, under D3D12, or once
//! the card failed a batch, nothing is taken and dstorage decodes on the CPU.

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

/// The lane records of `streams` (`blocks * Layout::stride()` bytes each),
/// made on the card in as few dispatches as fit; `None` for a stream the
/// card found corrupt or could not take (decode it on the CPU), and `None`
/// for the whole batch if the card is not available. Blocks until done.
pub fn bcpack_gpu_lanes(
    tables: &'static Tables,
    streams: &[BcpackStream],
) -> Option<Vec<Option<Vec<u8>>>> {
    #[cfg(all(windows, feature = "vk"))]
    {
        imp::lanes(tables, streams)
    }
    #[cfg(not(all(windows, feature = "vk")))]
    {
        let _ = (tables, streams);
        None
    }
}

#[cfg(all(windows, feature = "vk"))]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    use victory_formats::bcpack::{Layout, Tables};
    use victory_vk::bcpack_gpu::{BcpackGpu, Stream, fits_alone};
    use victory_vk::submit::{GpuEpoch, QueueKind};

    use super::BcpackStream;

    /// Stream bytes (input) and records (output) one batch holds at most.
    const INPUT_BYTES: u64 = 32 << 20;
    const OUTPUT_BYTES: u64 = 64 << 20;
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
                            "dstorage: BCPack's lane stage runs on the card (VICTORY_VK_GPU_BCPACK)"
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
    ) -> Option<Vec<Option<Vec<u8>>>> {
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
                    layout,
                    src: s.src,
                    blocks: s.blocks,
                })
            })
            .collect();
        let handle = b.submit.handle();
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
            let staged = d.gpu.stage(&run);
            let gpu = &d.gpu;
            let ran = handle.run_item_ex(QueueKind::Compute, GpuEpoch([0; 3]), &mut |dev, cb| {
                // SAFETY: `cb` records on the backend's device, which made
                // the decoder; the batch is waited for below before the
                // decoder stages again or its records are read.
                unsafe { gpu.record(dev, cb, &staged) }
            });
            let done = ran.and_then(|(q, value, _)| handle.wait_queue(q, value, TIMEOUT_NS));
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
            out.extend((0..staged.streams).map(|i| gpu.records(&staged, i).map(<[u8]>::to_vec)));
            at += staged.streams;
        }
        Some(out)
    }
}
