//! The staging ring: write-combined host-visible slabs for uploads (class B
//! pushes, texture data detiled on the CPU) and host-cached slabs for
//! copy-backs, recycled by timeline. No per-upload allocation: on D3D12,
//! creating and releasing staging buffers cost 117 ms in one frame (run
//! 383) before `STAGING_SLABS`. Package: WP-19 (Haiku, t3-OK).
//!
//! **Epochs come at submission** (re-review 2 C-new-3.4). A recording
//! thread takes space before anyone knows which submission (and so which
//! epoch) will carry it, and holdback may delay that submission. So
//! [`StagingRing::take`] hands out a [`Ticket`]; the recorder keeps it in
//! `Recorded::staged`; the submitter calls [`StagingRing::commit`] with the
//! epoch when the list is *released* to a queue. Space is never recycled
//! before its ticket is committed and its epoch has passed. A recording
//! that is dropped unsubmitted gives its space back with
//! [`StagingRing::cancel`].

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// A claim on ring space until its submission's epoch passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(pub u64);

/// A piece of a slab: where to write on the CPU, where the card reads.
#[derive(Clone, Copy, Debug)]
pub struct Staged {
    pub ptr: *mut u8,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub len: u64,
    pub ticket: Ticket,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// CPU writes, card reads (write-combined).
    Up,
    /// Card writes, CPU reads (host-cached).
    Down,
}

pub struct StagingRing {
    // (implementation: WP-19)
}

impl StagingRing {
    /// `slab` bytes per slab, at most `max_slabs` slabs per direction.
    pub fn new(dev: &Device, slab: u64, max_slabs: u32) -> Result<StagingRing> {
        todo!("WP-19")
    }

    /// `len` bytes aligned to `align`. `Exhausted` (counted) when every slab
    /// is in flight or uncommitted: the caller splits the upload over
    /// submissions, it never blocks a title thread. Many threads may take
    /// at once.
    pub fn take(&self, dir: Direction, len: u64, align: u64) -> Result<Staged> {
        todo!("WP-19")
    }

    /// The submission carrying `tickets` was released to a queue and ends at
    /// `epoch`.
    pub fn commit(&self, tickets: &[Ticket], epoch: victory_mem::GpuEpoch) {
        todo!("WP-19")
    }

    /// `tickets` will never be submitted: their space is free now.
    pub fn cancel(&self, tickets: &[Ticket]) {
        todo!("WP-19")
    }

    /// Frees the committed pieces whose epochs `done` has passed.
    pub fn recycle(&self, done: victory_mem::GpuEpoch) {
        todo!("WP-19")
    }

    /// (bytes taken and not yet free, `Exhausted` refusals), indexed
    /// `[Up, Down]`.
    pub fn counts(&self) -> [(u64, u64); 2] {
        todo!("WP-19")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-19")
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use victory_mem::GpuEpoch;

    use super::{Direction, Staged, StagingRing};
    use crate::error::Error;
    use crate::testkit::Kit;

    fn e(v: u64) -> GpuEpoch {
        GpuEpoch([v, 0, 0])
    }

    #[test]
    #[ignore = "WP-19: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_ring_recycles_by_epoch_and_refuses_when_full() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let ring = StagingRing::new(d, 1 << 20, 2).unwrap();
        // Up → card → Down round trip.
        let up = ring.take(Direction::Up, 4096, 256).unwrap();
        let down = ring.take(Direction::Down, 4096, 256).unwrap();
        for s in [&up, &down] {
            assert_eq!(s.offset % 256, 0);
            assert!(s.len >= 4096);
        }
        // SAFETY: ours, 4096 bytes.
        let w = unsafe { std::slice::from_raw_parts_mut(up.ptr, 4096) };
        for (i, b) in w.iter_mut().enumerate() {
            *b = (i ^ 0x5A) as u8;
        }
        d.once(|cb| {
            let r = [vk::BufferCopy::default()
                .src_offset(up.offset)
                .dst_offset(down.offset)
                .size(4096)];
            // SAFETY: recording; ring buffers live.
            unsafe { d.device.cmd_copy_buffer(cb, up.buffer, down.buffer, &r) };
            d.host_read_barrier(cb);
        })
        .unwrap();
        // SAFETY: ours, 4096 bytes.
        let r = unsafe { std::slice::from_raw_parts(down.ptr, 4096) };
        assert_eq!(r, &w[..]);
        ring.commit(&[up.ticket, down.ticket], e(1));

        // Fill the Up direction (2 slabs of 1 MiB): then it refuses, counted.
        let mut held: Vec<Staged> = Vec::new();
        let err = loop {
            match ring.take(Direction::Up, 256 << 10, 256) {
                Ok(s) => held.push(s),
                Err(e) => break e,
            }
            assert!(held.len() <= 8, "more than 2 MiB handed out");
        };
        assert!(matches!(err, Error::Exhausted(_)), "{err}");
        assert!(
            held.len() >= 6,
            "only {} pieces of 256 KiB from 2 MiB",
            held.len()
        );
        assert!(ring.counts()[0].1 >= 1, "refusal not counted");
        // Pieces in flight never overlap.
        for (i, a) in held.iter().enumerate() {
            for b in &held[i + 1..] {
                if a.buffer == b.buffer {
                    assert!(a.offset + a.len <= b.offset || b.offset + b.len <= a.offset);
                }
            }
        }
        // Uncommitted space is never recycled, however late the epoch.
        ring.recycle(e(1_000));
        assert!(ring.take(Direction::Up, 256 << 10, 256).is_err());
        // Committed at 5: not free at 4, free at 5.
        let tickets: Vec<_> = held.iter().map(|s| s.ticket).collect();
        ring.commit(&tickets, e(5));
        ring.recycle(e(4));
        assert!(ring.take(Direction::Up, 256 << 10, 256).is_err());
        ring.recycle(e(5));
        let again = ring.take(Direction::Up, 256 << 10, 256).unwrap();
        // Cancelled space is free at once.
        let in_use = ring.counts()[0].0;
        ring.cancel(&[again.ticket]);
        assert!(ring.counts()[0].0 < in_use);
        // The Down direction is separate: still has room.
        assert!(ring.take(Direction::Down, 256 << 10, 256).is_ok());

        // Many threads taking at once get disjoint space.
        let ring = std::sync::Arc::new(ring);
        let got: Vec<(u64, u64, u64)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8)
                .map(|_| {
                    let ring = &ring;
                    s.spawn(move || {
                        let mut v = Vec::new();
                        for _ in 0..16 {
                            if let Ok(p) = ring.take(Direction::Down, 4096, 64) {
                                v.push((ash::vk::Handle::as_raw(p.buffer), p.offset, p.len));
                            }
                        }
                        v
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        assert!(!got.is_empty());
        for (i, a) in got.iter().enumerate() {
            for b in &got[i + 1..] {
                if a.0 == b.0 {
                    assert!(a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1, "overlap {a:?} {b:?}");
                }
            }
        }
        // SAFETY: no other user is left (threads joined).
        let ring = std::sync::Arc::try_unwrap(ring).ok().unwrap();
        // SAFETY: the card is idle (`once` waits).
        unsafe { d.device.device_wait_idle() }.unwrap();
        ring.destroy(d);
        k.vvl_check().unwrap();
    }
}
