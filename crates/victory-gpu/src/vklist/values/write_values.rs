//! Values and timestamps written at their place in the list, and waits on
//! them.

use super::*;

// ---- the card's timestamp frequency (Q07) ----------------------------------

/// Ticks per second of the timestamps `write64` flag 1 and timestamp queries
/// store, when the vk backend runs: the card's period (`QueryHeap::period_ns`).
pub(crate) fn timestamp_frequency() -> Option<u64> {
    let b = active()?;
    ticks_per_second(QueryHeap::period_ns(&b.dev))
}
impl Side {
    // ---- value writes and waits ------------------------------------------

    /// `WriteValue32`.
    pub(crate) fn write32(&mut self, address: u64, value: u32) {
        self.store(address, u64::from(value), false);
    }

    /// `WriteValue64`: flag 1 is the GPU timestamp, flag 2 the system timestamp
    /// (not supported), any other a value.
    pub(crate) fn write64(&mut self, address: u64, value: u64, flags: u32) {
        match flags {
            GPU_TIMESTAMP => self.stamp(address),
            SYSTEM_TIMESTAMP => bad(
                C::SystemTimestamps,
                "WriteValue64 with the system timestamp flag",
            ),
            _ => self.store(address, value, true),
        }
    }

    /// A value the card stores after the work before it.
    fn store(&mut self, address: u64, value: u64, wide: bool) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        if address == 0 {
            return;
        }
        // Wave 17A: a value written after the work before it (another queue
        // or the CPU may wait on it) comes after what the list deferred.
        self.flush_deferred();
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        let len = if wide { 8 } else { 4 };
        if address % len != 0 {
            bad(C::Unaligned, "a value write");
            return;
        }
        let Ok(r) = b.resolve(snap, address, Some(len)) else {
            bad(C::Unresolved, "a value write");
            return;
        };
        rec.write_value_buf(
            ValueWrite {
                address,
                gpu: r.address,
                value,
                wide,
            },
            r.buffer,
            r.offset,
        );
        count(C::Writes, 1);
        note_recent(address, value, wide);
    }

    /// The card's timestamp, in ticks, into the 8 bytes at `address`.
    fn stamp(&mut self, address: u64) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        if address == 0 {
            return;
        }
        self.flush_deferred();
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        if address % 8 != 0 {
            bad(C::Unaligned, "a timestamp write");
            return;
        }
        let Ok(r) = b.resolve(snap, address, Some(8)) else {
            bad(C::Unresolved, "a timestamp write");
            return;
        };
        rec.write_timestamp((r.buffer, r.offset));
        rec.note_gpu_write_as(Range::new(address, 8), "value-8");
        count(C::Timestamps, 1);
    }

    /// `WaitValue` / `WaitValue64`: the segment ends here and the submitter holds
    /// the next until the memory value meets the comparison.
    pub(crate) fn wait_value(&mut self, address: u64, comparison: u32, reference: u64, wide: bool) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        // Wave 17A: the segment ends here; nothing deferred crosses it.
        self.flush_deferred();
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        let len = if wide { 8 } else { 4 };
        // The value is read where the title keeps it; naming it tells the engine
        // the list depends on it (a wait on memory the card does not know is
        // still recorded: the submitter reads title memory itself).
        if b.resolve(snap, address, Some(len)).is_ok() {
            rec.note_named_as(Range::new(address, len), "value");
        } else {
            count(C::Unresolved, 1);
        }
        rec.wait_value(ValueWait {
            address,
            comparison,
            reference,
            wide,
        });
        count(C::Waits, 1);
    }
}
