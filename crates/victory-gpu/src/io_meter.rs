//! Bytes the title has read from disk through DirectStorage, for the stats
//! overlay's `IO` (`stats`): one atomic that victory-hle's DirectStorage
//! module adds each finished read to (the module depends on this crate, not
//! the other way round, so the count lives here) and the overlay's sampler
//! reads four times a second. A relaxed add a read request; no lock, no
//! clock, nothing that waits.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static READ: AtomicU64 = AtomicU64::new(0);

/// Notes `bytes` read from a file by one DirectStorage request.
#[inline]
pub fn note_read(bytes: u64) {
    READ.fetch_add(bytes, Relaxed);
}

/// Bytes read so far.
pub fn total_read() -> u64 {
    READ.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_add_up() {
        let before = total_read();
        note_read(1000);
        note_read(24);
        // (Other tests of the process may add too: at least ours.)
        assert!(total_read() >= before + 1024);
    }
}
