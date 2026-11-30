//! `VICTORY_ALLOC_FREE` (on unless `0`, since run 945: wall -1.1 ms, within
//! noise, 4 of 6 cycles; flips in-run under `VICTORY_AB`):
//! allocations the house frame made per call, made once and reused
//! (reaudit, from run 861's allocator stacks; cpath's frame-chain-861
//! "open for others"):
//! - A1 `draw::State::bind`: the root constants on the stack, not a `Vec`;
//! - A2 a host list's per-recording containers (`host::Deferred`), emptied
//!   on the release thread and handed back to the next reset;
//! - A3 `host::Batch::flush`: one job a worker, not one a copy;
//! - A4 `texback::land`: the bytes of a read-back in a buffer of the
//!   thread's, kept;
//! - A5 `watch::writes_memo_as`: its lists in buffers kept for the next.

/// Whether the switch is on now.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(|t| t.get()) {
        return on;
    }
    crate::toggled!("VICTORY_ALLOC_FREE", on)
}

#[cfg(test)]
thread_local! {
    /// The switch as a test sets it (its thread only).
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The most bytes a thread keeps in its read-back buffer (A4): a bigger
/// read-back uses it once and lets it go.
pub(crate) const KEEP_BYTES: usize = 64 << 20;

/// A4: `f` with `size` bytes, zeroed, in the thread's buffer (kept up to
/// [`KEEP_BYTES`]) when on, else in a buffer of its own.
pub(crate) fn with_bytes<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    with_bytes_as(on(), size, f)
}

fn with_bytes_as<R>(on: bool, size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    if !on {
        return f(&mut vec![0u8; size]);
    }
    thread_local! {
        static BYTES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    BYTES.with(|cell| {
        // A nested use (none today) gets a buffer of its own.
        let Ok(mut bytes) = cell.try_borrow_mut() else {
            return f(&mut vec![0u8; size]);
        };
        bytes.clear();
        bytes.resize(size, 0);
        let r = f(&mut bytes);
        if bytes.capacity() > KEEP_BYTES {
            *bytes = Vec::new();
        }
        r
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn bytes_are_zeroed_each_time_and_big_ones_not_kept() {
        use super::with_bytes_as as with;
        with(true, 16, |b| b.fill(7));
        with(true, 32, |b| {
            assert_eq!(b.len(), 32);
            assert!(b.iter().all(|&x| x == 0));
        });
        with(true, super::KEEP_BYTES + 1, |b| {
            assert_eq!(b.len(), super::KEEP_BYTES + 1)
        });
        with(true, 8, |b| assert!(b.iter().all(|&x| x == 0)));
        with(false, 4, |b| assert_eq!(b, [0; 4]));
    }
}
