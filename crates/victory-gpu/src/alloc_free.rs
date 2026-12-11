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
