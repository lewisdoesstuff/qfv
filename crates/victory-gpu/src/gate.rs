//! Which test touches what (the GPU suite split, 11-30).
//!
//! Tests of this crate come in three kinds, told apart by the name of the
//! test function:
//!
//! - no prefix: CPU only. Never makes a D3D12 device or a DXGI factory, shares
//!   no global state with another test: run anywhere, in parallel
//!   (`--test-threads=N`), no lock. Also the kind a new test is, by default.
//! - `warp_`: makes a device on the software adapter (WARP). No card is
//!   opened, but it is real D3D12 work on the CPU: run on their own
//!   (`--test-threads=1`), after `wait-quiet.sh`, no lock.
//! - `gpu_`: opens the card (the shared host device, `crate::host::host()`,
//!   or a device of its own on the default adapter). Only through
//!   `tools/runq/gpu-test.sh`, which sets `VICTORY_GPU_LOCK=1`.
//!
//! The sites that make a device call [`card`] or [`warp`] first. In a
//! test build, [`card`] panics unless the lock's variable is set, so a
//! test of the wrong kind (a new one that opens the card, or one run by hand
//! without the lock) fails at once instead of sharing the card with a game
//! run. In a non-test build both are empty.

/// Whether the local `runq` GPU lock is satisfied (or not required because
/// this machine does not have `tools/runq`).
#[cfg(test)]
fn gpu_lock_ok() -> bool {
    match std::env::var_os("VICTORY_GPU_LOCK") {
        Some(v) => v != "0",
        None => !std::path::Path::new(r"D:\src\victory-notes\tools\runq").exists(),
    }
}

/// A site that opens the card (the default adapter): `what` names it.
#[cfg(test)]
pub(crate) fn card(what: &str) {
    static LOCKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*LOCKED.get_or_init(gpu_lock_ok) {
        // The line first, so a caught panic (a pipeline build runs under
        // `catch_unwind`) still shows in a test's output.
        eprintln!("GATE:card:{what}");
        panic!(
            "{what} opens the card: a `gpu_` test runs only through \
             tools/runq/gpu-test.sh (it sets VICTORY_GPU_LOCK=1)"
        );
    }
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn card(_what: &str) {}

#[cfg(not(test))]
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn warp(_what: &str) {}
