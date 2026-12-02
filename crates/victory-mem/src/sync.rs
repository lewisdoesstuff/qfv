//! The sync primitives victory-mem's concurrent parts use: std's normally,
//! loom's under `cfg(loom)` (model-checked tests; main 12-02: the lock-free
//! page table, the write log, two-phase ownership and the guards get loom
//! tests, written before their packages).
//!
//! **Concurrent modules import from here, never from `std::sync`
//! directly** (page, log, own, guard, engine), so a loom build checks every
//! interleaving and every weak-memory read of their atomics and locks.
//!
//! Loom tests: `#[cfg(loom)]` modules named `loom_tests`, test names
//! starting `loom_`. Build and run them natively on t3 (Linux only):
//! `RB_WT_KEY=loom-<name> RB_RUSTFLAGS="--cfg loom" bash tools/rbuild.sh <wt> <out> t3tests -p victory-mem`,
//! then `ssh t3 '<exe> loom_ --test-threads=4'`. Under `cfg(loom)` only the
//! `loom_` tests may run (loom types panic outside `loom::model`). The
//! models are kept small: a page table window of one or two pages.

// Not every primitive is used by every build yet (the shim is the crate's
// one list; modules move onto it package by package).
#[cfg(loom)]
#[allow(unused_imports)]
pub(crate) use loom::sync::{Arc, Condvar, Mutex, MutexGuard, atomic};
#[cfg(loom)]
#[allow(unused_imports)]
pub(crate) use loom::{thread, thread_local};

#[cfg(not(loom))]
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, Condvar, Mutex, MutexGuard, atomic};
#[cfg(not(loom))]
#[allow(unused_imports)]
pub(crate) use std::{thread, thread_local};

pub(crate) use std::sync::PoisonError;
