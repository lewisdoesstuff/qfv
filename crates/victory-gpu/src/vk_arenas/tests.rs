//! WP-M10 tests (phase 1 pinned the spec; phase 2 adds the "Body decisions"
//! tests at the end of the CPU set). They pin the spec
//! (victory-notes/vk/mem-arena-glue-2026-12-02.md), not an implementation:
//! they look at the engine's range table, the card's calls and the counters,
//! never at the glue's private state.
//!
//! CPU only: [`FakeCard`] stands in for the backend (it logs every call,
//! keeps its own address table and uses victory-vk's real `Resolver`, so the
//! unbound hook runs the way the backend runs it) over a real
//! `victory_mem::Engine` with no card. The one `gpu_` test uses the real
//! backend, `HostImport` and `BarArena`.
//!
//! Build: `rbuild.sh <wt> F:/victory-target/<x> tests --features victory-gpu/vk`
//! (the module is `cfg(windows)`). CPU set: the exe with
//! `--skip ::gpu_ --skip ::warp_ --skip ::serial_`, after wait-quiet.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex, RwLock};
use std::time::Duration;

use victory_mem::{ArenaId, Class, Engine, GpuEpoch, Home, Kind, Range};
use victory_vk::addr::{AddrTable, ArenaVk, Miss, Resolved, Resolver, UnboundHook};

use super::*;

// ---- WP-M18: title memory above 2^40 (phase 1) ----
//
// Spec: victory-notes/vk/mem-M18-high-band.md. Run 1117: buffers the title
// handed to the card lay in the Rust heap (band 0x201), where nothing homes
// them. Under vk the paths that allocate such memory take it from
// `vk_heap`'s region below 2^40 instead, in slabs the glue homes as class A.
// The tests run the real glue, engine and `Resolver` over [`FakeCard`], with
// a fake address space and a fake "after the card" queue; the heap never
// dereferences what it hands out.
//
// (Phase 1 ran them against a stub, `#[ignore]`d and failing; the body is in.)

use crate::vk_heap::{self, Heap, Later, Purpose, Route, SourceClass, Space};

mod below_4gib;
mod class_a;
mod class_c;
mod cpu_writes;
mod gpu;
mod harness;
mod high_band;
mod homes;
mod imports;
mod reuse;
mod ring;

use harness::*;
// The tests' own, not the glue's of the same name.
use harness::section_home;
use high_band::*;
