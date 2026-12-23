//! P2b phase 1: the tests pin the spec (victory-notes/vk/p2-design-2026-12-02.md
//! D2-D4 and "vk-lead's answers"; p2-memory-research §2-4; frontend-surface
//! §3.7 R01-R09), not an implementation. Phase 1 wrote them ignored and
//! failing on the unwritten bodies; phase 2 runs them all. They look at the card's calls, the lookups and the counters, never at private
//! state beyond the locks the spec names (`table`, the dead queue's `q`) and
//! the id counter.
//!
//! CPU only: [`FakeCard`] stands in for the backend. It logs every call,
//! keeps the locks the real backend has (the submitter's `st`, `images`,
//! `views`, the addr `RwLock`, the arena glue's state) and takes them in the
//! calls that take them there, so a test that holds them while running code
//! that must not need them finds a deadlock (the `within` watchdog). The
//! `gpu_` tests use the real backend.
//!
//! Build: `rbuild.sh <wt> F:/victory-target/<x> tests --features victory-gpu/vk`.
//! CPU set: the exe with `--skip ::gpu_ --skip ::warp_ --skip ::serial_`
//! after wait-quiet; the P2b tests with `--ignored`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex, RwLock, Weak};
use std::time::Duration;

use ash::vk::Handle as _;
use victory_decode::texture::{Desc, source_layout};

use super::*;

#[test]
fn vk_cpu_alias_watch_parses_ids_and_picks_its_frames() {
    use super::alias_watch::{due, overlaps, parse_ids};
    assert_eq!(parse_ids(Some("1703, 12,x,,7")), vec![1703, 12, 7]);
    assert!(parse_ids(None).is_empty());
    assert!(parse_ids(Some("")).is_empty());
    assert!(due(5, 300, true));
    assert!(due(600, 300, false));
    assert!(!due(601, 300, false));
    assert!(!due(0, 300, false));
    assert!(!due(600, 0, false));
    assert!(overlaps((0x100, 0x200), (0x1ff, 0x300)));
    assert!(!overlaps((0x100, 0x200), (0x200, 0x300)));
    assert!(overlaps((0x100, 0x400), (0x200, 0x300)));
}

// WP-20b: residency grow/shrink through the card seam (`tests/residency.rs`;
// a child of this module: it uses the fake card's private state).
mod residency;
// WP-M17: residency able to go live: the presence feed, the budget feed, the
// use stamps (`tests/presence.rs`).
mod presence;
// Retirement of dead superseded textures and the lean audit
// (`tests/retire.rs`).
mod retire;
// Main 12-07: the re-upload content-hash skip (`tests/reup_hash.rs`).
mod reup_hash;
// vk-wave4: the dead-queue drain on `vk-dead-drain` (`tests/dead_drain.rs`).
mod dead_drain;
// vk-audit-spike-killer: the audit's lock-light snapshot and the batched
// phase 2 (`tests/audit_snapshot.rs`).
mod audit_snapshot;
// vk-tex-sup-reup-opt: superseded at creation, the coalescing hold, the
// stale prefilter (`tests/eager_super.rs`).
mod eager_super;
// vk-tex-super-and-res-opt: clobbered subresources of superseded textures
// (`tests/clobber.rs`).
mod clobber;
// vk-w16b: the mips worker's re-points wait for their views' gate
// (`tests/views_first.rs`).
mod views_first;
// W42-2: the frame's upload budget on the batched walk and its round robin
// (`tests/budget.rs`).
mod budget;

mod audit_line;
mod conversion;
mod gpu;
mod harness;
mod hook;
mod lifetime;
mod random_ops;
mod sources;
mod stale;
mod texback;

use audit_line::*;
use gpu::*;
use harness::*;
use hook::*;
use stale::*;
