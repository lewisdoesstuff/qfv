//! Loom models of page ownership (WP-M3), written before its body (main
//! 12-02). Built and run only on t3 with `--cfg loom` (see `crate::sync`).
//! They need own.rs to take its locks and condvar from `crate::sync`, and
//! log.rs (WP-M2) to be built.

use std::time::Duration;

use crate::log::WriteLog;
use crate::own::{Owner, OwnershipTable};
use crate::sync::{Arc, thread};
use crate::{GpuEpoch, PhysPage, PhysRange, SectionId};

const PG: PhysPage = PhysPage {
    section: SectionId(1),
    page: 0,
};
const RUN: PhysRange = PhysRange {
    page: PG,
    offset: 0,
    len: 4,
};
const E1: GpuEpoch = GpuEpoch([1, 0, 0]);
const E5: GpuEpoch = GpuEpoch([5, 0, 0]);

/// One CPU reader: acquire, then finish its own fetch or wait for the
/// other's. Returns whether it fetched.
fn read(o: &OwnershipTable, log: &WriteLog) -> bool {
    let p = o.acquire_for_cpu(&[RUN], false, log);
    if !p.fetch.is_empty() {
        o.finish_cpu_acquire(&p.fetch);
        return true;
    }
    if !p.wait.is_empty() {
        o.wait_fetched(&p.wait, Duration::from_secs(60));
    }
    false
}

/// Two readers of one card-owned page: exactly one fetches (the other waits
/// or finds it CPU-owned), and the page ends CPU-owned (C-new-2.1).
#[test]
fn loom_two_readers_fetch_a_card_page_once() {
    loom::model(|| {
        let o = Arc::new(OwnershipTable::new());
        let log = Arc::new(WriteLog::new());
        o.note_gpu_write(&[RUN], E1);
        let other = {
            let (o, log) = (o.clone(), log.clone());
            thread::spawn(move || read(&o, &log))
        };
        let mine = read(&o, &log);
        let theirs = other.join().unwrap();
        assert_eq!(
            u32::from(mine) + u32::from(theirs),
            1,
            "fetched twice or never"
        );
        assert_eq!(o.owner(PG), Owner::Cpu);
    });
}

/// A claim racing a fetch: the page never ends CPU-owned unless a fetch
/// waited for the claim's epoch (no stale bytes after a later card write).
#[test]
fn loom_a_claim_racing_a_fetch_never_leaves_stale_cpu_ownership() {
    loom::model(|| {
        let o = Arc::new(OwnershipTable::new());
        let log = Arc::new(WriteLog::new());
        o.note_gpu_write(&[RUN], E1);
        let claim = {
            let o = o.clone();
            thread::spawn(move || o.note_gpu_write(&[RUN], E5))
        };
        let p = o.acquire_for_cpu(&[RUN], false, &log);
        o.finish_cpu_acquire(&p.fetch);
        claim.join().unwrap();
        match o.owner(PG) {
            Owner::Cpu => assert_eq!(p.after, E5, "CPU-owned without waiting for the claim"),
            Owner::Gpu(e) | Owner::Mixed(e) => assert_eq!(e, E5),
            Owner::Fetching(_) => panic!("left fetching"),
        }
    });
}
