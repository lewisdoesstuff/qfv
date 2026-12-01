//! The K/P flip harness (cpath 11-29): a title compute pipeline driven
//! through `draw::State::tables` and `bind` while `VICTORY_ROOTS_K` and
//! `VICTORY_ROOTS_P` (and the host bits that share their memos) flip with
//! lists in flight, every dispatch's output compared with K=P=0's.
//!
//! The pipeline is a real title container, read at test time from
//! `VICTORY_FLIP_CONTAINER=<path to a .cdxil>` and never kept in the
//! repository; without it the tests skip.

use super::*;

/// The container named by `VICTORY_FLIP_CONTAINER`, or none (skip).
fn fixture() -> Option<Vec<u8>> {
    let path = std::env::var_os("VICTORY_FLIP_CONTAINER")?;
    match std::fs::read(&path) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            panic!("VICTORY_FLIP_CONTAINER={path:?}: {e}");
        }
    }
}

/// Step 1: what the translator says the fixture reads (no device needed).
#[test]
#[ignore = "needs VICTORY_FLIP_CONTAINER=<a .cdxil> (a title container, kept out of the repository)"]
fn flip_fixture_reads_what_it_says() {
    let Some(bytes) = fixture() else {
        panic!("VICTORY_FLIP_CONTAINER is unset");
    };
    let t = translate(&bytes).expect("the fixture translates");
    eprintln!(
        "flip fixture: stage {:?}, stores {}, {} used ranges",
        t.host.stage,
        t.stores,
        t.used.len()
    );
    for u in &t.used {
        eprintln!("  {u:?}");
    }
    assert!(!t.used.is_empty());
}
