//! Loom models of the write log (WP-M2), written before its body (main
//! 12-02). Built and run only on t3 with `--cfg loom` (see `crate::sync`).
//! They need log.rs to take its atomics, locks and thread-locals from
//! `crate::sync` (loom threads share one OS thread, so a `std`
//! thread-local would be one buffer for all of them).

use crate::log::{Producer, WriteLog};
use crate::page::{Backing, PageTable};
use crate::sync::{Arc, thread};
use crate::table::RangeTable;
use crate::texidx::TextureIndex;
use crate::{ArenaId, Class, Home, Kind, PAGE, PhysPage, Range, SectionId};

const A: u64 = 1 << 34;

struct World {
    ranges: RangeTable,
    pages: PageTable,
    tex: TextureIndex,
}

/// One backed class B page at `A`.
fn world() -> World {
    let mut ranges = RangeTable::new();
    ranges
        .insert(
            Range::new(A, PAGE),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap();
    let pages = PageTable::new(Range::new(A, PAGE));
    let p = PhysPage {
        section: SectionId(1),
        page: 0,
    };
    pages.map(A, p);
    pages.set_backing(p, Backing { block: 0, page: 0 });
    pages.take_binds();
    World {
        ranges,
        pages,
        tex: TextureIndex::new(),
    }
}

fn pushed(d: &crate::log::Drained) -> u64 {
    d.pushes.iter().map(|(r, _)| u64::from(r.len)).sum()
}

/// A record racing a drain lands in exactly one of two drains, and a drain
/// whose `upto` covers the record's number holds it.
#[test]
fn loom_a_record_racing_a_drain_lands_in_exactly_one_drain() {
    loom::model(|| {
        let w = Arc::new(world());
        let log = Arc::new(WriteLog::new());
        let writer = {
            let (w, log) = (w.clone(), log.clone());
            thread::spawn(move || {
                log.record(
                    &w.ranges,
                    &w.pages,
                    Range::new(A + 0x10, 0x10),
                    Producer::Hle,
                )
            })
        };
        let d1 = log.drain(&w.ranges, &w.pages, &w.tex);
        let seq = writer.join().unwrap();
        let d2 = log.drain(&w.ranges, &w.pages, &w.tex);
        assert_eq!(pushed(&d1) + pushed(&d2), 0x10, "lost or pushed twice");
        if d1.upto >= seq {
            assert_eq!(pushed(&d1), 0x10, "upto covered a write the batch lacks");
        }
        assert!(d2.upto >= seq);
    });
}

/// Two writers on two threads and a drain between them: nothing lost,
/// nothing doubled, sequence numbers distinct.
#[test]
fn loom_two_writers_and_a_drain_lose_nothing() {
    loom::model(|| {
        let w = Arc::new(world());
        let log = Arc::new(WriteLog::new());
        let spawn = |at: u64| {
            let (w, log) = (w.clone(), log.clone());
            thread::spawn(move || {
                log.record(&w.ranges, &w.pages, Range::new(A + at, 0x10), Producer::Hle)
            })
        };
        let (a, b) = (spawn(0), spawn(0x100));
        let d1 = log.drain(&w.ranges, &w.pages, &w.tex);
        let (sa, sb) = (a.join().unwrap(), b.join().unwrap());
        assert_ne!(sa, sb);
        let d2 = log.drain(&w.ranges, &w.pages, &w.tex);
        assert_eq!(pushed(&d1) + pushed(&d2), 0x20);
        assert_eq!(log.seq(), sa.max(sb));
    });
}
