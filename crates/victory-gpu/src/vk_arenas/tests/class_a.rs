//! Class A arenas imported when the card names them, and grown.

use super::*;

// ---- 4. class A, lazy ----

#[test]
fn class_a_has_a_home_and_no_arena_until_the_card_names_it() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    let (r, h) = card.lookup(A).unwrap();
    assert_eq!(r, Range::new(A, 16 * MIB));
    assert_eq!(
        (h.class, h.kind, h.offset),
        (Class::InPlace, Kind::PcCached, 0)
    );
    // Nothing imported, registered or counted: memory the card never names
    // is never imported.
    assert_eq!(
        card.resolve_plain(A + 8, 4),
        Err(Miss::Unbound(h.arena, A + 8))
    );
    assert!(card.ops().is_empty());
    assert_eq!(a.counters(), Counters::default());

    // The card names it: the hook imports, once.
    let got = card.resolve(A + 0x1234, 0x40).unwrap();
    assert_eq!(
        (got.arena, got.offset, got.room),
        (h.arena, 0x1234, 16 * MIB - 0x1234)
    );
    assert_eq!(card.imports(), vec![(h.arena, A, 16 * MIB)]);
    assert_eq!(card.registered_ids(), vec![h.arena]);
    // Later names reuse it.
    let again = card.resolve(A + 0x80_0000, 0x40).unwrap();
    assert_eq!(again.address - got.address, 0x80_0000 - 0x1234);
    assert_eq!(card.imports().len(), 1);
    assert_eq!(
        card.resolver.stats().bound,
        1,
        "bound once through the hook"
    );
}

#[test]
fn two_threads_naming_one_arena_import_it_once() {
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(60));
    reserve_committed(&a, A, 16 * MIB);
    let id = card.lookup(A).unwrap().1.arena;
    let start = Arc::new(Barrier::new(4));
    let threads: Vec<_> = (0..4)
        .map(|i| {
            let (a, card, start) = (a.clone(), card.clone(), start.clone());
            std::thread::spawn(move || {
                start.wait();
                if i % 2 == 0 {
                    // Through the backend's resolve path.
                    card.resolve(A + 0x100, 16).ok().map(|r| r.address)
                } else {
                    // And straight into the hook body.
                    a.on_unbound(id).map(|vk| vk.address + 0x100)
                }
            })
        })
        .collect();
    let got: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(got.iter().all(|g| g.is_some()), "{got:?}");
    assert!(
        got.iter().all(|g| *g == got[0]),
        "one object for everyone: {got:?}"
    );
    assert_eq!(card.imports().len(), 1, "exactly one import");
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 1);
    assert_eq!(a.counters().host_imports, 1);
}

#[test]
fn the_import_covers_the_committed_extent_not_the_reservation() {
    // 64 MiB reserved, 8 MiB committed in two commits from its start: one
    // import of exactly those 8 MiB.
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (2 * MIB) as usize);
    a.on_committed((A + 2 * MIB) as usize, (6 * MIB) as usize);
    card.resolve(A + 7 * MIB, 16).unwrap();
    let id = card.lookup(A + 7 * MIB).unwrap().1.arena;
    assert_eq!(card.imports(), vec![(id, A, 8 * MIB)]);
    assert_eq!(a.counters().host_import_bytes, 8 * MIB);
    // 4 KiB aligned: what HostImport::new requires.
    let (_, at, len) = card.imports()[0];
    assert_eq!((at % IMPORT_ALIGN, len % IMPORT_ALIGN), (0, 0));
}

#[test]
fn growth_before_the_import_only_widens_the_extent() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (2 * MIB) as usize);
    a.on_committed((A + 2 * MIB) as usize, (6 * MIB) as usize);
    assert!(card.ops().is_empty(), "nothing is imported by a commit");
    assert_eq!(a.counters(), Counters::default());
    card.resolve(A + 7 * MIB + 0x10, 16).unwrap();
    assert_eq!(card.imports().len(), 1, "one import, over the grown extent");
    assert_eq!(card.retired(), vec![], "nothing to retire");
}

#[test]
fn growth_after_the_import_replaces_it_and_retires_the_old_one() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    let first = card.resolve(A + 0x10, 16).unwrap();
    assert_eq!(card.imports().len(), 1);
    assert_eq!(card.imports()[0].2, 4 * MIB);
    // More is committed, past the imported extent.
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    // The card names the new part (whether the glue re-imports at the commit
    // or at this miss, the card sees one new import over all 8 MiB).
    let tail = card.resolve(A + 7 * MIB + 0x10, 16).unwrap();
    let imports = card.imports();
    assert_eq!(imports.len(), 2, "{imports:?}");
    assert_eq!((imports[1].1, imports[1].2), (A, 8 * MIB));
    // The old import went through Retire, at the latest submitted epoch,
    // once; the new one is live.
    assert_eq!(
        card.retired(),
        vec![(1, EPOCH)],
        "the first import's handle"
    );
    // Old and new addresses resolve to one contiguous arena.
    let head = card.resolve(A + 0x10, 16).unwrap();
    assert_eq!(tail.address - head.address, 7 * MIB);
    assert_ne!(
        head.address, first.address,
        "the replacement is a new object"
    );
    // Counters are live (body decision): the replaced import is not held.
    assert_eq!(a.counters().host_imports, 1);
    assert_no_stale_arenas(&card, &[A]);
}

#[test]
fn a_failed_import_is_a_miss_not_a_registration() {
    let (a, card) = attached();
    card.fail_import.store(true, Relaxed);
    reserve_committed(&a, A, 16 * MIB);
    let id = card.lookup(A).unwrap().1.arena;
    assert_eq!(card.resolve(A, 4), Err(Miss::Unbound(id, A)));
    assert_eq!(a.on_unbound(id), None);
    assert!(card.registered_ids().is_empty());
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 0);
    let c = a.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (0, 0));
}

#[test]
fn the_unbound_hook_ignores_arenas_that_are_not_class_a_of_ours() {
    let (a, card) = attached();
    reserve_placeholder(&a, P, 64 * MIB);
    let c = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let ops_before = card.ops();
    // Unknown ids and the pool's / probe's: nothing to import for them.
    // (An already bound class C arena is not asked about: the resolver only
    // calls the hook on `Miss::Unbound`.)
    assert_eq!(a.on_unbound(ArenaId(4242)), None);
    assert_eq!(a.on_unbound(SPARSE_ARENA), None);
    assert_eq!(a.on_unbound(ArenaId(u32::MAX)), None);
    assert_eq!(card.ops(), ops_before, "no card calls");
    let _ = c;
}
