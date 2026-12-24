//! Counters, commit gaps, and imports that lose a race.

use super::*;

// ---- 7. counters ----

#[test]
fn the_counters_count_imports_bars_placeholders_and_window_full_events() {
    let (a, card) = attached();
    assert_eq!(a.counters(), Counters::default());
    // Placeholders: bytes homed.
    reserve_placeholder(&a, P, 64 * MIB);
    reserve_placeholder(&a, P + 64 * MIB, 32 * MIB);
    // Window full: events, not bytes.
    reserve_placeholder(&a, POOL_END, 16 * MIB);
    a.placeholder_refused((16 * MIB) as usize);
    // Class C: one bar arena.
    a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap();
    // Class A: counted when imported, not when homed.
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A2, 8 * MIB);
    assert_eq!(a.counters().host_imports, 0);
    card.resolve(A, 4).unwrap();
    assert_eq!(
        a.counters(),
        Counters {
            host_imports: 1,
            host_import_bytes: 16 * MIB,
            bar_arenas: 1,
            bar_bytes: 64 * MIB,
            placeholder_bytes: 96 * MIB,
            window_full: 2,
            class_c_placed: 1,
            ..Counters::default()
        }
    );
    // The second arena is imported when named.
    card.resolve(A2 + 4096, 4).unwrap();
    let c = a.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (2, 24 * MIB));
}

// ---- body decisions (vk-mem, 12-02) ----

#[test]
fn an_import_stops_at_a_commit_gap() {
    // The import covers the contiguous committed run from the base: no
    // import past a gap (a HostImport needs committed memory).
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    a.on_committed((A + 8 * MIB) as usize, (4 * MIB) as usize);
    let got = card.resolve(A + 0x10, 16).unwrap();
    let id = card.lookup(A).unwrap().1.arena;
    assert_eq!(card.imports(), vec![(id, A, 4 * MIB)]);
    assert_eq!(card.registered.lock().unwrap()[&id].size, 4 * MIB);
    assert_eq!(a.counters().host_import_bytes, 4 * MIB);
    assert_ne!(got.address, 0);
    // The commit that closes the gap grows the run: imported afresh.
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    card.resolve(A + 11 * MIB, 16).unwrap();
    assert_eq!(card.imports().last().copied(), Some((id, A, 12 * MIB)));
}

#[test]
fn a_reservation_whose_base_is_not_committed_finds_no_import() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    let id = card.lookup(A + 5 * MIB).unwrap().1.arena;
    assert_eq!(
        card.resolve(A + 5 * MIB, 16),
        Err(Miss::Unbound(id, A + 5 * MIB))
    );
    assert!(card.imports().is_empty());
    assert_eq!(a.counters(), Counters::default());
    // Asked again: still a miss, and no import is tried.
    assert!(card.resolve(A + 5 * MIB, 16).is_err());
    assert!(card.imports().is_empty());
    // Once the base is committed it imports (the run from the base).
    a.on_committed(A as usize, (4 * MIB) as usize);
    assert!(card.resolve(A + 5 * MIB, 16).is_ok());
    assert_eq!(card.imports(), vec![(id, A, 8 * MIB)]);
}

#[test]
fn growth_after_the_import_is_unbound_until_the_next_naming_and_keeps_the_id() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    card.resolve(A + 0x10, 16).unwrap();
    let id = card.lookup(A).unwrap().1.arena;
    assert_eq!(card.registered_ids(), vec![id]);
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    // At the commit: unbound at once (the old object retired), nothing
    // imported yet.
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(
        card.imports().len(),
        1,
        "nothing is imported at commit time"
    );
    assert!(card.registered_ids().is_empty());
    assert_eq!(
        card.resolve_plain(A + 0x10, 16),
        Err(Miss::Unbound(id, A + 0x10))
    );
    // The next naming imports the grown extent, under the same id.
    card.resolve(A + 0x10, 16).unwrap();
    let imports = card.imports();
    assert_eq!(imports.len(), 2);
    assert_eq!(imports[1], (id, A, 8 * MIB));
    assert_eq!(card.lookup(A).unwrap().1.arena, id);
    assert_eq!(card.registered_ids(), vec![id]);
    // Growth within the imported extent changes nothing.
    let before = card.ops().len();
    a.on_committed((A + 4 * MIB) as usize, MIB as usize);
    assert_eq!(card.ops().len(), before);
}

#[test]
fn counters_are_live_and_drop_on_reuse_and_growth() {
    let (a, card) = attached();
    let w = PLACEHOLDER_FLOOR + 0x1_0000_0000;
    reserve_placeholder(&a, w, 64 * MIB);
    let bar = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    card.resolve(A, 4).unwrap();
    let held = |a: &Arenas| {
        let c = a.counters();
        (
            c.host_imports,
            c.host_import_bytes,
            c.bar_arenas,
            c.bar_bytes,
            c.placeholder_bytes,
        )
    };
    assert_eq!(held(&a), (1, 4 * MIB, 1, 64 * MIB, 64 * MIB));
    // Growth drops the import's count until it is imported again.
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    assert_eq!(held(&a), (0, 0, 1, 64 * MIB, 64 * MIB));
    card.resolve(A, 4).unwrap();
    assert_eq!(held(&a), (1, 8 * MIB, 1, 64 * MIB, 64 * MIB));
    // Reuse drops each kind.
    a.on_reserved(A as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(held(&a), (0, 0, 1, 64 * MIB, 64 * MIB));
    // (Not the placed size: that would be xmem's own notice, a confirmation.)
    a.on_reserved(bar as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(held(&a), (0, 0, 0, 0, 64 * MIB));
    a.on_reserved(w as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(held(&a), (0, 0, 0, 0, 0));
}

#[test]
fn window_full_stays_counted_after_the_placeholders_are_gone() {
    // All-time, unlike the rest.
    let (a, _card) = attached();
    a.placeholder_refused((64 * MIB) as usize);
    reserve_placeholder(&a, POOL_END, 64 * MIB);
    reserve_placeholder(&a, P, 64 * MIB);
    a.on_reserved(P as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (2, 0));
}

#[test]
fn a_placed_class_c_arena_is_confirmed_only_by_the_same_address_and_size() {
    // xmem's notice for the placement carries the size it asked for; a
    // reservation at the same address with another size is a reuse.
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let id = card.lookup(at).unwrap().1.arena;
    a.on_reserved(at as usize, (32 * MIB) as usize, C_PROTECT, C_KIND);
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(card.retired().len(), 1);
    assert_eq!(a.counters().bar_arenas, 0);
    // The new reservation is its own: class A over 32 MiB, lazy.
    a.on_committed(at as usize, (32 * MIB) as usize);
    let (r, h) = card.lookup(at).unwrap();
    assert_eq!((r, h.class), (Range::new(at, 32 * MIB), Class::InPlace));
    assert_ne!(h.arena, id);
    assert!(
        card.lookup(at + 32 * MIB).is_none(),
        "the old home is gone whole"
    );
}

#[test]
fn a_confirmed_class_c_arena_is_reused_by_the_same_reservation_again() {
    // Confirmation is once: the same (at, len) again means the title freed
    // and reserved there again.
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let id = card.lookup(at).unwrap().1.arena;
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(a.counters().bar_arenas, 0);
}

#[test]
fn a_slow_import_does_not_block_the_title_threads() {
    // The import runs outside the glue's lock: xmem's notices (title
    // threads) go on while a recording thread waits on the driver.
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(600));
    reserve_committed(&a, A, 16 * MIB);
    let t = {
        let card = card.clone();
        std::thread::spawn(move || card.resolve(A + 0x10, 16).is_ok())
    };
    // Wait until the import has started.
    let started = std::time::Instant::now();
    while card.imports().is_empty() {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "import never started"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let t0 = std::time::Instant::now();
    reserve_placeholder(&a, P, 64 * MIB);
    reserve_committed(&a, A2, 16 * MIB);
    a.on_committed(A2 as usize, (16 * MIB) as usize);
    let _ = a.counters();
    let _ = a.reservation(A as usize);
    assert!(
        t0.elapsed() < Duration::from_millis(300),
        "blocked for {:?} behind a 600 ms import",
        t0.elapsed()
    );
    assert!(t.join().unwrap());
    assert_eq!(card.imports().len(), 1);
}

#[test]
fn a_reservation_reused_during_its_import_discards_the_import() {
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(300));
    reserve_committed(&a, A, 16 * MIB);
    let id = card.lookup(A).unwrap().1.arena;
    let t = {
        let card = card.clone();
        std::thread::spawn(move || card.resolve(A + 0x10, 16))
    };
    while card.imports().is_empty() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The title frees it and reserves there again, mid-import.
    a.on_reserved(A as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(t.join().unwrap(), Err(Miss::Unbound(id, A + 0x10)));
    // The object made for the gone arena was retired, never registered.
    assert_eq!(card.retired().len(), 1);
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 0);
    assert!(card.registered_ids().is_empty());
    assert_eq!(a.counters(), Counters::default());
}

#[test]
fn a_commit_outside_every_reservation_is_ignored() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    // Past the end, below any reservation, and in no reservation at all.
    a.on_committed((A + 16 * MIB) as usize, MIB as usize);
    a.on_committed(0x1000, 0x1000);
    a.on_committed((1usize << 41) + 0x1_0000, 0x1_0000);
    assert_eq!(card.engine.ranges().len(), 1);
    assert_eq!(
        a.reservation(A as usize).unwrap().committed,
        vec![Range::new(A, 16 * MIB)]
    );
    assert!(card.ops().is_empty());
}

#[test]
fn a_class_a_home_is_pc_cached_whatever_the_bits() {
    // Under vk the bytes are PC memory: write-combined bits too.
    let (a, card) = attached();
    a.on_reserved(A as usize, (16 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(A as usize, (16 * MIB) as usize);
    reserve_committed(&a, A2, 16 * MIB);
    for at in [A, A2] {
        let h = card.lookup(at).unwrap().1;
        assert_eq!(
            (h.class, h.kind, h.offset),
            (Class::InPlace, Kind::PcCached, 0)
        );
    }
}

#[test]
fn reuse_retires_everything_it_removed_at_one_epoch_after_the_lock_is_dropped() {
    // `latest_epoch` and `retire` take the submitter's lock in the real card:
    // never under the glue's state lock (a recorder holding the submitter's
    // lock enters the unbound hook, which takes the state lock).
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A + 16 * MIB, 16 * MIB);
    card.resolve(A, 4).unwrap();
    card.resolve(A + 16 * MIB, 4).unwrap();
    let bar = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let epochs = card.epoch_calls.load(Relaxed);
    // One reservation over both imported homes.
    a.on_reserved(A as usize, (32 * MIB) as usize, 0x4, A_RESERVE);
    let mut retired = card.retired();
    retired.sort_by_key(|r| r.0);
    assert_eq!(retired, vec![(1, EPOCH), (2, EPOCH)]);
    assert_eq!(
        card.epoch_calls.load(Relaxed) - epochs,
        1,
        "one epoch for all"
    );
    // A class C arena (confirmed, then reused).
    a.on_reserved(bar as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_reserved(bar as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.retired().len(), 3);
    assert_eq!(card.lock_violations.load(Relaxed), 0);
}

#[test]
fn growth_retires_the_old_import_after_the_lock_is_dropped() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    card.resolve(A, 4).unwrap();
    let epochs = card.epoch_calls.load(Relaxed);
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(card.epoch_calls.load(Relaxed) - epochs, 1);
    assert_eq!(card.lock_violations.load(Relaxed), 0);
}

#[test]
fn a_stale_import_is_retired_after_the_lock_is_dropped() {
    // The reservation is reused while its import runs (the discarded path),
    // and grown while it runs (discarded, then imported again).
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(200));
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    let t = {
        let card = card.clone();
        std::thread::spawn(move || card.resolve(A + 0x10, 16).is_ok())
    };
    while card.imports().is_empty() {
        std::thread::sleep(Duration::from_millis(1));
    }
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    assert!(t.join().unwrap(), "imported again at the grown extent");
    let imports = card.imports();
    assert_eq!(
        imports.iter().map(|i| i.2).collect::<Vec<_>>(),
        vec![4 * MIB, 8 * MIB]
    );
    // The first object was retired, never registered.
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 1);
    assert_eq!(card.lock_violations.load(Relaxed), 0);
    assert_eq!(a.counters().host_imports, 1);
}

#[test]
fn class_c_is_searched_below_the_placeholder_window_first() {
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let asks: Vec<_> = card
        .ops()
        .into_iter()
        .filter_map(|o| match o {
            Op::Target {
                lowest, highest, ..
            } => Some((lowest, highest)),
            _ => None,
        })
        .collect();
    assert_eq!(asks.len(), 1, "found below the window: no second ask");
    assert!(asks[0].1 <= PLACEHOLDER_FLOOR, "{asks:?}");
    assert!(at + 64 * MIB <= PLACEHOLDER_FLOOR);
}

#[test]
fn class_c_falls_back_to_the_placeholder_window_only_when_nothing_is_free_below() {
    let (a, card) = attached();
    card.target_floor.store(PLACEHOLDER_FLOOR, Relaxed);
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let asks: Vec<_> = card
        .ops()
        .into_iter()
        .filter_map(|o| match o {
            Op::Target {
                lowest, highest, ..
            } => Some((lowest, highest)),
            _ => None,
        })
        .collect();
    assert_eq!(asks.len(), 2, "{asks:?}");
    assert!(
        asks[0].1 <= PLACEHOLDER_FLOOR,
        "the first ask is below the floor"
    );
    assert!(
        asks[1].0 >= PLACEHOLDER_FLOOR && asks[1].1 <= POOL_END,
        "{asks:?}"
    );
    assert!(at >= PLACEHOLDER_FLOOR && at + 64 * MIB <= POOL_END);
    // Nothing free anywhere: still None.
    card.no_target.store(true, Relaxed);
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
}

#[test]
fn class_c_asked_only_inside_the_window_when_the_title_allows_nothing_below() {
    // `lowest` already at the window: one ask, inside it, never above the
    // window's end or the title's own highest.
    let (a, card) = attached();
    let (lo, hi) = (PLACEHOLDER_FLOOR as usize, (1usize << 36) - 1);
    let at = a.place_class_c((64 * MIB) as usize, lo, hi).unwrap() as u64;
    let asks: Vec<_> = card
        .ops()
        .into_iter()
        .filter_map(|o| match o {
            Op::Target {
                lowest, highest, ..
            } => Some((lowest, highest)),
            _ => None,
        })
        .collect();
    assert_eq!(asks, vec![(PLACEHOLDER_FLOOR, 1 << 36)]);
    assert!(at >= PLACEHOLDER_FLOOR);
}

#[test]
fn the_global_counters_start_at_zero() {
    // The process-global instance (nothing in the CPU set feeds it).
    assert_eq!(super::super::counters(), Counters::default());
}
