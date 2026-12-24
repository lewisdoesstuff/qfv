//! What a stage is given: user-data words, root views and their caps, what a
//! watched draw keeps, and a title thread's waits for pipelines.

use super::*;

#[test]
fn vk_cpu_root_cbvs_are_bound_on_16_bytes_for_the_aligned_load() {
    // H19: on 16 bytes as given; off them, `& !15` with the switch (the
    // shader's `Aligned 16` load), as given without it (`Aligned 4`).
    for at in [0u64, 0x10, 0x1_0000_0100, 0xFFFF_FFF0] {
        assert_eq!(root_cbv_at(at, true), at);
        assert_eq!(root_cbv_at(at, false), at);
    }
    let before = ROOT_CBV_OFF16.load(Relaxed);
    assert_eq!(root_cbv_at(0x1_0000_0104, true), 0x1_0000_0100);
    assert_eq!(root_cbv_at(0x1_0000_010C, true), 0x1_0000_0100);
    assert_eq!(root_cbv_at(0x1_0000_0104, false), 0x1_0000_0104);
    assert!(ROOT_CBV_OFF16.load(Relaxed) >= before + 3);
}

/// W40-2 `VICTORY_VK_TABLE_UAV_WRITE_SKIP`: a shader known to store to
/// no buffer claims none of its table UAVs; one that stores, and one not
/// translated (it may store), still claim; with the switch off every
/// shader claims, as before.
#[test]
fn table_uav_write_skip_claims_only_shaders_that_may_store() {
    assert!(!table_uav_writes(Some(false), true), "non-storing: skipped");
    assert!(table_uav_writes(Some(true), true), "storing: claimed");
    assert!(table_uav_writes(None, true), "untranslated: claimed");
    for stores in [Some(false), Some(true), None] {
        assert!(table_uav_writes(stores, false), "=0: {stores:?} claimed");
    }
}

/// vk-cut-sparse-dup: an unknown root SRV is named strongly to its
/// 4 MiB cell's end and weakly past it.
#[test]
fn unknown_root_srvs_are_weak_past_their_4_mib_cell() {
    let cell = 4u64 << 20;
    let a = 0x7_0000_0000u64 + 0x1000;
    let r = |s: u64, e: u64| Range { start: s, end: e };
    assert_eq!(
        unknown_srv_split(r(a, a + (1 << 30))),
        (
            r(a, 0x7_0000_0000 + cell),
            Some(r(0x7_0000_0000 + cell, a + (1 << 30)))
        )
    );
    // Within the cell: all strong.
    assert_eq!(unknown_srv_split(r(a, a + 0x800)), (r(a, a + 0x800), None));
    assert_eq!(
        unknown_srv_split(r(a, 0x7_0000_0000 + cell)),
        (r(a, 0x7_0000_0000 + cell), None)
    );
    // At a cell's start: the whole cell is strong.
    let b = 0x7_0000_0000u64;
    assert_eq!(
        unknown_srv_split(r(b, b + 2 * cell)),
        (r(b, b + cell), Some(r(b + cell, b + 2 * cell)))
    );
}

// --- pure helpers (CPU) ------------------------------------------------------------------

// P5, vk-lead 12-02: the user-data words of a stage as `draw::State::bind` computes
// them: a table is its byte offset in the heap that holds it (0 and a count when it lies in
// none), constants are their dwords, an argument the title did not set is 0 and counted,
// `ViewBias` is the root view's address & 15, a buffer-view address is the title address of
// the view at that table entry (low and high halves), and a shader that finds title memory
// by address is refused.
#[test]
fn vk_cpu_user_words_follow_the_title_roots() {
    let heap = |h: u64| (0x1000..0x9000).contains(&h).then_some(0x1000);
    let roots = [
        Root::Constants(vec![7, 8, 9]),
        Root::Table(0x1140),
        Root::View(0x2_0000_0014),
        Root::Table(0xdead_0000),
        Root::None,
    ];
    let entry = |at: u64| (at == 0x1140 + 3 * 4).then_some(0x1_2345_6780);
    let data = [
        user(0, 0, RootType::Constants, 0),
        user(1, 0, RootType::Constants, 2),
        user(2, 1, RootType::Table, 0),
        user(3, 2, RootType::Other(USER_VIEW_BIAS), 0),
        user(4, 1, RootType::Other(USER_VIEW_ADDRESS), 3),
        user(5, 1, RootType::Other(USER_VIEW_ADDRESS + 1), 3),
        // A table outside the bound heaps, an argument not set, a constant past the end.
        user(6, 3, RootType::Table, 0),
        user(7, 4, RootType::Constants, 0),
        user(8, 0, RootType::Constants, 5),
        // A host value this build does not know.
        user(9, 0, RootType::Other(0x1ff), 0),
    ];
    let w = user_words(&data, 12, &roots, heap, entry, None).expect("no memory path");
    assert_eq!(
        w.words,
        [7, 9, 0x140, 4, 0x2345_6780, 1, 0, 0, 0, 0, 0, 0],
        "constants, a table's offset in its heap, the view's bias, its address halves"
    );
    assert_eq!(
        (w.unset, w.outside, w.no_address, w.unknown),
        (1, 1, 0, 1),
        "one argument not set, one table outside the heaps, one host value unknown"
    );
    // A buffer view that is not there reads 0 and is counted.
    let none = |_: u64| None;
    let w = user_words(
        &[user(0, 1, RootType::Other(USER_VIEW_ADDRESS), 0)],
        4,
        &roots,
        heap,
        none,
        None,
    )
    .expect("no memory path");
    assert_eq!((w.words[0], w.no_address), (0, 1));
    // The memory directory's base: the path's base slot when it is bound
    // (vk-lead 12-03), else the call is skipped for the memory path.
    assert_eq!(
        user_words(
            &[user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
            4,
            &roots,
            heap,
            none,
            None
        ),
        Err(Skip::MemoryPath)
    );
    let w = user_words(
        &[user(2, 0, RootType::Other(USER_MEMORY_BASE), 0)],
        4,
        &roots,
        heap,
        none,
        Some(1_245_184),
    )
    .expect("the path is bound");
    assert_eq!(w.words, [0, 0, 1_245_184, 0]);
}

// The words live on the stack up to 64 and in a Vec past that, the same either way.
#[test]
fn vk_cpu_user_words_past_the_inline_64_read_the_same() {
    let roots = [Root::Constants((0..80).collect())];
    let heap = |_: u64| None;
    let none = |_: u64| None;
    for len in [0usize, 1, 63, 64, 65, 80] {
        let data: Vec<UserData> = (0..len as u32)
            .map(|i| user(i, 0, RootType::Constants, i))
            .collect();
        let w = user_words(&data, len, &roots, heap, none, None).expect("no memory path");
        let want: Vec<u32> = (0..len as u32).collect();
        assert_eq!(&*w.words, &want[..], "{len} words");
        let mut copy = w.words.clone();
        if len > 0 {
            copy[len - 1] = 7;
            assert_ne!(copy, w.words, "{len} words: a change is seen");
        }
        assert_eq!(format!("{:?}", w.words), format!("{want:?}"));
    }
}

// P5, vk-lead 12-02: a root view is named to the recorder by its place among the stage's
// root views (`RootLayout::root_views`, ordered by register then kind), not by its root slot.
#[test]
fn vk_cpu_a_draw_is_watched_if_any_of_its_stages_is_and_the_ring_keeps_the_last() {
    // r1q (run 1133: the watch looked at dispatches only, and the faulting shader was a
    // pixel shader): a draw is watched when any stage's hash is listed, in any case.
    let w = watch_list(" D126BCAE5D5D8D26 ,17af15c4015cb4b6,,");
    assert_eq!(w, ["d126bcae5d5d8d26", "17af15c4015cb4b6"]);
    assert!(watched_in(&w, &["089d6271be6650ef", "d126bcae5d5d8d26"]));
    assert!(!watched_in(&w, &["089d6271be6650ef"]));
    assert!(!watched_in(&[], &["d126bcae5d5d8d26"]));
    let call = |key: &str, i: usize| Watched {
        key: key.into(),
        text: format!("{key} {i}"),
        tables: vec![],
        t1: None,
        frame: 0,
        t2_said: false,
        call: i as u64,
        snap: None,
        seq: 0,
        ran: None,
        vsnaps: vec![],
    };
    let mut q = std::collections::VecDeque::new();
    for i in 0..(WATCHED_KEPT + 3) {
        push_watched(&mut q, call("d126", i));
    }
    assert_eq!(q.len(), WATCHED_KEPT);
    assert_eq!(q.front().map(|w| w.text.as_str()), Some("d126 3"));
    assert_eq!(tables_state(&[]), "");
    assert_eq!(
        watch_key(&w, &["089d6271be6650ef", "D126BCAE5D5D8D26"]).as_deref(),
        Some("d126bcae5d5d8d26")
    );
}

#[test]
fn vk_cpu_words_near_a_fault_address_are_named_with_their_offsets() {
    // r1t (main 12-03): a root view's memory is searched for a pointer that lands near a
    // fault range (16 MiB either side); zero never matches.
    let ranges = [
        (1, 0x8198_0000u64, 0x8198_1000u64),
        (0, 0xd713_b000, 0xd713_c000),
    ];
    let words: [u64; 6] = [
        0,
        0x8198_0040,
        0x1234,
        0x8098_0000,
        0xd800_0000,
        0x7198_0000,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(
        near_fault(&bytes, &ranges),
        [(8, 0x8198_0040), (24, 0x8098_0000), (32, 0xd800_0000)]
    );
    assert!(near_fault(&[0; 64], &ranges).is_empty());
}

#[test]
fn vk_cpu_a_frequent_watched_draw_does_not_push_out_a_rare_dispatch() {
    // r1t (runs 1139/1140): with one ring of 6 for every watched shader, the frequent
    // d126 draws after 89d08e5's one dispatch would push it out before the loss is seen.
    // Each listed hash keeps its own last WATCHED_KEPT calls.
    let call = |key: &str, i: usize| Watched {
        key: key.into(),
        text: format!("{key} {i}"),
        tables: vec![],
        t1: None,
        frame: 0,
        t2_said: false,
        call: i as u64,
        snap: None,
        seq: 0,
        ran: None,
        vsnaps: vec![],
    };
    let mut q = std::collections::VecDeque::new();
    push_watched(&mut q, call("89d08e561897d4e5", 0));
    for i in 0..50 {
        push_watched(&mut q, call("d126bcae5d5d8d26", i));
    }
    let texts: Vec<&str> = q.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(texts.len(), WATCHED_KEPT + 1);
    assert_eq!(texts[0], "89d08e561897d4e5 0");
    assert_eq!(texts[WATCHED_KEPT], "d126bcae5d5d8d26 49");
}

#[test]
fn vk_cpu_a_title_threads_waits_stay_within_its_budget() {
    // vk-lead 12-02 (run 1119): a thread may wait wait_budget() per WAIT_WINDOW in all;
    // a new window gives the budget back.
    let t0 = Instant::now();
    let budget = wait_budget();
    let mut b = WaitBudget::new(t0);
    assert_eq!(b.allowed(t0), budget);
    b.spend(budget - Duration::from_millis(500));
    assert_eq!(
        b.allowed(t0 + Duration::from_secs(3)),
        Duration::from_millis(500)
    );
    b.spend(Duration::from_millis(700));
    assert_eq!(
        b.allowed(t0 + Duration::from_secs(4)),
        Duration::ZERO,
        "spent"
    );
    assert_eq!(b.allowed(t0 + WAIT_WINDOW), budget, "a new window");
    assert!(
        budget * 3 < Duration::from_secs(30),
        "far inside the title's watchdog"
    );
}

#[test]
fn vk_cpu_view_index_is_the_place_among_the_root_views() {
    let layout = RootLayout::for_title(&[1], &[3, 5], &[2], 4, true);
    assert_eq!(view_index(&layout, 1, RootViewKind::Cbv), Some(0));
    assert_eq!(view_index(&layout, 2, RootViewKind::Uav), Some(1));
    assert_eq!(view_index(&layout, 3, RootViewKind::Srv), Some(2));
    assert_eq!(view_index(&layout, 5, RootViewKind::Srv), Some(3));
    assert_eq!(
        view_index(&layout, 2, RootViewKind::Srv),
        None,
        "wrong kind"
    );
    assert_eq!(
        view_index(&layout, 9, RootViewKind::Uav),
        None,
        "not a view"
    );
}

// P5, vk-lead 12-02: the host-owned root views a shader may read: the strides table is ours
// to give; the memory directory (and the fault notes) are the path vk does not support yet
// and skip the draw as such; the other options of the D3D12 host (records, rows) are
// skipped as host views.
#[test]
fn vk_cpu_host_owned_root_views_are_given_or_skipped() {
    use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_RECORDS};
    let with = |srvs: Vec<u8>, uavs: Vec<u8>| host_shader(Vec::new(), Vec::new(), srvs, uavs);
    assert_eq!(
        host_views(&with(vec![3, SLOT_STRIDES], vec![2]), false),
        Ok(())
    );
    assert_eq!(
        host_views(&with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![]), false),
        Err(Skip::MemoryPath)
    );
    assert_eq!(
        host_views(&with(vec![], vec![SLOT_FAULTS]), false),
        Err(Skip::MemoryPath)
    );
    // vk-lead 12-03: with the memory path bound, its slots are given.
    assert_eq!(
        host_views(
            &with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![SLOT_FAULTS]),
            true
        ),
        Ok(())
    );
    assert!(uses_memory(&with(vec![SLOT_MEMORY], vec![])));
    assert!(!uses_memory(&with(vec![SLOT_STRIDES], vec![2])));
    assert_eq!(
        host_views(&with(vec![SLOT_RECORDS], vec![]), true),
        Err(Skip::HostView)
    );
}

#[test]
fn vk_cpu_wait_pipelines_env_honors_standard_and_larp_switches() {
    let none = |_: &str| None;
    assert!(
        !wait_pipelines_from(none),
        "default uses async pipelines (bounded wait) for normal play"
    );
    for key in [
        "WAIT_PIPELINES",
        "LARP_WAIT_PIPELINES",
        "VICTORY_WAIT_PIPELINES",
    ] {
        let off = |k: &str| (k == key).then(|| "0".to_string());
        assert!(!wait_pipelines_from(off), "{key}=0 must allow skipping");
        let on = |k: &str| (k == key).then(|| "1".to_string());
        assert!(wait_pipelines_from(on), "{key}=1 must enable full waits");
    }
    assert!(
        wait_pipelines_from(|k| (k == "VICTORY_ASYNC_PIPELINES").then(|| "0".to_string())),
        "VICTORY_ASYNC_PIPELINES=0 must enable full waits"
    );
    assert!(
        !wait_pipelines_from(|k| (k == "VICTORY_ASYNC_PIPELINES").then(|| "1".to_string())),
        "VICTORY_ASYNC_PIPELINES=1 must allow skipping"
    );
    // Explicit wait switch overrides VICTORY_ASYNC_PIPELINES=1.
    let both = |k: &str| match k {
        "VICTORY_WAIT_PIPELINES" => Some("1".to_string()),
        "VICTORY_ASYNC_PIPELINES" => Some("1".to_string()),
        _ => None,
    };
    assert!(wait_pipelines_from(both));
}
