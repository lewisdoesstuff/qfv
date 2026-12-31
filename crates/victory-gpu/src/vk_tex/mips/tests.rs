use super::*;

#[test]
#[cfg(windows)]
fn mip_allocations_are_zeroed_and_outside_the_title_window() {
    let end = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
    for cap in [4096, 65536, 2 << 20] {
        let at = os_alloc(cap).expect("allocate a mip block");
        assert!(at as u64 >= end);
        assert_eq!(at % 4096, 0);
        // SAFETY: os_alloc committed this whole private block.
        let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, cap) };
        assert!(bytes.iter().all(|&b| b == 0));
        bytes.fill(0xa5);
        os_free(at, cap);
    }
}

#[test]
fn handles_have_their_shape_and_generations_move_on() {
    let h = handle_of(5, 3);
    assert!(is_handle(h));
    assert_eq!(parts(h), Some((5, 3)));
    assert_eq!(parts(h | 1 << 50), None);
    assert!(!is_handle(0x1_4000_0000));
}

#[test]
fn size_classes_waste_at_most_a_quarter() {
    assert_eq!(class_size(1), 64 << 10);
    assert_eq!(class_size(64 << 10), 64 << 10);
    assert_eq!(class_size((64 << 10) + 1), 80 << 10);
    assert_eq!(class_size(1 << 20), 1 << 20);
    assert_eq!(class_size((1 << 20) + 4096), 1280 << 10);
    assert_eq!(class_size(3 << 20), 3 << 20);
    for len in [70_000usize, 300_000, 5 << 20, (7 << 20) + 1, 100 << 20] {
        let c = class_size(len);
        assert!(c >= len && c - len <= len / 4 + 1, "{len} -> {c}");
    }
}

#[test]
fn regions_are_above_the_page_window_and_reused() {
    let window_end = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
    let a = Memory::new(200_000).unwrap();
    assert!(cfg!(not(windows)) || a.at as u64 >= window_end);
    assert_eq!((a.len, a.cap), (200_704, class_size(200_704)));
    let at = a.at;
    drop(a);
    let b = Memory::new(class_size(200_704)).unwrap();
    assert_eq!(b.at, at, "a region of the same class is reused");
}

#[test]
fn landed_bytes_join_and_cover() {
    let mut l = BTreeMap::new();
    assert!(!cover(&mut l, 0, 10));
    assert!(!cover(&mut l, 20, 30));
    assert!(!covers(&l, 0, 30));
    assert!(!cover(&mut l, 10, 20));
    assert!(covers(&l, 0, 30));
    assert_eq!(l.len(), 1);
    assert!(cover(&mut l, 5, 25), "bytes landed twice are said");
    assert!(covers(&l, 3, 3));
}

#[test]
fn the_shifted_description_halves_and_drops_levels() {
    let mut k = [0u32; 14];
    k[4] = 1024;
    k[6] = 512;
    k[7] = 6 | 11 << 16;
    let s = shifted_key(&k, 2);
    assert_eq!((s[4], s[6], s[7] & 0xFFFF, s[7] >> 16), (256, 128, 6, 9));
}

#[test]
fn the_store_keeps_released_images_under_its_cap_only() {
    // An image is needed for the store; its bookkeeping is tested with
    // names alone through `kept_bytes` (no card in the CPU tests).
    let mut s = Store::default();
    s.trim(0);
    assert_eq!(s.kept_bytes, 0);
}

/// The read blocks' address range: addresses step through it, a given
/// back address is given out again for its size only, and an address
/// that is no live block of it is refused.
#[test]
fn space_gives_addresses_out_and_takes_them_back_by_size() {
    let base = 0x40_0000_0000usize;
    let mut s = Space::new(base, 1 << 20);
    let a = s.take(64 << 10).unwrap();
    let b = s.take(100 << 10).unwrap(); // rounds to 128 KiB
    let c = s.take(64 << 10).unwrap();
    assert_eq!((a, b, c), (base, base + (64 << 10), base + (192 << 10)));
    assert!(s.holds(a) && s.holds(base + (1 << 20) - 1));
    assert!(!s.holds(base - 1) && !s.holds(base + (1 << 20)));
    // Given back with its own size; a second time, or no block: refused.
    assert_eq!(s.give(b), Some(128 << 10));
    assert_eq!(s.give(b), None);
    assert_eq!(s.give(a + 4096), None);
    assert_eq!(s.give(base - (64 << 10)), None);
    // Its address serves its size again, not another size.
    assert_eq!(s.take(64 << 10), Some(base + (256 << 10)));
    assert_eq!(s.take(128 << 10), Some(b));
    // Used up: none, and nothing changes.
    assert_eq!(s.take(1 << 20), None);
    assert_eq!(s.take(704 << 10), Some(base + (320 << 10)));
    assert_eq!(s.take(64 << 10), None);
    assert_eq!(s.give(a), Some(64 << 10));
    assert_eq!(s.take(64 << 10), Some(a));
}

/// The trim order: plain names go first, oldest first; a name that came
/// back is protected until the plain segment is empty or the protected
/// one is over its share; a dropped name is known when it enters again.
#[test]
fn kept_order_protects_names_that_came_back() {
    let n = |i: u32| Name {
        path: 7,
        index: i,
        first: 0,
    };
    let mut k = KeptOrder::default();
    // 1 (hot, oldest), then 2 and 3 plain, then 4 hot: 10 bytes each.
    k.insert(1, n(1), 10, true);
    k.insert(2, n(2), 10, false);
    k.insert(3, n(3), 10, false);
    k.insert(4, n(4), 10, true);
    assert_eq!((k.len(), k.hot_bytes), (4, 20));
    // A wide cap (protected under 3/4 of it): the plain ones, oldest first.
    assert_eq!(k.pop(1000), Some(n(2)));
    assert_eq!(k.pop(1000), Some(n(3)));
    // The plain segment is empty: the protected one, oldest first.
    assert_eq!(k.pop(1000), Some(n(1)));
    assert_eq!(k.hot_bytes, 10);
    // Protected over its share of the cap goes before a plain name.
    k.insert(5, n(5), 10, false);
    k.insert(6, n(6), 30, true);
    assert_eq!(k.pop(40), Some(n(4)), "40 hot bytes of a 40 byte cap");
    assert_eq!(k.pop(40), Some(n(5)), "30 hot bytes: within 3/4 of 40");
    // In use again: out of its segment.
    k.remove(6, true);
    assert_eq!((k.len(), k.hot_bytes), (0, 0));
    assert_eq!(k.pop(0), None);
    // A dropped name that enters again has come back once more.
    assert_eq!(k.entered(n(9)), 0);
    k.dropped(n(9), 0);
    assert_eq!(k.entered(n(9)), 1);
    assert_eq!(k.entered(n(9)), 0, "known once");
    k.dropped(n(9), 4);
    assert_eq!(k.entered(n(9)), 5);
    // The memory of dropped names is bounded.
    for i in 0..(KEPT_GHOSTS as u32 + 10) {
        k.dropped(n(1000 + i), 0);
    }
    assert!(k.ghosts.len() <= KEPT_GHOSTS && k.ghost_fifo.len() <= KEPT_GHOSTS);
    assert_eq!(k.entered(n(1000)), 0, "the oldest was forgotten");
    assert_eq!(k.entered(n(1000 + KEPT_GHOSTS as u32)), 1);
}

#[test]
fn kept_cap_sheds_under_vram_pressure_and_recovers() {
    let max = 1536 << 20;
    let floor = 512 << 20;
    // 300 MiB pressure with 1340 MiB kept -> drops by 300 MiB to 1040 MiB.
    let c1 = next_kept_cap(max, max, 1340 << 20, 300 << 20);
    assert_eq!(c1, 1040 << 20);
    // 900 MiB pressure -> clamps at 512 MiB floor.
    let c2 = next_kept_cap(c1, max, 1040 << 20, 900 << 20);
    assert_eq!(c2, floor);
    // Pressure clears -> gently recovers +64 MiB per step up to max.
    let c3 = next_kept_cap(c2, max, 512 << 20, 0);
    assert_eq!(c3, (512 + 64) << 20);
    assert_eq!(next_kept_cap(max, max, max, 0), max);
}

// W4: after pressure the cap regrows to the held floor at most; a cap
// under it still recovers to it.
#[test]
fn kept_cap_regrows_only_to_the_held_floor_after_pressure() {
    let max: u64 = 1536 << 20;
    let ceiling = kept_ceiling_after_pressure(max);
    assert_eq!(ceiling, 1024 << 20);
    // A small cap is never raised by the ceiling.
    assert_eq!(kept_ceiling_after_pressure(512 << 20), 512 << 20);
    let grow_to = max.min(ceiling);
    let mut c: u64 = 768 << 20;
    for _ in 0..64 {
        c = next_kept_cap(c, grow_to, 0, 0);
    }
    assert_eq!(c, ceiling);
    // Without a pressure seen (ceiling u64::MAX) the full cap comes back.
    let mut c: u64 = 768 << 20;
    let ceiling_none = u64::MAX;
    for _ in 0..64 {
        c = next_kept_cap(c, max.min(ceiling_none), 0, 0);
    }
    assert_eq!(c, max);
}

// Wave 11B: the gentle trim steps 128 MiB a tick whatever the pressure,
// holds 768 MiB while the pressure is a blip and goes to 512 MiB only
// after it has held for the persist ticks; recovery is as before.
#[test]
fn kept_cap_gentle_trim_steps_and_holds_its_floor() {
    let max: u64 = 1536 << 20;
    // Run 2034's tick: ~917 MiB pressure, 1536 MiB kept: one step only.
    let c1 = next_kept_cap_gentle(max, max, max, 917 << 20, 1);
    assert_eq!(c1, (1536 - 128) << 20);
    // Kept under the cap: the step is from what is kept.
    assert_eq!(
        next_kept_cap_gentle(max, max, 1200 << 20, 917 << 20, 2),
        (1200 - 128) << 20
    );
    // A blip never goes under 768 MiB...
    let mut c = max;
    for tick in 1..KEPT_TRIM_PERSIST_TICKS {
        c = next_kept_cap_gentle(c, max, c, 917 << 20, tick);
    }
    assert!(c >= 768 << 20);
    assert_eq!(
        next_kept_cap_gentle(800 << 20, max, 800 << 20, 917 << 20, 1),
        768 << 20
    );
    // ...held pressure may reach 512 MiB, never less.
    assert_eq!(
        next_kept_cap_gentle(
            768 << 20,
            max,
            768 << 20,
            917 << 20,
            KEPT_TRIM_PERSIST_TICKS
        ),
        640 << 20
    );
    assert_eq!(
        next_kept_cap_gentle(
            600 << 20,
            max,
            600 << 20,
            917 << 20,
            KEPT_TRIM_PERSIST_TICKS + 3
        ),
        512 << 20
    );
    // No pressure: +64 MiB a tick, as before.
    assert_eq!(
        next_kept_cap_gentle(768 << 20, max, 0, 0, 0),
        (768 + 64) << 20
    );
    // A cap under the floor (a small VICTORY_VK_KEPT_MIPS_MB) is the floor.
    let small: u64 = 256 << 20;
    assert_eq!(
        next_kept_cap_gentle(small, small, small, 917 << 20, 1),
        small
    );
}

// Wave 27B: pressure that is not acute never takes the kept cap under
// 1 GiB (nor under the cap it found), however long it holds; acute
// pressure trims as the gentle trim does; no pressure recovers as before.
#[test]
fn w27b_non_acute_pressure_holds_the_kept_cap_at_its_floor() {
    let max: u64 = 1536 << 20;
    let held = W27B_HELD_FLOOR;
    // Runs 2110/2116: usage just over the high watermark for minutes,
    // eviction dry: hundreds of triggers in a row.
    let mut c = max;
    let mut held_count = 0;
    for tick in 1..400 {
        let (next, h) = next_kept_cap_w27b(c, max, c, 950 << 20, tick, false);
        held_count += u32::from(h);
        assert!(next >= held, "tick {tick}: {} MiB", next >> 20);
        assert!(next <= c, "a trim never raises the cap");
        c = next;
    }
    assert_eq!(c, held);
    assert!(held_count > 0);
    // Gentle steps above the floor are unchanged.
    assert_eq!(
        next_kept_cap_w27b(max, max, max, 917 << 20, 1, false),
        ((1536 - 128) << 20, false)
    );
    // A cap already under the floor (an acute trim before) stays put.
    assert_eq!(
        next_kept_cap_w27b(600 << 20, max, 600 << 20, 917 << 20, 9, false),
        (600 << 20, true)
    );
    // Acute pressure: the gentle trim, down to 512 MiB once held.
    let mut c = max;
    for tick in 1..40 {
        c = next_kept_cap_w27b(c, max, c, 950 << 20, tick, true).0;
    }
    assert_eq!(c, KEPT_TRIM_FLOOR_BYTES);
    // No pressure: +64 MiB a tick.
    assert_eq!(
        next_kept_cap_w27b(held, max, 0, 0, 0, false),
        (held + (64 << 20), false)
    );
    // A small VICTORY_VK_KEPT_MIPS_MB is its own floor.
    let small: u64 = 256 << 20;
    assert_eq!(
        next_kept_cap_w27b(small, small, small, 917 << 20, 50, false),
        (small, false)
    );
}

/// VRAM reclaim #2: under the peak nothing changes (W27B's floors hold);
/// at or over 100 % of the budget (98 % with the shrinks dry) the kept
/// cap goes down to 64 MiB, then to 0 while the card stays over; a peak
/// trim never raises the cap.
#[test]
fn vk_cpu_reclaim_peak_kept_trim_only_at_the_peak() {
    let max: u64 = 1536 << 20;
    let held = W27B_HELD_FLOOR;
    let p = 950u64 << 20;
    // Steady state under the peak: not the peak trim's.
    assert_eq!(next_kept_cap_peak(held, max, held, p, 960, false), None);
    assert_eq!(next_kept_cap_peak(held, max, held, p, 979, true), None);
    assert_eq!(next_kept_cap_peak(held, max, held, p, 985, false), None);
    // No pressure: never.
    assert_eq!(next_kept_cap_peak(held, max, held, 0, 1100, true), None);
    // 98 % with the shrinks dry: down to the 64 MiB floor, not 0.
    let mut c = held;
    for _ in 0..20 {
        let n = next_kept_cap_peak(c, max, c, p, 985, true).unwrap();
        assert!(n <= c);
        c = n;
    }
    assert_eq!(c, PEAK_FLOOR);
    // Over 100 %: from the held floor in large steps to 64 MiB...
    let mut c = held;
    let mut ticks = 0;
    while c > PEAK_FLOOR {
        c = next_kept_cap_peak(c, max, c, p, 1045, false).unwrap();
        ticks += 1;
    }
    assert_eq!(c, PEAK_FLOOR);
    assert!(ticks <= 2, "{ticks} ticks from 1 GiB");
    // ...then 0 if the card is still over.
    assert_eq!(next_kept_cap_peak(c, max, c, p, 1045, false), Some(0));
    assert_eq!(next_kept_cap_peak(0, max, 0, p, 1045, false), Some(0));
    // Back under 100 % with the shrinks dry: it stays where it is.
    assert_eq!(next_kept_cap_peak(0, max, 0, p, 985, true), Some(0));
    // The kept side holds less than the cap: the cap follows it down.
    assert_eq!(
        next_kept_cap_peak(held, max, 200 << 20, 64 << 20, 1010, false),
        Some(PEAK_FLOOR)
    );
    // A small VICTORY_VK_KEPT_MIPS_MB.
    let small: u64 = 32 << 20;
    assert_eq!(
        next_kept_cap_peak(small, small, small, p, 1010, false),
        Some(0)
    );
}

#[test]
fn a_change_completes_once_issued_and_landed_in_order() {
    let range = Range {
        kind: Kind::InPlace,
        texinfo: 1,
        class: 0,
        desc: [0; 14],
        first: 2,
        view_from: u32::MAX,
        size: 0x4000,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let h = hand_out(&range);
    assert!(is_handle(h));
    assert!(wants_reads(h));
    let at = read_into(h, 0x1000, 0x800) as usize;
    assert!(reads_pending(h));
    issued(h);
    assert!(reads_pending(h), "issued, its read still to land");
    landed(at, 0x400, true);
    assert!(reads_pending(h));
    landed(at + 0x400, 0x400, true);
    assert!(!reads_pending(h), "every byte landed");
    set_levels(h, 1);
    issued(h);
    assert!(!reads_pending(h));
    release(h);
    assert!(!reads_pending(h), "a released handle reads nothing");
    assert!(!is_loaded(h));
}

/// With the split, two completions may reach the records in the other
/// order than the index saw them: the change completes once both did,
/// with every byte counted.
#[test]
fn landings_applied_out_of_order_complete_the_change() {
    let range = Range {
        kind: Kind::InPlace,
        texinfo: 2,
        class: 0,
        desc: [0; 14],
        first: 1,
        view_from: u32::MAX,
        size: 0x4000,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let h = hand_out(&range);
    let a = read_into(h, 0, 0x1000) as usize;
    let b = read_into(h, 0x1000, 0x1000) as usize;
    assert_eq!(b, a + 0x1000, "one region for the change");
    issued(h);
    let (first, gone_first) = land(&mut lock_landings(), a, 0x1000, true);
    assert!(gone_first.is_none(), "a read still to land");
    let (second, gone_second) = land(&mut lock_landings(), b, 0x1000, true);
    assert!(gone_second.is_some(), "every read landed: out of the index");
    let (first, second) = (first.unwrap(), second.unwrap());
    assert_eq!(second.ranges.get(&0), Some(&0x2000));
    with_mips(|m| apply(m, second));
    assert!(reads_pending(h), "the first read is not counted yet");
    with_mips(|m| apply(m, first));
    assert!(!reads_pending(h));
    let (open, covered) = with_mips_ref(|m| {
        let Ok(r) = record_ref(m, h) else {
            panic!("the handle lives")
        };
        (
            r.changes.len(),
            r.changes.front().map(|c| covers(&c.landed, 0, 0x2000)),
        )
    });
    // No shape (an empty description): the complete change is dropped.
    assert_eq!((open, covered), (0, None));
    release(h);
}

// ---- `succeed`: a new handle shows the old one's image until its own --

/// A whole range of texinfo `texinfo` from level `first`; `width` tells
/// descriptions apart. No shape: the worker is driven by hand
/// ([`finish`]).
pub(super) fn mip_range(texinfo: usize, first: u32, width: u32) -> Range {
    let mut desc = [0u32; 14];
    desc[4] = width;
    Range {
        kind: Kind::Whole,
        texinfo,
        class: 0,
        desc,
        first,
        view_from: u32::MAX,
        size: 0x4000,
        cpu_read: false,
        shifted: false,
        content: None,
    }
}

static NEXT_IMAGE: AtomicU64 = AtomicU64::new(0x5ecc_0000);

/// A stand-in image (no card) of an 11-level texture holding the title
/// levels from `first` on, retired as a replaced image.
pub(super) fn fake_image(first: u32) -> Arc<TexImage> {
    let mut t = placeholder();
    t.image = <vk::Image as vk::Handle>::from_raw(NEXT_IMAGE.fetch_add(1, Relaxed));
    t.desc.mips = 11;
    t.first_level = first;
    let i = TexImage::new(t, super::super::global().dead.clone());
    i.replace_later();
    i
}

/// A change to the levels from `first` on that brings nothing.
pub(super) fn done(first: u32) -> Done {
    Done {
        id: 0,
        asked: Instant::now(),
        completed: Instant::now(),
        first,
        new: (first, first),
        region: None,
        upload: Vec::new(),
        missing: 0,
        found: None,
        name: None,
        tries: 0,
    }
}

/// The image the table's texture of `h` shows (no use counted).
fn shown_image(h: u64) -> Option<vk::Image> {
    super::super::global()
        .lookup(&TexKey::Handle(h))
        .map(|t| t.texture().image)
}

fn users(name: Name) -> Option<u32> {
    with_mips_ref(|m| m.store.by_name.get(&name).map(|s| s.users))
}

/// `h`'s shown image's first level, store name and whole flag.
fn shown_of(h: u64) -> Option<(u32, Option<Name>, bool)> {
    with_mips_ref(|m| {
        record_ref(m, h)
            .ok()
            .and_then(|r| r.shown.as_ref().map(|s| (s.first, s.name, s.whole)))
    })
}

/// `h` holds `image` under the store's `name` (as an image it entered).
fn hold_in_store(h: u64, name: Name, image: &Arc<TexImage>) {
    with_mips(|m| {
        assert!(m.store.enter(name, [0; 14], image, 4096));
        let Ok(r) = mip_record(m, h) else {
            panic!("the handle lives")
        };
        r.shown.as_mut().expect("an image").name = Some(name);
    });
}

/// The swap-in moved the texture from A to B: B shows A's image at once
/// (no null at a use), A's release leaves it, and B's own image is a
/// swap of the same texture, named by no store hold of B's.
#[test]
fn succeed_lends_the_old_image_until_the_new_one_shows() {
    let a = hand_out(&mip_range(0x5ecc_0001, 3, 0));
    let b = hand_out(&mip_range(0x5ecc_0001, 1, 0));
    let i1 = fake_image(3);
    finish(a, Some((i1.clone(), true)), done(3), None);
    assert_eq!(shown_image(a), Some(i1.image));
    assert_eq!(shown_image(b), None, "no image of its own yet");
    let name = Name {
        path: 0x5ecc_0001,
        index: 1,
        first: 3,
    };
    hold_in_store(a, name, &i1);
    let inherited = INHERITED.load(Relaxed);
    assert!(inherit_if(true, a, b));
    assert!(INHERITED.load(Relaxed) > inherited);
    let nulls = NULLS.load(Relaxed);
    let vk_b = texture(b).expect("B shows A's image");
    assert_eq!(NULLS.load(Relaxed), nulls, "a use of B is no null");
    assert_eq!(vk_b.texture().image, i1.image);
    assert_eq!(shown_of(b), Some((3, None, false)));
    assert_eq!(users(name), Some(1), "B takes no store hold");
    release(a);
    assert_eq!(shown_image(a), None);
    assert_eq!(shown_image(b), Some(i1.image), "A's release leaves B");
    assert_eq!(users(name), Some(0), "A's hold went, once");
    // B's own image: `finish`'s swap of the texture B has.
    let swaps = vk_b.swaps.load(Relaxed);
    let i2 = fake_image(1);
    finish(b, Some((i2.clone(), true)), done(1), None);
    let now = texture(b).expect("B shows");
    assert!(Arc::ptr_eq(&now, &vk_b), "the same texture, swapped");
    assert_eq!(now.texture().image, i2.image);
    assert_eq!(vk_b.swaps.load(Relaxed), swaps + 1);
    assert_eq!(shown_of(b).map(|s| (s.0, s.1)), Some((1, None)));
    assert_eq!(users(name), Some(0), "B's swap releases no hold");
    release(b);
    assert_eq!(shown_image(b), None);
    assert_eq!(users(name), Some(0));
}

/// B released before the worker shows its own image: its texture
/// leaves the table, no store hold moves, and the job's late end is
/// dropped; A still shows its image.
#[test]
fn a_new_handle_released_before_its_own_image_goes_cleanly() {
    let a = hand_out(&mip_range(0x5ecc_0002, 2, 0));
    let b = hand_out(&mip_range(0x5ecc_0002, 2, 0));
    let i1 = fake_image(2);
    finish(a, Some((i1.clone(), true)), done(2), None);
    let name = Name {
        path: 0x5ecc_0002,
        index: 1,
        first: 2,
    };
    hold_in_store(a, name, &i1);
    assert!(inherit_if(true, a, b));
    release(b);
    assert_eq!(shown_image(b), None);
    assert_eq!(users(name), Some(1), "B's release lets go of no hold");
    finish(b, Some((fake_image(2), true)), done(2), None);
    assert_eq!(shown_image(b), None, "the late job is dropped");
    assert_eq!(shown_image(a), Some(i1.image));
    assert_eq!(shown_of(a), Some((2, Some(name), true)));
    release(a);
    assert_eq!(users(name), Some(0));
}

/// B's change found in the store the very image B was lent: the
/// change's hold becomes B's (released once, at B's release).
#[test]
fn a_found_image_the_new_handle_was_lent_gives_it_the_hold() {
    let a = hand_out(&mip_range(0x5ecc_0003, 2, 0));
    let b = hand_out(&mip_range(0x5ecc_0003, 2, 0));
    let i1 = fake_image(2);
    finish(a, Some((i1.clone(), true)), done(2), None);
    let name = Name {
        path: 0x5ecc_0003,
        index: 1,
        first: 2,
    };
    hold_in_store(a, name, &i1);
    assert!(inherit_if(true, a, b));
    let found = with_mips(|m| m.store.find(name, &[0; 14], 0x5ecc_0003));
    assert!(found.as_ref().is_some_and(|f| Arc::ptr_eq(f, &i1)));
    assert_eq!(users(name), Some(2));
    let mut d = done(2);
    d.found = found;
    d.name = Some(name);
    finish(b, Some((i1.clone(), true)), d, None);
    assert_eq!(shown_of(b), Some((2, Some(name), true)));
    assert_eq!(users(name), Some(2), "the change's hold is B's now");
    release(b);
    assert_eq!(users(name), Some(1));
    release(a);
    assert_eq!(users(name), Some(0));
}

/// No image is lent where it must not be: the switch off, a handle to
/// itself or 0, an old handle with no image, another description or
/// texture, a loaded handle, or a new handle that shows its own.
#[test]
fn succeed_lends_nothing_where_it_must_not() {
    let ti = 0x5ecc_0004;
    let a = hand_out(&mip_range(ti, 2, 0));
    let empty = hand_out(&mip_range(ti, 2, 0));
    let b = hand_out(&mip_range(ti, 1, 0));
    assert!(!inherit_if(true, empty, b), "nothing to lend");
    finish(a, Some((fake_image(2), true)), done(2), None);
    assert!(!inherit_if(false, a, b), "VICTORY_VK_MIPS_SUCCEED=0");
    assert!(!inherit_if(true, a, a));
    assert!(!inherit_if(true, 0, b));
    assert!(!inherit_if(true, a, 0));
    assert_eq!(shown_image(b), None);
    let other_desc = hand_out(&mip_range(ti, 1, 64));
    let other_tex = hand_out(&mip_range(ti + 1, 1, 0));
    assert!(!inherit_if(true, a, other_desc));
    assert!(!inherit_if(true, a, other_tex));
    let loaded = hand_out(&mip_range(ti, 1, 0));
    let set_loaded = |on: bool| {
        with_mips(|m| {
            if let Ok(r) = record(m, loaded) {
                r.loaded = on.then(|| {
                    Box::new(Loading {
                        field: false,
                        told: false,
                        objects: 0,
                        memory: 0,
                        size: 0,
                        row_prefix: None,
                    })
                });
            }
        })
    };
    set_loaded(true);
    assert!(!inherit_if(true, a, loaded));
    assert!(!inherit_if(true, loaded, b));
    set_loaded(false);
    let i2 = fake_image(1);
    finish(b, Some((i2.clone(), true)), done(1), None);
    assert!(!inherit_if(true, a, b), "B shows its own image");
    assert_eq!(shown_image(b), Some(i2.image));
    for h in [empty, other_desc, other_tex, loaded] {
        assert_eq!(shown_image(h), None);
    }
    release(a);
    assert!(!inherit_if(true, a, empty), "a released old handle");
    for h in [empty, b, other_desc, other_tex, loaded] {
        release(h);
    }
}

/// B holds finer levels (from 0) than the lent image (from 3): its
/// views clamp to the levels the image holds; an unordered view of a
/// level it lacks is refused (a null), never another level's texels.
#[test]
fn a_finer_new_handle_sees_the_lent_images_levels_clamped() {
    let a = hand_out(&mip_range(0x5ecc_0005, 3, 0));
    let b = hand_out(&mip_range(0x5ecc_0005, 0, 0));
    finish(a, Some((fake_image(3), true)), done(3), None);
    assert!(inherit_if(true, a, b));
    let first = texture(b).expect("lent").texture().first_level;
    assert_eq!(first, 3);
    let look = crate::vkdesc::Look {
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        components: [vk::ComponentSwizzle::IDENTITY; 4],
        base_mip: 0,
        mips: 11,
        base_layer: 0,
        layers: 1,
        aspect: vk::ImageAspectFlags::COLOR,
        storage: false,
    };
    let at = |base_mip: u32, mips: u32, storage: bool| {
        crate::vkdesc::resident(
            crate::vkdesc::Look {
                base_mip,
                mips,
                storage,
                ..look
            },
            first,
        )
        .map(|l| (l.base_mip, l.mips))
    };
    // Every title level: the image's 8.
    assert_eq!(at(0, 11, false), Ok((0, 8)));
    // B's finest two only: the image's finest alone.
    assert_eq!(at(0, 2, false), Ok((0, 1)));
    assert_eq!(at(1, 3, false), Ok((0, 1)));
    // Levels the image holds: shifted down.
    assert_eq!(at(5, 3, false), Ok((2, 3)));
    assert!(at(1, 1, true).is_err());
    assert_eq!(at(4, 1, true), Ok((1, 1)));
    release(a);
    release(b);
}

/// W40-1 `VICTORY_VK_MIPS_POOL_FIT`: an exact miss takes the smallest
/// block of the next classes up to twice the size; never one larger,
/// never with the switch off. The block keeps its own class.
#[test]
fn pool_fit_takes_the_smallest_larger_block_up_to_twice() {
    let mut p = Pool::default();
    let c = class_size(1 << 20);
    let up1 = class_size(c + 1);
    let up2 = class_size(up1 + 1);
    let far = class_size(2 * c + 1);
    assert_eq!(p.give(0x10_0000, up2, u64::MAX, false), Given::Kept);
    assert_eq!(p.give(0x20_0000, up1, u64::MAX, false), Given::Kept);
    assert_eq!(p.give(0x30_0000, far, u64::MAX, false), Given::Kept);
    assert_eq!(p.take(c, false), None, "exact classes only when off");
    assert_eq!(
        p.take(c, true),
        Some((0x20_0000, up1, true)),
        "the smallest"
    );
    assert_eq!(p.take(c, true), Some((0x10_0000, up2, true)));
    assert_eq!(p.take(c, true), None, "past twice the size: a miss");
    assert_eq!(p.bytes, far as u64);
    // An exact block first, unfitted.
    p.give(0x40_0000, up1, u64::MAX, false);
    p.give(0x50_0000, c, u64::MAX, false);
    assert_eq!(p.take(c, true), Some((0x50_0000, c, false)));
    assert_eq!(p.bytes, (far + up1) as u64);
}

/// W40-1 `VICTORY_VK_MIPS_POOL_EVICT`: a full pool keeps the block given
/// and lets the oldest blocks of its fullest class go to the evicted
/// list (the worker's to free); with the switch off it refuses, as
/// before.
#[test]
fn pool_evict_keeps_the_new_block_and_queues_the_oldest() {
    let small = 64 << 10;
    let big = 1 << 20;
    let limit = (2 * big + 2 * small) as u64;
    let mut p = Pool::default();
    for at in [0x1, 0x2] {
        assert_eq!(p.give(at << 32, big, limit, true), Given::Kept);
    }
    for at in [0x3, 0x4] {
        assert_eq!(p.give(at << 32, small, limit, true), Given::Kept);
    }
    assert_eq!(p.bytes, limit);
    let mut off = Pool {
        free: p.free.clone(),
        bytes: p.bytes,
        ..Pool::default()
    };
    assert_eq!(off.give(0x9 << 32, small, limit, false), Given::Full);
    assert!(off.evicted.is_empty());
    // One small block more: the big class holds the most, its oldest goes.
    assert_eq!(p.give(0x5 << 32, small, limit, true), Given::Kept);
    assert_eq!(p.evicted, vec![(0x1 << 32, big)]);
    assert_eq!(p.bytes, (big + 3 * small) as u64);
    assert!(
        p.free[&small].contains(&(0x5 << 32)),
        "the new block is kept"
    );
    assert_eq!(p.take(big, false), Some((0x2 << 32, big, false)));
    // A block over the whole cap is refused.
    assert_eq!(p.give(0x6 << 32, 4 * big, limit, true), Given::Full);
    let freed = p.take_evicted();
    assert_eq!(freed, vec![(0x1 << 32, big)]);
    assert!(p.evicted.is_empty() && p.evicted_bytes == 0);
    // Past the evicted list's cap a give is refused again.
    p.evicted_bytes = EVICTED_MAX;
    p.bytes = limit;
    assert_eq!(p.give(0x7 << 32, small, limit, true), Given::Full);
}

/// H35a `VICTORY_VK_MIPS_POOL_PRESSURE`: under memory pressure the
/// limit is the pressure cap (never over the cap), with hysteresis, and
/// the trim lets the oldest blocks of the fullest classes go down to it.
#[test]
fn pool_pressure_limit_has_hysteresis_and_trims_to_it() {
    assert_eq!(pool_limit_of(1024 << 20, 256 << 20, false), 1024 << 20);
    assert_eq!(pool_limit_of(1024 << 20, 256 << 20, true), 256 << 20);
    assert_eq!(pool_limit_of(128 << 20, 256 << 20, true), 128 << 20);
    // On under the low mark, off only over the high one.
    for marks in [
        (PRESSURE_LOW_MB, PRESSURE_HIGH_MB),
        (EARLY_LOW_MB, EARLY_HIGH_MB),
    ] {
        let (low, high) = marks;
        assert!(!pressed_next(false, low, marks));
        assert!(pressed_next(false, low - 1, marks));
        assert!(pressed_next(true, low + 1, marks));
        assert!(pressed_next(true, high - 1, marks));
        assert!(!pressed_next(true, high, marks));
    }
    // W4: the early marks start the trims before the old ones would.
    assert!(pressed_next(false, 2500, (EARLY_LOW_MB, EARLY_HIGH_MB)));
    assert!(!pressed_next(
        false,
        2500,
        (PRESSURE_LOW_MB, PRESSURE_HIGH_MB)
    ));
    let (small, big) = (64usize << 10, 1usize << 20);
    let mut p = Pool::default();
    let cap = u64::MAX;
    for at in [0x1, 0x2, 0x3] {
        assert_eq!(p.give(at << 32, big, cap, true), Given::Kept);
    }
    for at in [0x4, 0x5] {
        assert_eq!(p.give(at << 32, small, cap, true), Given::Kept);
    }
    assert_eq!(p.trim_to(u64::MAX), 0, "under the limit: nothing goes");
    let limit = (big + 2 * small) as u64;
    assert_eq!(p.trim_to(limit), 2);
    assert_eq!(p.bytes, limit);
    assert_eq!(p.evicted, vec![(0x1 << 32, big), (0x2 << 32, big)]);
    assert_eq!(p.take(big, false), Some((0x3 << 32, big, false)));
    assert_eq!(p.trim_to(0), 2, "an empty limit lets everything go");
    assert_eq!(p.bytes, 0);
}

/// W40-1 `VICTORY_VK_MIPS_POOL_PREFILL`: the classes that missed are
/// made ahead, as often as they missed (at most four, less those held),
/// room made by evicting other classes, never the class itself.
#[test]
fn pool_prefill_plans_the_missed_classes_within_budget() {
    let small = 64 << 10;
    let mid = class_size(300 << 10);
    let big = 1 << 20;
    let mut p = Pool::default();
    for _ in 0..6 {
        p.note_miss(mid);
    }
    p.note_miss(small);
    p.give(0x1 << 32, small, u64::MAX, false);
    let plan = p.prefill_plan(u64::MAX);
    assert_eq!(
        plan,
        vec![mid, mid, mid, mid],
        "four of mid, none of small (held)"
    );
    assert!(p.missed.is_empty(), "the list empties");
    assert!(p.prefill_plan(u64::MAX).is_empty());
    // A full pool: room from the other classes' oldest blocks.
    let limit = (2 * big) as u64;
    let mut q = Pool::default();
    q.give(0x2 << 32, big, limit, false);
    q.give(0x3 << 32, big, limit, false);
    q.note_miss(mid);
    q.note_miss(mid);
    let plan = q.prefill_plan(limit);
    assert_eq!(plan, vec![mid, mid]);
    assert_eq!(q.evicted, vec![(0x2 << 32, big)]);
    assert!(q.bytes + 2 * mid as u64 <= limit);
    // No room but the missed class's own: nothing.
    let mut r = Pool::default();
    r.give(0x4 << 32, mid, mid as u64, false);
    r.note_miss(mid);
    r.note_miss(mid);
    assert!(r.prefill_plan(mid as u64).is_empty());
    assert!(r.evicted.is_empty());
    // At most MISSED_MAX classes are remembered.
    let mut s = Pool::default();
    for i in 0..(MISSED_MAX + 4) {
        s.note_miss((i + 1) << 16);
    }
    assert_eq!(s.missed.len(), MISSED_MAX);
}

/// W40-1: each refusal of a lend is counted by its reason, and the
/// successor link is made for the same description only; a release
/// finds a live successor with a texture as its heir.
#[test]
fn succeed_counts_refusals_and_links_the_successor() {
    let ti = 0x5ecc_0006;
    let count = |i: usize| INHERIT_NO[i].load(Relaxed);
    let a = hand_out(&mip_range(ti, 2, 0));
    let empty = hand_out(&mip_range(ti, 2, 0));
    let b = hand_out(&mip_range(ti, 1, 0));
    let other_desc = hand_out(&mip_range(ti, 1, 64));
    let other_tex = hand_out(&mip_range(ti + 1, 1, 0));
    let before = count(INHERIT_OLD_UNSHOWN);
    assert!(!succeed_with(true, true, empty, b));
    assert!(count(INHERIT_OLD_UNSHOWN) > before);
    finish(a, Some((fake_image(2), true)), done(2), None);
    let before = count(INHERIT_KEY_MISMATCH);
    assert!(!succeed_with(true, true, a, other_desc));
    assert!(count(INHERIT_KEY_MISMATCH) > before);
    let before = count(INHERIT_TEXINFO_MISMATCH);
    assert!(!succeed_with(true, true, a, other_tex));
    assert!(count(INHERIT_TEXINFO_MISMATCH) > before);
    let successor = |h: u64| with_mips_ref(|m| record_ref(m, h).map(|r| r.successor).ok());
    assert_eq!(successor(a), Some(0), "no link to another description");
    // The empty handle's link was made (same description), with no heir:
    // neither empty nor B has a texture.
    assert_eq!(successor(empty), Some(b));
    assert!(with_mips(|m| heir(m, empty)).is_none());
    assert!(succeed_with(true, true, a, b));
    assert_eq!(successor(a), Some(b));
    let heir_of_a = with_mips(|m| heir(m, a)).expect("B has a texture");
    assert_eq!(heir_of_a.0, b);
    assert_eq!(heir_of_a.1.texture().image, shown_image(b).unwrap());
    // B shows an image now: a second lend is refused as such.
    let c = hand_out(&mip_range(ti, 1, 0));
    finish(c, Some((fake_image(1), true)), done(1), None);
    let before = count(INHERIT_NEW_HAS_VK);
    assert!(!succeed_with(true, false, a, c));
    assert!(count(INHERIT_NEW_HAS_VK) > before);
    assert_eq!(successor(a), Some(b), "no link without the switch");
    // A released successor is no heir; a stale old handle is counted.
    release(b);
    assert!(with_mips(|m| heir(m, a)).is_none());
    release(a);
    let before = count(INHERIT_STALE);
    assert!(!succeed_with(true, true, a, c));
    assert!(count(INHERIT_STALE) > before);
    for h in [empty, other_desc, other_tex, c] {
        release(h);
    }
}

#[test]
fn hand_out_shows_store_found_image_immediately() {
    let ti = 0x5ecc_0099;
    let mut r = mip_range(ti, 2, 1024);
    // Valid 2D 1024x1024 11-mip RGBA8 console description so `shape_of` is `Some`.
    r.desc[0] = 3; // TEXTURE2D
    r.desc[4] = 1024;
    r.desc[6] = 1024;
    r.desc[7] = 1 | (11 << 16);
    r.desc[8] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    r.desc[9] = 1; // sample_count
    r.content = Some(Content {
        path: 0xbeef_1234,
        index: 7,
    });
    let a = hand_out(&r);
    let img = fake_image(2);
    let img_handle = img.image;
    let name = Name {
        path: 0xbeef_1234,
        index: 7,
        first: 2,
    };
    let mut d = done(2);
    d.new = (2, 11);
    d.name = Some(name);
    finish(a, Some((img, true)), d, None);
    release(a);

    // Now `name` lives in the kept store: a new handle for it must be
    // immediately visible to `texture(b)` without bumping `NULLS`, report
    // `wants_reads == false`, and queue no worker job on `issued`.
    let nulls_before = NULLS.load(Relaxed);
    let imm_before = FOUND_IMMEDIATE.load(Relaxed);
    let b = hand_out(&r);
    assert!(FOUND_IMMEDIATE.load(Relaxed) > imm_before);
    assert!(!wants_reads(b));
    let vk = texture(b).expect("store-found handle shown immediately");
    assert_eq!(vk.texture().image, img_handle);
    assert_eq!(NULLS.load(Relaxed), nulls_before, "no null lookup");
    issued(b);
    assert!(
        with_mips_ref(|m| record_ref(m, b).is_ok_and(|rec| rec.ready.is_empty())),
        "no redundant worker job queued"
    );
    release(b);
    // Hold count returned to 0 (image back in kept, not leaked).
    assert!(with_mips_ref(|m| m
        .store
        .by_name
        .get(&name)
        .is_some_and(|e| e.users == 0)));
}

#[test]
fn is_predecessor_tracks_one_and_two_hop_chains_past_old_release() {
    let ti = 0x5ecc_00aa;
    let a = hand_out(&mip_range(ti, 3, 0));
    let b = hand_out(&mip_range(ti, 2, 0));
    let c = hand_out(&mip_range(ti, 1, 0));
    finish(a, Some((fake_image(3), true)), done(3), None);
    assert!(succeed_with(true, true, a, b));
    assert!(is_predecessor(a, b));
    assert!(!is_predecessor(b, a));
    assert!(succeed_with(true, true, b, c));
    assert!(is_predecessor(b, c));
    assert!(is_predecessor(a, c), "2-hop predecessor chain");
    // Survives release of `a` (the common case when `vkdesc` syncs `b`/`c`).
    release(a);
    assert!(is_predecessor(a, b), "survives old handle release");
    assert!(is_predecessor(a, c), "2-hop survives oldest handle release");
    release(b);
    assert!(is_predecessor(b, c), "1-hop survives middle handle release");
    assert!(!is_predecessor(a, c), "2-hop stops once middle handle gone");
    release(c);
}

// ---- H34: the worker's order, prune and rounds (`prio`) ----------------

/// A record of texinfo `texinfo` asking for levels from `target`, with
/// no shape (a round takes its change and drops it: no card work), in a
/// [`Mips`] of the test's own.
fn local_record(texinfo: usize, target: u32) -> Record {
    Record {
        range: mip_range(texinfo, target, 0),
        key: [0; 14],
        shape: None,
        shown: None,
        vk: None,
        target,
        changes: VecDeque::new(),
        next_change: 0,
        ready: VecDeque::new(),
        busy: false,
        begun: false,
        cpu_image: None,
        loaded: None,
        successor: 0,
        predecessor: 0,
    }
}

#[test]
fn a_superseded_handles_queued_changes_are_all_dropped_or_none() {
    let mut m = Mips::default();
    let old = insert(&mut m, local_record(7, 3));
    let new = insert(&mut m, local_record(7, 1));
    record(&mut m, old).ok().unwrap().successor = new;
    let ready = |m: &mut Mips, firsts: &[u32]| {
        let r = record(m, old).ok().unwrap();
        r.ready = firsts.iter().map(|&f| done(f)).collect();
    };
    // The successor asks for levels 1.. : changes to 3 and 2 superseded.
    ready(&mut m, &[3, 2]);
    assert_eq!(prune_superseded(&mut m, old), 2);
    assert!(record_ref(&m, old).ok().unwrap().ready.is_empty());
    // One change finer than the successor's: all kept.
    ready(&mut m, &[2, 0]);
    assert_eq!(prune_superseded(&mut m, old), 0);
    assert_eq!(record_ref(&m, old).ok().unwrap().ready.len(), 2);
    // A busy handle's queue is not touched (its item is under way).
    ready(&mut m, &[3]);
    record(&mut m, old).ok().unwrap().busy = true;
    assert_eq!(prune_superseded(&mut m, old), 0);
    record(&mut m, old).ok().unwrap().busy = false;
    // The successor gone: nothing is superseded.
    let _ = free(&mut m, new);
    assert_eq!(prune_superseded(&mut m, old), 0);
    // No successor at all.
    let lone = insert(&mut m, local_record(8, 2));
    record(&mut m, lone).ok().unwrap().ready.push_back(done(2));
    assert_eq!(prune_superseded(&mut m, lone), 0);
}

/// [`local_record`] with a shape (a 1024x1024 11-level RGBA8 2D
/// texture): a round makes a job of its change.
fn shaped_record(texinfo: usize, target: u32) -> Record {
    let mut r = local_record(texinfo, target);
    let mut d = [0u32; 14];
    d[0] = 3; // TEXTURE2D
    d[4] = 1024;
    d[6] = 1024;
    d[7] = 1 | (11 << 16);
    d[8] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    d[9] = 1;
    r.key = desc_key(&d);
    r.shape = shape_of(&r.key, None).map(Arc::new);
    assert!(r.shape.is_some(), "a shape for the test description");
    r
}

/// The worker is woken for what is queued: not for a read that leaves its
/// change waiting for another, nor for a handle whose job is under way.
#[test]
fn a_landing_wakes_the_worker_only_when_it_queues_the_handle() {
    if !wake_trim() {
        return;
    }
    let mut m = Mips::default();
    let h = insert(&mut m, shaped_record(10, 2));
    let change = |id: u64, open: u32| Change {
        id,
        first: 2,
        new: (2, 11),
        region: None,
        open,
        failed: false,
        issued: true,
        name: None,
        found: None,
        landed: BTreeMap::new(),
        asked: Instant::now(),
    };
    let landed = |change: u64| Landed {
        handle: h,
        change,
        done: 1,
        failed: false,
        ranges: BTreeMap::new(),
    };
    record(&mut m, h).ok().unwrap().changes = [change(1, 2), change(2, 1)].into();
    assert!(!apply(&mut m, landed(1)), "a read of it still to land");
    assert!(!apply(&mut m, landed(2)), "behind one that is not complete");
    assert!(m.work.is_empty());
    assert!(apply(&mut m, landed(1)));
    assert_eq!(m.work, [h]);
    assert_eq!(record_ref(&m, h).ok().unwrap().ready.len(), 2);
    let r = record(&mut m, h).ok().unwrap();
    r.busy = true;
    r.changes = [change(3, 1)].into();
    assert!(!apply(&mut m, landed(3)), "`finish` queues it again");
    assert_eq!(m.work, [h]);
}

#[test]
fn a_round_drops_the_superseded_before_taking_them_only_with_prio() {
    let _figures = super::figures();
    for prio_on in [true, false] {
        let mut m = Mips::default();
        let old = insert(&mut m, shaped_record(9, 2));
        let new = insert(&mut m, shaped_record(9, 0));
        record(&mut m, old).ok().unwrap().successor = new;
        record(&mut m, old).ok().unwrap().ready.push_back(done(2));
        m.work.push_back(old);
        let jobs = take_round(&mut m, prio_on, None);
        assert!(m.work.is_empty());
        let r = record_ref(&m, old).ok().unwrap();
        assert!(r.ready.is_empty());
        if prio_on {
            assert!(jobs.is_empty(), "superseded: no image, no item");
            assert!(!r.busy);
        } else {
            assert_eq!(jobs.len(), 1, "H33: the round takes it");
            assert!(r.busy);
        }
    }
}

/// 130 handles queued, every one with a change: a round takes 128; the
/// two left are the FIFO's last without ranks, the two coldest with.
#[test]
fn an_over_full_round_leaves_the_coldest_queued_when_ranked() {
    let _figures = super::figures();
    let fill = |m: &mut Mips| -> Vec<u64> {
        (0..ROUND_CAP + 2)
            .map(|i| {
                let h = insert(m, local_record(0x100 + i, 1));
                record(m, h).ok().unwrap().ready.push_back(done(1));
                m.work.push_back(h);
                h
            })
            .collect()
    };
    // First come without ranks: the last two stay.
    let mut m = Mips::default();
    let hs = fill(&mut m);
    let _ = take_round(&mut m, true, None);
    assert_eq!(
        m.work.iter().copied().collect::<Vec<_>>(),
        vec![hs[ROUND_CAP], hs[ROUND_CAP + 1]]
    );
    // Ranked: the first two are cold (last used long ago), the rest on
    // screen; the first two stay, in their order.
    let mut m = Mips::default();
    let hs = fill(&mut m);
    let now = 1000;
    let at = Instant::now();
    let ranks: HashMap<u64, prio::Cand> = hs
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            (
                h,
                prio::Cand {
                    unshown: false,
                    last_use: Some(if i < 2 { 1 } else { now }),
                    completed: at,
                    cur_first: Some(3),
                    target_first: 1,
                },
            )
        })
        .collect();
    let _ = take_round(&mut m, true, Some(&(ranks, now)));
    assert_eq!(
        m.work.iter().copied().collect::<Vec<_>>(),
        vec![hs[0], hs[1]]
    );
    // Every handle taken lost its change (no shape); the two left keep
    // theirs.
    assert_eq!(record_ref(&m, hs[0]).ok().unwrap().ready.len(), 1);
    assert!(record_ref(&m, hs[2]).ok().unwrap().ready.is_empty());
}

#[test]
fn a_handle_queued_twice_gives_a_round_one_job() {
    let _figures = super::figures();
    for prio_on in [true, false] {
        let mut m = Mips::default();
        let h = insert(&mut m, shaped_record(0x300, 1));
        {
            let r = record(&mut m, h).ok().unwrap();
            r.ready.push_back(done(2));
            r.ready.push_back(done(1));
        }
        m.work.push_back(h);
        m.work.push_back(h);
        let jobs = take_round(&mut m, prio_on, None);
        assert_eq!(jobs.len(), 1, "one job a handle at a time");
        assert_eq!(jobs[0].done.first, 2, "its oldest change first");
        let r = record_ref(&m, h).ok().unwrap();
        assert!(r.busy);
        assert_eq!(r.ready.len(), 1, "its next change waits for `finish`");
        assert!(m.work.is_empty(), "`finish` queues it again");
    }
}

#[test]
fn clamped_first_drops_finest_mips_for_large_sampled_2d_only() {
    let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let mk = |w: u32, h: u32, mips: u32, usage: vk::ImageUsageFlags| tex::TextureDesc {
        dxgi: 98,
        image_type: vk::ImageType::TYPE_2D,
        extent: vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        },
        mips,
        layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        usage,
        source: None,
    };
    assert_eq!(clamped_first(&mk(4096, 4096, 13, sampled), 0, 0), 0);
    assert_eq!(clamped_first(&mk(4096, 4096, 13, sampled), 0, 1024), 2);
    assert_eq!(clamped_first(&mk(2048, 2048, 12, sampled), 0, 1024), 1);
    assert_eq!(clamped_first(&mk(2048, 1024, 12, sampled), 0, 1024), 1);
    assert_eq!(clamped_first(&mk(1024, 1024, 11, sampled), 0, 1024), 0);
    assert_eq!(clamped_first(&mk(2048, 2048, 12, sampled), 3, 1024), 3);
    // Never clamps render targets, UAVs, or flat (<4 mip) UI textures.
    assert_eq!(
        clamped_first(
            &mk(2048, 2048, 12, sampled | vk::ImageUsageFlags::STORAGE),
            0,
            1024
        ),
        0
    );
    assert_eq!(clamped_first(&mk(2048, 2048, 1, sampled), 0, 1024), 0);
    // BC textures with 2 mips clamp, while uncompressed 2-mip textures do not.
    assert_eq!(clamped_first(&mk(2048, 2048, 2, sampled), 0, 1024), 1);
    let mut rgba = mk(2048, 2048, 2, sampled);
    rgba.dxgi = 28;
    assert_eq!(clamped_first(&rgba, 0, 1024), 0);
}

#[test]
fn loaded_mips_default_unclamped_even_on_tight_vram() {
    // Streamed mips default to 512 on tight VRAM and 0 (unclamped) on 16 GB+.
    assert_eq!(mips_max_dim_from(None, true), 512);
    assert_eq!(mips_max_dim_from(None, false), 0);
    assert_eq!(mips_max_dim_from(Some("1024"), true), 1024);
    assert_eq!(mips_max_dim_from(Some("0"), true), 0);
    // Whole-loaded textures (loading screens) stay unclamped by default so
    // tight-VRAM / Series S GPUs keep sharp loading artwork; explicit env
    // overrides still apply.
    assert_eq!(loaded_mips_max_dim_from(None), 0);
    assert_eq!(loaded_mips_max_dim_from(Some("")), 0);
    assert_eq!(loaded_mips_max_dim_from(Some("bad")), 0);
    assert_eq!(loaded_mips_max_dim_from(Some("0")), 0);
    assert_eq!(loaded_mips_max_dim_from(Some(" 1024 ")), 1024);

    let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let loading_screen = tex::TextureDesc {
        dxgi: 98,
        image_type: vk::ImageType::TYPE_2D,
        extent: vk::Extent3D {
            width: 3840,
            height: 2160,
            depth: 1,
        },
        mips: 12,
        layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: sampled,
        source: None,
    };
    assert_eq!(
        clamped_first(&loading_screen, 0, loaded_mips_max_dim_from(None)),
        0
    );
    assert_eq!(
        clamped_first(&loading_screen, 0, loaded_mips_max_dim_from(Some("512"))),
        3
    );
}

/// xorshift64*: the random tests' numbers, the same in every run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) % n
    }
}

/// A loaded handle with its texture in the table, as [`hand_out_loaded`]
/// leaves it when there is a card to make the image.
fn loaded_handle(texinfo: usize) -> u64 {
    let image = fake_image(0);
    let loading = Loading {
        field: false,
        told: false,
        objects: 0,
        memory: 0,
        size: 0,
        row_prefix: None,
    };
    let rec = Record {
        loaded: Some(Box::new(loading)),
        ..local_record(texinfo, 0)
    };
    with_mips(|m| {
        let h = insert(m, rec);
        let vk = handle_texture(TexKey::Handle(h), image);
        super::super::global().handle_insert(TexKey::Handle(h), &vk);
        let Ok(r) = record(m, h) else {
            panic!("the handle lives")
        };
        r.vk = Some(vk);
        h
    })
}

/// A loaded handle lives while the title's memory field or a resource object
/// names it, and at least until the title said once what the field names;
/// then it goes, with its texture, at the call that took the last name away.
/// Gone handles (their index may serve again) and mip handles name no object.
#[test]
fn a_loaded_handle_goes_with_its_last_name() {
    #[derive(Clone, Copy, Debug)]
    struct Names {
        field: bool,
        told: bool,
        objects: u32,
        live: bool,
    }
    let mut rng = Rng(0x10ad_10ad_10ad_10ad);
    let mip = hand_out(&mip_range(0x10ad_0000, 0, 0));
    let mut all: Vec<(u64, Names)> = Vec::new();
    let (mut by_object, mut by_field) = (0, 0);
    for step in 0..1500 {
        if all.iter().filter(|h| h.1.live).count() < 4 {
            let fresh = Names {
                field: false,
                told: false,
                objects: 0,
                live: true,
            };
            all.push((loaded_handle(0x10ad_0001 + step), fresh));
        }
        // Any that lives, or one of the last few that went.
        let gone = all.iter().filter(|h| !h.1.live).count();
        if gone > 3 {
            let oldest = all.iter().position(|h| !h.1.live).unwrap();
            all.remove(oldest);
        }
        let at = rng.below(all.len() as u64) as usize;
        let (h, n) = &mut all[at];
        let h = *h;
        match rng.below(8) {
            0 | 1 => {
                let loaded = matches!(object_asked(h, &[0; 14]), AtHandle::Loaded);
                assert_eq!(loaded, n.live, "step {step}");
                n.objects += u32::from(n.live);
            }
            2..=4 => {
                // Also one too many: the count stays at 0.
                object_gone(h);
                n.objects = n.objects.saturating_sub(1);
                if n.live && n.told && !n.field && n.objects == 0 {
                    n.live = false;
                    by_object += 1;
                }
            }
            5 => {
                field_names(h, true);
                (n.field, n.told) = (true, true);
            }
            _ => {
                field_names(h, false);
                (n.field, n.told) = (false, true);
                if n.live && n.objects == 0 {
                    n.live = false;
                    by_field += 1;
                }
            }
        }
        assert!(matches!(object_asked(mip, &[0; 14]), AtHandle::Mip));
        object_gone(mip);
        for &(h, n) in &all {
            assert_eq!(is_loaded(h), n.live, "step {step}: {n:?}");
            let listed = super::super::global().lookup(&TexKey::Handle(h)).is_some();
            assert_eq!(listed, n.live, "step {step}: {n:?}, its texture");
        }
    }
    assert!(by_object > 20 && by_field > 20, "{by_object}, {by_field}");
    assert!(
        with_mips_ref(|m| record_ref(m, mip).is_ok()),
        "an object gone releases no mip handle"
    );
    release(mip);
    for (h, n) in all.iter().filter(|h| h.1.live) {
        field_names(*h, false);
        for _ in 0..n.objects {
            object_gone(*h);
        }
        assert!(!is_loaded(*h));
    }
}

/// A handle's texture is in the table, the fast mirror and the id lookup, or
/// in none of them, and what waited for it goes with it.
#[test]
fn a_handles_texture_is_in_every_lookup_or_in_none() {
    let t = super::super::Textures::new();
    let mut rng = Rng(0x4a4d_1e5a);
    let mut model: BTreeMap<u64, Arc<VkTexture>> = BTreeMap::new();
    let key = |n: u64| TexKey::Handle(handle_of(n as u32, 1));
    for step in 0..2000 {
        let n = rng.below(24);
        if let Some(vk) = model.remove(&n) {
            let gone = t.handle_remove(key(n)).expect("its texture");
            assert!(Arc::ptr_eq(&gone, &vk));
            assert!(t.by_id(vk.texture_id()).is_none(), "step {step}");
            assert!(t.handle_remove(key(n)).is_none(), "once");
        } else {
            let vk = handle_texture(key(n), fake_image(0));
            t.handle_insert(key(n), &vk);
            let mut table = super::super::lock(&t.table);
            table.pending.entry(vk.texture_id()).or_default().insert(0);
            drop(table);
            model.insert(n, vk);
        }
        for n in 0..24 {
            let found = t.lookup(&key(n));
            assert_eq!(found.is_some(), model.contains_key(&n), "step {step}");
            if let Some(vk) = model.get(&n) {
                assert!(Arc::ptr_eq(&found.unwrap(), vk));
                assert!(Arc::ptr_eq(&t.by_id(vk.texture_id()).unwrap(), vk));
            }
        }
        let table = super::super::lock(&t.table);
        let (slots, ids) = (table.slots.len(), t.ids.entries().len());
        let n = model.len();
        assert_eq!((slots, ids, table.pending.len()), (n, n, n), "step {step}");
    }
}

/// `VICTORY_VK_TEX_LAYOUT_MEMO`: the shared shape of a description is the one
/// worked out for it alone, field for field, for every kind, size, format,
/// swizzle mode and first level tried, on several threads at once; a second
/// ask gives the same one.
#[test]
fn a_shared_shape_is_the_one_worked_out_alone() {
    let same = |a: &Shape, b: &Shape| {
        assert_eq!(format!("{:?}", a.td), format!("{:?}", b.td));
        assert_eq!(format!("{:?}", a.layout), format!("{:?}", b.layout));
        assert_eq!(format!("{:?}", a.shifted), format!("{:?}", b.shifted));
    };
    // (Before the many below fill the memo.) Asked again: the same one, and
    // never another description's or level's.
    let mut k = [0u32; 14];
    (k[0], k[4], k[6], k[7], k[8], k[9], k[11]) = (3, 2048, 1036, 6 | 9 << 16, 98, 1, 0x109);
    let a = shared_shape(&k, Some(2)).expect("a shape");
    if crate::resource::layout_memo_on() {
        assert!(Arc::ptr_eq(&a, &shared_shape(&k, Some(2)).unwrap()));
    }
    assert!(!Arc::ptr_eq(&a, &shared_shape(&k, Some(1)).unwrap()));
    assert!(!Arc::ptr_eq(&a, &shared_shape(&k, None).unwrap()));
    let mut keys = Vec::new();
    for (kind, slices) in [(2u32, 1u32), (3, 1), (3, 6), (3, 5), (4, 8)] {
        for (w, h) in [(4u32, 4u32), (64, 64), (200, 120), (512, 256), (1, 1)] {
            for mips in [0u32, 1, 3, 7] {
                for format in [28u32, 71, 98, 10, 61, 0] {
                    for layout in [0u32, 1, 0x105, 0x109, 0x11b] {
                        for flags in [0u32, 1, 2] {
                            let mut k = [0u32; 14];
                            (k[0], k[4], k[6]) = (kind, w, if kind == 2 { 1 } else { h });
                            (k[7], k[8], k[9]) = (slices | mips << 16, format, 1);
                            (k[11], k[12]) = (layout, flags);
                            keys.push(k);
                        }
                    }
                }
            }
        }
    }
    std::thread::scope(|s| {
        for t in 0..4 {
            let keys = &keys;
            s.spawn(move || {
                let mut found = 0;
                for (i, k) in keys.iter().enumerate().skip(t % 2) {
                    let from = [None, Some(0), Some(1), Some(2)][i % 4];
                    let (alone, shared) = (shape_of(k, from), shared_shape(k, from));
                    assert_eq!(alone.is_some(), shared.is_some(), "{k:x?} from {from:?}");
                    if let (Some(a), Some(b)) = (alone, shared) {
                        same(&a, &b);
                        found += 1;
                    }
                }
                assert!(found > 500, "{found} shapes");
            });
        }
    });
}

#[test]
fn mips_gpu_detile_line_reports_counters_and_fallback() {
    let m = Memory::new(8192).expect("fallback os_alloc when no card attached");
    assert_eq!(m.bda, 0);
    assert!(m.slab.is_none());
    let line = mips_gpu_detile_line();
    assert!(line.contains("mips_gpu_detile="), "{line}");
    assert!(line.contains("gpu_subs="), "{line}");
    assert!(line.contains("cpu_fb="), "{line}");
}
