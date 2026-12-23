use super::*;

/// B1 (Neon 12-03): a heap range the vk sync could not read (its dirty
/// bits already taken) comes back at that heap's next sync, once, and
/// not at another heap's. The old code dropped it.
#[cfg(windows)]
#[test]
fn vk_cpu_a_heap_range_a_sync_could_not_read_comes_back_next_time() {
    let (a, b) = (0xA11C_0000_usize, 0xB11C_0000_usize);
    keep_for_retry(a, 0x1000, 0x1100);
    keep_for_retry(b, 0x2000, 0x2040);
    keep_for_retry(a, 0x3000, 0x3020);
    assert_eq!(heap_retries(a), [(0x1000, 0x1100), (0x3000, 0x3020)]);
    assert!(heap_retries(a).is_empty(), "once");
    assert_eq!(heap_retries(b), [(0x2000, 0x2040)]);
    assert!(heap_read_counts()[2] >= 3, "kept ones are counted");
}

/// H18b-A: a placed buffer view's words name its resource's address
/// (any shape number); a placed texture, a constant view, an entry or
/// words not ours name none.
#[test]
fn vk_cpu_h18b_placed_buffer_address_is_read_from_the_words() {
    for (shape, address) in [
        (0u32, 0x1000u64),
        (7, 0x12_3456_0000),
        (1 << 20, 0xff_ffff_f000),
    ] {
        let [i, generation] = placed_words(shape, address, false);
        assert_eq!(
            placed_buffer_address([VIEW_TAG, i, generation]),
            Some(address),
            "shape {shape}"
        );
        let [i, generation] = placed_words(shape, address, true);
        assert_eq!(
            placed_buffer_address([VIEW_TAG, i, generation]),
            None,
            "a texture"
        );
        assert!(is_placed_texture([VIEW_TAG, i, generation]));
    }
    let [i, generation] = constant_words(0x1000, 256).unwrap();
    assert_eq!(placed_buffer_address([VIEW_TAG, i, generation]), None);
    assert_eq!(placed_buffer_address([VIEW_TAG, 5, 3]), None, "an entry");
    let [i, generation] = placed_words(3, 0x1000, false);
    assert_eq!(placed_buffer_address([0, i, generation]), None, "not ours");
}

/// `VICTORY_AGAIN_RECORDS`: a constant view decoded from record words
/// is the one [`view`] finds at a slot holding them; other words hold
/// none.
#[test]
fn constants_in_record_words_are_what_view_finds() {
    for (address, size) in [
        (0x1000u64, 256u32),
        (0x7fff_0000_0040, 16_384),
        (0x2_0000_0100, 64),
    ] {
        let [i, generation] = constant_words(address, size).expect("encodable");
        let words = [VIEW_TAG, i, generation];
        let found = view(std::ptr::from_ref(&words) as u64);
        assert!(matches!(found, Some(View::Constant(a, s)) if a == address && s == size));
        assert!(
            matches!(constant_in(words), Some(View::Constant(a, s)) if a == address && s == size)
        );
    }
    assert!(constant_in([0, 1, 1]).is_none());
    assert!(constant_in([VIEW_TAG, 5, 3]).is_none());
}

/// `crate::replay_cache` keeps a looked-up view while its record words
/// still name it: an entry's words stop doing so when its resource is
/// released (the entry freed, its generation moved on), and a reused
/// entry's new words are not the old ones; words holding the view whole
/// always do.
#[test]
fn record_words_stop_naming_a_released_entry() {
    let resource = 0x5eed_0000_usize;
    let [i, generation] = views_write().entry(View::Shader(resource, None));
    let words = [VIEW_TAG, i, generation];
    assert!(record_still_names(words));
    forget(resource);
    assert!(!record_still_names(words));
    // The entry given out again holds another generation.
    let [j, again] = views_write().entry(View::Shader(resource + 1, None));
    if j == i {
        assert_ne!(again, generation);
    }
    assert!(!record_still_names(words));
    assert!(record_still_names([VIEW_TAG, j, again]));
    forget(resource + 1);
    // Not ours: never.
    assert!(!record_still_names([0, i, generation]));
}

/// Two placed views alike but for the words their kind does not use
/// (the padding after the component mapping, the union's unused tail)
/// are one record; a used word still tells them apart.
#[test]
fn placed_views_ignore_unused_view_words() {
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let null = std::ptr::null();
    let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
    // A structured buffer view: words 4-5 first element, 6 count, 7
    // stride, 8 flags; 3 and 9 are not used.
    let srv = [
        0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0,
    ];
    // An unordered buffer view: words 2-3 first element, 4 count, 5
    // stride, 6-7 counter offset, 8 flags; 9 is not used.
    let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
    for (unordered, create, desc, unused, used) in [
        (
            false,
            create_placed_srv as extern "system" fn(_, _, _, _),
            srv,
            [3usize, 9],
            6usize,
        ),
        (true, create_placed_uav, uav, [9, 9], 4),
    ] {
        create(null, &resource, &desc, handle);
        let first = slot;
        assert_eq!(view(handle), Some(View::Placed(unordered, resource, desc)));
        let mut noisy = desc;
        for w in unused {
            noisy[w] = 0xdead_beef;
        }
        create(null, &resource, &noisy, handle);
        assert_eq!(slot, first, "unused words left out");
        let mut other = desc;
        other[used] += 1;
        create(null, &resource, &other, handle);
        assert_ne!(slot, first, "a used word counts");
    }
    // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
    let mut tex = [
        28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0,
    ];
    create_placed_srv(null, &resource, &tex, handle);
    tex[3] = 0;
    (tex[8], tex[9]) = (0, 0);
    assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
}

/// The same of views of a resource object: a description that differs in
/// unused words only is the entry made before (each was a new one, kept
/// until the resource went).
#[test]
fn views_of_a_resource_ignore_unused_view_words() {
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let null: This = std::ptr::null();
    let (texture, counter) = (0x7e57_4000_0000usize as This, 0x7e57_4100_0000usize as This);
    // A 2D view uses words 4-7 of a shader view, 2-3 of an unordered one.
    let srv = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
    let uav = [28, 4, 1, 0, 0, 0, 0, 0, 0, 0];
    let shader = View::Shader(texture as usize, Some(srv));
    let unordered = View::Unordered(texture as usize, counter as usize, Some(uav));
    for noise in [0, 1, 0xdead_beef] {
        let (mut s, mut u) = (srv, uav);
        for w in [3, 8, 9] {
            s[w] = noise;
        }
        u[4..].fill(noise);
        create_srv(null, texture, &s, handle);
        let first = slot;
        assert_eq!(view(handle), Some(shader.clone()));
        create_uav(null, texture, counter, &u, handle);
        assert_eq!(view(handle), Some(unordered.clone()));
        create_srv(null, texture, &srv, handle);
        assert_eq!(slot, first);
    }
    assert_eq!(views_read().by_resource[&(texture as usize)].len(), 2);
    // A used word still counts, and no description is one of its own.
    let mut other = srv;
    other[5] = 2;
    create_srv(null, texture, &other, handle);
    create_srv(null, texture, std::ptr::null(), handle);
    assert_eq!(view(handle), Some(View::Shader(texture as usize, None)));
    assert_eq!(views_read().by_resource[&(texture as usize)].len(), 4);
    forget(texture as usize);
    forget(counter as usize);
}
use crate::object::{S_OK, slot};

/// What newer titles pass; tests use it throughout, so that reading the
/// placement stays inside the value.
#[repr(C)]
struct Extended(HeapDesc, Placement);

fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
    let extended = Extended(desc, placement);
    create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
}

#[cfg(windows)]
#[test]
fn raw_heap_sync_stops_before_dynamic_host_slots() {
    let start = 0x1000usize;
    let step = 32;
    let capped = 5;
    assert_eq!(
        changed_slots(
            start + 3 * step + 4,
            start + 4 * step + 8,
            start,
            step as u64,
            capped
        ),
        3..5
    );
    assert_eq!(
        changed_slots(
            start + 6 * step,
            start + 9 * step,
            start,
            step as u64,
            capped
        ),
        5..5
    );
}

#[test]
fn heaps_hold_count_descriptors_from_their_start() {
    let null = std::ptr::null();
    let desc = HeapDesc {
        kind: 0,
        count: 1000,
        flags: 1,
        nodes: 0,
    };
    let none = Placement {
        address: 0,
        size: 0,
    };
    let mut h = null;
    assert_eq!(create(desc, none, &mut h), S_OK);
    let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
    assert_eq!(cpu % 64, 0);
    assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
    assert_eq!(increment_size(null, 0), 32);
    // SAFETY: the heap holds 1000 descriptors of 32 bytes.
    unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
    assert_eq!(increment_size(null, 9), 0);
    let bad = HeapDesc { kind: 9, ..desc };
    assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
}

/// Constant buffer views are named whole in their records: any address
/// a program can have, any size below 16 KiB, multiples of 256 bytes
/// up to 4 MiB; what does not fit says so.
#[test]
fn constant_views_fit_their_records() {
    let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
    for address in [
        0u64,
        0x100,
        0x2602_0000,
        0xd_6b60_0000,
        0x7ffd_a34f_0000,
        top,
    ] {
        for size in [
            0u32,
            1,
            255,
            256,
            4000,
            (1 << 14) - 1,
            1 << 14,
            65536,
            (1 << 22) - 256,
        ] {
            let [i, generation] = constant_words(address, size).expect("fits");
            assert_eq!(generation >> KIND_SHIFT, CONSTANT);
            assert_eq!(
                view_at(i, generation),
                Some(View::Constant(address, size)),
                "{address:#x} {size}"
            );
        }
    }
    assert_eq!(
        constant_words(top + 1, 256),
        None,
        "an address past 47 bits"
    );
    assert_eq!(
        constant_words(0x1000, (1 << 14) + 1),
        None,
        "16 KiB or more, no multiple of 256"
    );
    assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
    // Different views never share their words.
    assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
    assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
    assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
}

/// The leak of run 65: a title that writes constant buffer views and
/// views of placed memory at ever new addresses adds nothing to the
/// table; one shape stands for all the placed views alike.
#[test]
fn views_at_new_addresses_add_no_entries() {
    if !inline() {
        return;
    }
    let null = std::ptr::null();
    let slots = [0u64; 4];
    let at = slots.as_ptr() as u64;
    // A resource description and a view no other test uses.
    // (Padding words 1 and 13 zero, as placed views record them.)
    let resource: [u32; 14] = std::array::from_fn(|k| {
        if k == 1 || k == 13 {
            0
        } else {
            0x5ee0_0000 + k as u32
        }
    });
    let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
    let mine = |v: &View| match v {
        View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
        View::Placed(_, r, _) => *r == resource,
        _ => false,
    };
    let entries = || {
        VIEWS
            .read()
            .unwrap()
            .list
            .iter()
            .filter(|(v, _)| mine(v))
            .count()
    };
    let shapes = || {
        VIEWS
            .read()
            .unwrap()
            .shapes
            .iter()
            .filter(|s| s.1 == resource)
            .count()
    };
    for n in 0..20_000u64 {
        let address = 0x6_0000_0000 + n * 0x100;
        create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
        assert_eq!(view(at), Some(View::Constant(address, 512)));
        let placed = 0xd_4940_0000 + n * 0x1_0000;
        (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
    }
    assert_eq!(entries(), 0, "no table entries");
    assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
    // The same shape, unordered: another shape.
    create_placed_uav(null, &resource, &desc, at);
    assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
    assert_eq!(shapes(), 2);
    // Placed memory past 1 TiB (not title memory) is a table entry.
    (desc[10], desc[11]) = (0, 0x100);
    create_placed_srv(null, &resource, &desc, at);
    assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
    assert_eq!(entries(), 1);
    // A record's words are the same for the same view (the host knows
    // a slot's view by them), and differ with the address.
    // SAFETY: both handles are slots of 32 bytes above.
    let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
    let other = [0u64; 4];
    create_cbv(null, &[0x40, 6, 512, 0], at);
    create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
    assert_eq!(words(at), words(other.as_ptr() as u64));
    create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
    assert_ne!(words(at), words(other.as_ptr() as u64));
}

/// Lookups without the lock (`VICTORY_VIEWS_QUICK`, called directly
/// here) by a thread that looked the views up before find a slot's new
/// view once the title rewrites it, and none for a released resource's,
/// also when its entry holds another view since; `LIVE` answers as the
/// table does.
#[test]
fn quick_lookups_see_views_rewritten_and_released() {
    quick_lookups_by(entry_quick, 0x7788_0000);
}

/// The same with the tags apart from the views (`VICTORY_VIEW_TAGS`).
#[test]
fn tagged_lookups_see_views_rewritten_and_released() {
    quick_lookups_by(entry_tagged, 0x7798_0000);
}

fn quick_lookups_by(find: fn(u32, u32) -> Option<View>, base: usize) {
    let null = std::ptr::null();
    let slots = [0u64; 3 * 4];
    let a = slots.as_ptr() as u64;
    let (b, c) = (a + 32, a + 64);
    let (first, second, third) = (base, base + 0x1_0000, base + 0x2_0000);
    // SAFETY: slots of `slots`.
    let words = |at: u64| unsafe { *(at as *const [u32; 3]) };
    let (ask, asked) = std::sync::mpsc::channel::<[u32; 3]>();
    let (answer, answers) = std::sync::mpsc::channel::<(Option<View>, bool)>();
    std::thread::scope(|s| {
        s.spawn(move || {
            for [_, i, generation] in asked {
                let alive = live(i).map(|l| l == generation);
                let locked = view_at_locked(i, generation).is_some();
                assert_eq!(alive, Some(locked), "LIVE as the table");
                answer.send((find(i, generation), locked)).unwrap();
            }
        });
        let look = |at: u64| {
            ask.send(words(at)).unwrap();
            answers.recv().unwrap().0
        };
        create_srv(null, first as This, std::ptr::null(), a);
        assert_eq!(look(a), Some(View::Shader(first, None)));
        assert_eq!(look(a), Some(View::Shader(first, None)), "again, kept");
        create_srv(null, second as This, std::ptr::null(), a);
        assert_eq!(look(a), Some(View::Shader(second, None)), "rewritten");
        create_srv(null, first as This, std::ptr::null(), b);
        assert_eq!(look(b), Some(View::Shader(first, None)));
        let old = words(b);
        forget(first);
        assert_eq!(look(b), None, "released");
        create_srv(null, third as This, std::ptr::null(), c);
        assert_eq!(look(c), Some(View::Shader(third, None)));
        // The old record, whether or not its entry holds the new view.
        ask.send(old).unwrap();
        assert_eq!(
            answers.recv().unwrap(),
            (None, false),
            "released, its entry reused or free"
        );
        drop(ask);
    });
    forget(second);
    forget(third);
}

/// A view of placed memory found without the lock (its shape kept by the
/// thread) is the one found under it.
#[test]
fn quick_placed_views_are_the_same() {
    let null = std::ptr::null();
    let slots = [0u64; 4];
    let at = slots.as_ptr() as u64;
    let mut desc = [0u32; 16];
    desc[0] = 41; // a format
    desc[10] = 0x5000; // the address
    // (Padding words 1 and 13 zero, as placed views record them.)
    let mut resource = [0x51u32; 14];
    (resource[1], resource[13]) = (0, 0);
    create_placed_srv(null, &resource, &desc, at);
    // SAFETY: a slot of `slots`.
    let [_, i, generation] = unsafe { *(at as *const [u32; 3]) };
    if !matches!(generation >> KIND_SHIFT, PLACED | PLACED_TEX) {
        return; // `VICTORY_VIEW_INLINE=0`: an entry
    }
    let locked = views_read().placed_of(i, generation);
    for find in [placed_quick as fn(u32, u32) -> Option<View>, placed_tagged] {
        assert_eq!(find(i, generation), locked);
        assert_eq!(find(i, generation), locked, "from the thread's shapes");
    }
    assert_eq!(locked, Some(View::Placed(false, resource, desc)));
}

/// vk-desc-sync-opt: every numbered shape is in the shared table, the
/// same as under the lock, from any thread, and a placed view found
/// through it is the one found under the lock (two shapes, several
/// addresses each).
#[test]
fn shared_shapes_are_the_locked_ones() {
    let null = std::ptr::null();
    let slots = [0u64; 4 * 4];
    let base = slots.as_ptr() as u64;
    let mut resource = [0x63u32; 14];
    (resource[1], resource[13]) = (0, 0);
    let mut records = Vec::new();
    for (n, format) in [(0u64, 29u32), (1, 2), (2, 29), (3, 2)] {
        let mut desc = [0u32; 16];
        desc[0] = format;
        desc[10] = 0x9000 + n as u32 * 0x100; // the address
        let at = base + n * 32;
        create_placed_srv(null, &resource, &desc, at);
        // SAFETY: a slot of `slots`.
        let words = unsafe { *(at as *const [u32; 3]) };
        if !matches!(words[2] >> KIND_SHIFT, PLACED | PLACED_TEX) {
            return; // `VICTORY_VIEW_INLINE=0`: entries
        }
        records.push((words, View::Placed(false, resource, desc)));
    }
    let shapes = views_read().shapes.clone();
    assert!(!shapes.is_empty());
    for (n, shape) in shapes.iter().enumerate() {
        assert_eq!(shape_shared(n as u64), Some(shape), "shape {n}");
    }
    assert_eq!(shape_shared(shapes.len() as u64 + (1 << 20)), None);
    std::thread::scope(|s| {
        s.spawn(|| {
            for (words, view) in &records {
                let [_, i, generation] = *words;
                let n = payload(i, generation) >> PLACED_ADDRESS_BITS;
                assert!(shape_shared(n).is_some(), "published before the record");
                assert_eq!(placed_quick(i, generation).as_ref(), Some(view));
                assert_eq!(views_read().placed_of(i, generation).as_ref(), Some(view));
                assert_eq!(view_at(i, generation).as_ref(), Some(view));
            }
        });
    });
}

/// A released resource's views go stale; the same view of a new
/// vk-render-words-opt: the shape table finds every numbered shape as
/// the lock does, from any thread, and a shape never numbered not at all.
#[test]
fn the_shape_table_finds_what_the_lock_does() {
    let mut resource = [0x71u32; 14];
    (resource[1], resource[13]) = (0, 0);
    for format in [10u32, 11, 12, 13] {
        let mut desc = [0u32; 16];
        desc[0] = format;
        desc[10] = 0xa000 + format * 0x100; // the address
        let [_, generation] = words_for(View::Placed(false, resource, desc));
        if !matches!(generation >> KIND_SHIFT, PLACED | PLACED_TEX) {
            return; // `VICTORY_VIEW_INLINE=0`: entries
        }
    }
    let shapes: Vec<(Shape, u32)> = views_read()
        .shape_index
        .iter()
        .map(|(s, &n)| (*s, n))
        .collect();
    assert!(shapes.len() >= 4);
    std::thread::scope(|s| {
        s.spawn(|| {
            for (shape, n) in &shapes {
                let h = crate::front_cache::shape_hash(shape);
                assert_eq!(shape_find(shape, h), Some(*n), "shape {n}");
            }
        });
    });
    let never: Shape = (true, [0x5a5a_5a5a; 14], [0xa5a5_a5a5; 14]);
    let h = crate::front_cache::shape_hash(&never);
    assert_eq!(shape_find(&never, h), None);
    // Placed views named again come back with the same words.
    let mut desc = [0u32; 16];
    desc[0] = 12;
    desc[10] = 0xb000;
    let view = View::Placed(false, resource, desc);
    assert_eq!(words_for(view.clone()), words_for(view));
}

/// vk-render-words-opt: a view named again gets its entry's words from
/// the thread's memo, the same as under the lock; once its resource is
/// released, the memo never gives the old words, here or on another
/// thread.
#[test]
fn memoed_entries_are_the_locked_ones() {
    let resource = 0x6e6d_0000_usize;
    let view = View::Shader(resource, Some([7; 10]));
    let first = words_for(view.clone());
    assert_eq!(words_for(view.clone()), first);
    assert_eq!(views_read().entry_of(&view), Some(first));
    let sampler = View::Sampler([3; 13]);
    let s = words_for(sampler.clone());
    assert_eq!(words_for(sampler.clone()), s);
    forget(resource);
    let again = words_for(view.clone());
    assert_ne!(again, first, "a new entry or generation");
    assert_eq!(views_read().entry_of(&view), Some(again));
    assert_eq!(words_for(view.clone()), again);
    std::thread::scope(|t| {
        t.spawn(|| assert_eq!(words_for(view.clone()), again));
    });
    forget(resource);
    let third = words_for(view.clone());
    assert_ne!(third, again);
    assert_eq!(words_for(sampler), s);
    forget(resource);
}

/// resource at the same address is a new record.
#[test]
fn views_die_with_their_resource() {
    let null = std::ptr::null();
    let slots = [0u64; 2 * 4];
    let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
    let resource = 0x7777_0000usize as This;
    create_srv(null, resource, std::ptr::null(), a);
    assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
    forget(0x7777_0000);
    assert_eq!(view(a), None, "stale after release");
    create_srv(null, resource, std::ptr::null(), b);
    assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
    // SAFETY: both slots are in `slots`.
    let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
    assert_ne!(old, new, "a new generation");
}

/// The title places its shader-visible heap in its own memory
/// and checks that the heap starts there.
#[test]
fn placed_heaps_start_at_the_title_memory() {
    let mut memory = vec![0u8; 64 * 32];
    let address = memory.as_mut_ptr() as u64;
    let desc = HeapDesc {
        kind: 0,
        count: 64,
        flags: 1,
        nodes: 1,
    };
    let mut h = std::ptr::null();
    assert_eq!(
        create(
            desc,
            Placement {
                address,
                size: 64 * 32
            },
            &mut h
        ),
        S_OK
    );
    assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
    // A size that does not match the count is not a placement.
    assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
    assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
}
