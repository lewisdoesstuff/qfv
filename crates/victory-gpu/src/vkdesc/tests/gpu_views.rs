//! Buffer views, samplers, copies and raw writes, on the card.

use super::*;

// P3, vk-lead 12-02 (H02, H03, H04, H09): a constant buffer view and
// buffer shader and unordered views made through the device's table land
// in the vk heap (the slot names the title range it views) and in the
// strides table; a view that resolves to nothing is a null, counted; a
// record that goes leaves a null of its kind and clears its entry.
#[test]
fn gpu_vk_buffer_views_land_in_the_heap_and_the_strides_table() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title();
    let heap = make_heap(0, 256, true, Some(base));
    assert!(claimed(heap.at(), false), "the first view heap is vk's");
    let data = (base + 0x20000) as u64;
    let before = counts();

    create_cbv(heap.handle(3), data, 256);
    create_placed(
        false,
        buffer_resource(0x10000),
        srv_words(4, 64, 16, 0, 0, data + 0x1000),
        heap.handle(4),
    );
    create_placed(
        true,
        buffer_resource(0x10000),
        uav_words(8, 100, 0, 1, 0, data + 0x4000),
        heap.handle(5),
    );
    // Typed views (R32_FLOAT) over class A: a texel buffer each, shader
    // and unordered.
    create_placed(
        false,
        buffer_resource(0x10000),
        srv_words(0, 64, 0, 0, 41, data + 0x8000),
        heap.handle(6),
    );
    create_placed(
        true,
        buffer_resource(0x10000),
        uav_words(0, 32, 0, 0, 41, data + 0xA000),
        heap.handle(8),
    );
    // An address the title never reserved.
    create_cbv(heap.handle(7), 0x10, 256);

    let got = since(before);
    assert_eq!(
        (got.written, got.nulls, got.resolve_misses),
        (5, 1, 1),
        "{got:?}"
    );
    assert_eq!(
        (got.refused, got.textures_pending, got.extra_heap_writes),
        (0, 0, 0)
    );
    shows(b, 3, (data, 256));
    shows(b, 4, (data + 0x1000 + 64, 1024));
    shows(b, 5, (data + 0x4000 + 32, 400));
    shows(b, 6, (data + 0x8000, 256));
    shows(b, 8, (data + 0xA000, 128));
    shows_null(b, 7, NullKind::Uniform);
    assert_eq!(kind_at(3), Some(NullKind::Uniform));
    assert_eq!(kind_at(4), Some(NullKind::Storage));
    assert_eq!(kind_at(5), Some(NullKind::Storage));
    // r1u: typed views are storage descriptors unless VICTORY_VK_TYPED_AS_RAW=0.
    // r1v: with the texel array, storage here and a texel descriptor in binding 1.
    let (typed_srv, typed_uav) = if typed_as_raw() || b.heap.has_texel_array() {
        (NullKind::Storage, NullKind::Storage)
    } else {
        (NullKind::UniformTexel, NullKind::StorageTexel)
    };
    assert_eq!(kind_at(6), Some(typed_srv));
    assert_eq!(kind_at(8), Some(typed_uav));
    if b.heap.has_texel_array() {
        let texel_null = b.heap.texel_slot_bytes(3);
        assert_eq!(got.texels, 2, "the two typed views: {got:?}");
        for s in [6, 8] {
            assert_ne!(b.heap.texel_slot_bytes(s), texel_null, "slot {s}'s texel");
            assert_ne!(b.heap.texel_slot_bytes(s), b.heap.slot_bytes(s), "slot {s}");
        }
    }
    assert_eq!(kind_at(7), Some(NullKind::Uniform));
    // A raw view's stride is 1 and a typed one's its element's bytes: 0 says
    // that the slot holds no buffer view.
    assert_eq!(
        strides_of(b, &[3, 4, 5, 6, 7, 8]),
        vec![
            (0, 0),
            (16, data + 0x1000 + 64),
            (1, data + 0x4000 + 32),
            (4, data + 0x8000),
            (0, 0),
            (4, data + 0xA000)
        ]
    );

    // The structured slot made a constant buffer view: no stride left.
    create_cbv(heap.handle(4), data + 0x2000, 512);
    shows(b, 4, (data + 0x2000, 512));
    assert_eq!(kind_at(4), Some(NullKind::Uniform));
    assert_eq!(strides_of(b, &[4]), vec![(0, 0)]);

    // The title zeroes the record of the raw unordered view and the
    // slot is mirrored: a null storage buffer, no strides entry.
    let before = counts();
    write_raw(heap.handle(5), [0; 32]);
    crate::descriptor::mirror(heap.handle(5));
    assert_eq!(since(before).nulls, 1);
    shows_null(b, 5, NullKind::Storage);
    assert_eq!(kind_at(5), None, "cleared once, not at every look");
    assert_eq!(strides_of(b, &[5]), vec![(0, 0)]);
    // A slot that never held anything stays as it is.
    let before = counts();
    crate::descriptor::mirror(heap.handle(100));
    assert_eq!(since(before).nulls, 0);

    drop(heap);
    assert_eq!(VIEWS_HEAP.load(Relaxed), 0, "the claim goes with the heap");
    vvl_clean();
}

// P3, vk-lead 12-02 (H06): a sampler in each encoding (D3D12's 13 words,
// the console's 27) is decoded, made by the view cache and written to the
// sampler heap at its title slot.
#[test]
fn gpu_vk_samplers_of_both_encodings_land_in_the_sampler_heap() {
    if !in_vk() {
        return;
    }
    backend();
    let base = title() + 2 * MIB;
    let heap = make_heap(1, 128, true, Some(base));
    assert!(claimed(heap.at(), true), "the first sampler heap is vk's");
    let before = counts();

    // Linear everything, wrap / clamp / border (opaque black).
    let mut w = [0u32; 13];
    w[0] = 0x15;
    w[1..4].copy_from_slice(&[1, 3, 4]);
    w[6] = 1;
    w[7..11].copy_from_slice(&[0, 0, 0, 1.0f32.to_bits()]);
    w[12] = 1000.0f32.to_bits();
    create_sampler(w, heap.handle(0));
    // The console's: bilinear mag, point min, linear mips, clamp, a
    // less-or-equal test.
    let mut x = [0u32; 27];
    x[1] = 1;
    x[3] = 2;
    x[6..9].copy_from_slice(&[3, 3, 3]);
    x[10] = 1000.0f32.to_bits();
    x[16] = 4;
    create_sampler_x(x, heap.handle(1));

    let got = since(before);
    assert_eq!(
        (got.sampler_writes, got.refused, got.unsupported),
        (2, 0, 0)
    );
    let a = sampler_at(0).expect("slot 0 written");
    assert_eq!(a, sampler_desc(&sampler_of_d3d(&w)));
    assert_eq!(
        (a.mag, a.min, a.mip),
        (
            vk::Filter::LINEAR,
            vk::Filter::LINEAR,
            vk::SamplerMipmapMode::LINEAR
        )
    );
    assert_eq!(a.address[2], vk::SamplerAddressMode::CLAMP_TO_BORDER);
    assert_eq!(a.border, vk::BorderColor::FLOAT_OPAQUE_BLACK);
    assert_eq!(a.compare, None);
    let c = sampler_at(1).expect("slot 1 written");
    assert_eq!(c, sampler_desc(&victory_decode::view::console_sampler(&x)));
    assert_eq!((c.mag, c.min), (vk::Filter::LINEAR, vk::Filter::NEAREST));
    assert_eq!(c.compare, Some(vk::CompareOp::LESS_OR_EQUAL));
    assert_eq!(c.max_lod, 1000.0f32.to_bits());
    // Nothing else was written, and no slot of the view heap.
    assert_eq!(sampler_at(2), None);
    assert_eq!(got.written + got.nulls, 0);

    drop(heap);
    vvl_clean();
}

// P3, vk-lead 12-02 (H07): CopyDescriptorsSimple and CopyDescriptors.
// Views copied inside the vk heap are slot copies (ranges, strides and
// kinds follow, overlapping runs included); views copied from a heap that
// is not shader-visible, and samplers, are decoded again at their
// destination.
#[test]
fn gpu_vk_copied_descriptors_follow_their_sources() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 3 * MIB;
    let views = make_heap(0, 256, true, Some(base));
    let samplers = make_heap(1, 128, true, Some(base + 0x10000));
    let cpu = make_heap(0, 16, false, None);
    let data = (base + 0x20000) as u64;

    // Inside the heap: a constant buffer view and a structured one.
    create_cbv(views.handle(10), data, 256);
    create_placed(
        false,
        buffer_resource(0x10000),
        srv_words(0, 64, 16, 0, 0, data + 0x1000),
        views.handle(11),
    );
    let before = counts();
    copy_simple(2, views.handle(20), views.handle(10), 0);
    let got = since(before);
    assert_eq!((got.copied_slots, got.written), (2, 0), "{got:?}");
    shows(b, 20, (data, 256));
    shows(b, 21, (data + 0x1000, 1024));
    assert_eq!(kind_at(20), Some(NullKind::Uniform));
    assert_eq!(kind_at(21), Some(NullKind::Storage));
    assert_eq!(strides_of(b, &[20, 21]), vec![(0, 0), (16, data + 0x1000)]);
    // Overlapping, the destination above the source: 10, 11 go to 11, 12.
    copy_simple(2, views.handle(11), views.handle(10), 0);
    shows(b, 11, (data, 256));
    shows(b, 12, (data + 0x1000, 1024));
    assert_eq!(strides_of(b, &[11, 12]), vec![(0, 0), (16, data + 0x1000)]);
    // The records are the title's bytes: the sync finds nothing new.
    assert_eq!(record_at(views.handle(12)), record_at(views.handle(21)));
    let before = counts();
    crate::descriptor::sync_heaps();
    assert_eq!(since(before).raw_slots, 0);

    // From a heap of the title's that is not shader-visible: decoded.
    create_cbv(cpu.handle(0), data + 0x2000, 256);
    create_cbv(cpu.handle(1), data + 0x3000, 128);
    let before = counts();
    copy_simple(2, views.handle(30), cpu.handle(0), 0);
    let got = since(before);
    assert_eq!((got.written, got.copied_slots), (2, 0), "{got:?}");
    shows(b, 30, (data + 0x2000, 256));
    shows(b, 31, (data + 0x3000, 128));
    copy_ranges((views.handle(40), 2), (cpu.handle(0), 2), 0);
    shows(b, 40, (data + 0x2000, 256));
    shows(b, 41, (data + 0x3000, 128));
    // Into a heap the title keeps to itself: nothing happens.
    let before = counts();
    copy_simple(2, cpu.handle(4), cpu.handle(0), 0);
    assert_eq!(since(before), Counts::default());

    // Samplers have no slot copy: the destination record is decoded.
    let mut w = [0u32; 13];
    w[0] = 0x15;
    w[1..4].copy_from_slice(&[1, 1, 1]);
    w[6] = 1;
    w[12] = 1000.0f32.to_bits();
    create_sampler(w, samplers.handle(0));
    let mut x = [0u32; 27];
    x[1] = 1;
    x[6..9].copy_from_slice(&[3, 3, 3]);
    x[10] = 8.0f32.to_bits();
    create_sampler_x(x, samplers.handle(1));
    let before = counts();
    copy_simple(2, samplers.handle(5), samplers.handle(0), 1);
    let got = since(before);
    assert_eq!((got.sampler_writes, got.copied_slots), (2, 0), "{got:?}");
    assert_eq!(sampler_at(5), sampler_at(0));
    assert_eq!(sampler_at(6), sampler_at(1));
    assert_ne!(sampler_at(5), sampler_at(6));

    drop((views, samplers, cpu));
    vvl_clean();
}

// vk-lead 12-02 (H08, run 1118): a placed heap in memory the kernel does
// not watch (the title's heaps sit in section views) gets the engine's CPU
// watch, not the untracked warning; the ranges the watch reports are read
// after the take and their records mirrored; a range outside the heap is
// cut to it. On the old code the heap was untracked and nothing mirrored.
// The counters are the host's own, so the card decodes no records here (it
// does by default where the CPU maps the view heap in card memory: ReBAR).
#[test]
fn gpu_vk_a_heap_the_kernel_cannot_watch_is_synced_from_the_engines_cpu_watch() {
    if !in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "0")]) {
        return;
    }
    let b = backend();
    // Not write-watched: the kernel watch is not there for this heap.
    let mem = victory_vk::platform::host_alloc(MIB, false).expect("heap memory");
    let base = mem.ptr as usize;
    let before = counts();
    let views = make_heap(0, 256, true, Some(base));
    assert_eq!(
        since(before).untracked_heaps,
        0,
        "a placed heap the kernel cannot watch is watched by the engine"
    );
    let cpu = make_heap(0, 16, false, None);
    let data = (title() + 0x60000) as u64;
    create_cbv(cpu.handle(0), data, 256);
    crate::descriptor::sync_heaps();

    // A raw record and no report: not seen (the watch is the only source).
    let before = counts();
    write_raw(views.handle(50), record_at(cpu.handle(0)));
    crate::descriptor::sync_heaps();
    assert_eq!(since(before).raw_slots, 0);
    assert_eq!(kind_at(50), None, "the slot was never written");

    // The watch reports the slot's unit (and a range past the heap's end,
    // which is cut): mirrored as a list the title executed is submitted
    // (run 1119: nothing called the sync under vk).
    let slot_at = views.handle(50) as u64;
    INJECTED_CPU_WRITES.lock().unwrap().extend([
        Range::new(slot_at & !0xfff, 0x1000),
        Range::new(base as u64 + 256 * 32, 0x1000),
    ]);
    let before = counts();
    run_an_empty_list();
    let got = since(before);
    assert_eq!((got.raw_slots, got.nulls), (1, 0), "{got:?}");
    shows(b, 50, (data, 256));

    // The title makes another view there after the sync read the page and
    // before it writes the slot. Its record passes the watch by, so nothing
    // names the page again: the sync's second look has to see that its own
    // write put the older view back.
    write_raw(views.handle(51), record_at(cpu.handle(0)));
    let (fifty, newer) = (views.handle(50), data + 0x1000);
    *crate::descriptor::MEANWHILE.lock().unwrap() =
        Some(Box::new(move || create_cbv(fifty, newer, 256)));
    create_cbv(views.handle(50), data + 0x2000, 256);
    write_raw(views.handle(50), record_at(cpu.handle(0)));
    INJECTED_CPU_WRITES
        .lock()
        .unwrap()
        .push(Range::new(slot_at & !0xfff, 0x1000));
    crate::descriptor::sync_heaps();
    assert!(crate::descriptor::MEANWHILE.lock().unwrap().is_none());
    shows(b, 50, (newer, 256));
    shows(b, 51, (data, 256));

    // Reported again, unchanged: looked at, not mirrored.
    INJECTED_CPU_WRITES
        .lock()
        .unwrap()
        .push(Range::new(slot_at & !0xfff, 0x1000));
    let before = counts();
    crate::descriptor::sync_heaps();
    assert_eq!(since(before).raw_slots, 0);

    drop((views, cpu));
    victory_vk::platform::host_free(mem);
    vvl_clean();
}

// The same second look where the card decodes the records: the sync's older
// record and the view the title made meanwhile are both staged for the card,
// and the slot shows the newer one once the batch has run.
#[test]
fn gpu_vk_a_view_made_during_the_sync_is_the_one_the_card_decodes_last() {
    if !in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "force")]) {
        return;
    }
    let b = backend();
    let mem = victory_vk::platform::host_alloc(MIB, false).expect("heap memory");
    let views = make_heap(0, 256, true, Some(mem.ptr as usize));
    let cpu = make_heap(0, 16, false, None);
    let data = (title() + 0x60000) as u64;
    let slot_at = views.handle(50) as u64;
    let write_and_tell = |at: u64| {
        create_cbv(cpu.handle(0), at, 256);
        write_raw(views.handle(50), record_at(cpu.handle(0)));
        let page = Range::new(slot_at & !0xfff, 0x1000);
        INJECTED_CPU_WRITES.lock().unwrap().push(page);
    };
    let owned = || arch_a::gpu_owned(b, 50);
    write_and_tell(data);
    run_an_empty_list();
    assert!(owned(), "the card decodes this slot");
    shows_buffer(b, 50, NullKind::Uniform, (data, 256));

    let (fifty, newer) = (views.handle(50), data + 0x1000);
    *crate::descriptor::MEANWHILE.lock().unwrap() =
        Some(Box::new(move || create_cbv(fifty, newer, 256)));
    write_and_tell(data + 0x2000);
    run_an_empty_list();
    assert!(crate::descriptor::MEANWHILE.lock().unwrap().is_none());
    assert!(owned());
    shows_buffer(b, 50, NullKind::Uniform, (newer, 256));

    drop((views, cpu));
    victory_vk::platform::host_free(mem);
    vvl_clean();
}

// P3, vk-lead 12-02 (H08): a record the title copies into a placed heap
// as bytes, with no API call, is found by the sync from the heap's
// write-watched pages and mirrored; a record seen again is not; one the
// title zeroes leaves a null of its kind. Counted as raw slots.
#[test]
fn gpu_vk_raw_record_writes_are_found_by_the_sync() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 4 * MIB;
    let before = counts();
    let views = make_heap(0, 256, true, Some(base));
    assert_eq!(
        since(before).untracked_heaps,
        0,
        "a placed heap in write-watched memory is tracked"
    );
    let cpu = make_heap(0, 16, false, None);
    let data = (base + 0x20000) as u64;
    // Records made where no heap mirrors them, to be copied as bytes.
    create_cbv(cpu.handle(0), data, 256);
    create_placed(
        false,
        buffer_resource(0x10000),
        srv_words(0, 64, 16, 0, 0, data + 0x1000),
        cpu.handle(1),
    );
    // What the heap's creation left is looked at once.
    crate::descriptor::sync_heaps();

    let before = counts();
    write_raw(views.handle(40), record_at(cpu.handle(0)));
    write_raw(views.handle(41), record_at(cpu.handle(1)));
    crate::descriptor::sync_heaps();
    let got = since(before);
    assert_eq!((got.raw_slots, got.nulls), (2, 0), "{got:?}");
    shows(b, 40, (data, 256));
    shows(b, 41, (data + 0x1000, 1024));
    assert_eq!(kind_at(41), Some(NullKind::Storage));
    assert_eq!(strides_of(b, &[40, 41]), vec![(0, 0), (16, data + 0x1000)]);

    // Nothing written since: nothing looked at. The same record written
    // again: looked at, not mirrored.
    let before = counts();
    crate::descriptor::sync_heaps();
    write_raw(views.handle(40), record_at(cpu.handle(0)));
    crate::descriptor::sync_heaps();
    assert_eq!(since(before).raw_slots, 0);

    // The title clears a slot.
    let before = counts();
    write_raw(views.handle(41), [0; 32]);
    crate::descriptor::sync_heaps();
    let got = since(before);
    assert_eq!((got.raw_slots, got.nulls), (1, 1), "{got:?}");
    shows_null(b, 41, NullKind::Storage);
    assert_eq!(kind_at(41), None, "cleared");
    assert_eq!(strides_of(b, &[41]), vec![(0, 0)]);
    shows(b, 40, (data, 256));

    drop((views, cpu));
    vvl_clean();
}

// P3, vk-lead 12-02 (H03, the P2 seam): a texture view writes a null of
// its kind and counts as pending until textures exist.
#[test]
fn gpu_vk_texture_views_write_a_null_and_count_pending() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 5 * MIB;
    let heap = make_heap(0, 256, true, Some(base));
    let data = (base + 0x20000) as u64;
    // A buffer view first, so the slot has something to let go of.
    create_cbv(heap.handle(50), data, 256);
    shows(b, 50, (data, 256));
    let before = counts();
    create_placed(
        false,
        texture_resource(),
        [
            28,
            4,
            0x1688,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            data as u32,
            (data >> 32) as u32,
            0,
            0,
            0,
            0,
        ],
        heap.handle(50),
    );
    create_placed(
        true,
        texture_resource(),
        [
            28,
            4,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            data as u32,
            (data >> 32) as u32,
            0,
            0,
            0,
            0,
        ],
        heap.handle(51),
    );
    let got = since(before);
    assert_eq!(
        (got.textures_pending, got.written, got.nulls),
        (2, 0, 0),
        "{got:?}"
    );
    // The buffer it replaced is let go of.
    assert_eq!(kind_at(50), Some(NullKind::SampledImage));
    shows_null(b, 50, NullKind::SampledImage);
    assert_eq!(kind_at(51), Some(NullKind::StorageImage));
    drop(heap);
    vvl_clean();
}

// P3, vk-lead 12-02 (H01): a second shader-visible heap of a kind gets no
// vk slots (counted, its records ignored); the claim goes with the heap,
// and the next one made takes it.
#[test]
fn gpu_vk_a_second_view_heap_gets_no_vk_slots() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() + 6 * MIB;
    let first = make_heap(0, 64, true, Some(base));
    let before = counts();
    let second = make_heap(0, 64, true, Some(base + 0x10000));
    assert_eq!(since(before).extra_heaps, 1);
    assert!(claimed(first.at(), false) && !claimed(second.at(), false));
    let data = (base + 0x20000) as u64;
    let before = counts();
    create_cbv(second.handle(1), data, 256);
    let got = since(before);
    assert_eq!((got.extra_heap_writes, got.written), (1, 0), "{got:?}");
    assert_eq!(kind_at(1), None, "the slot was never written");
    // The first heap's slot is another one.
    create_cbv(first.handle(1), data, 256);
    shows(b, 1, (data, 256));
    drop(first);
    assert!(!claimed(second.at(), false));
    let third = make_heap(0, 64, true, Some(base + 0x20000 + 0x10000));
    assert!(claimed(third.at(), false), "a free claim is taken");
    drop((second, third));
    vvl_clean();
}
