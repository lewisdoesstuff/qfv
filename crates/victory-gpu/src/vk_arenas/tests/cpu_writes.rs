//! The CPU's writes to class A, read over texture ranges only.

use super::*;

// ---- WP-M20a: the CPU's writes to class A, read over texture ranges only ----
//
// Run 1120: the intro movie's planes are written by the CPU into the title's
// own reservations (class A, `MEM_WRITE_WATCH` from xmem), and nothing read
// those bits. The heap now keeps the source range of every live texture over
// a write-watched class A reservation (or the heap's `Other` region), and
// once per `ExecuteCommandLists` reads the watch over those ranges only.

/// A class A reservation the glue knows: `len` bytes at `at`, committed.
fn class_a(arenas: &Arenas, at: u64, len: u64) {
    reserve_committed(arenas, at, len);
}

fn tex_id(n: u32) -> victory_mem::TextureId {
    victory_mem::TextureId(n)
}

/// vk texback (the re-upload loop): a readback landing in a class A texture's
/// source runs inside `own_write`, which drops the write-watch bits of its own
/// range (the landing's, and a title store before it that the landing
/// overwrote), so the harvest never marks the texture and the release hook
/// never uploads the landed bytes back over the card's. A neighbour sharing
/// the edge page is still marked, and its other writes are left for the
/// harvest.
#[test]
fn texback_own_write_drops_its_own_watch_bits_and_marks_a_neighbour() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let t1 = A2 + 0x1_0000;
    // The landing's texture ends mid-page; the neighbour starts there.
    let (len1, t2, len2) = (0x3800, A2 + 0x1_3800, 0x2000);
    assert_eq!(
        heap.register_texture(1, t1, len1),
        SourceClass::TitleWatched
    );
    assert_eq!(
        heap.register_texture(2, t2, len2),
        SourceClass::TitleWatched
    );
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, len1));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(t2, len2));
    // A title store before the landing, inside the landing's range.
    space.dirty.lock().unwrap().push((t1 + 0x2000, 0x1000));
    let (out, ours) = heap.own_write(t1, len1, || {
        // The landing's own writes: two whole pages and the shared edge
        // page; and a write of the neighbour's own past the edge page.
        space.dirty.lock().unwrap().extend([
            (t1, 0x2000),
            (t1 + 0x3000, 0x1000),
            (t1 + 0x4000, 0x1000),
        ]);
        7
    });
    assert_eq!(out, 7, "the write's result");
    assert_eq!(
        ours, 4,
        "pages of ours dropped: 2 written, 1 before, the edge"
    );
    assert_eq!(
        space.take_asked(),
        vec![(t1, 0x4000)],
        "the pages that hold the range"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert!(
        plan.dirty_textures.iter().all(|(id, _)| *id != tex_id(1)),
        "the landing's texture is not marked: {:?}",
        plan.dirty_textures
    );
    assert!(
        plan.dirty_textures
            .iter()
            .any(|(id, r)| *id == tex_id(2) && r.start == t2 && r.end <= t1 + 0x4000),
        "the neighbour's part of the edge page is: {:?}",
        plan.dirty_textures
    );
    // The neighbour's own page is the harvest's.
    assert_eq!(heap.harvest_writes(), 1, "the neighbour's page");
    let plan = card.engine().begin_submission(2, &[]);
    assert!(plan.dirty_textures.iter().all(|(id, _)| *id == tex_id(2)));
    // Nothing of ours is left for a later pass.
    assert_eq!(heap.harvest_writes(), 0);
}

/// vk texback lands a list's textures under one hold (`own_writes`): two
/// landings sharing an edge page drop it between them (neither marks the
/// other), each page span is read and reset once, and a third texture on
/// the far edge page is still marked.
#[test]
fn texback_own_writes_share_an_edge_page_without_marking_each_other() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    // t1 [0x1_0000, 0x1_1800), t2 [0x1_1800, 0x1_3800), t3 from 0x1_3800.
    let (t1, len1) = (A2 + 0x1_0000, 0x1800);
    let (t2, len2) = (A2 + 0x1_1800, 0x2000);
    let (t3, len3) = (A2 + 0x1_3800, 0x1000);
    for (id, at, len) in [(1, t1, len1), (2, t2, len2), (3, t3, len3)] {
        assert_eq!(
            heap.register_texture(id, at, len),
            SourceClass::TitleWatched
        );
        card.engine()
            .textures
            .watch(tex_id(id as u32), Range::new(at, len));
    }
    let (out, w) = heap.own_writes(&[(t2, len2), (t1, len1)], || {
        // Both landings' pages, including the shared one and t3's edge.
        space.dirty.lock().unwrap().push((t1, 0x4000));
        "ok"
    });
    assert_eq!(out, "ok");
    assert_eq!(w.pages, 4, "the four pages under the two ranges");
    assert_eq!(
        space.take_asked(),
        vec![(t1, 0x4000)],
        "one span over both ranges, read once"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert!(
        plan.dirty_textures
            .iter()
            .all(|(id, _)| *id != tex_id(1) && *id != tex_id(2)),
        "neither landing is marked: {:?}",
        plan.dirty_textures
    );
    assert!(
        plan.dirty_textures.iter().any(|(id, _)| *id == tex_id(3)),
        "the neighbour on the far edge page is: {:?}",
        plan.dirty_textures
    );
}

/// A texture over a write-watched class A reservation: the CPU writes a page
/// of it; the next harvest marks the texture, with the part written.
#[test]
fn m20a_a_cpu_write_to_a_class_a_texture_is_harvested_and_marks_it() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let at = A2 + 0x1_0000;
    assert_eq!(
        heap.register_texture(7, at, 0x4000),
        SourceClass::TitleWatched
    );
    card.engine()
        .textures
        .watch(tex_id(7), Range::new(at, 0x4000));
    space.dirty.lock().unwrap().push((at + 0x2000, 0x1000));
    assert_eq!(heap.harvest_writes(), 1, "pages found");
    assert_eq!(
        space.take_asked(),
        vec![(at, 0x4000)],
        "the texture's range"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(7), Range::new(at + 0x2000, 0x1000))]
    );
    // Reset: nothing more the next time.
    assert_eq!(heap.harvest_writes(), 0);
    assert!(
        card.engine()
            .begin_submission(2, &[])
            .dirty_textures
            .is_empty()
    );
}

/// A write outside every texture range marks nothing. The kernel is asked
/// once for the span from the first texture to the last (WP-M20d: one call per
/// reservation, not one per range), so a written page between the textures is
/// read and reset with it, and dropped; pages before the first texture and past
/// the last are never asked about.
#[test]
fn m20a_a_write_outside_every_texture_range_marks_nothing_and_is_not_scanned() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let (t1, t2) = (A2 + 0x1_0000, A2 + 0x4_0000);
    heap.register_texture(1, t1, 0x4000);
    heap.register_texture(2, t2, 0x2000);
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, 0x4000));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(t2, 0x2000));
    // Written: between the textures, before them, far past them.
    space.dirty.lock().unwrap().extend([
        (A2 + 0x2_0000, 0x1000),
        (A2 + 0x1000, 0x1000),
        (A2 + 0x20_0000, 0x1000),
    ]);
    assert_eq!(heap.harvest_writes(), 0);
    assert_eq!(
        space.take_asked(),
        vec![(t1, t2 + 0x2000 - t1)],
        "one call, first texture to last"
    );
    assert!(
        card.engine()
            .begin_submission(1, &[])
            .dirty_textures
            .is_empty()
    );
    assert_eq!(
        space.dirty.lock().unwrap().clone(),
        vec![(A2 + 0x1000, 0x1000), (A2 + 0x20_0000, 0x1000)],
        "the page between the textures was read and reset; the two outside the span were not asked"
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.pages, k.outside_pages), (0, 1));
}

#[test]
fn m20a_release_removes_the_range() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let at = A2 + 0x1_0000;
    heap.register_texture(7, at, 0x4000);
    heap.register_texture(8, at + 0x8000, 0x1000);
    card.engine()
        .textures
        .watch(tex_id(7), Range::new(at, 0x4000));
    heap.forget_texture(7);
    heap.forget_texture(7); // idempotent
    space.dirty.lock().unwrap().push((at + 0x1000, 0x1000));
    assert_eq!(heap.harvest_writes(), 0);
    assert_eq!(
        space.take_asked(),
        vec![(at + 0x8000, 0x1000)],
        "only the other texture's range"
    );
    assert_eq!(space.dirty.lock().unwrap().len(), 1, "unread");
    heap.forget_texture(8);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty(), "no range left: no call");
}

/// Ranges merge at 4 KiB granularity when they touch or overlap, and never
/// across two reservations (a call must lie inside one).
#[test]
fn m20a_ranges_merge_at_4k_and_never_across_reservations() {
    let (heap, arenas, _card, space, _later) = heap();
    let (r1, r2) = (A2, A2 + MIB);
    class_a(&arenas, r1, MIB);
    class_a(&arenas, r2, MIB);
    heap.register_texture(1, r1 + 0x1000, 0x1000);
    // Touches the first at 4 KiB granularity (0x2000..0x4000).
    heap.register_texture(2, r1 + 0x2000, 0x1800);
    // Inside a page of its own, unaligned.
    heap.register_texture(3, r1 + 0x8010, 0x20);
    // Ends at the end of the first reservation; the next starts where it ends.
    heap.register_texture(4, r1 + MIB - 0x1000, 0x1000);
    heap.register_texture(5, r2, 0x1000);
    // Four runs (the first two ranges merge), two reservations.
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 4);
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(r1 + 0x1000, MIB - 0x1000), (r2, 0x1000)],
        "one call per reservation, never across two"
    );
}

/// Textures that alias the same bytes (placed in one heap) share a range: it
/// stays until the last of them goes.
#[test]
fn m20a_aliased_textures_keep_the_range_until_the_last_is_released() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, MIB);
    heap.register_texture(1, A2, 0x4000);
    heap.register_texture(2, A2 + 0x1000, 0x2000);
    heap.forget_texture(1);
    heap.harvest_writes();
    assert_eq!(space.take_asked(), vec![(A2 + 0x1000, 0x2000)]);
    heap.forget_texture(2);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty());
}

/// The restriction M18's harvest gets: textures in the heap's `Other` region
/// are read by their ranges, not by the region's whole used extent.
#[test]
fn m20a_the_heap_other_region_is_read_over_texture_ranges_only() {
    let (heap, _arenas, card, space, _later) = heap();
    let b = heap.alloc(4 * MIB, ALIGN, Purpose::Other).expect("room");
    let at = b.at + 0x2_0000;
    assert_eq!(heap.register_texture(3, at, 0x8000), SourceClass::HeapOther);
    card.engine()
        .textures
        .watch(tex_id(3), Range::new(at, 0x8000));
    space.dirty.lock().unwrap().extend([
        (at + 0x1000, 0x1000),
        (b.at + 0x20_0000, 0x1000), // elsewhere in the block
    ]);
    assert_eq!(heap.harvest_writes(), 1);
    assert_eq!(
        space.take_asked(),
        vec![(at, 0x8000)],
        "not the whole extent"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(3), Range::new(at + 0x1000, 0x1000))]
    );
    // No texture, no call: an `Other` region with only blocks costs nothing.
    heap.forget_texture(3);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty());
}

/// xmem sets `MEM_WRITE_WATCH` only for a reservation it places at an address
/// of its own choosing; a title reservation at a fixed address is not watched.
/// One probe at the first texture over it tells them apart: the watched kind is
/// harvested, the other is counted apart and never read.
#[test]
fn m20a_a_class_a_reservation_the_kernel_does_not_watch_is_its_own_class() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A, 4 * MIB);
    class_a(&arenas, A2, 4 * MIB);
    space.unwatched.lock().unwrap().push((A, 4 * MIB));
    for n in 1..=3 {
        assert_eq!(
            heap.register_texture(n, A + n * 0x1_0000, 0x4000),
            SourceClass::TitleUnwatched
        );
    }
    assert_eq!(
        heap.register_texture(10, A2 + 0x1_0000, 0x4000),
        SourceClass::TitleWatched
    );
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(A2 + 0x1_0000, 0x4000)],
        "only the watched reservation is read"
    );
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 1);
}

/// The reservation was watched when the first texture came, but the OS refuses
/// to read it now (freed and reused): the first refused read drops its
/// ranges, counts it, and nothing is kept over it again.
#[test]
fn m20a_a_reservation_the_os_stops_watching_is_dropped_and_counted_once() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    heap.register_texture(1, A2 + 0x1000, 0x1000);
    heap.register_texture(2, A2 + 0x8000, 0x1000);
    space.refuse_reads.lock().unwrap().push((A2, 4 * MIB));
    heap.harvest_writes();
    assert_eq!(
        space.take_asked().len(),
        1,
        "the first run was refused: the reservation's other run is not asked"
    );
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.calls, k.refused, held), (1, 1, 0), "one reservation");
    heap.harvest_writes();
    assert!(space.take_asked().is_empty(), "not asked again");
    // A texture made later over the same reservation is not kept either.
    heap.register_texture(3, A2 + 0x2_0000, 0x1000);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty());
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 0);
}

/// Each kind of memory is told apart, and only the two write-watched kinds
/// are ever read.
#[test]
fn m20a_the_source_classes_are_told_apart_and_only_watched_ones_are_read() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    class_a(&arenas, A, 4 * MIB);
    space.unwatched.lock().unwrap().push((A, 4 * MIB));
    reserve_placeholder(&arenas, P, 4 * MIB);
    let class_c = arenas
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .expect("placed") as u64;
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let other = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    let cases = [
        (A2 + 0x1000, SourceClass::TitleWatched),
        (A + 0x1000, SourceClass::TitleUnwatched),
        (other.at + 0x1000, SourceClass::HeapOther),
        (buf.at + 0x1000, SourceClass::HeapBuffer),
        (P + 0x1000, SourceClass::ClassB),
        (class_c + 0x1000, SourceClass::ClassC),
        (0x2010fd50000, SourceClass::Unhomed),
        (A2 + 8 * MIB, SourceClass::Unhomed), // past the reservation
    ];
    for (i, &(at, want)) in cases.iter().enumerate() {
        assert_eq!(
            heap.register_texture(i as u64 + 1, at, 0x1000),
            want,
            "{at:#x}"
        );
    }
    heap.harvest_writes();
    let mut asked = space.take_asked();
    asked.sort();
    assert_eq!(
        asked,
        vec![(A2 + 0x1000, 0x1000), (other.at + 0x1000, 0x1000)],
        "class A and the heap's Other region only"
    );
}

/// The harvest's own figures: calls, ranges asked, bytes scanned, runs and
/// pages, per class (the minute line's).
#[test]
fn m20a_the_class_harvests_are_counted() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    heap.register_texture(1, A2, 0x4000);
    heap.register_texture(2, A2 + 0x10_0000, 0x2000);
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 2);
    heap.harvest_writes(); // nothing written
    space
        .dirty
        .lock()
        .unwrap()
        .extend([(A2 + 0x1000, 0x2000), (A2 + 0x10_1000, 0x1000)]);
    heap.harvest_writes();
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(held, 2, "merged runs held");
    assert_eq!(k.calls, 2, "harvests that had a range");
    assert_eq!(k.asked, 2, "one call a time: the span of one reservation");
    assert_eq!(k.scanned_bytes, 2 * 0x10_2000);
    assert_eq!((k.runs, k.pages, k.outside_pages), (2, 3, 0));
    assert_eq!(k.refused, 0);
    assert!(k.total_us >= k.max_us);
    // The Other class did nothing.
    assert_eq!(
        heap.class_harvest(SourceClass::HeapOther).0,
        Default::default()
    );
}

// ---- WP-M20d: one call per reservation span ----
//
// Run 1123: 361 textures over a few reservations made 232 `GetWriteWatch`
// calls and ~1 ms per `ExecuteCommandLists`. The kernel is now asked once per
// reservation (over the span from its first texture range to its last, split
// where a gap is wider than the limit), and the answer is cut to the texture
// ranges.

/// Many small ranges in one reservation: one call.
#[test]
fn m20d_many_small_texture_ranges_in_one_reservation_make_one_call() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 64 * MIB);
    for n in 0..200u64 {
        heap.register_texture(n + 1, A2 + n * 0x4_0000, 0x2000);
    }
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 200, "runs");
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(A2, 199 * 0x4_0000 + 0x2000)],
        "one call, first range to last"
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(
        (k.calls, k.asked, k.scanned_bytes),
        (1, 1, 199 * 0x4_0000 + 0x2000)
    );
}

/// Written pages between two textures are read and reset with the call, and
/// dropped: not marked. A written run that covers the end of one texture,
/// the gap and the start of the next marks the two pieces inside the textures.
#[test]
fn m20d_written_pages_between_textures_are_dropped_and_a_straddling_run_is_cut() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let (t1, t2) = (A2 + 0x1_0000, A2 + 0x4_0000);
    heap.register_texture(1, t1, 0x4000);
    heap.register_texture(2, t2, 0x4000);
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, 0x4000));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(t2, 0x4000));
    // One run of written pages: t1's last page, the whole gap, t2's first.
    space
        .dirty
        .lock()
        .unwrap()
        .push((t1 + 0x3000, t2 + 0x1000 - (t1 + 0x3000)));
    // 1 page in t1 and 1 in t2 are inside; the gap's pages are outside.
    let inside = heap.harvest_writes();
    assert_eq!(inside, 2);
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![
            (tex_id(1), Range::new(t1 + 0x3000, 0x1000)),
            (tex_id(2), Range::new(t2, 0x1000)),
        ]
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(k.pages, 2);
    assert_eq!(
        k.outside_pages,
        (t2 - (t1 + 0x4000)) / 0x1000,
        "the run's gap pages"
    );
    assert!(space.dirty.lock().unwrap().is_empty(), "all read and reset");
    // Reset: nothing the next time.
    assert_eq!(heap.harvest_writes(), 0);
}

/// A gap wider than the limit (64 MB) splits the span: the pages in it are
/// never asked about. A narrower one does not.
#[test]
fn m20d_a_gap_over_the_limit_splits_the_span_a_narrower_one_does_not() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 1024 * MIB);
    heap.register_texture(1, A2, 0x2000);
    heap.register_texture(2, A2 + 10 * MIB, 0x2000);
    heap.register_texture(3, A2 + 74 * MIB, 0x2000); // 64 MiB after 2's end (less 0x2000)
    heap.register_texture(4, A2 + 400 * MIB, 0x2000); // far
    heap.register_texture(5, A2 + 410 * MIB, 0x2000);
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(A2, 74 * MIB + 0x2000), (A2 + 400 * MIB, 10 * MIB + 0x2000)],
        "textures 1-3 in one call (gaps up to 64 MiB), 4-5 in another"
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(k.asked, 2);
}

/// More written pages than one answer holds (the real call returns up to 1024
/// at a time) are all read: that is `Space`'s job, and the heap passes the
/// whole span once.
#[test]
fn m20d_the_heap_asks_once_whatever_the_kernel_needs_to_answer_it() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 64 * MIB);
    heap.register_texture(1, A2, 32 * MIB);
    {
        let mut d = space.dirty.lock().unwrap();
        for i in 0..3000u64 {
            d.push((A2 + i * 0x1000 * 2, 0x1000)); // every other page
        }
    }
    assert_eq!(heap.harvest_writes(), 3000);
    assert_eq!(space.take_asked(), vec![(A2, 32 * MIB)]);
}

// Heat: one call over 659 MiB costs ~0.5 ms whatever is written (the kernel
// walks the pages it covers), so the per-Execute pass reads only the textures
// the CPU is writing; a sweep reads them all now and then.

/// Two class A textures far apart in one reservation (two spans).
fn two_textures(heap: &Heap, arenas: &Arenas) -> (u64, u64) {
    class_a(arenas, A2, 1024 * MIB);
    let (t1, t2) = (A2 + 0x1_0000, A2 + 400 * MIB);
    heap.register_texture(1, t1, 0x4000);
    heap.register_texture(2, t2, 0x4000);
    (t1, t2)
}

/// A texture is hot from its creation for `hot` passes; a cold one is not read
/// by the per-Execute pass, only by the sweep, which finds a write there and
/// makes the texture hot again.
#[test]
fn m20d_a_new_texture_is_hot_a_cold_one_waits_for_the_sweep_and_a_find_reheats() {
    let (heap, arenas, card, space, _later) = heap();
    heap.set_tiers(3, 0);
    let (t1, t2) = two_textures(&heap, &arenas);
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, 0x4000));
    // Passes 1 and 2: hot, both read (two spans: a gap over 64 MiB).
    for _ in 0..2 {
        heap.harvest_writes();
        assert_eq!(space.take_asked(), vec![(t1, 0x4000), (t2, 0x4000)]);
    }
    // Pass 3: hot ran out at 3. Nothing asked.
    heap.harvest_writes();
    assert!(space.take_asked().is_empty(), "both cold");
    // The CPU writes texture 1. The per-Execute pass does not see it...
    space.dirty.lock().unwrap().push((t1 + 0x1000, 0x1000));
    assert_eq!(heap.harvest_writes(), 0);
    assert!(space.take_asked().is_empty());
    // ...the sweep does: it reads all, marks the texture, and heats it.
    assert_eq!(heap.sweep_cold(), 1);
    assert_eq!(space.take_asked(), vec![(t1, 0x4000), (t2, 0x4000)]);
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(1), Range::new(t1 + 0x1000, 0x1000))]
    );
    // Texture 1 is hot again (found at pass 4, hot until 4 + 3); 2 is cold.
    space.dirty.lock().unwrap().push((t1 + 0x2000, 0x1000));
    assert_eq!(heap.harvest_writes(), 1, "read by the per-Execute pass now");
    assert_eq!(space.take_asked(), vec![(t1, 0x4000)]);
    // Each find keeps it hot: write again at pass 6, still hot at pass 8.
    heap.harvest_writes();
    space.dirty.lock().unwrap().push((t1, 0x1000));
    assert_eq!(heap.harvest_writes(), 1);
    heap.harvest_writes();
    heap.harvest_writes();
    assert_eq!(space.take_asked().len(), 4, "passes 6-9 ask texture 1");
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(k.sweeps, 1);
}

/// With no sweep thread, every `cold_every`-th pass reads all (1: every pass,
/// no tiers: what run 1123 had, one call per span).
#[test]
fn m20d_without_a_sweep_thread_every_nth_pass_reads_all() {
    let (heap, arenas, _card, space, _later) = heap();
    heap.set_tiers(1, 4);
    let (t1, t2) = two_textures(&heap, &arenas);
    let mut asked = Vec::new();
    for _ in 0..8 {
        heap.harvest_writes();
        asked.push(space.take_asked().len());
    }
    // Hot for one pass from creation (number 0): pass 1 is already cold, so
    // only the 4th and the 8th ask, with both spans.
    assert_eq!(asked, vec![0, 0, 0, 2, 0, 0, 0, 2]);
    assert_eq!(heap.skipped_passes(), 0);
    heap.set_tiers(1, 1);
    heap.harvest_writes();
    assert_eq!(space.take_asked(), vec![(t1, 0x4000), (t2, 0x4000)]);
    heap.harvest_writes();
    assert_eq!(space.take_asked().len(), 2, "every pass");
}

/// The sweep's time is its own: the title thread's figures do not include it.
/// A pass that comes while the sweep is reading is skipped, counted, and does
/// not wait.
#[test]
fn m20d_a_pass_beside_the_sweep_is_skipped_and_the_sweeps_time_is_its_own() {
    let (heap, arenas, _card, space, _later) = heap();
    let heap = Arc::new(heap);
    heap.set_tiers(1000, 0);
    let (t1, _) = two_textures(&heap, &arenas);
    space.hold.store(true, Relaxed);
    let sweeper = {
        let h = heap.clone();
        std::thread::spawn(move || h.sweep_cold())
    };
    while !space.inside.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The sweep is inside its first call: a title-thread pass does not wait.
    let t = std::time::Instant::now();
    assert_eq!(heap.harvest_writes(), 0);
    assert!(t.elapsed() < Duration::from_millis(500));
    assert_eq!(heap.skipped_passes(), 1);
    space.hold.store(false, Relaxed);
    sweeper.join().unwrap();
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.sweeps, k.calls), (1, 1), "only the sweep read");
    assert_eq!(k.total_us, 0, "the title thread paid nothing");
    // Not skipped any more.
    space.dirty.lock().unwrap().push((t1, 0x1000));
    assert_eq!(heap.harvest_writes(), 1);
    assert_eq!(heap.skipped_passes(), 1);
}

/// The real OS, numbers in the report: one call over a ~500 MB span against
/// one call per range, in a real `MEM_WRITE_WATCH` reservation, with a few
/// written pages; and the heap's whole harvest at the shape of run 1123
/// (361 textures, 659 MB, a few reservations). `serial_` and ignored: it times
/// the machine (`cargo test -- --ignored serial_m20d --nocapture`).
#[test]
#[ignore = "bench: prints timings (WP-M20d)"]
fn serial_m20d_one_call_over_a_span_costs_next_to_nothing_on_the_real_os() {
    use std::time::Instant;
    let space = vk_heap::WinSpace;
    let len = 1024 * MIB;
    let at = space
        .reserve(len, vk_heap::REGION_LOWEST, vk_heap::REGION_HIGHEST, true)
        .expect("address space");
    assert!(space.commit(at, 700 * MIB));
    let avg = |n: u32, f: &mut dyn FnMut()| {
        let t = Instant::now();
        for _ in 0..n {
            f();
        }
        t.elapsed().as_secs_f64() * 1e6 / f64::from(n)
    };
    let mut out = Vec::new();
    for span in [64 * MIB, 659 * MIB] {
        let us = avg(200, &mut || {
            out.clear();
            assert!(space.take_dirty(at, span, &mut out));
        });
        eprintln!(
            "one call over {} MiB, nothing written: {us:.1} us",
            span >> 20
        );
    }
    // A few dirty pages a call (1123's ~60 pages an Execute).
    for pages in [60u64, 600, 6000] {
        let t = Instant::now();
        let rounds = 50;
        let mut total = 0.0;
        for _ in 0..rounds {
            for i in 0..pages {
                // SAFETY: committed memory of ours (700 MiB), a page apart.
                unsafe { ((at + (i * 7919 % 150_000) * 4096) as *mut u8).write_volatile(1) };
            }
            let t0 = Instant::now();
            out.clear();
            assert!(space.take_dirty(at, 659 * MIB, &mut out));
            total += t0.elapsed().as_secs_f64() * 1e6;
        }
        let _ = t;
        eprintln!(
            "one call over 659 MiB, {pages} pages written (scattered): {:.1} us per call ({} runs)",
            total / f64::from(rounds),
            out.len()
        );
    }
    // 361 separate calls over 659 MB in 1.8 MB pieces, nothing written.
    let piece = 659 * MIB / 361;
    let us = avg(50, &mut || {
        for i in 0..361u64 {
            out.clear();
            assert!(space.take_dirty(at + i * piece, piece, &mut out));
        }
    });
    eprintln!(
        "361 calls of {} KiB, nothing written: {us:.1} us per sweep",
        piece >> 10
    );
    // The heap's harvest at 1123's shape: 361 textures, 659 MB, 3 reservations,
    // ~60 written pages an Execute.
    let (arenas, _card) = attached();
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        Arc::new(FakeLater::default()),
        vk_heap::Config::default(),
    );
    let mut bases = Vec::new();
    for _ in 0..3 {
        let base = space
            .reserve(
                256 * MIB,
                vk_heap::REGION_LOWEST,
                vk_heap::REGION_HIGHEST,
                true,
            )
            .expect("address space");
        assert!(space.commit(base, 256 * MIB));
        arenas.on_reserved(base as usize, (256 * MIB) as usize, A_PROTECT, A_COMMIT);
        arenas.on_committed(base as usize, (256 * MIB) as usize);
        bases.push(base);
    }
    for n in 0..361u64 {
        let base = bases[(n % 3) as usize];
        let at = base + (n / 3) * 2 * MIB; // 1.8 MB textures, 2 MiB apart
        heap.register_texture(n + 1, at, 1_900_000);
    }
    // The movie: four textures (n = 100..104, spread over the reservations)
    // the CPU rewrites 16 pages of at every Execute (64 pages).
    let planes: Vec<u64> = (100..104).collect();
    let write_planes = || {
        for &n in &planes {
            let base = bases[(n % 3) as usize];
            let at = base + (n / 3) * 2 * MIB;
            for p in 0..16u64 {
                // SAFETY: committed memory of ours, inside the texture.
                unsafe { ((at + p * 4096) as *mut u8).write_volatile(1) };
            }
        }
    };
    let stats = |label: &str, mut us: Vec<f64>| {
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "{label}: median {:.1} us, p99 {:.1} us, max {:.1} us per Execute",
            us[us.len() / 2],
            us[us.len() * 99 / 100],
            us[us.len() - 1]
        );
        us[us.len() / 2]
    };
    // (a) One call per reservation span, every pass reads all: tiers off.
    heap.set_tiers(120, 1);
    let mut v = Vec::new();
    for _ in 0..200 {
        write_planes();
        let t0 = Instant::now();
        heap.harvest_writes();
        v.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    stats("spans only (every pass reads all 361 textures)", v);
    // (b) Tiers: the textures cool, the planes are found by a sweep and are
    // hot; the per-Execute pass reads them alone.
    heap.set_tiers(120, 0);
    for _ in 0..130 {
        heap.harvest_writes(); // cool every texture off
    }
    write_planes();
    let t0 = Instant::now();
    let found = heap.sweep_cold();
    eprintln!(
        "first sweep after the planes were written: {:.1} us, found {found} pages",
        t0.elapsed().as_secs_f64() * 1e6
    );
    let mut v = Vec::new();
    for _ in 0..300 {
        write_planes();
        let t0 = Instant::now();
        heap.harvest_writes();
        v.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let median = stats("tiers: hot planes only", v);
    let mut sw = Vec::new();
    for _ in 0..100 {
        write_planes();
        let t0 = Instant::now();
        heap.sweep_cold();
        sw.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    sw.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "the sweep (all 361 textures, 659 MB), on its own thread in the game: median {:.1} us, max {:.1} us",
        sw[sw.len() / 2],
        sw[sw.len() - 1]
    );
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    eprintln!(
        "totals ({held} runs): {} passes, {} kernel calls, {} MB read, {} pages (+{} between textures), title thread {} us / {} us longest",
        k.calls,
        k.asked,
        k.scanned_bytes >> 20,
        k.pages,
        k.outside_pages,
        k.total_us,
        k.max_us
    );
    // The bound the fix is for: under 100 us an Execute at 1123's shape.
    assert!(median < 100.0, "median {median:.1} us");
}

/// The real OS: a texture range inside a `MEM_WRITE_WATCH` reservation, the
/// CPU writes inside and outside it; the harvest finds the first only and
/// leaves the other page's bit set. A reservation made without the watch is
/// refused by the real `GetWriteWatch`, dropped and counted, with no error.
#[test]
fn m20a_a_real_write_watched_class_a_reservation_reports_only_the_texture_range() {
    let (arenas, card) = attached();
    let space = vk_heap::WinSpace;
    let reserve = |len: u64, watch: bool| {
        let at = space
            .reserve(len, vk_heap::REGION_LOWEST, vk_heap::REGION_HIGHEST, watch)
            .expect("address space");
        assert!(space.commit(at, len));
        arenas.on_reserved(at as usize, len as usize, A_PROTECT, A_COMMIT);
        arenas.on_committed(at as usize, len as usize);
        at
    };
    let len = 2 * MIB;
    let at = reserve(len, true);
    let later = Arc::new(FakeLater::default());
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        later,
        vk_heap::Config::default(),
    );
    // The texture: pages 4..7 of the reservation.
    let tex = at + 4 * 4096;
    assert_eq!(
        heap.register_texture(1, tex, 3 * 4096),
        SourceClass::TitleWatched
    );
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(tex, 3 * 4096));
    let p = at as *mut u8;
    // SAFETY: committed memory of ours, 2 MiB.
    unsafe {
        p.add(5 * 4096 + 7).write_volatile(1); // inside
        p.add(6 * 4096).write_volatile(2); // inside, next page
        p.add(20 * 4096).write_volatile(3); // outside every texture
    }
    assert_eq!(heap.harvest_writes(), 2, "the two pages in the texture");
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(1), Range::new(at + 5 * 4096, 2 * 4096))]
    );
    assert_eq!(heap.harvest_writes(), 0, "reset over the texture's range");
    // The page outside was not read, so its bit is still set.
    let mut left = Vec::new();
    assert!(space.take_dirty(at, len, &mut left));
    assert_eq!(left, vec![(at + 20 * 4096, 4096)]);

    // The real probe, one `GetWriteWatch` call: a reservation made without
    // `MEM_WRITE_WATCH` (ERROR_INVALID_PARAMETER) is a class of its own, its
    // range is never read, and the probe reset nothing.
    assert!(space.is_watched(at));
    let plain = reserve(len, false);
    assert!(!space.is_watched(plain));
    assert_eq!(
        heap.register_texture(2, plain + 4096, 4096),
        SourceClass::TitleUnwatched
    );
    // SAFETY: committed memory of ours, 2 MiB.
    unsafe { (at as *mut u8).add(8 * 4096).write_volatile(9) };
    assert!(space.is_watched(at), "asking resets nothing");
    let mut left = Vec::new();
    assert!(space.take_dirty(at, len, &mut left));
    assert!(left.contains(&(at + 8 * 4096, 4096)), "{left:x?}");
    heap.harvest_writes();
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.refused, held), (0, 1), "no refusal: never asked");
}

/// `VICTORY_TITLE_LARGE_PAGES`: in a pool of 2 MiB pages the kernel says only
/// which of those were written. There the textures are looked at by content
/// (and nowhere else): a store beside one in the same large page marks nothing (the
/// release hook would upload stale bytes over the card's), a store inside one
/// marks its 4 KiB page, a landing of ours marks nothing, and a texture that
/// is gone is not read.
#[test]
fn a_texture_in_large_pages_is_marked_by_its_own_bytes_only() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    space.large.lock().unwrap().push((A2, 4 * MIB));
    let (t1, len) = (A2 + 0x1_0000, 0x4000);
    let write = |at: u64, v: u128| {
        space.bytes.lock().unwrap().insert(at, v);
        let page = at / (2 * MIB) * (2 * MIB);
        space.dirty.lock().unwrap().push((page, 2 * MIB));
    };
    // Filled before it is made: the first upload reads that.
    write(t1, 1);
    assert_eq!(heap.register_texture(1, t1, len), SourceClass::TitleLarge);
    card.engine().textures.watch(tex_id(1), Range::new(t1, len));
    assert_eq!(heap.harvest_writes(), 0);
    // The title writes all around it.
    write(t1 - 0x1000, 2);
    write(t1 + len, 2);
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 0);
    let plan = card.engine().begin_submission(1, &[]);
    assert!(plan.dirty_textures.is_empty(), "{:?}", plan.dirty_textures);
    // And into it, once: found once.
    write(t1 + 0x2000, 3);
    assert_eq!(heap.harvest_writes(), 1);
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 0);
    let plan = card.engine().begin_submission(2, &[]);
    assert_eq!(plan.dirty_textures.len(), 1, "{:?}", plan.dirty_textures);
    let (id, r) = &plan.dirty_textures[0];
    assert_eq!((*id, r.start), (tex_id(1), t1 + 0x2000));
    // A landing of ours over it (`vk_texback`).
    let ((), ours) = heap.own_write(t1, len, || {
        write(t1, 4);
        write(t1 + 0x3000, 4);
    });
    assert_eq!(ours, 2);
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 0);
    assert!(
        card.engine()
            .begin_submission(3, &[])
            .dirty_textures
            .is_empty()
    );
    // A store long after its heat ran out is the sweep's to find.
    write(t1 + 0x1000, 5);
    assert_eq!(heap.sweep_cold(), 1);
    // Two textures in one large page, one of them cold: what the hot pass
    // leaves aside is the sweep's, though the kernel's answer is used up.
    heap.set_tiers(2, 0);
    let t2 = A2 + 0x10_0000;
    for _ in 0..200 {
        heap.harvest_writes();
    }
    assert_eq!(
        heap.register_texture(2, t2, 0x1000),
        SourceClass::TitleLarge
    );
    write(t2, 7);
    write(t1, 7);
    assert_eq!(heap.harvest_writes(), 1, "the hot one");
    assert_eq!(heap.sweep_cold(), 1, "the cold one");
    assert_eq!(heap.sweep_cold(), 0);
    heap.forget_texture(2);
    // Gone: neither marked nor read.
    heap.forget_texture(1);
    write(t1, 6);
    space.large.lock().unwrap().clear();
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 0);
}

/// `VICTORY_VK_LARGE_SKIP_TEXBACK`: GPU-written `vk_texback` textures in
/// `TitleLarge` (`slot0` 2 MiB pages) are classified as `TitleLarge` but
/// skipped from content-print watching (both at creation via `skip_large` and
/// dynamically via `forget_large_texture`), while ordinary Class-A textures
/// (such as sampled-only 1D LUTs) in the same 2 MiB pool remain watched and
/// detect CPU writes identically.
#[test]
fn large_skip_texback_exempts_readback_targets_while_keeping_ordinary_textures_watched() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    space.large.lock().unwrap().push((A2, 4 * MIB));
    let water = A2 + 0x1_0000;
    let lut = A2 + 0x20_0000; // second 2 MiB page
    let water_late = A2 + 0x24_0000; // shares second 2 MiB page with `lut`
    let write = |at: u64, v: u128| {
        space.bytes.lock().unwrap().insert(at, v);
        let page = at / (2 * MIB) * (2 * MIB);
        space.dirty.lock().unwrap().push((page, 2 * MIB));
    };

    // Water RT|UAV texback target registered with `skip_large = true`:
    // still classified as `TitleLarge`, but NOT added to content-print ranges.
    assert_eq!(
        heap.register_texture_with_opts(1, water, 0x4_0000, true),
        SourceClass::TitleLarge
    );
    // Ordinary 1D LUT registered normally (`skip_large = false`): stays watched.
    assert_eq!(
        heap.register_texture_with_opts(2, lut, 0x2000, false),
        SourceClass::TitleLarge
    );
    // A texture initially watched, then exempted dynamically when texback attaches.
    assert_eq!(
        heap.register_texture_with_opts(3, water_late, 0x4_0000, false),
        SourceClass::TitleLarge
    );
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(water, 0x4_0000));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(lut, 0x2000));
    card.engine()
        .textures
        .watch(tex_id(3), Range::new(water_late, 0x4_0000));

    // Writes to the skipped water target's 2 MiB page do NOT hash or mark it.
    write(water, 10);
    write(water + 0x1_0000, 11);
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 0);
    let (h0, held0) = heap.class_harvest(SourceClass::TitleLarge);
    assert_eq!(held0, 2, "only `lut` and `water_late` are held");
    assert_eq!(h0.scanned_bytes, 0, "first 2 MiB page was never scanned");

    // Dynamic exemption via `forget_large_texture(3)` removes `water_late`
    // while keeping `lut` watched in the exact same 2 MiB page.
    heap.forget_large_texture(3);
    let (_, held1) = heap.class_harvest(SourceClass::TitleLarge);
    assert_eq!(held1, 1, "only `lut` remains held");

    // Writing to `water_late` (now exempted) and `lut` (still watched):
    // ONLY `lut` is marked; `water_late` is never hashed or marked!
    write(water_late, 20);
    write(lut, 30);
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 1);
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(plan.dirty_textures.len(), 1, "{:?}", plan.dirty_textures);
    assert_eq!(plan.dirty_textures[0].0, tex_id(2));
    assert_eq!(plan.dirty_textures[0].1.start, lut);

    // `own_writes` over the exempted water target skips hashing (0 pages
    // tracked in `prints`) and marks nothing.
    let ((), ours) = heap.own_write(water, 0x4_0000, || {
        write(water, 99);
    });
    assert_eq!(ours, 0);
    assert_eq!(heap.harvest_writes() + heap.sweep_cold(), 0);

    heap.forget_texture(2);
    space.large.lock().unwrap().clear();
}
