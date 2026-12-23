//! Title memory above 2^40: slabs, big blocks, and when a freed one is used
//! again.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SpaceOp {
    Reserve {
        len: u64,
        lowest: u64,
        highest: u64,
        watch: bool,
    },
    Commit {
        at: u64,
        len: u64,
    },
    Decommit {
        at: u64,
        len: u64,
    },
}

/// An address space that hands out synthetic addresses, 64 KiB aligned,
/// inside the window it is asked for.
pub(super) struct FakeSpace {
    pub(super) next: Mutex<u64>,
    pub(super) ops: Mutex<Vec<SpaceOp>>,
    refuse: AtomicBool,
    commit_fails: AtomicBool,
    /// Pages the "CPU wrote": `take_dirty` hands out what lies in its range.
    pub(super) dirty: Mutex<Vec<(u64, u64)>>,
    /// WP-M20a: every range `take_dirty` was asked about, and the
    /// reservations `(base, len)` that are not write-watched (a range inside
    /// one is refused).
    pub(super) asked: Mutex<Vec<(u64, u64)>>,
    pub(super) unwatched: Mutex<Vec<(u64, u64)>>,
    /// Reservations the probe calls watched but whose reads the OS then
    /// refuses (freed and reused, say).
    pub(super) refuse_reads: Mutex<Vec<(u64, u64)>>,
    /// WP-M20d: while set, `take_dirty` waits (after setting `inside`): a
    /// sweep that is reading, for a test to run a pass beside.
    pub(super) hold: AtomicBool,
    pub(super) inside: AtomicBool,
}

impl FakeSpace {
    pub(super) fn new() -> Arc<FakeSpace> {
        Arc::new(FakeSpace {
            next: Mutex::new(0),
            ops: Mutex::new(Vec::new()),
            refuse: AtomicBool::new(false),
            commit_fails: AtomicBool::new(false),
            dirty: Mutex::new(Vec::new()),
            asked: Mutex::new(Vec::new()),
            unwatched: Mutex::new(Vec::new()),
            refuse_reads: Mutex::new(Vec::new()),
            hold: AtomicBool::new(false),
            inside: AtomicBool::new(false),
        })
    }

    /// The ranges `take_dirty` was asked about since the last call.
    pub(super) fn take_asked(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut *self.asked.lock().unwrap())
    }

    /// `(len, lowest, highest, watch)` of each reserve.
    fn reserves(&self) -> Vec<(u64, u64, u64, bool)> {
        self.ops
            .lock()
            .unwrap()
            .iter()
            .filter_map(|o| match o {
                SpaceOp::Reserve {
                    len,
                    lowest,
                    highest,
                    watch,
                } => Some((*len, *lowest, *highest, *watch)),
                _ => None,
            })
            .collect()
    }

    fn decommits(&self) -> Vec<(u64, u64)> {
        self.ops
            .lock()
            .unwrap()
            .iter()
            .filter_map(|o| match o {
                SpaceOp::Decommit { at, len } => Some((*at, *len)),
                _ => None,
            })
            .collect()
    }
}

impl Space for FakeSpace {
    fn is_watched(&self, at: u64) -> bool {
        !self
            .unwatched
            .lock()
            .unwrap()
            .iter()
            .any(|&(b, l)| at >= b && at < b + l)
    }
    fn take_dirty(&self, at: u64, len: u64, out: &mut Vec<(u64, u64)>) -> bool {
        self.asked.lock().unwrap().push((at, len));
        if self.hold.load(Relaxed) {
            self.inside.store(true, Relaxed);
            while self.hold.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let inside = |v: &Mutex<Vec<(u64, u64)>>| {
            v.lock()
                .unwrap()
                .iter()
                .any(|&(b, l)| at >= b && at < b + l)
        };
        if inside(&self.unwatched) || inside(&self.refuse_reads) {
            return false;
        }
        let mut d = self.dirty.lock().unwrap();
        let (mine, rest): (Vec<_>, Vec<_>) = d
            .drain(..)
            .partition(|&(s, l)| s >= at && s + l <= at + len);
        *d = rest;
        out.extend(mine);
        true
    }
    fn reserve(&self, len: u64, lowest: u64, highest: u64, watch: bool) -> Option<u64> {
        self.ops.lock().unwrap().push(SpaceOp::Reserve {
            len,
            lowest,
            highest,
            watch,
        });
        if self.refuse.load(Relaxed) {
            return None;
        }
        let mut next = self.next.lock().unwrap();
        let base = (*next).max(lowest).next_multiple_of(64 << 10);
        if base.checked_add(len)? > highest {
            return None;
        }
        *next = base + len;
        Some(base)
    }
    fn commit(&self, at: u64, len: u64) -> bool {
        self.ops.lock().unwrap().push(SpaceOp::Commit { at, len });
        !self.commit_fails.load(Relaxed)
    }
    fn decommit(&self, at: u64, len: u64) {
        self.ops.lock().unwrap().push(SpaceOp::Decommit { at, len });
    }
}

/// "After the card is past what was submitted": held until [`FakeLater::run`].
#[derive(Default)]
pub(super) struct FakeLater {
    queue: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

impl FakeLater {
    fn pending(&self) -> usize {
        self.queue.lock().unwrap().len()
    }

    /// The card passes everything: runs what was queued; how many.
    fn run(&self) -> usize {
        let q = std::mem::take(&mut *self.queue.lock().unwrap());
        let n = q.len();
        for f in q {
            f();
        }
        n
    }
}

impl Later for FakeLater {
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>) {
        self.queue.lock().unwrap().push(f);
    }
}

/// A heap over the attached glue and fakes.
pub(super) fn heap() -> (
    Heap,
    Arc<Arenas>,
    Arc<FakeCard>,
    Arc<FakeSpace>,
    Arc<FakeLater>,
) {
    let (arenas, card) = attached();
    let space = FakeSpace::new();
    let later = Arc::new(FakeLater::default());
    let heap = Heap::new(arenas.clone(), space.clone(), later.clone());
    (heap, arenas, card, space, later)
}

pub(super) const BUF: u64 = 0x2_0000;
pub(super) const ALIGN: u64 = 0x1_0000;

/// The finding, pinned: memory the glue was never told about (a Rust-heap
/// address in band 0x201, as in run 1117) resolves to nothing, and the
/// resolver counts it. Passes now and after: a block homed by the heap is
/// the other half.
#[test]
fn high_band_today_a_rust_heap_address_is_homeless() {
    let (_arenas, card) = attached();
    for at in [0x2010fd50000u64, 0x20108180000] {
        assert_eq!(card.resolve(at, 0x2_0000), Err(Miss::Homeless(at)));
    }
    assert_eq!(card.resolver.stats().homeless, 2);
    assert_eq!(card.count(|_| true), 0, "nothing was imported or placed");
}

#[test]
fn high_band_an_allocation_lands_in_the_window_below_2_40() {
    let (heap, _arenas, _card, space, _later) = heap();
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(b.at >= vk_heap::REGION_LOWEST && b.at + BUF <= vk_heap::REGION_HIGHEST);
    assert_eq!(b.at % ALIGN, 0);
    assert_eq!(b.len, BUF);
    heap.alloc(0x1000, 16, Purpose::Other).expect("room");
    heap.alloc(0x1000, 16, Purpose::Other).expect("room");
    let (lo, hi, r) = (
        vk_heap::REGION_LOWEST,
        vk_heap::REGION_HIGHEST,
        vk_heap::RESERVE,
    );
    assert_eq!(
        space.reserves(),
        vec![(r, lo, hi, false), (r, lo, hi, true)],
        "one region per purpose, once, in the window; only `Other` is write-watched"
    );
    assert!(heap.owns(b.at));
}

#[test]
fn high_band_the_glue_homes_an_allocation_as_class_a_and_it_resolves() {
    let (heap, arenas, card, _space, _later) = heap();
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let (r, home) = card.lookup(b.at).expect("the block is homed");
    assert_eq!(home.class, Class::InPlace);
    assert!(r.start <= b.at && b.at + BUF <= r.end);
    assert_eq!(r.end - r.start, vk_heap::SLAB, "one home per slab");
    assert_eq!(
        card.imports().len(),
        0,
        "nothing is imported before it is named"
    );
    let got = card.resolve(b.at + 0x10, 0x100).expect("through the hook");
    assert!(got.room >= BUF - 0x10);
    let imports = card.imports();
    assert_eq!(
        imports
            .iter()
            .map(|&(_, at, len)| (at, len))
            .collect::<Vec<_>>(),
        vec![(r.start, vk_heap::SLAB)],
        "one import over the whole slab"
    );
    assert!(
        matches!(card.resolve(r.end - 0x10, 0x100), Err(Miss::Straddles(_))),
        "a range past the slab is refused"
    );
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, vk_heap::SLAB));
    assert_eq!(
        card.resolver.stats().missed(),
        1,
        "only the one past the slab"
    );
}

#[test]
fn high_band_one_slab_is_imported_once_for_many_allocations() {
    let (heap, arenas, card, _space, _later) = heap();
    let blocks: Vec<_> = (0..100)
        .map(|_| heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room"))
        .collect();
    for b in &blocks {
        card.resolve(b.at, BUF).expect("resolves");
    }
    assert_eq!(card.imports().len(), 1, "100 buffers, one slab, one import");
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, vk_heap::SLAB));
    assert_eq!(heap.counters().slabs, 1);
}

#[test]
fn high_band_a_slab_is_committed_whole_so_it_never_regrows() {
    let (heap, arenas, card, space, _later) = heap();
    let first = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let slab = card.lookup(first.at).expect("homed").0;
    let rec = arenas.reservation(slab.start as usize).expect("recorded");
    assert_eq!(rec.committed, vec![Range::new(slab.start, vk_heap::SLAB)]);
    assert!(
        space.ops.lock().unwrap().contains(&SpaceOp::Commit {
            at: slab.start,
            len: vk_heap::SLAB
        }),
        "the OS commit is the whole slab"
    );
    card.resolve(first.at, BUF).expect("resolves");
    for _ in 0..50 {
        let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
        card.resolve(b.at, BUF).expect("resolves");
    }
    assert_eq!(card.imports().len(), 1);
    assert_eq!(
        card.count(|o| matches!(o, Op::RemoveArena(_))),
        0,
        "no growth, no unbind"
    );
}

#[test]
fn high_band_buffer_and_other_allocations_do_not_share_slabs() {
    let (heap, arenas, card, _space, _later) = heap();
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let other = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    let (rb, ro) = (
        card.lookup(buf.at).unwrap().0,
        card.lookup(other.at).unwrap().0,
    );
    assert!(rb.end <= ro.start || ro.end <= rb.start, "two slabs");
    card.resolve(buf.at, BUF).expect("resolves");
    assert_eq!(
        card.imports()
            .iter()
            .map(|&(_, at, _)| at)
            .collect::<Vec<_>>(),
        vec![rb.start],
        "naming a buffer imports its slab only"
    );
    assert_eq!(arenas.counters().host_import_bytes, vk_heap::SLAB);
    assert_eq!(
        card.registered_ids().len(),
        1,
        "the other slab has no object"
    );
}

#[test]
fn high_band_a_freed_block_is_not_reused_until_the_card_is_past_it() {
    let (heap, _arenas, _card, _space, later) = heap();
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(heap.free(a.at));
    assert_eq!(heap.counters().pending_frees, 1);
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert_ne!(b.at, a.at, "the card may still read the freed block");
    assert!(later.run() >= 1, "the free waited for the card");
    assert_eq!(heap.counters().pending_frees, 0);
    let c = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(c.at, a.at, "a freed block is used before the slab grows");
}

#[test]
fn high_band_a_freed_block_leaves_the_slab_home_in_place() {
    let (heap, _arenas, card, _space, later) = heap();
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    card.resolve(a.at, BUF).expect("resolves");
    assert!(heap.free(a.at));
    later.run();
    assert_eq!(
        card.count(|o| matches!(o, Op::RemoveArena(_) | Op::Retire { .. })),
        0,
        "a slab block's free touches nothing of the card's"
    );
    assert!(card.resolve(a.at, 0x100).is_ok(), "the slab stays imported");
    assert_eq!(card.imports().len(), 1);
}

#[test]
fn high_band_a_big_block_has_its_own_home_and_it_goes_when_freed_and_reuse_is_not_stale() {
    let (heap, _arenas, card, space, later) = heap();
    let big = 16 * MIB;
    let b = heap.alloc(big, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(heap.counters().dedicated, 1);
    let (r, _) = card.lookup(b.at).expect("homed");
    assert_eq!(
        (r.start, r.end - r.start),
        (b.at, big),
        "its own reservation"
    );
    let first = card.resolve(b.at, 0x1000).expect("resolves");
    assert_eq!(
        card.imports()
            .iter()
            .map(|&(_, at, len)| (at, len))
            .collect::<Vec<_>>(),
        vec![(b.at, big)]
    );
    assert!(heap.free(b.at));
    assert!(card.lookup(b.at).is_none(), "the home goes with the free");
    let retired = card.retired();
    assert_eq!(retired.len(), 1, "its import is retired");
    assert_eq!(retired[0].1, EPOCH, "at the latest submitted epoch");
    assert!(
        space.decommits().is_empty(),
        "not before the card is past it"
    );
    assert!(later.pending() >= 1);
    later.run();
    assert_eq!(space.decommits(), vec![(b.at, big)]);
    assert_eq!(heap.counters().dedicated, 0);
    // The same address again: a new home and a new import, nothing stale.
    let c = heap.alloc(big, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(c.at, b.at, "the freed range is reused");
    let second = card.resolve(c.at, 0x1000).expect("resolves");
    assert_eq!(card.imports().len(), 2);
    assert_ne!(second.arena, first.arena, "arena ids are never reused");
    assert_ne!(second.address, first.address, "the new import, not the old");
}

#[test]
fn high_band_a_foreign_free_is_refused() {
    let (heap, _arenas, card, _space, _later) = heap();
    assert!(!heap.free(0x2010fd50000), "a Rust heap address");
    assert!(!heap.owns(0x2010fd50000));
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(heap.owns(a.at));
    assert!(heap.free(a.at));
    assert!(!heap.free(a.at), "a double free");
    assert!(!heap.free(a.at + 0x10), "inside a block is not a block");
    assert_eq!(
        heap.counters().foreign_frees,
        2,
        "inside the region, not a live block; a Rust address is not counted"
    );
    assert_eq!(heap.counters().frees, 1);
    assert_eq!(card.count(|_| true), 0, "the card was not touched");
}

#[test]
fn high_band_fresh_blocks_say_so_and_reused_ones_do_not() {
    let (heap, _arenas, _card, _space, later) = heap();
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(
        a.fresh && b.fresh,
        "new pages are zero: no need to zero them"
    );
    assert!(heap.free(a.at));
    later.run();
    let c = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(c.at, a.at);
    assert!(!c.fresh, "a reused block holds the old bytes");
    assert_eq!(heap.counters().fresh, 2);
}

#[test]
fn high_band_no_room_is_a_counted_refusal_not_a_panic() {
    let (heap, arenas, card, space, _later) = heap();
    space.refuse.store(true, Relaxed);
    assert!(heap.alloc(BUF, ALIGN, Purpose::Buffer).is_none());
    assert_eq!(heap.counters().refused, 1);
    space.refuse.store(false, Relaxed);
    space.commit_fails.store(true, Relaxed);
    assert!(heap.alloc(BUF, ALIGN, Purpose::Buffer).is_none());
    let c = heap.counters();
    assert_eq!((c.refused, c.allocs, c.slabs, c.live_bytes), (2, 0, 0, 0));
    assert_eq!(card.count(|_| true), 0);
    assert_eq!(
        arenas.counters(),
        Counters::default(),
        "no slab was reported"
    );
}

#[test]
fn high_band_the_counters_follow_alloc_and_free() {
    let (heap, _arenas, _card, _space, later) = heap();
    let big = 16 * MIB;
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let _b = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    let c = heap.alloc(big, ALIGN, Purpose::Buffer).expect("room");
    let k = heap.counters();
    assert_eq!((k.allocs, k.frees, k.refused, k.fresh), (3, 0, 0, 3));
    assert_eq!(k.live_bytes, 2 * BUF + big);
    assert_eq!((k.slabs, k.slab_bytes), (2, 2 * vk_heap::SLAB));
    assert_eq!((k.dedicated, k.dedicated_bytes), (1, big));
    assert_eq!(k.pending_frees, 0);
    assert!(heap.free(a.at));
    assert!(heap.free(c.at));
    let k = heap.counters();
    assert_eq!((k.frees, k.pending_frees), (2, 2));
    assert_eq!(k.live_bytes, BUF, "a freed block is no longer live");
    later.run();
    let k = heap.counters();
    assert_eq!(k.pending_frees, 0);
    assert_eq!((k.dedicated, k.dedicated_bytes), (0, 0));
    assert_eq!(
        (k.slabs, k.slab_bytes),
        (2, 2 * vk_heap::SLAB),
        "slabs stay"
    );
}

#[test]
fn high_band_only_what_the_card_can_name_is_routed_to_the_region() {
    assert_eq!(
        vk_heap::route(xmem(attrs(1), None), true),
        Route::Region(Purpose::Other),
        "graphics memory"
    );
    assert_eq!(
        vk_heap::route(Path::CreateHeap, true),
        Route::Region(Purpose::Buffer)
    );
    assert_eq!(
        vk_heap::route(Path::AllocateUpload, true),
        Route::Region(Purpose::Buffer)
    );
    assert_eq!(vk_heap::route(Path::DescriptorHeap, true), Route::Rust);
    assert_eq!(
        vk_heap::route(Path::XMemAlloc32Bit, true),
        Route::Rust,
        "already an XMemVirtualAlloc, already homed"
    );
    for p in [
        xmem(attrs(1), None),
        xmem(attrs(0), Some(Purpose::Buffer)),
        Path::CreateHeap,
        Path::AllocateUpload,
    ] {
        assert_eq!(vk_heap::route(p, false), Route::Rust, "not vk: as before");
    }
}

/// XMem allocation attributes of the title's D3D allocator with this memory
/// type (xmem.h: object type 0-13, page size 14-15, allocator id 16-23,
/// alignment 24-28, memory type 29-32, 32-bit mapping 33).
fn attrs(memory_type: u64) -> u64 {
    128 << 16 | 1 << 14 | 16 << 24 | memory_type << 29
}

fn xmem(attributes: u64, purpose: Option<Purpose>) -> Path {
    Path::XMemAllocDefault {
        attributes,
        purpose,
    }
}

/// `XMemAllocDefault` is most of the title's CPU heap: it takes the region
/// only for a caller that says what it is for, or a graphics memory type
/// (xmem.h `XALLOC_MEMTYPE_*`: 0 is the cacheable CPU heap, 1-6 and 0xA-0xC
/// graphics, 7-9 physical).
#[test]
fn high_band_the_title_cpu_heap_stays_in_the_rust_heap() {
    // A cacheable CPU allocation, and the physical types: the Rust heap.
    for t in [0u64, 7, 8, 9, 0xd, 0xf] {
        assert_eq!(
            vk_heap::route(xmem(attrs(t), None), true),
            Route::Rust,
            "type {t:#x}"
        );
    }
    // Every graphics type: the region, as `Other` (watched) with no purpose.
    for t in [1u64, 2, 3, 4, 5, 6, 0xa, 0xb, 0xc] {
        assert_eq!(
            vk_heap::route(xmem(attrs(t), None), true),
            Route::Region(Purpose::Other),
            "type {t:#x}"
        );
    }
    // A caller that set a purpose (for_resource around the title's hook): its
    // region, whatever the type.
    for t in [0u64, 1, 7] {
        assert_eq!(
            vk_heap::route(xmem(attrs(t), Some(Purpose::Buffer)), true),
            Route::Region(Purpose::Buffer)
        );
        assert_eq!(
            vk_heap::route(xmem(attrs(t), Some(Purpose::Other)), true),
            Route::Region(Purpose::Other)
        );
    }
    // The 32-bit mapping is an XMemVirtualAlloc, already homed.
    assert_eq!(
        vk_heap::route(xmem(attrs(1) | 1 << 33, Some(Purpose::Buffer)), true),
        Route::Rust
    );
    assert_eq!(vk_heap::memory_type(attrs(0xa)), 0xa);
    assert_eq!(vk_heap::memory_type(attrs(0xf) | 1 << 33), 0xf);
}

#[test]
fn high_band_harvest_times_are_counted() {
    let t = vk_heap::HarvestTimes::new();
    assert_eq!(t.snapshot(), (0, 0, 0));
    t.record(5);
    t.record(40);
    t.record(7);
    assert_eq!(t.snapshot(), (3, 52, 40), "calls, total µs, longest µs");
}

/// WP-M18b: which region an address is in, lock-free; a texture over the
/// unwatched `Buffer` region is counted, one over `Other`, class B, a class A
/// reservation elsewhere or the Rust heap is not.
#[test]
fn high_band_a_texture_over_buffer_region_memory_is_counted_and_others_are_not() {
    let (heap, _arenas, _card, _space, _later) = heap();
    let counted = vk_heap::UnwatchedTextures::new();
    // Before any region exists nothing is ours, so nothing is counted.
    assert_eq!(heap.purpose_of(A), None);
    assert!(!counted.note(&heap, A + 0x1000, 0x4000, 28));
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let other = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    assert_eq!(heap.purpose_of(buf.at), Some(Purpose::Buffer));
    assert_eq!(heap.purpose_of(other.at), Some(Purpose::Other));
    for at in [A, P, 0x2010fd50000] {
        assert_eq!(heap.purpose_of(at), None, "{at:#x}");
    }
    assert!(counted.note(&heap, buf.at + 0x1000, 0x4000, 28));
    assert!(counted.note(&heap, buf.at, 0x2_0000, 71));
    assert!(!counted.note(&heap, other.at, 0x4000, 28), "watched");
    assert!(!counted.note(&heap, P, 0x4000, 28), "class B");
    assert!(!counted.note(&heap, A, 0x4000, 28), "a class A reservation");
    assert!(!counted.note(&heap, 0x2010fd50000, 0x4000, 28), "Rust heap");
    assert_eq!(counted.snapshot(), (2, 0x4000 + 0x2_0000));
}

#[test]
fn high_band_threads_allocating_and_freeing_agree_with_the_counters() {
    let (heap, _arenas, _card, _space, later) = heap();
    let heap = Arc::new(heap);
    let held: Vec<Vec<vk_heap::Block>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4u64)
            .map(|t| {
                let h = &heap;
                s.spawn(move || {
                    (0..60u64)
                        .map(|i| {
                            let purpose = if i % 2 == 0 {
                                Purpose::Buffer
                            } else {
                                Purpose::Other
                            };
                            h.alloc(ALIGN * (1 + (i + t) % 4), ALIGN, purpose)
                                .expect("room")
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let mut all: Vec<_> = held.iter().flatten().copied().collect();
    all.sort_by_key(|b| b.at);
    for w in all.windows(2) {
        assert!(
            w[0].at + w[0].len <= w[1].at,
            "{:?} overlaps {:?}",
            w[0],
            w[1]
        );
    }
    std::thread::scope(|s| {
        for part in &held {
            let h = &heap;
            s.spawn(move || {
                for b in part {
                    assert!(h.free(b.at));
                }
            });
        }
    });
    later.run();
    let k = heap.counters();
    assert_eq!((k.allocs, k.frees), (240, 240));
    assert_eq!((k.live_bytes, k.pending_frees, k.foreign_frees), (0, 0, 0));
}

// ---- the CPU's writes (the engine's texture index) ----

/// Under vk nothing else tells the engine the CPU wrote class A memory: the
/// write watch over the `Other` region does, once per `ExecuteCommandLists`.
#[test]
fn high_band_the_cpus_writes_to_texture_memory_mark_the_textures_over_them() {
    let (heap, _arenas, card, space, _later) = heap();
    // Only `Other` is watched: with just a buffer there is nothing to read.
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    space.dirty.lock().unwrap().push((buf.at, 0x1000));
    assert_eq!(heap.harvest_writes(), 0);
    space.dirty.lock().unwrap().clear();

    let tex = heap.alloc(MIB, ALIGN, Purpose::Other).expect("room");
    let id = victory_mem::TextureId(7);
    card.engine()
        .textures
        .watch(id, Range::new(tex.at + 0x2000, 0x4000));
    // WP-M20a: the watch is read over texture source ranges only.
    assert_eq!(
        heap.register_texture(7, tex.at + 0x2000, 0x4000),
        SourceClass::HeapOther
    );
    // The CPU wrote two pages inside the texture and one far away (outside
    // every texture: not read, so not found).
    space
        .dirty
        .lock()
        .unwrap()
        .extend([(tex.at + 0x3000, 0x2000), (tex.at + 0x8_0000, 0x1000)]);
    assert_eq!(heap.harvest_writes(), 2, "pages found");
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(id, Range::new(tex.at + 0x3000, 0x2000))],
        "the texture, with the part of the write inside it"
    );
    // The watch was reset: nothing new, nothing reported.
    assert_eq!(heap.harvest_writes(), 0);
    assert!(
        card.engine()
            .begin_submission(2, &[])
            .dirty_textures
            .is_empty()
    );
    let k = heap.counters();
    assert_eq!(
        (k.harvest_calls, k.harvest_runs, k.harvest_pages),
        (1, 1, 2)
    );
}

#[test]
fn high_band_a_wait_for_the_card_goes_through_the_glue_and_runs_at_once_without_one() {
    let (arenas, card) = attached();
    let ran = Arc::new(AtomicBool::new(false));
    let r = ran.clone();
    arenas.after_latest(Box::new(move || r.store(true, Relaxed)));
    assert!(!ran.load(Relaxed), "held for the card");
    assert_eq!(card.lock_violations.load(Relaxed), 0);
    assert_eq!(card.pass(), 1);
    assert!(ran.load(Relaxed));
    // No card yet: nothing was submitted, so nothing to wait for.
    let alone = Arenas::new();
    let r = Arc::new(AtomicBool::new(false));
    let r2 = r.clone();
    alone.after_latest(Box::new(move || r2.store(true, Relaxed)));
    assert!(r.load(Relaxed));
}

/// The real OS side on Windows: a region reserved with `MEM_WRITE_WATCH`
/// below 2^40, a slab committed in it, and the watch reading the CPU's
/// writes. The glue and the engine are the fakes'.
#[test]
fn high_band_a_real_write_watched_slab_reports_what_the_cpu_wrote() {
    let (arenas, card) = attached();
    let later = Arc::new(FakeLater::default());
    let cfg = vk_heap::Config {
        reserve: 256 * MIB,
        slab: 4 * MIB,
        dedicated: MIB,
    };
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        later.clone(),
        cfg,
    );
    let b = heap
        .alloc(0x10_0000 / 2, ALIGN, Purpose::Other)
        .expect("room");
    assert!(b.at >= vk_heap::REGION_LOWEST && b.at < vk_heap::REGION_HIGHEST);
    assert!(b.fresh);
    let p = b.at as *mut u8;
    // A texture over the whole block (WP-M20a: the watch is read over texture
    // source ranges only).
    assert_eq!(
        heap.register_texture(1, b.at, b.len),
        SourceClass::HeapOther
    );
    // Commit alone leaves nothing dirty.
    let after_commit = heap.harvest_writes();
    // SAFETY: the block is committed memory of ours, 512 KiB.
    unsafe {
        assert!(
            (0..b.len as usize)
                .step_by(4096)
                .all(|i| p.add(i).read() == 0)
        );
    }
    // Reading a fresh page the first time may count as a write (a demand-zero
    // page is mapped dirty): either way it is one report, and it resets.
    let after_reads = heap.harvest_writes();
    eprintln!("write watch: after commit {after_commit} pages, after first reads {after_reads}");
    let id = victory_mem::TextureId(1);
    card.engine().textures.watch(id, Range::new(b.at, b.len));
    // Drain what the first touches marked, then nothing is pending.
    card.engine().begin_submission(0, &[]);
    assert_eq!(heap.harvest_writes(), 0);
    // SAFETY: as above.
    unsafe {
        p.add(3 * 4096 + 5).write_volatile(1);
        p.add(9 * 4096).write_volatile(2);
        p.add(10 * 4096 + 4095).write_volatile(3);
    }
    assert_eq!(heap.harvest_writes(), 3, "three pages, two runs");
    let plan = card.engine().begin_submission(1, &[]);
    let got: Vec<_> = plan.dirty_textures.iter().map(|&(_, r)| r).collect();
    assert_eq!(
        got,
        vec![
            Range::new(b.at + 3 * 4096, 4096),
            Range::new(b.at + 9 * 4096, 2 * 4096)
        ]
    );
    assert_eq!(heap.harvest_writes(), 0, "the watch was reset");
    // The slab is homed for the card all the same.
    assert_eq!(card.lookup(b.at).expect("homed").1.class, Class::InPlace);
    let k = heap.counters();
    // The reads' report (when the OS counted them: one run of the block),
    // then the three written pages.
    assert_eq!(k.harvest_calls, 1 + u64::from(after_reads > 0));
    assert_eq!(k.harvest_pages, after_reads + 3);
}

/// What victory-hle's `XMemAllocDefault`/`XMemFreeDefault` call under vk: the
/// global heap over the real address space, the glue recording the block
/// (no card yet: it is replayed when the engine exists). In a child with
/// `VICTORY_BACKEND=vk` (the backend is chosen once per process).
#[test]
fn high_band_the_xmem_entry_points_take_the_title_heap_under_vk() {
    if !crate::backend::on() {
        crate::test_child::run_self_in_child(
            &[("VICTORY_BACKEND", "vk")],
            "the backend is chosen once per process",
        );
        return;
    }
    // The title's CPU heap (memory type 0) is not taken: the Rust heap answers,
    // and the probe counts it apart. Its frees take no lock.
    let rust0 = vk_heap::probe_counts(vk_heap::Probe::XMemRust);
    let refused0 = vk_heap::probe_counts(vk_heap::Probe::XMemRefused);
    let region0 = vk_heap::probe_counts(vk_heap::Probe::XMemRegion);
    let delta = |a: (u64, u64), b: (u64, u64)| (a.0 - b.0, a.1 - b.1);
    assert_eq!(crate::vk_heap_alloc(0x2000, 16, attrs(0)), None);
    crate::vk_heap_fell_back(0x2000, 0x2010fd50000, attrs(0));
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRust), rust0),
        (1, 0x2000)
    );
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRefused), refused0),
        (0, 0)
    );
    // A graphics allocation that fell back (the heap had no room) is a
    // refusal, counted apart.
    crate::vk_heap_fell_back(0x3000, 0x2010fd60000, attrs(1));
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRefused), refused0),
        (1, 0x3000)
    );
    // Graphics memory is.
    let at = crate::vk_heap_alloc(0x2_0000, 0x1_0000, attrs(1)).expect("heap memory") as u64;
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRegion), region0),
        (1, 0x2_0000)
    );
    assert!(at >= vk_heap::REGION_LOWEST && at + 0x2_0000 <= vk_heap::REGION_HIGHEST);
    assert_eq!(at % 0x1_0000, 0);
    assert!(vk_heap::owns(at));
    assert!(vk_heap::fresh_covers(at, 0x2_0000), "new pages: no zeroing");
    // The glue recorded the slab as a committed class A reservation.
    assert!(crate::vk_arenas::global().covers(at));
    // SAFETY: the block is committed memory of ours.
    unsafe { (at as *mut u32).write(7) };
    assert!(crate::vk_heap_free(at as usize));
    assert!(
        !crate::vk_heap_free(at as usize),
        "a second free is not ours"
    );
    assert!(!crate::vk_heap_free(0x2010fd50000), "a Rust heap address");
    // The purpose a caller names reaches the allocation (buffer slabs and
    // other slabs are different slabs).
    let other = crate::vk_heap_alloc(0x1_0000, 0x1_0000, attrs(1)).expect("heap memory") as u64;
    let buffer = vk_heap::with_purpose(Purpose::Buffer, || {
        // Even a CPU memory type: a call inside `with_purpose` is a resource's.
        crate::vk_heap_alloc(0x1_0000, 0x1_0000, attrs(0)).expect("heap memory") as u64
    });
    assert!(other.abs_diff(buffer) >= vk_heap::SLAB, "two regions");

    // "Fresh" counts only for a block allocated during this call: the title's
    // hook may hand out a piece of a block it got earlier (old bytes). Here
    // `buffer` was fresh (the last block this thread got), then the hook
    // returns a piece of it for a new resource with no new allocation.
    assert!(vk_heap::fresh_covers(buffer, 0x1_0000));
    vk_heap::with_purpose(Purpose::Buffer, || {});
    assert!(
        !vk_heap::fresh_covers(buffer, 0x1000),
        "no allocation in this call: not fresh"
    );
    // And an allocation inside the call does count.
    let again = vk_heap::with_purpose(Purpose::Buffer, || {
        crate::vk_heap_alloc(0x1_0000, 0x1_0000, attrs(0)).expect("heap memory") as u64
    });
    assert!(vk_heap::fresh_covers(again, 0x1_0000));
}

/// Waits through the glue, as the global heap does.
pub(super) struct ViaGlue(pub(super) Arc<Arenas>);

impl Later for ViaGlue {
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>) {
        self.0.after_latest(f);
    }
}
