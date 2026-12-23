//! Arenas on the real card.

use super::*;

// ---- the real card ----

#[test]
fn gpu_vk_arenas_import_and_bar_placement_on_the_real_backend() {
    // The real `HostImport` and `BarArena` paths the fake can't cover: class
    // A over real host memory through `Backend::resolve`, and class C placed
    // by `platform::target` + `BarArena::place` (needs ReBAR; without it
    // `place_class_c` is None and only class A is checked).
    crate::gate::card("vk_arenas");
    let dir = tempfile::tempdir().unwrap();
    let cfg = victory_vk::backend::Config {
        vvl: false,
        heap_slots: victory_vk::desc::TITLE_SLOTS,
        sampler_slots: 4096,
        compile_threads: 1,
        cache_dir: dir.path().to_path_buf(),
        staging_slab: 64 << 20,
        staging_slabs: 2,
        fence_slots: 64,
        device_extra: Default::default(),
        hdr: None,
    };
    let backend: &'static victory_vk::backend::Backend =
        Box::leak(Box::new(victory_vk::backend::Backend::new(&cfg).unwrap()));
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));

    // Class A: the title's memory, imported when the card names it.
    let mem = victory_vk::platform::host_alloc((8 * MIB) as usize, true).unwrap();
    let at = mem.ptr as usize;
    arenas.on_reserved(at, mem.len, A_PROTECT, A_COMMIT);
    arenas.on_committed(at, mem.len);
    assert_eq!(arenas.counters().host_imports, 0);
    let mut snap = backend.addr();
    let got = backend
        .resolve(&mut snap, at as u64 + 0x1000, Some(64))
        .unwrap();
    assert_eq!(got.room, mem.len as u64 - 0x1000);
    assert_ne!(got.address, 0);
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, mem.len as u64));
    assert_eq!(backend.resolver.stats().missed(), 0);

    // Class C: a BarArena at the address `platform::target` found.
    if let Some(bar) =
        arenas.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
    {
        assert_eq!(bar % (64 << 10), 0);
        let mut snap = backend.addr();
        let got = backend.resolve(&mut snap, bar as u64, Some(4096)).unwrap();
        assert_eq!(got.room, 64 * MIB);
        assert_eq!(arenas.counters().bar_arenas, 1);
        // The title's own notices confirm it; the arena stays.
        arenas.on_reserved(bar, (64 * MIB) as usize, C_PROTECT, C_KIND);
        arenas.on_committed(bar, (64 * MIB) as usize);
        let mut snap = backend.addr();
        assert!(backend.resolve(&mut snap, bar as u64, Some(4096)).is_ok());
    }
    victory_vk::platform::host_free(mem);
}

#[test]
fn gpu_vk_heap_slabs_and_dedicated_blocks_import_on_the_real_backend() {
    // The real `HostImport` over the heap's own memory (real `VirtualAlloc2`
    // regions below 2^40): a buffer slab imports once however many buffers
    // name it, a dedicated block has its own import, a freed dedicated block
    // is homeless again. Prints the import times by size (the knob for the
    // slab size).
    crate::gate::card("vk_heap");
    let dir = tempfile::tempdir().unwrap();
    let cfg = victory_vk::backend::Config {
        vvl: false,
        heap_slots: victory_vk::desc::TITLE_SLOTS,
        sampler_slots: 4096,
        compile_threads: 1,
        cache_dir: dir.path().to_path_buf(),
        staging_slab: 64 << 20,
        staging_slabs: 2,
        fence_slots: 64,
        device_extra: Default::default(),
        hdr: None,
    };
    let backend: &'static victory_vk::backend::Backend =
        Box::leak(Box::new(victory_vk::backend::Backend::new(&cfg).unwrap()));
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        Arc::new(ViaGlue(arenas.clone())),
        vk_heap::Config {
            reserve: GIB,
            slab: 32 * MIB,
            dedicated: 8 * MIB,
        },
    );
    let timed = |at: u64, len: u64| {
        let start = std::time::Instant::now();
        let mut snap = backend.addr();
        let got = backend.resolve(&mut snap, at, Some(len)).expect("resolves");
        (got, start.elapsed())
    };
    let first = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let (got, t) = timed(first.at, 0x1000);
    eprintln!("import of a 32 MiB slab: {t:?}");
    assert!(got.room >= BUF);
    for _ in 0..50 {
        let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
        timed(b.at, BUF);
    }
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, 32 * MIB));
    // A dedicated block: its own import; sizes for the knob.
    let mut dedicated = Vec::new();
    for mib in [16u64, 64, 256] {
        let b = heap.alloc(mib * MIB, ALIGN, Purpose::Buffer).expect("room");
        let (_, t) = timed(b.at, 0x1000);
        eprintln!("import of a {mib} MiB block: {t:?}");
        dedicated.push(b);
    }
    let c = arenas.counters();
    assert_eq!(
        (c.host_imports, c.host_import_bytes),
        (4, (32 + 16 + 64 + 256) * MIB)
    );
    // Freed, a dedicated block is homeless: nothing names it any more.
    let gone = dedicated.pop().unwrap();
    assert!(heap.free(gone.at));
    let before = backend.resolver.stats().homeless;
    let mut snap = backend.addr();
    assert!(backend.resolve(&mut snap, gone.at, Some(0x1000)).is_err());
    assert_eq!(backend.resolver.stats().homeless, before + 1);
    assert_eq!(arenas.counters().host_imports, 3);
}
