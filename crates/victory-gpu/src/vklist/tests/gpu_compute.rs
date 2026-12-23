//! Dispatches on the card: constants, tables, root views, the memory path,
//! and a list run again.

use super::*;

/// In the child: the vk backend exists, and the arena glue is attached.
// vk-lead 12-02 (rung 1, run 1114): the vk backend gives the translator its host wave (the
// card's widest subgroup), as the D3D12 host does at its device; it was 0 under vk, so console
// wave64 compute programs never got their 32-lane forms. Fails on the code before (0).
#[test]
fn gpu_vk_the_backend_gives_the_translator_its_host_wave() {
    if !in_vk("gpu_vk_the_backend_gives_the_translator_its_host_wave") {
        return;
    }
    backend();
    let lanes = crate::backend::HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed);
    assert!(lanes == 32 || lanes == 64, "host wave {lanes}");
}

// P5, vk-lead 12-02: a list made and recorded through the vtables (root constants, a table
// whose entry is a UAV in the title's descriptor heap, a root UAV) dispatches a compute PSO
// that writes into class A memory through both. Executed on a queue, a title fence behind it
// reaches its value, and the bytes the shader wrote are in the title's memory. The user
// data is the table's byte offset (heap slot 5 = 160) and the constants; VVL clean.
#[test]
fn gpu_vk_list_dispatches_with_constants_a_table_and_a_root_uav() {
    if !in_vk("gpu_vk_list_dispatches_with_constants_a_table_and_a_root_uav") {
        return;
    }
    backend();
    let base = title();
    let heap = make_heap(256, base);
    let (via_table, via_root) = (base + 0x20000, base + 0x30000);
    put_words(via_table, &[0xdead_beef; 64]);
    put_words(via_root, &[0xdead_beef; 64]);
    create_raw_uav(heap.handle(5), via_table as u64, 64);

    let container = b"p5 test container: table, constants and a root UAV".to_vec();
    prime_translation(
        "compute",
        &container,
        translated(
            hex(CS_TABLE),
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 0, RootType::Constants, 1),
                user(2, 0, RootType::Constants, 2),
                user(4, 1, RootType::Table, 0),
            ],
            vec![],
            vec![2],
        ),
    );
    let pso = compute_pso(&container);
    let before = counts();
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    set_pipeline(l, pso);
    set_heaps(l, &[heap.this]);
    compute_constants(l, 0, &[7, 100, 1000]);
    compute_table(l, 1, heap.handle(5));
    compute_uav(l, 2, via_root as u64);
    dispatch(l, 1, 1, 1);
    assert_eq!(close(l), S_OK);
    run(&[l]);

    let want_table: Vec<u32> = (0..64).map(|i| i * 7 + 100).collect();
    let want_root: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    assert_eq!(get_words(via_table, 64), want_table, "through the table");
    assert_eq!(get_words(via_root, 64), want_root, "through the root UAV");
    let after = counts();
    assert_eq!(after.dispatches - before.dispatches, 1);
    assert_eq!(after.executed - before.executed, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(
        after.unset_args, before.unset_args,
        "every argument was set"
    );
    assert_eq!(after.outside_heaps, before.outside_heaps);
    assert_eq!(after.view_misses, before.view_misses);
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    drop(heap);
    vvl_clean();
}

/// The console program of the memory-path test (GFX10 words, one thread, wave32): the title
/// address comes in user SGPRs s0 (low dword) and s1 (high byte) and is copied to v[2:3];
/// `global_load_dword v1, v[2:3], off` reads the title dword there, `v1 += 1`, and
/// `global_store_dword v[2:3], v1, off offset:4` writes it 4 bytes on.
fn memory_path_program() -> victory_shader::native::NativeProgram {
    use victory_shader::native::{ComputeIo, NativeProgram, RootParam, StageIo};
    let words: [u32; 9] = [
        0x7E04_0200, // v_mov_b32 v2, s0
        0x7E06_0201, // v_mov_b32 v3, s1
        0xDC30_8000, // global_load_dword v1, v[2:3], off (saddr 125 = no SGPR base, GFX10)
        0x017D_0002,
        0xBF8C_0F70, // s_waitcnt vmcnt(0) lgkmcnt(15) expcnt(7)
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xDC70_8004, // global_store_dword v[2:3], v1, off offset:4
        0x007D_0102,
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The host shader the translator makes of a console program: `emit::translate`'s steps
/// from the parsed program on, for a program that has no container of its own.
fn translate_native(native: &victory_shader::native::NativeProgram) -> HostShader {
    use victory_shader::{Container, emit, io, resource, spill, structure};
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
    };
    let p = spill::build(native).expect("spill::build");
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
        .expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let st = st.expect("structure");
    emit::emit(&c, native, &p, &st, &io, &res).expect("emit")
}

// vk-lead (memory path, 12-03): a translated compute shader that reads a title dword by its
// 40-bit address (`global_load`), adds 1 and stores it 4 bytes on (`global_store`), lowers to
// the memory directory (root SRV `SLOT_MEMORY`, fault list `SLOT_FAULTS`, the user word
// `USER_MEMORY_BASE`) and runs under vk: the title's bytes are read and written through the
// path, nothing is skipped, the calls are bound and VVL is clean.
#[test]
fn gpu_vk_a_shader_reads_and_writes_title_memory_by_address() {
    if !in_vk("gpu_vk_a_shader_reads_and_writes_title_memory_by_address") {
        return;
    }
    backend();
    let at = low_title() + 0x40000;
    let (lo, hi) = (at as u64 as u32, (at as u64 >> 32) as u32);
    assert!(hi < 256, "a 40-bit title address: {at:#x}");
    put_words(at, &[41, 0]);

    let host = translate_native(&memory_path_program());
    assert!(host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY));
    assert!(host.root_uavs.contains(&victory_shader::emit::SLOT_FAULTS));
    let container = b"memory path test container: a global load, +1, a global store".to_vec();
    prime_translation(
        "compute",
        &container,
        Translated {
            host,
            used: Vec::new(),
            stores: true,
        },
    );
    let pso = compute_pso(&container);
    let before = counts();
    let bound_before = crate::vk_mempath::counts()[0];
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    set_pipeline(l, pso);
    compute_constants(l, 0, &[lo, hi]);
    dispatch(l, 1, 1, 1);
    assert_eq!(close(l), S_OK);
    run(&[l]);

    assert_eq!(get_words(at, 2), [41, 42], "read 41, wrote 42 at +4");
    let after = counts();
    assert_eq!(after.dispatches - before.dispatches, 1);
    assert_eq!(after.executed - before.executed, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert!(
        crate::vk_mempath::counts()[0] > bound_before,
        "the memory path's calls were bound"
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// r1q (run 1134: a pixel shader's bound tables read "never written" at Draw; Neon 12-03:
// the title may write a table's records after the Draw that binds it, before the Execute,
// and H08's sync at Execute is what mirrors them). A table the mirror has not written at
// Draw is counted, never skipped or mirrored there; a record the title writes into its heap
// as raw bytes after the Draw is mirrored by the Execute's sync and the dispatch writes
// through it; an empty table's dispatch still runs (it reads a null).
#[test]
fn gpu_vk_a_table_written_after_the_draw_is_mirrored_by_the_executes_sync() {
    if !in_vk("gpu_vk_a_table_written_after_the_draw_is_mirrored_by_the_executes_sync") {
        return;
    }
    backend();
    let base = title();
    let heap = make_heap(256, base);
    assert_eq!(
        heap.start, base as u64,
        "the heap lies at its title address"
    );
    let (via_table, via_root) = (base + 0x20000, base + 0x30000);
    put_words(via_table, &[0xdead_beef; 64]);
    put_words(via_root, &[0xdead_beef; 64]);
    create_raw_uav(heap.handle(5), via_table as u64, 64);

    let container = b"r1q test container: a late table and an empty one".to_vec();
    prime_translation(
        "compute",
        &container,
        translated(
            hex(CS_TABLE),
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 0, RootType::Constants, 1),
                user(2, 0, RootType::Constants, 2),
                user(4, 1, RootType::Table, 0),
            ],
            vec![],
            vec![2],
        ),
    );
    let pso = compute_pso(&container);
    let before = counts();
    let late_before = COUNTS[C::LateTables as usize].load(Relaxed);
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    set_pipeline(l, pso);
    set_heaps(l, &[heap.this]);
    compute_constants(l, 0, &[7, 100, 1000]);
    compute_uav(l, 2, via_root as u64);
    compute_table(l, 1, heap.handle(41));
    dispatch(l, 1, 1, 1);
    compute_table(l, 1, heap.handle(100));
    dispatch(l, 1, 1, 1);
    assert_eq!(close(l), S_OK);
    assert!(crate::vkdesc::kind_at(41).is_none(), "not mirrored at Draw");
    // The title writes slot 41's record as raw bytes after the Draw, before the Execute.
    // SAFETY: both records lie inside the heap's 256 slots of title memory.
    unsafe {
        std::ptr::copy_nonoverlapping(
            heap.handle(5) as usize as *const u8,
            heap.handle(41) as usize as *mut u8,
            32,
        )
    };
    run(&[l]);

    let want_table: Vec<u32> = (0..64).map(|i| i * 7 + 100).collect();
    assert_eq!(
        get_words(via_table, 64),
        want_table,
        "through the slot written after the Draw, mirrored by the Execute's sync"
    );
    let after = counts();
    assert_eq!(after.dispatches - before.dispatches, 2);
    assert_eq!(after.skipped, before.skipped, "nothing is skipped at Draw");
    assert_eq!(
        COUNTS[C::LateTables as usize].load(Relaxed) - late_before,
        2,
        "both tables were looked up"
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    drop(heap);
    vvl_clean();
}

// P5, vk-lead 12-02 (re-execution, rung 0 run 1113): a closed list runs again on every
// Execute until it is reset, reading the title's memory as it is then (the second run sees
// the new source); named twice in one call it runs twice; a Reset then a new recording runs;
// a list released unsubmitted, open or closed, one reset while closed, and one released
// while its executions are in flight, give their arena back (`CmdArenaPool::counts`). The
// old code refused the second Execute (dst kept the first source).
#[test]
fn gpu_vk_a_closed_list_runs_again_until_reset_and_gives_its_arena_back() {
    if !in_vk("gpu_vk_a_closed_list_runs_again_until_reset_and_gives_its_arena_back") {
        return;
    }
    let b = backend();
    let base = title();
    let (src, dst) = (base + 0x40000, base + 0x41000);
    put_words(src, &(0..32).map(|i| 0x500 + i).collect::<Vec<_>>());
    put_words(dst, &[0; 8]);
    let pso = bias_pso(b"p5 test container: bias (twice)");
    let a = allocator();
    let record = |l: This| {
        compute_srv(l, 3, src as u64);
        compute_uav(l, 2, dst as u64);
        dispatch(l, 1, 1, 1);
        assert_eq!(close(l), S_OK);
    };

    // Released unsubmitted, open then closed: the arena is back at once.
    assert_eq!(arenas_out(b), 0);
    let l = new_list(a, pso);
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "a recording holds one"
    );
    assert_eq!(release(l), 0);
    assert_eq!(
        arenas_out(b),
        0,
        "an open list released gives its arena back"
    );
    let l = new_list(a, pso);
    record(l);
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "a closed one still holds it"
    );
    assert_eq!(release(l), 0);
    assert_eq!(
        arenas_out(b),
        0,
        "a closed list released gives its arena back"
    );
    // Reset while closed: the old recording goes, a new one holds one arena.
    let l = new_list(a, pso);
    record(l);
    assert_eq!(reset(l, a, pso), S_OK);
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "the reset begins one"
    );
    assert_eq!(close(l), S_OK);
    assert_eq!(release(l), 0);
    assert_eq!(arenas_out(b), 0, "a reset closed list gave its arena back");

    // Executed: runs; executed again without a Reset it runs again (counted), reading
    // the source as it is now.
    let before = counts();
    let l = new_list(a, pso);
    record(l);
    run(&[l]);
    assert_eq!(
        get_words(dst, 8),
        (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
    );
    let n = counts();
    assert_eq!(
        (n.executed - before.executed, n.twice - before.twice),
        (1, 0)
    );
    put_words(src, &(0..32).map(|i| 0x900 + i).collect::<Vec<_>>());
    run(&[l]);
    assert_eq!(
        get_words(dst, 8),
        (0..8).map(|i| 0x900 + i).collect::<Vec<_>>(),
        "the second Execute ran the list again"
    );
    let n = counts();
    assert_eq!(
        (n.executed - before.executed, n.twice - before.twice),
        (2, 1)
    );
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "executed, the list still holds its one arena"
    );
    // The same list twice in one call: twice. Reset and record again first.
    put_words(dst, &[0; 8]);
    put_words(src, &(0..32).map(|i| 0x500 + i).collect::<Vec<_>>());
    assert_eq!(reset(l, a, pso), S_OK);
    record(l);
    run(&[l, l]);
    let n = counts();
    assert_eq!(
        (n.executed - before.executed, n.twice - before.twice),
        (4, 2),
        "a recorded list runs, and named twice in a call it runs twice"
    );
    assert_eq!(
        get_words(dst, 8),
        (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
    );
    // Released while executions are in flight: the arena comes back once they pass.
    let (q, f) = (queue(0), fence());
    execute_lists(q, &[l, l, l]);
    assert_eq!(queue_signal(q, f, 1), S_OK);
    assert_eq!(release(l), 0);
    assert!(within(Duration::from_secs(10), || completed(f) == 1));
    assert_eq!(
        arenas_out(b),
        0,
        "a list released in flight gives its arena back after its last execution"
    );
    for o in [f, q, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P5, vk-lead 12-02: `ViewBias` for root views at addresses ending in 4 and c (the RT
// builder's counters): the shader is given the view from the 16 bytes below the address
// and the bias (4, 12) as user data, and reads the dword the title's address names.
#[test]
fn gpu_vk_root_views_at_unaligned_addresses_get_their_bias() {
    if !in_vk("gpu_vk_root_views_at_unaligned_addresses_get_their_bias") {
        return;
    }
    backend();
    let base = title();
    let src = base + 0x50000;
    let (dst1, dst2) = (base + 0x51000, base + 0x52000);
    put_words(src, &(0..32).map(|i| 0x1000 + i).collect::<Vec<_>>());
    put_words(dst1, &[0xdead_beef; 8]);
    put_words(dst2, &[0xdead_beef; 8]);
    let pso = bias_pso(b"p5 test container: bias");
    let a = allocator();
    let l = new_list(a, pso);
    for (view, dst) in [(src + 4, dst1), (src + 0xc, dst2)] {
        compute_srv(l, 3, view as u64);
        compute_uav(l, 2, dst as u64);
        dispatch(l, 1, 1, 1);
    }
    assert_eq!(close(l), S_OK);
    run(&[l]);
    assert_eq!(
        get_words(dst1, 8),
        (0..8).map(|i| 0x1001 + i).collect::<Vec<_>>(),
        "a view at an address ending in 4"
    );
    assert_eq!(
        get_words(dst2, 8),
        (0..8).map(|i| 0x1003 + i).collect::<Vec<_>>(),
        "a view at an address ending in c"
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}
