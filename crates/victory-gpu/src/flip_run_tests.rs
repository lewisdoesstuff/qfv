//! The K/P flip harness, run on the device (cpath 11-29; `pipeline`'s
//! `flip_tests` has the fixture): a title compute pipeline driven as the
//! title drives it (a descriptor heap, views in its slots, a table, a
//! dispatch, lists submitted and fenced), through `draw::State::tables` and
//! `bind`, while the switches `VICTORY_AB` names flip between submissions
//! with earlier ones still in flight. Every dispatch's output is compared
//! with what the same dispatch wrote with all of them off.
//!
//! `VICTORY_FLIP_CONTAINER=<a .cdxil> VICTORY_RECORD_ROOTS=1
//! VICTORY_SLOT_VIEW=1 VICTORY_AB=100000,VICTORY_ROOTS_K,VICTORY_ROOTS_P[,..]`;
//! skipped without any of them or without a host device. GPU test: one at a
//! time, with a timeout (`AGENTS.md`).
//!
//! The fixture's table is the one `flip_fixture_reads_what_it_says` lists
//! for ColorPicker:CS_SetPickedColors (9f1f02d6a35cd506): slot 0 a buffer
//! read (8-byte elements), slot 1 a buffer written (4-byte), slot 2
//! constants. Each dispatch has buffers and constants of its own, so a view
//! or root bound from another dispatch (a stale count, a stale address) shows
//! in its output.

use super::*;
use crate::object::slot;

/// Dispatches, each with its own inputs and output.
const DISPATCHES: usize = 24;
/// Dispatches a list.
const PER_LIST: usize = 3;
/// Submissions in flight at most.
const IN_FLIGHT: usize = 4;
const READ_ELEMENTS: u32 = 64;
const WRITE_ELEMENTS: u32 = 256;
const CONSTANT_BYTES: u32 = 256;

#[repr(C)]
struct Bytecode {
    code: *const u8,
    size: usize,
}

/// `pipeline::ComputeHead`'s layout.
#[repr(C)]
struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// `descriptor::HeapDesc`'s layout, and the zeros after it that tell the
/// heap it is not placed.
#[repr(C)]
struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
    after: [u64; 4],
}

/// A title buffer of `bytes` and its memory.
fn buffer(bytes: u64) -> (This, *mut u8) {
    let r = crate::resource::test_buffer(bytes);
    let mut at = std::ptr::null_mut();
    let map = slot::<extern "system" fn(This, u32, *const std::ffi::c_void, *mut *mut u8) -> HRESULT>(
        r, 0x40,
    );
    assert_eq!(map(r, 0, std::ptr::null(), &mut at), S_OK);
    (r, at)
}

fn gpu_address(r: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(r, 0x58)(r)
}

/// One dispatch's title side: its buffers and the table's first slot.
struct Dispatch {
    write: *mut u8,
    table: u64,
}

/// Its inputs, different for each dispatch `i` and each pass `pass`.
fn fill(i: usize, read: *mut u8, constants: *mut u8) {
    // What the fixture does (its DXIL): thread t of group 0 stores element
    // t's second word at the element its first word names, for t below
    // the third word of the constants' row the parameters name (row 0
    // here). So element e is (where, what): a place of its own in the
    // written buffer, shifted per dispatch, and a value of its own.
    // SAFETY: the test's own buffers of these sizes.
    unsafe {
        let r = read.cast::<u32>();
        for e in 0..READ_ELEMENTS as usize {
            let at = ((e * 3 + i * 5) % WRITE_ELEMENTS as usize) as u32;
            r.add(2 * e).write_volatile(at);
            r.add(2 * e + 1)
                .write_volatile(0x1000_0000 + (i as u32) * 0x1_0000 + e as u32);
        }
        let c = constants.cast::<u32>();
        for w in 0..(CONSTANT_BYTES / 4) as usize {
            // Row 0's third word the count of threads that store (16 to 64,
            // per dispatch); the rest a pattern.
            let v = match w {
                2 => 16 + (i as u32 % 4) * 16,
                0 | 1 | 3 => 0,
                _ => 0x2000_0000 + (i as u32) * 0x100 + w as u32,
            };
            c.add(w).write_volatile(v);
        }
    }
}

fn clear(write: *mut u8) {
    // SAFETY: the test's own buffer.
    unsafe { std::ptr::write_bytes(write, 0, (WRITE_ELEMENTS * 4) as usize) };
}

fn output(write: *mut u8) -> Vec<u32> {
    // SAFETY: the test's own buffer, its writes landed (fenced).
    unsafe {
        (0..WRITE_ELEMENTS as usize)
            .map(|e| write.cast::<u32>().add(e).read_volatile())
            .collect()
    }
}

/// The switches named in `VICTORY_AB`, in order (the bits the test sets).
fn switches() -> Vec<String> {
    crate::ab::switches()
        .map(<[String]>::to_vec)
        .unwrap_or_default()
}

/// The flip schedule over `n` switches: every combination, then the
/// reverse, then each next to each (a flip of one switch at a time), so
/// that each change happens with lists of the other side in flight.
fn schedule(n: usize) -> Vec<u32> {
    let all = 1u32 << n;
    let mut s: Vec<u32> = (0..all).collect();
    s.extend((0..all).rev());
    for b in 0..all {
        for k in 0..n {
            s.push(b);
            s.push(b ^ (1 << k));
        }
    }
    s
}

#[test]
#[ignore = "needs VICTORY_FLIP_CONTAINER=<a .cdxil> (a title container, kept out of the repository)"]
fn flip_k_and_p_with_lists_in_flight_and_every_dispatch_writes_the_same() {
    let Some(bytes) =
        std::env::var_os("VICTORY_FLIP_CONTAINER").and_then(|p| std::fs::read(p).ok())
    else {
        panic!("VICTORY_FLIP_CONTAINER is unset or unreadable");
    };
    if !crate::record_roots::on() {
        panic!("VICTORY_RECORD_ROOTS is off");
    }
    let names = switches();
    if crate::ab::bit("VICTORY_ROOTS_K").is_none() || crate::ab::bit("VICTORY_ROOTS_P").is_none() {
        panic!("VICTORY_AB names neither VICTORY_ROOTS_K nor VICTORY_ROOTS_P");
    }
    if crate::host::host().is_none() {
        eprintln!("flip_run_tests: skipped, no host device");
        return;
    }
    let null = std::ptr::null();
    crate::ab::set_bits_for_test(0);

    // The pipeline, as the title makes it.
    let head = ComputeHead {
        root: null,
        stage: Bytecode {
            code: bytes.as_ptr(),
            size: bytes.len(),
        },
    };
    let mut pso = null;
    assert_eq!(
        crate::pipeline::create_compute(
            null,
            std::ptr::from_ref(&head).cast(),
            &crate::pipeline::PIPELINE_IIDS[0],
            &mut pso
        ),
        S_OK
    );
    // A shader-visible heap of views.
    let desc = HeapDesc {
        kind: 0,
        count: (DISPATCHES * 3) as u32 + 8,
        flags: 1,
        nodes: 0,
        after: [0; 4],
    };
    let mut heap = null;
    assert_eq!(
        crate::descriptor::create_heap(
            null,
            std::ptr::from_ref(&desc).cast(),
            &crate::descriptor::HEAP_IIDS[0],
            &mut heap
        ),
        S_OK
    );
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);

    // Each dispatch's buffers and table: slot 0 the buffer read, 1 the one
    // written, 2 the constants.
    let mut dispatches = Vec::new();
    let mut keep = Vec::new();
    for i in 0..DISPATCHES {
        let (read, read_at) = buffer(u64::from(READ_ELEMENTS) * 8);
        let (write, write_at) = buffer(u64::from(WRITE_ELEMENTS) * 4);
        let (constants, constants_at) = buffer(u64::from(CONSTANT_BYTES));
        fill(i, read_at, constants_at);
        clear(write_at);
        let table = start + (i as u64) * 3 * 32;
        // Shader view: a structured buffer of 8-byte elements.
        let srv: [u32; 10] = [0, 1, 0x1688, 0, 0, 0, READ_ELEMENTS, 8, 0, 0];
        crate::descriptor::create_srv(null, read, &srv, table);
        // Unordered view: a structured buffer of 4-byte elements.
        let uav: [u32; 10] = [0, 1, 0, 0, WRITE_ELEMENTS, 4, 0, 0, 0, 0];
        crate::descriptor::create_uav(null, write, null, &uav, table + 32);
        let address = gpu_address(constants);
        let cbv: [u32; 4] = [address as u32, (address >> 32) as u32, CONSTANT_BYTES, 0];
        crate::descriptor::create_cbv(null, &cbv, table + 64);
        dispatches.push(Dispatch {
            write: write_at,
            table,
        });
        keep.push((read, write, constants));
    }

    let mut allocator = null;
    assert_eq!(
        create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let queue = crate::queue::for_tests::queue(0);
    let mut fence = null;
    assert_eq!(
        crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
        S_OK
    );
    let mut signalled = 0u64;
    let wait = |value: u64| {
        let began = std::time::Instant::now();
        while crate::fence::completed(fence) < value {
            assert!(
                began.elapsed() < std::time::Duration::from_secs(30),
                "submission {value} not done in 30 s (a hang)"
            );
            std::thread::yield_now();
        }
    };
    // One list of dispatches `of`, submitted and signalled.
    let mut submit = |of: &[usize]| -> u64 {
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        state::heaps(list, 1, &heap);
        set_pipeline(list, pso);
        for &i in of {
            state::compute_table(list, 0, dispatches[i].table);
            state::dispatch(list, 1, 1, 1);
        }
        assert_eq!(close(list), S_OK);
        crate::queue::for_tests::execute_lists(queue, &[list]);
        signalled += 1;
        assert_eq!(
            crate::queue::for_tests::signal_fence(queue, fence, signalled),
            S_OK
        );
        signalled
    };

    // The reference: every dispatch with every switch off.
    let groups: Vec<Vec<usize>> = (0..DISPATCHES)
        .collect::<Vec<_>>()
        .chunks(PER_LIST)
        .map(<[usize]>::to_vec)
        .collect();
    let mut last = 0;
    for g in &groups {
        last = submit(g);
    }
    wait(last);
    let reference: Vec<Vec<u32>> = dispatches.iter().map(|d| output(d.write)).collect();
    for d in &dispatches {
        clear(d.write);
    }
    let written = reference
        .iter()
        .filter(|o| o.iter().any(|&w| w != 0))
        .count();
    eprintln!(
        "flip: reference written by {written} of {DISPATCHES} dispatches; switches {names:?}"
    );
    let distinct: std::collections::HashSet<&Vec<u32>> = reference.iter().collect();
    eprintln!("flip: {} distinct outputs", distinct.len());
    assert_eq!(
        written, DISPATCHES,
        "the fixture wrote nothing for some dispatches with every switch off: the inputs do not drive it"
    );

    // The flips: a submission per step, the bits set right after it is
    // sent (it runs under the earlier ones), at most IN_FLIGHT unfinished.
    let steps = schedule(names.len());
    let mut wrong = Vec::new();
    let mut pending: std::collections::VecDeque<(u64, u32, Vec<usize>)> = Default::default();
    let check = |bits: u32, of: &[usize], wrong: &mut Vec<String>| {
        for &i in of {
            let got = output(dispatches[i].write);
            if got != reference[i] {
                let at = got
                    .iter()
                    .zip(&reference[i])
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                wrong.push(format!(
                    "dispatch {i} with bits {bits:#b}: word {at} {:#x}, K=P=0 {:#x}",
                    got[at], reference[i][at]
                ));
            }
            clear(dispatches[i].write);
        }
    };
    for (n, &bits) in steps.iter().enumerate() {
        crate::ab::set_bits_for_test(bits);
        let of = &groups[n % groups.len()];
        // Its outputs are cleared once the previous run of the same group
        // is checked: wait for that first.
        while let Some(&(value, _, ref was)) = pending.front() {
            if pending.len() < IN_FLIGHT && !was.iter().any(|i| of.contains(i)) {
                break;
            }
            wait(value);
            let (_, b, was) = pending.pop_front().unwrap();
            check(b, &was, &mut wrong);
        }
        let value = submit(of);
        pending.push_back((value, bits, of.clone()));
    }
    while let Some((value, b, was)) = pending.pop_front() {
        wait(value);
        check(b, &was, &mut wrong);
    }
    crate::ab::set_bits_for_test(0);
    eprintln!(
        "flip: {} steps, {} dispatches checked, {} wrong",
        steps.len(),
        steps.len() * PER_LIST,
        wrong.len()
    );
    for w in wrong.iter().take(20) {
        eprintln!("  {w}");
    }
    drop(keep);
    assert!(
        wrong.is_empty(),
        "{} dispatches wrote otherwise",
        wrong.len()
    );
}

/// The arena the home test's title buffers are made in: the next free byte
/// of it, and its end ([`home_alloc`]).
static HOME: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HOME_END: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title's allocator for the home test: committed resources' memory
/// from the arena, 64 KiB apart, never given back.
extern "system" fn home_alloc(size: usize, _attributes: u64) -> *mut std::ffi::c_void {
    use std::sync::atomic::Ordering::Relaxed;
    let size = size.next_multiple_of(64 << 10);
    let at = HOME.fetch_add(size, Relaxed);
    assert!(
        at + size <= HOME_END.load(Relaxed),
        "the test's arena is full"
    );
    at as *mut std::ffi::c_void
}

extern "system" fn home_free(_at: *mut std::ffi::c_void, _attributes: u64) {}

/// U1 (cpath 11-29, mission 1's tiled-shadow hang: the roots translation and
/// VRAM home together; slice K alone clean, run 761): what a dispatch writes
/// through an unordered view, read by the next dispatch through its shader
/// view (slice P's root SRV with `VICTORY_RECORD_ROOTS=1`), checked against
/// what the program computes on the CPU.
///
/// `VICTORY_FLIP_HOME=1` makes the title buffers in a placed arena, as
/// `VICTORY_VRAM_HOME` places class C (one shared host buffer, GPU_UPLOAD);
/// else ordinary title memory with host copies. `VICTORY_FLIP_QUEUE=2` runs
/// on a compute queue (mission 1's list is async compute), else direct.
/// `VICTORY_FLIP_SPLIT=1` puts the reader in the next list, not after a
/// barrier in the same one. Four processes give the matrix (roots x home).
///
/// The fixture: thread t below the count (constants row 0, word 2) stores
/// its element's second word at the element its first word names. Dispatch
/// A writes, with element e = (e, v_e), word e of W: words 2k = a place
/// p_k, 2k + 1 = a value m_k. Dispatch B reads W as its elements and, for
/// thread k below 32, stores m_k at p_k of its output.
#[test]
#[ignore = "needs VICTORY_FLIP_CONTAINER=<a .cdxil> (a title container, kept out of the repository)"]
fn a_dispatch_reads_what_the_one_before_it_wrote_through_its_shader_view() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(bytes) =
        std::env::var_os("VICTORY_FLIP_CONTAINER").and_then(|p| std::fs::read(p).ok())
    else {
        panic!("VICTORY_FLIP_CONTAINER is unset or unreadable");
    };
    if crate::host::host().is_none() {
        eprintln!("home flip: skipped, no host device");
        return;
    }
    // `VICTORY_FLIP_HOME=ring`: the arena in the PC's memory, as S1's ring
    // (`vram_home::Kind::Ring`; stage 2a's ring windows).
    let ring = std::env::var_os("VICTORY_FLIP_HOME").is_some_and(|v| v == "ring");
    let home = ring || std::env::var_os("VICTORY_FLIP_HOME").is_some_and(|v| v == "1");
    // `VICTORY_FLIP_HOME=c4`: ordinary memory, on 64 KiB lines, so that the
    // buffers' host copies may take C4 tiles (`crate::c4read`: shaders read
    // a card copy through the C4 table's address, write it through its own).
    let c4 = std::env::var_os("VICTORY_FLIP_HOME").is_some_and(|v| v == "c4");
    let kind: u32 = std::env::var("VICTORY_FLIP_QUEUE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let split = std::env::var_os("VICTORY_FLIP_SPLIT").is_some_and(|v| v == "1");
    const PAIRS: usize = 32;
    const ROUNDS: usize = 64;
    const READERS: u32 = 32;
    if home {
        assert!(
            crate::vram_home::on(),
            "VICTORY_FLIP_HOME=1 wants VICTORY_VRAM_HOME on"
        );
        let len = 64usize << 20;
        let at = if ring {
            crate::vram_home::place_ring_for_tests(len)
        } else {
            crate::vram_home::place_for_tests(len)
        }
        .expect("an arena placed");
        HOME.store(at, Relaxed);
        HOME_END.store(at + len, Relaxed);
        crate::resource::use_allocator(home_alloc, home_free);
    }
    if c4 {
        let len = 64usize << 20;
        let layout = std::alloc::Layout::from_size_align(len, 64 << 10).expect("a layout");
        // SAFETY: a non-zero size; the memory is the test's, never freed.
        let at = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
        assert!(at != 0);
        HOME.store(at, Relaxed);
        HOME_END.store(at + len, Relaxed);
        crate::resource::use_allocator(home_alloc, home_free);
    }
    eprintln!(
        "home flip: roots {}, home {home}, ring {ring}, c4 {c4}, queue {kind}, split {split}",
        crate::record_roots::on()
    );
    let null = std::ptr::null();
    let head = ComputeHead {
        root: null,
        stage: Bytecode {
            code: bytes.as_ptr(),
            size: bytes.len(),
        },
    };
    let mut pso = null;
    assert_eq!(
        crate::pipeline::create_compute(
            null,
            std::ptr::from_ref(&head).cast(),
            &crate::pipeline::PIPELINE_IIDS[0],
            &mut pso
        ),
        S_OK
    );
    // The host pipeline is made on a worker and dispatches are dropped
    // until it is there: wait for it first.
    let began = std::time::Instant::now();
    while crate::pipeline::host_pipeline(pso).is_none() {
        assert!(
            began.elapsed() < std::time::Duration::from_secs(60),
            "the fixture's host pipeline not made in 60 s"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let desc = HeapDesc {
        kind: 0,
        count: (PAIRS * 6) as u32 + 8,
        flags: 1,
        nodes: 0,
        after: [0; 4],
    };
    let mut heap = null;
    assert_eq!(
        crate::descriptor::create_heap(
            null,
            std::ptr::from_ref(&desc).cast(),
            &crate::descriptor::HEAP_IIDS[0],
            &mut heap
        ),
        S_OK
    );
    let start = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    let table = |srv_of: This, uav_of: This, constants: This, at: u64| {
        let srv: [u32; 10] = [0, 1, 0x1688, 0, 0, 0, READ_ELEMENTS, 8, 0, 0];
        crate::descriptor::create_srv(null, srv_of, &srv, at);
        let uav: [u32; 10] = [0, 1, 0, 0, WRITE_ELEMENTS, 4, 0, 0, 0, 0];
        crate::descriptor::create_uav(null, uav_of, null, &uav, at + 32);
        let address = gpu_address(constants);
        let cbv: [u32; 4] = [address as u32, (address >> 32) as u32, CONSTANT_BYTES, 0];
        crate::descriptor::create_cbv(null, &cbv, at + 64);
    };
    let count = |c: *mut u8, n: u32| {
        // SAFETY: the test's constants buffer.
        unsafe {
            let w = c.cast::<u32>();
            for k in 0..(CONSTANT_BYTES / 4) as usize {
                w.add(k).write_volatile(if k == 2 { n } else { 0 });
            }
        }
    };
    struct Pair {
        a_in: *mut u8,
        w: *mut u8,
        out: *mut u8,
        a_table: u64,
        b_table: u64,
    }
    let mut pairs = Vec::new();
    let mut keep = Vec::new();
    for i in 0..PAIRS {
        let (a_in, a_in_at) = buffer(u64::from(READ_ELEMENTS) * 8);
        let (a_cb, a_cb_at) = buffer(u64::from(CONSTANT_BYTES));
        let (w, w_at) = buffer(u64::from(WRITE_ELEMENTS) * 4);
        let (b_cb, b_cb_at) = buffer(u64::from(CONSTANT_BYTES));
        let (out, out_at) = buffer(u64::from(WRITE_ELEMENTS) * 4);
        if i == 0 {
            eprintln!(
                "home flip: first buffers at {:#x}, {:#x}; home memory: {}",
                a_in_at as usize,
                w_at as usize,
                crate::vram_home::inside(w_at as usize, 1024)
            );
        }
        assert_eq!(crate::vram_home::inside(w_at as usize, 1024), home);
        count(a_cb_at, READ_ELEMENTS);
        count(b_cb_at, READERS);
        let a_table = start + (i as u64) * 6 * 32;
        table(a_in, w, a_cb, a_table);
        table(w, out, b_cb, a_table + 96);
        pairs.push(Pair {
            a_in: a_in_at,
            w: w_at,
            out: out_at,
            a_table,
            b_table: a_table + 96,
        });
        keep.push((a_in, a_cb, w, b_cb, out));
    }
    // Round r of pair i: A's elements e = (e, v): v = p_k for e = 2k, m_k
    // for e = 2k + 1. The expected output of B: m_k at p_k for k < 32.
    let place = |i: usize, r: usize, k: usize| ((k * 7 + i * 3 + r * 11) % 256) as u32;
    let value = |i: usize, r: usize, k: usize| {
        0x4000_0000 | ((r as u32) << 16) | ((i as u32) << 8) | k as u32
    };
    let prepare = |i: usize, r: usize| {
        let p = &pairs[i];
        // SAFETY: the test's buffers.
        unsafe {
            let a = p.a_in.cast::<u32>();
            for e in 0..READ_ELEMENTS as usize {
                let v = if e % 2 == 0 {
                    place(i, r, e / 2)
                } else {
                    value(i, r, e / 2)
                };
                a.add(2 * e).write_volatile(e as u32);
                a.add(2 * e + 1).write_volatile(v);
            }
        }
        clear(p.w);
        clear(p.out);
    };
    let expected = |i: usize, r: usize| {
        let mut o = vec![0u32; WRITE_ELEMENTS as usize];
        for k in 0..READERS as usize {
            o[place(i, r, k) as usize] = value(i, r, k);
        }
        o
    };

    let mut allocator = null;
    assert_eq!(
        create_allocator(null, kind, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let queue = crate::queue::for_tests::queue(kind);
    let mut fence = null;
    assert_eq!(
        crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
        S_OK
    );
    let mut signalled = 0u64;
    let wait = |value: u64| {
        let began = std::time::Instant::now();
        while crate::fence::completed(fence) < value {
            assert!(
                began.elapsed() < std::time::Duration::from_secs(30),
                "submission {value} not done in 30 s (a hang)"
            );
            std::thread::yield_now();
        }
    };
    let list_of = |dispatches: &[(u64, Option<This>)]| -> This {
        let mut list = null;
        assert_eq!(
            create_list(null, 0, kind, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        state::heaps(list, 1, &heap);
        set_pipeline(list, pso);
        for &(t, barrier_on) in dispatches {
            if let Some(r) = barrier_on {
                // As the title orders a write before a read: a barrier on
                // the buffer written.
                let b = Barrier {
                    kind: 2,
                    flags: 0,
                    first: r,
                    second: 0,
                    last: 0,
                };
                barrier(list, 1, &b);
            }
            state::compute_table(list, 0, t);
            state::dispatch(list, 1, 1, 1);
        }
        assert_eq!(close(list), S_OK);
        list
    };
    let mut wrong = Vec::new();
    let mut checked = 0;
    for r in 0..ROUNDS {
        for i in 0..PAIRS {
            prepare(i, r);
        }
        let mut lists = Vec::new();
        for (i, p) in pairs.iter().enumerate() {
            let w = keep[i].2;
            if split {
                lists.push(list_of(&[(p.a_table, None)]));
                lists.push(list_of(&[(p.b_table, Some(w))]));
            } else {
                lists.push(list_of(&[(p.a_table, None), (p.b_table, Some(w))]));
            }
        }
        crate::queue::for_tests::execute_lists(queue, &lists);
        signalled += 1;
        assert_eq!(
            crate::queue::for_tests::signal_fence(queue, fence, signalled),
            S_OK
        );
        wait(signalled);
        #[cfg(feature = "diagnostics")]
        if r == 0 {
            // The copies' kinds (`Shadow::kind`: 0 in place, 1 C4 table, 2
            // card, 3 PC) of pair 0's input, W and output.
            let k = |at: *mut u8| crate::shadow::find(at as u64, 4).map(|s| s.kind());
            eprintln!(
                "home flip: copies' kinds: A's input {:?}, W {:?}, output {:?}",
                k(pairs[0].a_in),
                k(pairs[0].w),
                k(pairs[0].out)
            );
        }
        for (i, p) in pairs.iter().enumerate() {
            let got = output(p.out);
            let want = expected(i, r);
            checked += 1;
            if got != want {
                let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                let w = output(p.w);
                wrong.push(format!(
                    "round {r} pair {i}: out word {at} {:#x}, want {:#x}; W words 0..4 {:x?}",
                    got[at],
                    want[at],
                    &w[..4]
                ));
            }
        }
    }
    eprintln!("home flip: {checked} pairs checked, {} wrong", wrong.len());
    if crate::record_windows::on() {
        eprintln!("home flip: walk {:?}", crate::record_windows::walk_counts());
    }
    // `VICTORY_RECORD_BUFFERS_VERIFY=1`: the card's counters as of the last
    // copy (ahead of the last submission): compared, differing (table,
    // arena), log, -, -, not made, through a window, routes disagreeing,
    // all reads by record.
    if victory_shader::emit::record_buffers_verify_on() {
        let words: Vec<Option<u32>> = (64..84)
            .map(crate::descriptor::host::record_views::verify_word)
            .collect();
        eprintln!("home flip: verify counters {words:?}");
    }
    for w in wrong.iter().take(20) {
        eprintln!("  {w}");
    }
    drop(keep);
    assert!(wrong.is_empty(), "{} pairs read otherwise", wrong.len());
}
