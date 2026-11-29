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
fn flip_k_and_p_with_lists_in_flight_and_every_dispatch_writes_the_same() {
    let Some(bytes) =
        std::env::var_os("VICTORY_FLIP_CONTAINER").and_then(|p| std::fs::read(p).ok())
    else {
        eprintln!("flip_run_tests: skipped, VICTORY_FLIP_CONTAINER is unset or unreadable");
        return;
    };
    if !crate::record_roots::on() {
        eprintln!("flip_run_tests: skipped, VICTORY_RECORD_ROOTS is off");
        return;
    }
    let names = switches();
    if crate::ab::bit("VICTORY_ROOTS_K").is_none() || crate::ab::bit("VICTORY_ROOTS_P").is_none() {
        eprintln!(
            "flip_run_tests: skipped, VICTORY_AB names neither VICTORY_ROOTS_K nor VICTORY_ROOTS_P"
        );
        return;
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
