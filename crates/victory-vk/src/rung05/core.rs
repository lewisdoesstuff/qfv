//! Rung 0.5's test body (vk-lead, 12-02; BRINGUP.md "Rung 0.5"): the
//! submitter side over the real backend and vk-mem's fixture. One test, run
//! on the Windows card with VVL (and sync validation: `VICTORY_VK_VVL_SYNC=1`)
//! and on t3. A failure here is a core bug, by definition.
//!
//! Stages:
//! - **A. Ring wrap.** More than `staging_slabs × staging_slab` bytes pushed
//!   over several releases, each smaller than the ring; every page's card
//!   copy equals the title's bytes; nothing overflows.
//! - **B. A cross-queue value wait through an alias, and a held split
//!   list.** Compute waits at page 3's alias 1 for a value graphics writes at
//!   alias 0 (another title address of the same bytes); its second segment
//!   copies what graphics wrote (page 4, through the other alias) into class
//!   A. Compute is submitted first, so it is held; then graphics.
//! - **C. A title fence reused across frames.** Each frame takes a slot,
//!   graphics signals it after its write, compute waits for it and copies;
//!   the slot goes back at the frame's epoch.
//! - **D. A CPU touch of a card-written page while later work is held.**
//!   Compute holds a queue-level value wait on class A; a list behind it reads
//!   the page. The touch fetches (copy-back moves off the holding queue)
//!   within 2 s; then the title's store releases the held work.
//!
//! Pass: bytes right at every step, `homeless` and the memory counters'
//! `refused_runs`/`homeless_writes`/`unmapped_named` 0, no resolve misses, no
//! held item older than 2 s (`SubmitStats::stuck`), VVL 0 errors.

use std::time::{Duration, Instant};

use ash::vk;
use victory_mem::{GpuEpoch, PAGE};

use super::fixture::{ClassAMode, Fixture, Options, SECOND, pattern, same};
use crate::list::{ValueWait, ValueWrite};
use crate::submit::QueueKind;

/// `ValueWait::comparison` for `==` (`submit::holds`).
const EQUAL: u32 = 3;
/// `>=`.
const GREATER_EQUAL: u32 = 7;

/// Class B pages: 0-15 for stages B-D, 16.. for the ring wrap.
const PAGES: u32 = 96;
const WRAP_FIRST: u32 = 16;
/// Pages pushed per release in stage A (1 MiB: one slab, under the ring).
const PER_RELEASE: u32 = 16;

fn waited(f: &Fixture, e: GpuEpoch, what: &str) -> Duration {
    let t = Instant::now();
    assert!(
        f.backend()
            .submit
            .handle()
            .wait_epoch(e, 5 * SECOND)
            .expect("wait_epoch"),
        "{what}: epoch {e:?} not reached in 5 s"
    );
    t.elapsed()
}

#[test]
fn vk_gpu_rung05_core_over_the_real_backend() {
    let Some(f) = Fixture::for_test(Options {
        pages: PAGES,
        class_a_bytes: 4 * PAGE as usize,
        class_a: ClassAMode::Eager,
    }) else {
        return;
    };
    let b = f.backend();
    let dev = &b.dev;
    let stats0 = b.submit.stats();

    // ---- A. ring wrap -------------------------------------------------------
    let wrap_pages = (f.ring_wrap_bytes().div_ceil(PAGE) as u32).next_multiple_of(PER_RELEASE);
    assert!(
        WRAP_FIRST + wrap_pages <= PAGES,
        "{wrap_pages} pages to wrap"
    );
    let rb = f.host_buf(
        u64::from(PER_RELEASE) * PAGE,
        vk::BufferUsageFlags::TRANSFER_DST,
    );
    // Round 1 backs the pages (filled from their host bytes); round 2 pushes
    // the title's new bytes, written through the guard (logged).
    for round in 0..2u8 {
        for first in (WRAP_FIRST..WRAP_FIRST + wrap_pages).step_by(PER_RELEASE as usize) {
            for i in first..first + PER_RELEASE {
                let bytes = pattern(round * 0x40 + i as u8, PAGE as usize);
                if round == 0 {
                    f.put_host(i, 0, &bytes);
                } else {
                    f.cpu_write(i, 0, &bytes);
                }
            }
            let mut snap = f.snapshot();
            let mut rec = f.recorder();
            for (k, i) in (first..first + PER_RELEASE).enumerate() {
                // Alias 1 on round 1: the pushes go to the same backing.
                let a = usize::from(round);
                let r = f.resolve(&mut snap, f.alias(i, a), PAGE).unwrap();
                rec.note_named(f.alias_range(i, a, 0, PAGE));
                rec.copy_buffer((rb.buffer, k as u64 * PAGE), (r.buffer, r.offset), PAGE);
            }
            dev.host_read_barrier(rec.cb());
            waited(&f, f.submit(QueueKind::Graphics, rec), "stage A");
            // SAFETY: mapped host-coherent memory, written and waited for.
            let got = unsafe {
                std::slice::from_raw_parts(rb.mapped, (PER_RELEASE as u64 * PAGE) as usize)
            };
            for (k, i) in (first..first + PER_RELEASE).enumerate() {
                let at = k * PAGE as usize;
                same(
                    &got[at..at + PAGE as usize],
                    &pattern(round * 0x40 + i as u8, PAGE as usize),
                    &format!("stage A round {round} page {i}"),
                );
            }
        }
    }
    f.free_buf(&rb);
    let m = f.mem_counters();
    assert!(
        m.pushed_bytes >= f.ring_wrap_bytes(),
        "stage A pushed {} bytes, under the ring's {}: {m:?}",
        m.pushed_bytes,
        f.ring_wrap_bytes()
    );
    assert_eq!(m.overflow_bytes, 0, "every release fit the ring: {m:?}");

    // ---- B. value wait through an alias; held split list --------------------
    let a_src = pattern(0x11, PAGE as usize);
    f.class_a_write(0, &a_src);
    f.class_a_write(PAGE as usize, &vec![0; PAGE as usize]);
    let mut snap = f.snapshot();
    let flag0 = f.resolve(&mut snap, f.alias(3, 0), 8).unwrap();
    let p4a0 = f.resolve(&mut snap, f.alias(4, 0), PAGE).unwrap();
    let p4a1 = f.resolve(&mut snap, f.alias(4, 1), PAGE).unwrap();
    let ca = f.resolve(&mut snap, f.class_a_addr(), 2 * PAGE).unwrap();
    // Compute first: segment 0 empty, then the wait at alias 1, then the copy.
    let ec = {
        let mut rec = f.recorder_on(QueueKind::Compute);
        rec.wait_value(ValueWait {
            address: f.alias(3, 1),
            comparison: EQUAL,
            reference: 1,
            wide: false,
        });
        rec.note_named(f.alias_range(4, 1, 0, PAGE));
        rec.note_gpu_write(f.class_a_range(PAGE, PAGE));
        rec.copy_buffer(
            (ca.buffer, ca.offset + PAGE),
            (p4a1.buffer, p4a1.offset),
            PAGE,
        );
        f.submit(QueueKind::Compute, rec)
    };
    assert_eq!(
        b.submit.held(QueueKind::Compute),
        1,
        "the wait's segment is held"
    );
    // Graphics: class A page 0 -> page 4 (alias 0), then the flag at alias 0.
    let eg = {
        let mut rec = f.recorder();
        rec.note_named(f.class_a_range(0, PAGE));
        rec.note_gpu_write(f.alias_range(4, 0, 0, PAGE));
        rec.note_gpu_write(f.alias_range(3, 0, 0, 8));
        rec.copy_buffer((p4a0.buffer, p4a0.offset), (ca.buffer, ca.offset), PAGE);
        rec.write_value(ValueWrite {
            address: f.alias(3, 0),
            gpu: flag0.address,
            value: 1,
            wide: false,
        });
        f.submit(QueueKind::Graphics, rec)
    };
    waited(&f, eg, "stage B graphics");
    let took = waited(&f, ec, "stage B compute (held, released through the alias)");
    assert!(
        took < Duration::from_secs(2),
        "stage B compute took {took:?}"
    );
    same(
        &f.class_a_read(PAGE as usize, PAGE as usize),
        &a_src,
        "stage B: compute copied what graphics wrote, through the other alias",
    );

    // ---- C. a title fence reused across frames ------------------------------
    let mut ids = Vec::new();
    for frame in 0..4u64 {
        let slot = b.fences.take(0).expect("a fence slot");
        ids.push((slot.id, slot.generation));
        let word = pattern(0x20 + frame as u8, 16);
        let src = f.host_buf(16, vk::BufferUsageFlags::TRANSFER_SRC);
        // SAFETY: mapped, 16 bytes, nothing reads it yet.
        unsafe { std::ptr::copy_nonoverlapping(word.as_ptr(), src.mapped, 16) };
        let mut snap = f.snapshot();
        let ca = f.resolve(&mut snap, f.class_a_addr(), 3 * PAGE).unwrap();
        // Compute waits for the fence (held: nothing signalled it yet), then
        // copies class A [2 PAGE..+16) to [2 PAGE + 64..+16).
        b.submit
            .wait_title_fence(QueueKind::Compute, &slot, frame + 1)
            .unwrap();
        let ec = {
            let mut rec = f.recorder_on(QueueKind::Compute);
            rec.note_named(f.class_a_range(2 * PAGE, 16));
            rec.note_gpu_write(f.class_a_range(2 * PAGE + 64, 16));
            rec.copy_buffer(
                (ca.buffer, ca.offset + 2 * PAGE + 64),
                (ca.buffer, ca.offset + 2 * PAGE),
                16,
            );
            f.submit(QueueKind::Compute, rec)
        };
        let eg = {
            let mut rec = f.recorder();
            rec.note_gpu_write(f.class_a_range(2 * PAGE, 16));
            rec.copy_buffer((ca.buffer, ca.offset + 2 * PAGE), (src.buffer, 0), 16);
            f.submit(QueueKind::Graphics, rec)
        };
        let es = b
            .submit
            .signal_title_fence(dev, QueueKind::Graphics, &slot, frame + 1)
            .unwrap();
        waited(&f, eg, "stage C graphics");
        waited(&f, es, "stage C signal");
        waited(&f, ec, "stage C compute");
        same(
            &f.class_a_read(2 * PAGE as usize + 64, 16),
            &word,
            &format!("stage C frame {frame}: compute ran after the fence"),
        );
        // The slot goes back once both queues are past this frame.
        let h = b.submit.handle();
        b.fences.give_back(slot, h.submitted(), b.submit.retire());
        f.free_buf(&src);
        // Let the retire run before the next frame takes a slot.
        waited(&f, h.submitted(), "stage C retire");
    }
    // A slot id seen twice came back with a new generation (core review L6b).
    for (k, &(id, generation)) in ids.iter().enumerate() {
        for &(id2, gen2) in &ids[..k] {
            if id2 == id {
                assert_ne!(gen2, generation, "slot {id} reused with its old generation");
            }
        }
    }

    // ---- D. CPU touch of a card-written page while later work is held -------
    let w5 = pattern(0x77, PAGE as usize);
    let up = f.host_buf(PAGE, vk::BufferUsageFlags::TRANSFER_SRC);
    // SAFETY: mapped, one page, nothing reads it yet.
    unsafe { std::ptr::copy_nonoverlapping(w5.as_ptr(), up.mapped, PAGE as usize) };
    let mut snap = f.snapshot();
    let p5a0 = f.resolve(&mut snap, f.alias(5, 0), PAGE).unwrap();
    let p5a1 = f.resolve(&mut snap, f.alias(5, 1), PAGE).unwrap();
    let ca = f.resolve(&mut snap, f.class_a_addr(), 4 * PAGE).unwrap();
    {
        let mut rec = f.recorder();
        rec.note_gpu_write(f.alias_range(5, 0, 0, PAGE));
        rec.copy_buffer((p5a0.buffer, p5a0.offset), (up.buffer, 0), PAGE);
        waited(&f, f.submit(QueueKind::Graphics, rec), "stage D write");
    }
    f.free_buf(&up);
    // Compute holds: a queue-level wait on class A, then a list reading page 5.
    let gate = f.class_a_addr() + 3 * PAGE;
    f.class_a_write(3 * PAGE as usize, &[0; 8]);
    f.class_a_write(3 * PAGE as usize + 64, &vec![0; 256]);
    b.submit
        .wait_value(
            QueueKind::Compute,
            ValueWait {
                address: gate,
                comparison: GREATER_EQUAL,
                reference: 0xAB,
                wide: false,
            },
        )
        .unwrap();
    let ed = {
        let mut rec = f.recorder_on(QueueKind::Compute);
        rec.note_named(f.alias_range(5, 1, 0, 256));
        rec.note_gpu_write(f.class_a_range(3 * PAGE + 64, 256));
        rec.copy_buffer(
            (ca.buffer, ca.offset + 3 * PAGE + 64),
            (p5a1.buffer, p5a1.offset),
            256,
        );
        f.submit(QueueKind::Compute, rec)
    };
    assert!(b.submit.held(QueueKind::Compute) >= 1, "compute holds");
    let t = Instant::now();
    let touched = f.cpu_touch(5, 0x100, 0x200, false);
    let took = t.elapsed();
    assert!(
        touched.fetched(),
        "stage D: the touch fetched: {:?}",
        touched.touches
    );
    assert!(
        took < Duration::from_secs(2),
        "stage D: the touch took {took:?}"
    );
    same(
        &touched.bytes,
        &w5[0x100..0x300],
        "stage D: the card's bytes",
    );
    assert!(
        b.submit.held(QueueKind::Compute) >= 1,
        "the held work is still held after the touch"
    );
    // The title's store releases it.
    f.class_a_write(3 * PAGE as usize, &0xABu32.to_le_bytes());
    let took = waited(&f, ed, "stage D held list");
    assert!(
        took < Duration::from_secs(2),
        "stage D release took {took:?}"
    );
    same(
        &f.class_a_read(3 * PAGE as usize + 64, 256),
        &w5[..256],
        "stage D: the held list read page 5 after its release",
    );

    // ---- pass conditions ------------------------------------------------------
    let m = f.mem_counters();
    assert_eq!(f.homeless(), 0, "homeless");
    assert_eq!(
        (m.refused_runs, m.homeless_writes, m.unmapped_named),
        (0, 0, 0),
        "memory counters: {m:?}"
    );
    let r = f.resolve_stats();
    assert_eq!(r.missed(), 0, "resolve misses: {r:?}");
    let s = b.submit.stats();
    assert_eq!(
        s.stuck - stats0.stuck,
        0,
        "a held item older than 2 s: {s:?}"
    );
    assert!(s.held > stats0.held, "stages B-D held work: {s:?}");
    f.vvl_check().unwrap();
}
