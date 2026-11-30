//! H1 (`VICTORY_HOME_CONSTANTS`, toggled!, off by default): the title's
//! constants in class C done the console's way, on the card in queue order
//! (`classc-fills-2026-11-30.md`).
//!
//! Before: once a list, the title copies a few KiB of constants out of its
//! ring into a block of class C (a buffer copy), and the list's draws read
//! the block as a constant buffer. Both were done on the CPU when the list
//! was submitted: the copy across the bus into the card's memory, then a
//! fill that read the whole block back across the bus (streaming loads)
//! into the list's upload memory, a snapshot for that list's draws. About
//! 4 ms of the submitting thread a frame in the house (runs 916/922: 27
//! copies and 260 fills a frame, two blocks 92 % of the bytes). Class C is
//! the card's own memory (`crate::vram_home`): the CPU read it back only to
//! hand it to the card.
//!
//! With the switch, for a recording:
//! 1. A title buffer copy into class C whose source is home memory (the
//!    ring's arena or class C) is recorded in the list, where the title
//!    put it, as the card's copy ([`copy`]): from the source arena's reader
//!    into the class C arena's writer, behind a null aliasing barrier (what
//!    the list did before is done with the bytes) and ahead of another (what
//!    comes after sees them). The CPU leaves it out. Its destination goes
//!    with the submission as the flight's write
//!    (`HostList::home_written`): later submissions' CPU reads of it wait
//!    for or check against the flight.
//! 2. Constant buffers in class C are read in place by the card
//!    (`crate::cbv_in_place::place`), at the arena's address: no fill.
//!
//! Both or neither: in place with the copy on the CPU, a later
//! submission's copy would write the block before an earlier list's draws
//! read it. The switch is taken once per recording
//! (`HostList::home_constants`), so a list never has one half alone.
//!
//! What is left on the CPU is counted, with what could then be read out of
//! order: a fill of class C the card cannot read in place (not aligned, past
//! its copy), over bytes the same recording copied on the card; a CPU step
//! of a submission over bytes one of its recordings copied on the card.
//! Both should stay 0.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;

/// Whether the switch is on now (`VICTORY_HOME_CONSTANTS`, toggled!; off by
/// default). A recording takes it once (`HostList::home_constants`).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_HOME_CONSTANTS")
}

/// Counts since the last line.
pub(crate) static COUNTS: [AtomicU64; C_LEN] = [const { AtomicU64::new(0) }; C_LEN];
/// Title copies into class C done on the card, and their bytes.
pub(crate) const C_CARD: usize = 0;
pub(crate) const C_CARD_BYTES: usize = 1;
/// Refused, left on the CPU: the source not all in one arena.
pub(crate) const C_REFUSED_SOURCE: usize = 2;
/// Refused: no writer buffer, or a reader (the arenas' buffers not made).
pub(crate) const C_REFUSED_BUFFER: usize = 3;
/// Title copies into class C on the CPU (the switch off for the recording,
/// or refused): steps, microseconds of the step, microseconds of the move.
pub(crate) const C_CPU: usize = 4;
pub(crate) const C_CPU_US: usize = 5;
pub(crate) const C_CPU_MOVE_US: usize = 6;
/// Fills of upload memory from class C on the CPU: steps, bytes, microseconds.
pub(crate) const C_FILLS: usize = 7;
pub(crate) const C_FILL_BYTES: usize = 8;
pub(crate) const C_FILL_US: usize = 9;
/// With the switch: constant buffers in class C read in place (tables).
pub(crate) const C_IN_PLACE: usize = 10;
/// With the switch: fills of class C asked for all the same (the card
/// cannot read them in place), and those over bytes the same recording
/// copied on the card (read out of order: should stay 0).
pub(crate) const C_FILL_ASKED: usize = 11;
pub(crate) const C_FILL_OVER: usize = 12;
/// CPU steps of a submission over bytes one of its recordings copied on
/// the card (read or written out of order: should stay 0).
pub(crate) const C_STEP_OVER: usize = 13;
const C_LEN: usize = 14;

pub(crate) fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// A title buffer copy of `len` bytes from `src` into `dst`, recorded now
/// in `list`: done on the card if the recording takes the switch and it is
/// a copy into class C from home memory (true: the CPU leaves it out).
pub(crate) fn copy(list: &HostList, dst: usize, src: usize, len: usize) -> bool {
    if len == 0 || !crate::vram_home::class_c_inside(dst, len) || !list.home_constants() {
        return false;
    }
    let Some((reader, from)) = crate::vram_home::reader(src, len) else {
        add(C_REFUSED_SOURCE, 1);
        return false;
    };
    let Some((writer, to)) = crate::vram_home::class_c_writer(dst, len) else {
        add(C_REFUSED_BUFFER, 1);
        return false;
    };
    record(&list.list, &writer, to, &reader, from, len as u64);
    list.card_copied(dst, src, len);
    add(C_CARD, 1);
    add(C_CARD_BYTES, len as u64);
    true
}

/// The copy's commands: a null aliasing barrier, the writer to COPY_DEST,
/// the copy (the reader comes to COPY_SOURCE from COMMON by itself), the
/// writer back to COMMON, a null aliasing barrier.
fn record(
    list: &ID3D12GraphicsCommandList,
    writer: &ID3D12Resource,
    to: u64,
    reader: &ID3D12Resource,
    from: u64,
    len: u64,
) {
    let aliasing = || D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    let before = [
        aliasing(),
        crate::host::transition(
            writer,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
    ];
    let after = [
        crate::host::transition(
            writer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        ),
        aliasing(),
    ];
    // SAFETY: an open list; the arenas' buffers live as long as the process.
    unsafe {
        list.ResourceBarrier(&before);
        list.CopyBufferRegion(writer, to, reader, from, len);
        list.ResourceBarrier(&after);
    }
}

/// Whether `[a, a + n)` and `[b, b + m)` overlap.
pub(crate) fn overlaps(a: usize, n: usize, b: usize, m: usize) -> bool {
    a < b.saturating_add(m) && b < a.saturating_add(n)
}

/// The line, per frame.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c: Vec<f64> = COUNTS
        .iter()
        .map(|c| c.swap(0, Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "class C constants per frame (VICTORY_HOME_CONSTANTS={}): title copies into class C on the card {:.1} ({:.3} MB), \
         refused {:.1} (source not home memory) + {:.1} (no buffers); on the CPU {:.1}, {:.2} ms a step, {:.2} ms of it the move; \
         fills from class C on the CPU {:.1}, {:.3} MB, {:.2} ms; constant buffers read in place from class C {:.1}, \
         fills asked all the same {:.1}, {:.1} of them over bytes copied on the card; CPU steps over bytes copied on the card {:.1}",
        u8::from(on()),
        c[C_CARD],
        c[C_CARD_BYTES] / 1e6,
        c[C_REFUSED_SOURCE],
        c[C_REFUSED_BUFFER],
        c[C_CPU],
        c[C_CPU_US] / 1000.0,
        c[C_CPU_MOVE_US] / 1000.0,
        c[C_FILLS],
        c[C_FILL_BYTES] / 1e6,
        c[C_FILL_US] / 1000.0,
        c[C_IN_PLACE],
        c[C_FILL_ASKED],
        c[C_FILL_OVER],
        c[C_STEP_OVER],
    );
}
