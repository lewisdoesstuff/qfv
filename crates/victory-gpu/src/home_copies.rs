//! Title copies that read home memory on the CPU (`Step::Copy` whose source
//! is in `crate::vram_home`), by where they write: counts, bytes and the
//! submitting thread's time, for the frame lines (cpath, main 12-01, item 3
//! of cpath/card-ours-sizing-2026-12-01.md). Run 961: `copy_mapped` read
//! home memory for 2.4 ms a frame of the submitting thread (streaming loads
//! across the bus), 0.9 of it while the card had nothing of ours. H1
//! (`crate::home_consts`) already does copies into class C on the card; this
//! says what is left and whether the card could do it: a destination in
//! home memory too is card memory on both sides.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Since the last line, per kind of destination (home memory, class C,
/// other title memory): copies, bytes, µs.
static COUNTS: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];

/// A title copy of `len` bytes from `src` to `dst` ran on the CPU in `us`.
pub(crate) fn note(dst: usize, src: usize, len: usize, us: u64) {
    if !crate::vram_home::inside(src, len) {
        return;
    }
    let kind = if crate::vram_home::class_c_inside(dst, len) {
        1
    } else if crate::vram_home::inside(dst, len) {
        0
    } else {
        2
    };
    COUNTS[kind][0].fetch_add(1, Relaxed);
    COUNTS[kind][1].fetch_add(len as u64, Relaxed);
    COUNTS[kind][2].fetch_add(us, Relaxed);
}

/// The line, per frame over `frames` (nothing if there were none).
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c = COUNTS
        .each_ref()
        .map(|k| k.each_ref().map(|v| v.swap(0, Relaxed) as f64 / frames));
    if c.iter().all(|k| k[0] == 0.0) {
        return;
    }
    let part = |k: [f64; 3]| {
        format!(
            "{:.1} ({:.2} MB, {:.2} ms)",
            k[0],
            k[1] / 1048576.0,
            k[2] / 1000.0
        )
    };
    tracing::info!(
        "title copies from home memory on the CPU per frame: into home memory {}, into class C {}, into other title memory {}",
        part(c[0]),
        part(c[1]),
        part(c[2])
    );
}
