//! Stage 2a's windows (`VICTORY_RECORD_BUFFERS=1`,
//! `victory_shader::emit::record_buffers_on`; cpath/stage2a-design.md): the
//! translated shaders read a table's buffers by the title address their
//! record holds, through raw views of title memory picked by that address:
//!
//! - [`RECORD_WINDOWS_TABLE`] windows over the C4 table (`crate::c4table`,
//!   title address = table byte), one every 2^[`RECORD_WINDOW_STEP_LOG2`]
//!   bytes, each [`RECORD_WINDOW_BYTES`] long, so a view of at most 2^28
//!   bytes lies whole in the window it starts in;
//! - as many over VICTORY_VRAM_HOME's arena (its own buffer, title address
//!   minus the arena's = buffer byte): home memory is not in the table.
//!
//! Each shader-visible view heap gets the run once, in dynamic slots it
//! keeps for its life (as `crate::memory`'s copies), and the four dwords
//! at `RECORD_WINDOWS_AT` of its strides buffer: the two runs' first slots
//! and the arena's first and end 64 KiB pages. Without the table (or the
//! arena) those windows are views of nothing: reads give 0.

use std::collections::BTreeSet;
use std::sync::Mutex;

use victory_shader::emit::{
    RECORD_WINDOW_BYTES, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT, RECORD_WINDOWS_TABLE,
};

use crate::descriptor::host::HostHeap;

/// Whether shaders read table buffers by record (the translation's switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::record_buffers_on()
}

/// The heaps (by id) whose run is made.
static MADE: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

/// The windows over `len` bytes of a buffer: their count.
fn windows(len: u64) -> u32 {
    len.div_ceil(1 << RECORD_WINDOW_STEP_LOG2) as u32
}

/// Makes `heap`'s windows if they are not yet (once per heap).
pub(crate) fn ready(heap: &HostHeap) {
    if !on() {
        return;
    }
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if !made.insert(heap.heap_id()) {
        return;
    }
    let table = crate::host::host()
        .and_then(|h| crate::c4table::table_buffer(&h.device))
        .filter(|_| crate::c4table::on());
    let arena = crate::vram_home::arena_for_windows();
    let home_windows = arena.as_ref().map_or(1, |a| windows(a.2).max(1));
    let Some(run) = heap.dynamic(RECORD_WINDOWS_TABLE + home_windows) else {
        tracing::warn!(
            "VICTORY_RECORD_BUFFERS: no dynamic slots for the windows; table buffers read 0"
        );
        return;
    };
    let step = 1u64 << RECORD_WINDOW_STEP_LOG2;
    let span = crate::c4table::SPAN;
    // A buffer view must end below its resource's byte 2^32 (the debug
    // layer refuses CreateShaderResourceView past it, and the device is
    // removed): windows of the table beyond its first 4 GiB are views of
    // nothing until the table is cut into resources of at most 4 GiB.
    // shortcut: title buffers above 4 GiB that live in card copies read 0.
    for w in 0..RECORD_WINDOWS_TABLE {
        let start = u64::from(w) * step;
        let len = u64::from(RECORD_WINDOW_BYTES).min(span - start);
        let fits = start + len < 1 << 32;
        heap.raw_srv_at(run + w, table.filter(|_| fits), start, len);
    }
    let home0 = run + RECORD_WINDOWS_TABLE;
    let (lo, end) = match &arena {
        Some((buffer, at, len, count)) => {
            if *count > 1 {
                tracing::warn!(
                    count,
                    "VICTORY_RECORD_BUFFERS: windows over the first VRAM home arena only; the others' buffers read 0"
                );
            }
            for w in 0..home_windows {
                let start = u64::from(w) * step;
                let bytes = u64::from(RECORD_WINDOW_BYTES).min(len - start);
                heap.raw_srv_at(home0 + w, Some(buffer), start, bytes);
            }
            ((at >> 16) as u32, ((at + len) >> 16) as u32)
        }
        None => {
            heap.raw_srv_at(home0, None, 0, 4);
            (0, 0)
        }
    };
    if !heap.strides_write(RECORD_WINDOWS_AT, &[run, home0, lo, end]) {
        tracing::warn!("VICTORY_RECORD_BUFFERS: a view heap without a strides buffer");
    }
    #[cfg(test)]
    eprintln!(
        "record windows: run {run}, table {}, home windows {home_windows}, home pages {lo:#x}..{end:#x}",
        table.is_some()
    );
    tracing::info!(
        run,
        table = table.is_some(),
        home_windows,
        home_pages = ?(lo, end),
        "VICTORY_RECORD_BUFFERS: a view heap's windows made"
    );
}
