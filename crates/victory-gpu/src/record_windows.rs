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
//!   minus the arena's = buffer byte): home memory is not in the table;
//! - the ring's (`VICTORY_RING_HOME`, reaudit's S1), when it exists.
//!
//! Each shader-visible view heap gets the run once, in dynamic slots it
//! keeps for its life (as `crate::memory`'s copies), and eight dwords of its
//! strides buffer: at `RECORD_WINDOWS_AT` the table's and the home arena's
//! first slots and the arena's first and end 64 KiB pages; 32 bytes before
//! it the ring's first slot and pages and the first dynamic slot (a table
//! at or past it is no title table). A record the windows do not serve
//! ([`windowed`]: the same rules as the shaders') is read at its slot,
//! which the host then makes. Without the table (or the arena) those
//! windows are views of nothing: reads give 0.

use victory_shader::emit::{
    RECORD_WINDOW_BYTES, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT, RECORD_WINDOWS_TABLE,
};

use crate::descriptor::host::HostHeap;

/// Whether shaders read table buffers by record (the translation's switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::record_buffers_on()
}

/// The windows over `len` bytes of a buffer: their count.
fn windows(len: u64) -> u32 {
    len.div_ceil(1 << RECORD_WINDOW_STEP_LOG2) as u32
}

/// `heap`'s eight window dwords, its windows made the first time.
pub(crate) fn ready(heap: &HostHeap) -> [u32; 8] {
    *heap.record_windows.get_or_init(|| make(heap))
}

/// Whether shaders read the buffer view whose record at title slot `slot`
/// of `heap` is `words` through a window (else at its slot, which the host
/// must make).
pub(crate) fn windowed(heap: &HostHeap, words: [u32; 8], slot: u32) -> bool {
    victory_shader::emit::record_buffer_windowed(words, slot, ready(heap))
}

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The slim walk's records since the last line: read through a window; of
/// those, through a table window past 4 GiB (a view of nothing until the
/// table is cut, read 0); read at their slot because the check failed (an
/// upper half the title's copies left behind), because no window holds
/// their address (above the table's 2^37 and not home: the ring's bytes),
/// because the view is not whole in its window; and of those at their
/// slot, how many lie past the host's cap (no slot: read null).
static WALK: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// A record the slim walk saw: through a window (`at_slot` `None`), or at
/// its slot (`Some(past the host's cap)`).
pub(crate) fn note_walk(words: &[u32; 8], at_slot: Option<bool>, heap: &HostHeap) {
    let cfg = ready(heap);
    let address = u64::from(words[5] & 0xFF) << 32 | u64::from(words[4]);
    let page = (address >> 16) as u32;
    let home = (cfg[2]..cfg[3]).contains(&page) || (cfg[5]..cfg[6]).contains(&page);
    let i = match at_slot {
        None if !home && address + u64::from(words[6]) >= 1 << 32 => {
            WALK[0].fetch_add(1, Relaxed);
            1
        }
        None => 0,
        Some(past) => {
            if past {
                WALK[6].fetch_add(1, Relaxed);
            }
            if words[7] != victory_shader::emit::record_buffer_check(words[0], words[1], words[2]) {
                2
            } else if !home && address >> 37 != 0 {
                3
            } else {
                4
            }
        }
    };
    WALK[i].fetch_add(1, Relaxed);
}

/// The frame line over `frames` (with the entries' line).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let v: Vec<f64> = WALK
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "table buffers read by record per frame (VICTORY_RECORD_BUFFERS): {:.0} through a window ({:.0} of them past the table's first 4 GiB: read 0 until it is cut); at their slot: {:.1} the check failed, {:.1} no window (above 2^37, not home), {:.1} not whole in a window; {:.1} of those past the host's cap (read null)",
        v[0],
        v[1],
        v[2],
        v[3],
        v[4],
        v[6],
    );
}

fn make(heap: &HostHeap) -> [u32; 8] {
    // Until there are windows, every record is read at its slot.
    let none = [0, 0, 0, 0, 0, 0, 0, 1];
    let table = crate::host::host()
        .and_then(|h| crate::c4table::table_buffer(&h.device))
        .filter(|_| crate::c4table::on());
    let arena = crate::vram_home::arena_for_windows();
    let home_windows = arena.as_ref().map_or(1, |a| windows(a.2).max(1));
    let Some(run) = heap.dynamic(RECORD_WINDOWS_TABLE + home_windows) else {
        tracing::warn!(
            "VICTORY_RECORD_BUFFERS: no dynamic slots for the windows; table buffers are read at their slots"
        );
        heap.strides_write(RECORD_WINDOWS_AT - 32, &none[4..]);
        return none;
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
    // shortcut: no ring arena yet (reaudit's S1 adds its run).
    let cfg = [run, home0, lo, end, 0, 0, 0, heap.dynamic_from()];
    let written = heap.strides_write(RECORD_WINDOWS_AT, &cfg[..4])
        && heap.strides_write(RECORD_WINDOWS_AT - 32, &cfg[4..]);
    if !written {
        tracing::warn!("VICTORY_RECORD_BUFFERS: a view heap without a strides buffer");
        return none;
    }
    tracing::info!(
        run,
        table = table.is_some(),
        home_windows,
        home_pages = ?(lo, end),
        dynamic_from = cfg[7],
        "VICTORY_RECORD_BUFFERS: a view heap's windows made"
    );
    cfg
}
