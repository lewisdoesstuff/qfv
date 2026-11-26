//! Marks the card writes as it starts and finishes each host list, read
//! when the host device is removed (`VICTORY_HANG_MARKS=1`; off by
//! default in every build: the marks trio, runs 382/387/392, found them
//! costing the recording threads ~45 ms a frame summed, ~10 ms on the
//! busiest, far more than their own logged cost; mission1 and hang-hunt
//! runs set it).
//!
//! Device-removed data's breadcrumbs say which list and command a removed
//! device stopped in, but with them on (`light`, `crumbs`) none of nine
//! runs faulted where two of seven without did, and they cost the worker
//! 7-9 ms a frame (hangs-2026-11-26.md §7). These are two writes a list
//! (some 110 a frame): at its start, `WriteBufferImmediate` in
//! `MARKER_IN` mode (written when the card reaches it), at its end in
//! `MARKER_OUT` mode (written when the work before it is done). Each list
//! takes the next of [`SLOTS`] slots of a buffer in the PC's memory that
//! stays mapped; on removal, a slot whose start is written and whose end
//! is not names the list the card was in, a slot whose start is not
//! written one recorded and not reached. With what the CPU noted of each
//! (when it was begun and closed, the pipelines it binds), and the hang
//! ring (`crate::hang_ring`) beside it.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Whether lists are marked.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HANG_MARKS").is_some_and(|v| v == "1"))
}

/// Slots, one per list begun, used round: a frame begins some 55 lists,
/// so a slot is used again after ~70 frames.
const SLOTS: u32 = 4096;

/// The buffer: the resource, its mapping (two words a slot: start, end)
/// and its host GPU address.
struct Marks {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// which the card writes and the CPU only reads.
unsafe impl Send for Marks {}
unsafe impl Sync for Marks {}

fn marks() -> Option<&'static Marks> {
    static MARKS: OnceLock<Option<Marks>> = OnceLock::new();
    MARKS
        .get_or_init(|| {
            let (buffer, data) = crate::host::host()?.shared_buffer(u64::from(SLOTS) * 8)?;
            crate::host::name(&buffer, || "hang marks".to_owned());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            // SAFETY: the mapping is `SLOTS * 8` bytes, ours.
            unsafe { std::ptr::write_bytes(data, 0, SLOTS as usize * 8) };
            Some(Marks {
                _buffer: buffer,
                data: data as usize,
                gpu,
            })
        })
        .as_ref()
}

/// What the CPU noted of the list in a slot: its serial, when it was begun
/// and closed (microseconds since the start), and up to 8 of the pipelines
/// it binds, with how many there were.
#[derive(Clone, Default)]
struct Noted {
    serial: u32,
    begun_us: u64,
    closed_us: u64,
    pipelines: Vec<String>,
    pipeline_count: usize,
}

static NOTED: Mutex<Vec<Noted>> = Mutex::new(Vec::new());
static NEXT: AtomicU32 = AtomicU32::new(0);
static SERIAL: AtomicU32 = AtomicU32::new(0);

/// Since the last frame-rate line: marks recorded, and nanoseconds spent
/// recording them.
pub(crate) static COST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A list's slot and serial, kept by the list from its start to its close
/// (`u64::MAX`: none).
pub(crate) fn none() -> u64 {
    u64::MAX
}

fn write(
    list: &ID3D12GraphicsCommandList,
    at: u64,
    value: u32,
    mode: D3D12_WRITEBUFFERIMMEDIATE_MODE,
) -> bool {
    let Ok(list2) = list.cast::<ID3D12GraphicsCommandList2>() else {
        return false;
    };
    let parameter = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
        Dest: at,
        Value: value,
    };
    // SAFETY: an open list; the address is in our marks buffer (a buffer
    // in the common state, promoted to a copy destination by the write).
    unsafe { list2.WriteBufferImmediate(1, &raw const parameter, Some(&raw const mode)) };
    true
}

/// Marks the start of `list`, just opened: its slot and serial.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList) -> u64 {
    if !on() {
        return none();
    }
    let began = std::time::Instant::now();
    let Some(marks) = marks() else {
        return none();
    };
    let slot = NEXT.fetch_add(1, Ordering::Relaxed) % SLOTS;
    let serial = SERIAL
        .fetch_add(1, Ordering::Relaxed)
        .wrapping_add(1)
        .max(1);
    {
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        if noted.len() < SLOTS as usize {
            noted.resize(SLOTS as usize, Noted::default());
        }
        noted[slot as usize] = Noted {
            serial,
            begun_us: crate::host::now_us(),
            ..Default::default()
        };
    }
    let at = marks.gpu + u64::from(slot) * 8;
    if !write(list, at, serial, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN) {
        return none();
    }
    COST[0].fetch_add(1, Ordering::Relaxed);
    COST[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    (u64::from(slot) << 32) | u64::from(serial)
}

/// Marks the end of `list` (`mark` from [`begin`]), about to close, with
/// the pipelines it binds.
pub(crate) fn end(
    list: &ID3D12GraphicsCommandList,
    mark: u64,
    pipelines: &std::collections::BTreeSet<String>,
) {
    if mark == none() {
        return;
    }
    let began = std::time::Instant::now();
    let Some(marks) = marks() else {
        return;
    };
    let (slot, serial) = ((mark >> 32) as u32, mark as u32);
    {
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = noted.get_mut(slot as usize)
            && n.serial == serial
        {
            n.closed_us = crate::host::now_us();
            n.pipelines = pipelines.iter().take(8).cloned().collect();
            n.pipeline_count = pipelines.len();
        }
    }
    let at = marks.gpu + u64::from(slot) * 8 + 4;
    if write(list, at, serial, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT) {
        COST[0].fetch_add(1, Ordering::Relaxed);
    }
    COST[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// What the marks say after a removal: the lists the card started and did
/// not finish (newest serial last), and how many closed lists it never
/// started. Waits for no lock: an empty answer if the notes are busy.
pub(crate) fn report() -> String {
    if !on() {
        return "off (VICTORY_HANG_MARKS=0)".to_owned();
    }
    let Some(marks) = marks() else {
        return "no buffer for them".to_owned();
    };
    let Ok(noted) = NOTED.try_lock() else {
        return "busy (their notes' lock is held where the removal was found)".to_owned();
    };
    let now = crate::host::now_us();
    // SAFETY: the mapping holds `SLOTS` pairs of words; the card wrote
    // them, nothing else.
    let words = unsafe { std::slice::from_raw_parts(marks.data as *const u32, SLOTS as usize * 2) };
    let mut running: Vec<(u32, String)> = Vec::new();
    let mut not_reached = 0;
    let mut newest_done = 0u32;
    for (slot, n) in noted.iter().enumerate() {
        if n.serial == 0 || n.closed_us == 0 {
            continue;
        }
        let (start, end) = (words[slot * 2], words[slot * 2 + 1]);
        if start == n.serial && end != n.serial {
            running.push((
                n.serial,
                format!(
                    "list {} (slot {slot}) begun {:.1} ms and closed {:.1} ms before the removal, {} pipelines{}{:?}",
                    n.serial,
                    now.saturating_sub(n.begun_us) as f64 / 1e3,
                    now.saturating_sub(n.closed_us) as f64 / 1e3,
                    n.pipeline_count,
                    if n.pipeline_count > n.pipelines.len() { ", the first 8: " } else { ": " },
                    n.pipelines,
                ),
            ));
        } else if start != n.serial {
            not_reached += 1;
        } else {
            newest_done = newest_done.max(n.serial);
        }
    }
    running.sort_by_key(|r| r.0);
    let mut text = format!(
        "{} lists started and not finished, {not_reached} closed and not started, the newest finished {newest_done}",
        running.len()
    );
    for (_, line) in running.iter().rev().take(16).rev() {
        text.push_str("\n  ");
        text.push_str(line);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list begun, closed and run leaves its start and end in its slot:
    /// the report then names no list as started and not finished.
    #[test]
    fn a_list_run_writes_its_start_and_end() {
        if !on() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("a host list");
        let mark = list.mark.load(Ordering::Relaxed);
        assert_ne!(mark, none(), "a new list is marked");
        let (slot, serial) = ((mark >> 32) as usize, mark as u32);
        list.close();
        host.execute(&[&list]);
        let marks = marks().expect("the marks buffer");
        // SAFETY: the mapping holds `SLOTS` pairs of words.
        let words =
            unsafe { std::slice::from_raw_parts(marks.data as *const u32, SLOTS as usize * 2) };
        assert_eq!((words[slot * 2], words[slot * 2 + 1]), (serial, serial));
        assert!(
            report().contains("0 lists started and not finished"),
            "{}",
            report()
        );
    }
}
