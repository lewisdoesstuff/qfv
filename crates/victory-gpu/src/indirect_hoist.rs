//! Clamps of indirect draws gathered in a list of their own that runs just
//! before the host list that draws (`VICTORY_HOIST_CLAMPS`: 2 by default,
//! with list cuts; 1 without them; 0 off).
//!
//! Every indirect draw has its records clamped by a compute pass of ours
//! (`crate::indirect`). Recorded in the drawing list, each clamp stands
//! between two waits for every earlier shader write, so a run of draws
//! becomes draw, wait, clamp, wait, draw: in the gameplay frame some 4,300
//! draw clamps a frame at ~3.6 µs each on the card (18 ms with the
//! dispatches' own clamps, gpu-passes run 133), and every draw runs alone,
//! its latency exposed (bare cost: 2.1 µs a draw for the pass and its
//! waits, against 0.01 for draws with nothing between them).
//!
//! With the switch, a draw recorded while nothing in its host list has
//! written title buffers yet (no shader write declared, `Shadow::gpu_writes`)
//! has its records clamped in the list's **clamp prelude** instead, each
//! draw into a slot of its own in the list's argument buffers, with no
//! barrier between the clamps: one wait for earlier shader writes at the
//! prelude's start (what the lists submitted before wrote), one move of
//! the buffers to indirect arguments at its end. The draws then follow each
//! other with nothing of ours between them. The clamp reads what an inline
//! clamp at the draw would read: the copies are brought up to date before
//! any list of the submission runs, and no shader of the host list has
//! written before the draw. A draw recorded after such a write is clamped
//! inline, as before.
//!
//! The idea is Belobug's (`ccab973`, "Clamps of a run of indirect draws go
//! to a list before it", GPL-3.0 VIctory lineage). Their form cuts the
//! title list at each run of draws; ours keeps the host list whole and
//! uses the per-list prelude this tree already has for texture states.
//!
//! With `VICTORY_HOIST_BATCH=1` the prelude's clamps are not recorded
//! one by one (each its root signature, pipeline, constants and views and
//! a dispatch of one group, some 4,000 a frame, gpu-passes Nsight run 156):
//! each draw adds its rows to a table, and when the list closes the
//! prelude clamps them all in one dispatch per source and count buffer,
//! the pipeline bound once (`crate::indirect`'s `BATCH` clamp). A draw of
//! 64 records or fewer also has the clamp store its count, up to its last
//! record that runs anything, after its records, and the draw reads it as
//! its count buffer: a draw left with nothing to run (37% of the indirect
//! mesh draws in run 156 asked for 0 groups) is skipped by the command
//! processor instead of launched empty.
//! shortcut: the records of a batch charge the budget in table order, by
//! source buffer, not in the order the draws were recorded; that differs
//! only for lists past the budget, whose last records run empty.
//!
//! The prelude has a budget word of its own (2^27 vertex instances or
//! groups, as each list's): the clamps in it and those inline each have
//! theirs. shortcut: the budget's notes on mesh records (largest group
//! count asked for, groups asked) are not read back for hoisted clamps.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{HostList, host, transition};

/// Bytes of one argument buffer of a list's clamp prelude.
const CHUNK: u64 = 256 << 10;

/// `VICTORY_HOIST_CLAMPS`: 2 (the default since gpu-passes run 149, card
/// busy 170 -> 72 ms a frame with small buffers on the card) hoists the
/// draw clamps and cuts a host list whose shaders wrote before its next
/// indirect draw; 1 hoists only while nothing in the host list wrote; 0
/// clamps every draw inline, as before.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_HOIST_CLAMPS").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    })
}

/// `VICTORY_HOIST_BATCH=1`: hoisted clamps go in batches, and draws read
/// their counts from the clamp (above). Off by default until measured.
fn batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_HOIST_BATCH").is_ok_and(|v| v == "1")
            && crate::indirect::batch_ready()
    })
}

/// Whether draw clamps are hoisted into the clamp prelude
/// (`VICTORY_HOIST_CLAMPS` 1 or 2, the default).
pub(crate) fn on() -> bool {
    mode() >= 1
}

/// A host list's clamp prelude: its allocator and list (made at its first
/// hoisted clamp), whether it is open for this recording, its argument
/// buffers, how many of them this recording uses and the bytes taken of
/// the last, and its budget word.
#[derive(Default)]
pub(crate) struct Hoist {
    made: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    open: bool,
    /// Closed with clamps in it: run before the host list.
    ready: bool,
    chunks: Vec<ID3D12Resource>,
    used: usize,
    at: u64,
    budget: Option<ID3D12Resource>,
    /// Shader writes to title buffers declared in the host list since its
    /// reset.
    written: bool,
    /// The open prelude's clamps bound their signature, pipeline and
    /// budget (`crate::once_per_list::clamp_bind`).
    bound: bool,
    /// Batches (`VICTORY_HOIST_BATCH`): the rows of this recording's
    /// clamps, each with its source, count and argument buffer
    /// addresses.
    rows: Vec<crate::indirect::BatchRow>,
}

/// What a host list keeps for its clamp prelude.
pub(crate) type State = Mutex<Hoist>;

fn lock(list: &HostList) -> std::sync::MutexGuard<'_, Hoist> {
    list.hoist().lock().unwrap_or_else(|e| e.into_inner())
}

/// The host list declared a shader write to title memory: draws recorded
/// from here on are clamped inline.
pub(crate) fn written(list: &HostList) {
    if on() {
        lock(list).written = true;
    }
}

/// Whether a host list whose shaders wrote title memory is cut before its
/// next indirect draw, so that the draws after it are hoisted too
/// (`VICTORY_HOIST_CLAMPS=2`; `crate::list`).
pub(crate) fn cuts() -> bool {
    mode() == 2
}

/// Whether an indirect draw recorded now in `list` has its clamp hoisted
/// (the switch is on and nothing in `list` has written title buffers).
pub(crate) fn hoists(list: &HostList) -> bool {
    on() && !lock(list).written
}

/// The records of an indirect draw clamped in `list`'s clamp prelude, if
/// that can be done: the switch is on, nothing in `list` has written title
/// buffers yet, and the records fit a slot. The buffer and the offset the
/// draw reads its records at, as indirect arguments, and in batches the
/// offset in it of the draw's count, which the draw reads instead of the
/// title's count buffer.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
) -> Option<(ID3D12Resource, u64, Option<u64>)> {
    if !on() || records == 0 {
        return None;
    }
    let batch = batch();
    let word = batch && records <= 64;
    let bytes = u64::from(stride)
        .checked_mul(u64::from(records))?
        .next_multiple_of(16)
        + if word { 16 } else { 0 };
    if bytes > CHUNK {
        return None;
    }
    let mut h = lock(list);
    if h.written {
        return None;
    }
    let host = host()?;
    if !h.open {
        if h.made.is_none() {
            h.made = host.make_prelude();
        }
        if h.budget.is_none() {
            h.budget = host.uav_buffer(256);
            if let Some(b) = &h.budget {
                crate::host::name(b, || "hoisted clamps' budget".to_owned());
            }
        }
        let (Some((allocator, l)), Some(budget)) = (h.made.as_ref(), h.budget.as_ref()) else {
            return None;
        };
        let list2 = l.cast::<ID3D12GraphicsCommandList2>().ok()?;
        // SAFETY: the prelude is not executing: a host list's clamp
        // prelude is recorded only while the host list is, which is never
        // while a submission of it may run. The budget buffer is common
        // at the start of every recording.
        unsafe {
            allocator.Reset().ok()?;
            l.Reset(allocator, None).ok()?;
            let at = budget.GetGPUVirtualAddress();
            let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + offset,
                Value: 0,
            });
            // What lists submitted before wrote (the title's argument
            // passes) first.
            l.ResourceBarrier(&[
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                },
                transition(
                    budget,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            l.ResourceBarrier(&[transition(
                budget,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        h.open = true;
        h.bound = false;
        h.used = 0;
        h.at = 0;
        h.rows.clear();
    }
    // A slot: in the last buffer taken, or the next one (made if need be),
    // moved to unordered access.
    if h.used == 0 || h.at + bytes > CHUNK {
        if h.used == h.chunks.len() {
            let chunk = host.uav_buffer(CHUNK)?;
            crate::host::name(&chunk, || "hoisted indirect arguments".to_owned());
            h.chunks.push(chunk);
        }
        let (chunk, l) = (&h.chunks[h.used], &h.made.as_ref()?.1);
        // SAFETY: an open list; the buffer is common at the start of every
        // recording (the host list moves it back when it closes).
        unsafe {
            l.ResourceBarrier(&[transition(
                chunk,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )])
        };
        h.used += 1;
        h.at = 0;
    }
    let chunk = h.chunks[h.used - 1].clone();
    let at = h.at;
    if batch {
        // SAFETY: a live buffer.
        let dst_gpu = unsafe { chunk.GetGPUVirtualAddress() };
        let (rows, src_gpu, count_gpu) =
            crate::indirect::batch_rows(at as u32, src, count, (kind, stride, records), word)?;
        h.rows
            .extend(rows.into_iter().map(|r| ((src_gpu, count_gpu, dst_gpu), r)));
        h.at += bytes;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::IndirectHoisted, 1);
        let counted = word.then(|| crate::indirect::count_word_at(at as u32, stride, records));
        return Some((chunk, at, counted));
    }
    // SAFETY: live buffers.
    let (dst_gpu, budget) = unsafe {
        (
            chunk.GetGPUVirtualAddress() + at,
            h.budget.as_ref()?.GetGPUVirtualAddress(),
        )
    };
    let l = h.made.as_ref()?.1.clone();
    let mut bound = h.bound;
    let recorded = crate::indirect::record_clamp_into(
        &l,
        dst_gpu,
        budget,
        src,
        count,
        (kind, stride, records),
        &mut bound,
    );
    h.bound = bound;
    if !recorded {
        return None;
    }
    h.at += bytes;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectHoisted, 1);
    Some((chunk, at, None))
}

/// The batches of an open clamp prelude `l`, when its host list closes
/// (`crate::indirect::record_batches`), the table in upload memory the
/// host list keeps until its reset. False if the table could not be had or
/// the clamp not recorded: the draws would read arguments nobody wrote.
fn record_batches(list: &HostList, h: &mut Hoist, l: &ID3D12GraphicsCommandList) -> bool {
    if h.rows.is_empty() {
        return true;
    }
    let (Some(table), Some(budget)) = (list.scratch(h.rows.len() as u64 * 32), h.budget.as_ref())
    else {
        return false;
    };
    // SAFETY: a live buffer.
    let budget = unsafe { budget.GetGPUVirtualAddress() };
    let Some(_dispatches) = crate::indirect::record_batches(l, &mut h.rows, table, budget) else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::IndirectHoistBatches,
        u64::from(_dispatches),
    );
    true
}

/// Before `list` closes: its clamp prelude, if open, makes the arguments
/// readable and closes; `list` itself moves them back to common at its end
/// (recorded here, in `list`, which is still open).
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    let mut h = lock(list);
    if !h.open {
        return;
    }
    h.open = false;
    let Some(l) = h.made.as_ref().map(|(_, l)| l.clone()) else {
        return;
    };
    if !record_batches(list, &mut h, &l) {
        crate::host::fail(format_args!(
            "a host list's batched clamps were not recorded"
        ));
    }
    h.rows.clear();
    let used = &h.chunks[..h.used];
    let readable: Vec<_> = used
        .iter()
        .map(|c| {
            transition(
                c,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )
        })
        .chain(h.budget.iter().map(|b| {
            transition(
                b,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
        }))
        .collect();
    let back: Vec<_> = used
        .iter()
        .map(|c| {
            transition(
                c,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COMMON,
            )
        })
        .collect();
    // SAFETY: both lists open; the buffers are the list's own.
    let closed = unsafe {
        l.ResourceBarrier(&readable);
        if !back.is_empty() {
            list.list.ResourceBarrier(&back);
        }
        l.Close()
    };
    match closed {
        Ok(()) => h.ready = true,
        Err(e) => crate::host::fail(format_args!(
            "a host list's clamp prelude did not close ({e})"
        )),
    }
}

/// At submission: the clamp prelude to run right before `list`, if this
/// recording has one.
pub(crate) fn prelude(list: &HostList) -> Option<ID3D12CommandList> {
    let h = lock(list);
    if !h.ready {
        return None;
    }
    h.made.as_ref()?.1.cast().ok()
}

/// The host list was reset: a new recording starts with no clamp prelude
/// and nothing written.
pub(crate) fn reset(list: &HostList) {
    let mut h = lock(list);
    h.open = false;
    h.ready = false;
    h.used = 0;
    h.at = 0;
    h.written = false;
    h.rows.clear();
}
