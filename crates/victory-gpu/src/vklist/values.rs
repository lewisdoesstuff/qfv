//! The vk side of value writes and waits, ExecuteIndirect and queries
//! (`VICTORY_BACKEND=vk`, work package P7; `victory-notes/vk/WORK-PACKAGES.md`,
//! `frontend-surface-2026-12-02.md` §3.2 L17, L31-L33, §3.6 X06, X07, §3.3 Q07).
//!
//! `list.rs` calls in here at the start of the list methods, before `defer!`
//! (and so before `defer_write`, which under vk stores at record time), when
//! the list holds a [`Side`]. Card addresses go through `Backend::resolve` with
//! the recording's address snapshot.
//!
//! - **Value writes** (L33): `write32`/`write64` flag 0 are `Recorder::write_value`;
//!   flag 1 (the GPU timestamp) is `write_timestamp` of raw ticks, and
//!   [`timestamp_frequency`] (Q07) is the card's, so the two agree; flag 2 (the
//!   system timestamp) is skipped, counted and said once.
//! - **Value waits** (L32): `Recorder::wait_value`, which ends the segment; the
//!   submitter holds it.
//! - **ExecuteIndirect** (L31, X06): a signature of one draw, indexed draw,
//!   dispatch, mesh dispatch or console single dispatch (105) becomes an
//!   [`Indirect`] call with the arguments and the count resolved; the draw state
//!   is P5's (`Side::draw`, `Side::dispatch_as`). A signature that changes root
//!   arguments is skipped and counted (`indirect_args`).
//! - **Queries** (L17, X07): a query heap holds its vk pool, made at its first
//!   use by the query type (the heap description's type numbers are D3D12's heap
//!   types, the calls' are query types; the call is the one that is certain).
//!   Occlusion and binary occlusion share an occlusion pool, timestamps their
//!   own; pipeline statistics write zeros, as on D3D12, and are counted. Each
//!   query is reset in the list right before its begin (or timestamp), outside a
//!   pass, so nothing depends on a first-use rule. A query is resolved only if
//!   a recording has ended it (else a wait for its availability could never end):
//!   the rest of the range resolves to zero.
//!
//!   **All visible** ([`all_queries_visible`], on): as on the D3D12 path, every
//!   occlusion and binary occlusion query resolves visible (`1 << 20`, `1`:
//!   `victory_decode::misc::resolved`) and none runs on the card (no reset,
//!   begin or end, no pool). The card query was opened inside a render pass,
//!   and a pass break while it was open (a barrier, copy or inline clamp) ended
//!   the pass with the query active, which Vulkan leaves undefined: results of
//!   0 culled whole groups of objects for a frame. Timestamps and pipeline
//!   statistics are as before.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use victory_mem::Range;
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::list::{Indirect, Recorder, ValueWait, ValueWrite};
use victory_vk::query::{QueryHeap, QueryKind};
use victory_vk::submit::{GpuEpoch, QueueKind};
use victory_vk::sync::ConsoleBarrier;

use super::{Draw, Phase, Side, active};
use crate::object::This;

mod counters;
mod indirect;
mod queries;
mod query_heap;
mod write_values;

pub(crate) use counters::*;
pub(crate) use indirect::*;
#[cfg(test)]
use queries::*;
pub(crate) use query_heap::*;
pub(crate) use write_values::*;

/// `write64`'s flags: the GPU timestamp and the system timestamp.
const GPU_TIMESTAMP: u32 = 1;
const SYSTEM_TIMESTAMP: u32 = 2;

/// The query types of `BeginQuery`/`EndQuery`/`ResolveQueryData`
/// (`victory_decode::misc`).
const OCCLUSION: u32 = victory_decode::misc::OCCLUSION;
const TIMESTAMP: u32 = victory_decode::misc::TIMESTAMP;
/// Pipeline statistics (`victory_decode::misc` keeps the number private).
const STATISTICS: u32 = 3;

// ---- the list's side -----------------------------------------------------

/// What a list keeps for the P7 calls (reset with the list).
#[derive(Default)]
pub(crate) struct State {
    /// The query a BeginQuery opened and no EndQuery has closed: the title's
    /// heap object and the index. Vulkan ends a query in the render pass that
    /// began it, so while one is open nothing may end the pass: another
    /// begin or a timestamp is skipped (counted `nested`).
    open: Option<(usize, u32)>,
}

/// What a call works on while the recording is open and has not failed.
struct Parts<'a> {
    b: &'static Backend,
    snap: &'a mut std::sync::Arc<AddrTable>,
    rec: &'a mut Recorder,
    st: &'a mut State,
}

/// Ends the open render pass, if any, and orders what comes after (a query
/// reset or resolve, a fill) behind earlier transfers. A global barrier ends the
/// pass; the recorder begins another when the next draw needs one.
fn outside_pass(b: &Backend, rec: &mut Recorder) {
    rec.barrier(&[ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    }]);
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let transfers = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_TRANSFER)
        .src_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
        .dst_stage_mask(S::ALL_TRANSFER)
        .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
    // SAFETY: the recorder's command buffer is recording, and no render pass is
    // open (the barrier above ended it).
    unsafe {
        b.dev.device.cmd_pipeline_barrier2(
            rec.cb(),
            &vk::DependencyInfo::default().memory_barriers(&transfers),
        )
    };
}

impl Side {
    fn parts(&mut self) -> Option<Parts<'_>> {
        let Side {
            b,
            snap,
            phase,
            failed,
            values,
            ..
        } = self;
        let Phase::Open(rec) = phase else {
            bad(C::NotRecording, "a call on a list that is not open");
            return None;
        };
        if failed.is_some() {
            bad(C::NotRecording, "a call after a failure");
            return None;
        }
        Some(Parts {
            b,
            snap,
            rec,
            st: values,
        })
    }
}

#[cfg(test)]
mod tests;
