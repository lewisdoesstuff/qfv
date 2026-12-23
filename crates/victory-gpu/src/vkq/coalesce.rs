//! `ExecuteCommandLists` calls coalesced: a call's recordings are parked and go
//! to the submitter with the next ones, in the title's order, at the latest
//! when something the title can see depends on them.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use victory_vk::backend::Backend;
use victory_vk::lockrank::{Rank, Ranked, RankedGuard};
use victory_vk::pipe::{JobKind, Phase};
use victory_vk::submit::{
    CoalesceConfig, CoalesceFlush, CoalesceStats, EclCoalesce, Executable, FlushReason, QueueKind,
    SignalPark,
};

use crate::object::This;

mod breaker;
mod calls;
mod env;
mod publish;
mod run;
mod title_side;

pub(in crate::vkq) use breaker::*;
pub(in crate::vkq) use calls::*;
pub(in crate::vkq) use env::*;
use publish::*;
use run::*;
use title_side::*;

/// One parked call.
pub(super) struct Pend {
    b: &'static Backend,
    recs: Vec<Executable>,
    holds: Vec<Arc<crate::vklist::ListKeep>>,
    frame: u32,
    ecl_id: u64,
}

/// One parked queue `Signal`: the title's fence object (a reference
/// taken when it parked, given back after the signal) and the value.
pub(super) struct SigPend {
    b: &'static Backend,
    kind: QueueKind,
    fence: usize,
    value: u64,
}

impl SigPend {
    fn kind(&self) -> QueueKind {
        self.kind
    }
}

/// M10: calls per OS thread id, for the 16 first threads seen (the rest
/// counted together), since the last 10 s line.
#[derive(Default)]
struct TidHist {
    slots: [(u32, u64); 16],
    other: u64,
}

impl TidHist {
    fn note(&mut self) {
        // SAFETY: no arguments; the calling thread's id.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        // Thread ids are never 0: 0 marks a free slot.
        for s in &mut self.slots {
            if s.0 == tid || s.0 == 0 {
                *s = (tid, s.1 + 1);
                return;
            }
        }
        self.other += 1;
    }

    /// `[tid:n ...]`, most calls first, then `other=n` when any; and
    /// empties it for the next line.
    fn take_line(&mut self) -> String {
        let mut v: Vec<(u32, u64)> = self.slots.iter().copied().filter(|s| s.0 != 0).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut out: Vec<String> = v.iter().map(|(t, n)| format!("{t}:{n}")).collect();
        if self.other > 0 {
            out.push(format!("other={}", self.other));
        }
        *self = TidHist::default();
        format!("[{}]", out.join(" "))
    }
}

struct Co {
    core: EclCoalesce<Pend, SigPend>,
    /// M10: the threads that made coalesced ECL calls, and those that
    /// ran flushes (a flush runs on whichever thread triggers it).
    ecl_tids: TidHist,
    flush_tids: TidHist,
    /// ns spent parking calls (take + decide), since the start.
    park_ns: u64,
    /// The last 10 s line: when, at which frame, the stats, park ns and
    /// signal polls then.
    line: Option<(Instant, u64, CoalesceStats, u64, u64)>,
}

/// Ranked `Co` (T2.3 v2): the lowest rank; the pipe's worker never
/// takes it (`IN_FLUSH`).
static CO: Ranked<Option<Co>> = Ranked::new(Rank::Co, None);
/// Lists parked now, and when the oldest came (ns on `clock`): read
/// lock-free by the fence poll and the stall breaker.
static PENDING: AtomicUsize = AtomicUsize::new(0);
static SINCE_NS: AtomicU64 = AtomicU64::new(0);
static BREAKER: AtomicBool = AtomicBool::new(false);
/// Polls that spun on a fence with a parked signal (cumulative).
static SIG_POLLS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread runs a flush (holds `CO`).
    static IN_FLUSH: Cell<bool> = const { Cell::new(false) };
}

fn clock() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn lock() -> RankedGuard<'static, Option<Co>> {
    CO.lock()
}

fn co(g: &mut Option<Co>) -> &mut Co {
    g.get_or_insert_with(|| Co {
        core: EclCoalesce::new(env().cfg),
        ecl_tids: TidHist::default(),
        flush_tids: TidHist::default(),
        park_ns: 0,
        line: None,
    })
}

fn kind_of(qi: usize) -> QueueKind {
    match qi {
        0 => QueueKind::Graphics,
        1 => QueueKind::Compute,
        _ => QueueKind::Transfer,
    }
}

#[cfg(test)]
mod w39_tests;

/// T2.3 (`VICTORY_VK_PIPE_SUBMIT=1`, default off; only with coalescing
/// on): the submit side of each coalesced flush runs on one
/// `vk-pipe-submit` thread, at most one flush in flight
/// (`victory_vk::pipe`). The worker is marked `IN_FLUSH` for good, so
/// anything it calls back into here goes straight through and it never
/// takes `CO` (a title thread may hold `CO` while it waits for room).
///
/// What moved and why it is safe: the ring take inside `release` now
/// runs after the title has gone on. Under D3D12 rules the title does
/// not overwrite memory a list it executed reads until a fence says the
/// card is done, and those fences pass only once the worker has
/// submitted (their signals queue behind it). Writes it makes for later
/// lists may be taken into this flush's copy, as they already are when
/// another title thread writes while one flushes; other queues' batches
/// wait on that prelude (`VICTORY_VK_PREP_WAIT`, on by default).
mod pipe;
