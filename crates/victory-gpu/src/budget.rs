//! Diagnostics: where a frame's milliseconds go (`VICTORY_FRAME_BUDGET=1`).
//!
//! Four measurements, logged together every five seconds (lines starting
//! "frame budget"), all per presented frame:
//!
//! 1. **Spans**: timers around the steps of ours that the frame line lumps
//!    together (the submission's preparing, its settles, the present; on
//!    the recording threads binding, descriptor tables, pipeline lookups,
//!    barriers, device-removed notes), each with its count and time, and
//!    the title's list calls by the line of `list.rs` they came through.
//! 2. **A sampler**: a thread of ours suspends each thread that ran since
//!    its last look (`VICTORY_FRAME_BUDGET_HZ` times a second, 500 by
//!    default), reads its registers, walks its stack and resumes it. Each
//!    sample says whose code ran (the title's images, ours, the graphics
//!    driver, the D3D12 runtime, the system) and on whose behalf (the first
//!    frame that is ours or the title's), the span the thread was in, and
//!    our functions on the stack. With each thread's processor time that
//!    makes milliseconds: how much of the frame is the title's own work.
//! 3. **The card's busy time**: a thread of ours waits for every value our
//!    queue's fence is signalled to, in order, so each submission's time on
//!    the card is known (from when it was sent or the one before finished,
//!    to when it finished).
//! 4. **A timeline** (`VICTORY_FRAME_BUDGET_DIR=<folder>`): the spans of at
//!    least 20 microseconds, the title's list calls in bursts, the card's
//!    busy stretches and the presents, as Chrome trace files (chrome://tracing,
//!    Perfetto) of the last three seconds, written every twenty seconds.
//!
//! What it costs is measured too (the sampler's own processor time and the
//! time threads stood suspended); the switch off costs one test per span.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// The steps timed (span kinds). The order is the report's.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub(crate) enum K {
    // The submitting thread (`Host::submit`, `Host::settle`).
    Submit = 1,
    SubmitLock,
    LateBlocked,
    Sweep,
    MakeWaiting,
    AskOnce,
    Deferred,
    StepCopy,
    StepRun,
    StepGpuWrite,
    StepTexture,
    // Inside run_deferred's umbrella (cpath 11-28, 704: ~6 ms a frame had no
    // span): refreshes noted into the batch, and the final flush.
    StepRefresh,
    DeferredFlush,
    AskAhead,
    Refresh,
    Snapshots,
    CardBefore,
    Execute,
    Declared,
    SettleWait,
    SettleBack,
    SettleLand,
    RelayWait,
    Present,
    // The recording threads (list calls).
    Bind,
    Tables,
    HeapBuffers,
    HeapTextures,
    MemoryReady,
    PipelineLookup,
    RecordRefresh,
    EnsureState,
    Note,
    ListClose,
    ListReset,
    // Inside Shadow::update on submit (C3-hybrid probe, cpath/C3-HYBRID.md).
    ShadowPending,
    ShadowLight,
    ShadowMemo,
    ShadowAsk,
    ShadowStale,
    ShadowWhole,
    BatchBrought,
    // Inside the heap sync (descriptor::sync_heaps, its thread).
    SyncRead,
    SyncCompare,
    SyncMirror,
    SyncCatchUp,
    SyncPass,
    // Inside HostHeap::mirror_locked, for the heap sync's records only.
    MirSlotLock,
    MirViewAt,
    MirNull,
    MirNoteBuffer,
    MirWaiting,
    MirMake,
    MirKeep,
    MirUnmake,
    // Inside the title copy and fill steps (run_deferred).
    CopyFlush,
    CopyCurrent,
    CopyHold,
    CopyDiag,
    CopyMove,
    CopyWrote,
    FillMove,
    // Inside `submit`, what had no span (cpath, SUBMIT-BUDGET #4).
    SubPrelude,
    SubQueueOrder,
    SubDiag,
    SubDrop,
    // Anywhere.
    TexRefresh,
    WideJob,
    WideOwn,
    WideTail,
    // `card_before` and the relay's main-queue fetch, apart.
    CardOrderLock,
    CardWorkLock,
    CardExecute,
    RelayOrderHeld,
    // Inside `submit` (`local/subspan`): `late_blocked`'s parts, and what
    // had no span of its own.
    LateReads,
    FillAhead,
    LateMerge,
    SyncHeaps,
    Preparing,
    AskOnceSpans,
    AfterExecute,
    // Inside `stale_under_flights`'s merge (`Shadow::merge_under_writes`).
    MergeAsk,
    MergeCompare,
    MergeNote,
    // Inside `watch::guard` (inplace, after cpath's 635: ~74 us a call).
    GuardAll,
    GuardLock,
    GuardClean,
    GuardWalk,
    GuardProtect,
    GuardAliases,
    // Inside `State::tables` (R2.4b sizing, cpath 11-28).
    TabKey,
    TabHit,
    TabFill,
    TabFillPlace,
    TabFillReadable,
    TabEntry,
    TabRecord,
    TabRecordPlace,
    TabRecordReadable,
    TabRecordKey,
    TabRecordHit,
    TabEntryViews,
    Kinds,
}

const KINDS: usize = K::Kinds as usize;

const NAMES: [&str; KINDS] = [
    "-",
    "submit (all)",
    "submit: waiting for the submission lock",
    "submit: is a flight's write read? (late_blocked, stale_under_flights)",
    "submit: sweep of idle objects",
    "submit: slots waiting for textures (make_waiting)",
    "submit: one write-watch asking (ask_once)",
    "submit: the lists' steps (run_deferred, all)",
    "step: title copies and fills",
    "step: work run on title memory",
    "step: ranges shaders write (snapshots)",
    "step: texture staging refresh",
    "step: refresh noted into the batch (batch.add)",
    "submit: the lists' steps' final refresh flush (batch.flush, wide)",
    "refresh: write-watch asking ahead",
    "refresh: buffer copies brought up to date",
    "submit: snapshots taken (take_snapshots)",
    "submit: copies in the card's memory (card_before)",
    "submit: ExecuteCommandLists and Signal",
    "submit: declared writes",
    "settle: waiting for the card",
    "settle: copy-back (card_back, hand_back)",
    "settle: landing (read-backs, bottom-of-pipe writes, fences)",
    "relay: waiting",
    "present (all)",
    "record: bind (root signature, pipeline, user data, views)",
    "record: descriptor tables",
    "record: heap buffer views",
    "record: heap textures",
    "record: title memory by address",
    "record: pipeline lookup",
    "record: buffer refresh noted (Shadow::refresh)",
    "record: resource states (barriers)",
    "record: device-removed note (DRED marker)",
    "record: list close",
    "record: list reset",
    "update: ranges shaders write, filtered (pending)",
    "update: light check (journal: nothing_new + refresh_check)",
    "update: memo check (current)",
    "update: what was written asked (writes_memo)",
    "update: stale pages stored (copy_stale: copy or merge)",
    "update: whole range stored (not watched)",
    "batch: copied ranges kept (brought)",
    "heap sync: changed pages read (read_into)",
    "heap sync: records compared with those last seen",
    "heap sync: new records mirrored (host views made)",
    "heap sync: the worker's catch-up (VICTORY_SYNC_THREAD)",
    "heap sync: a pass of its thread (VICTORY_SYNC_THREAD)",
    "sync mirror: the slot's lock waited for",
    "sync mirror: the view looked up (key_of, view_at)",
    "sync mirror: not a view, slot made null",
    "sync mirror: buffer bookkeeping (note_buffer, stale slots found)",
    "sync mirror: a texture waiting for its host copy (wait_for)",
    "sync mirror: the host view made (make, null_for)",
    "sync mirror: kind, kept resource and key noted",
    "sync mirror: stale slots made null (unmake)",
    "title copy: refreshes before it done (flush)",
    "title copy: copies kept current cut (textures, bulk, current.retain)",
    "copy or fill: held behind flights? (hold)",
    "copy or fill: diagnostics only (fill_check, backreads)",
    "title copy: bytes moved (copy_mapped)",
    "title copy: the journal told (watch::wrote)",
    "fill: bytes moved (copy_fill)",
    "submit: preludes of the lists (clamps, states)",
    "submit: after card_before, before ExecuteCommandLists",
    "submit: diagnostics only (copystat submission begins/ends)",
    "submit: the batch and lists let go",
    "texture refresh (detiling)",
    "wide job (helper threads)",
    "wide: the caller's own share of the jobs (wide_run_own)",
    "wide: the caller waiting for the helpers' last jobs (wide_run_own)",
    "card_before: waiting for the queue order lock",
    "card_before: waiting for the card work lock",
    "card_before: ExecuteCommandLists of the sends",
    "relay: queue order held for a main-queue fetch",
    "late_blocked: the steps that read what flights write (blocked_by)",
    "late_blocked: fills read ahead noted (fill_ahead::read_many)",
    "late_blocked: title bytes merged under flights (stale_under_flights)",
    "submit: descriptor heaps synced (sync_heaps)",
    "submit: ranges shaders write counted (shadow::preparing)",
    "submit: ranges for the one asking gathered",
    "submit: after ExecuteCommandLists (flight noted, declared writes, copystat)",
    "merge under flights: what the title wrote (watch::writes)",
    "merge under flights: title memory read and compared",
    "merge under flights: changed runs noted for the card",
    "guards: all of an asking (watch::guard)",
    "guards: waiting for the guards' lock",
    "guards: the range's clean blocks listed",
    "guards: the walk over the range's blocks (protect included)",
    "guards: made read-only again (VirtualProtect)",
    "guards: aliases of the blocks taken",
    "tables: records read, hashed and looked up in the list's cache (fresh_tables)",
    "tables: a list-cache hit's tail (constants again, views readable)",
    "tables: made in dynamic slots (all of it)",
    "tables, made: constants placed (cbv_in_place::place)",
    "tables, made: views made readable",
    "tables: read at title slots without R2.4 (table_entry)",
    "tables, R2.4: bound at title slots (record_table, all of it)",
    "tables, R2.4: constants placed (cbv_in_place::place)",
    "tables, R2.4: views made readable",
    "tables, R2.4: records read and hashed for the list's cache",
    "tables, R2.4: a list-cache hit's tail (constants again, views readable)",
    "tables: read at title slots through the record map (readable only)",
];

/// Whether the measurement is on (`VICTORY_FRAME_BUDGET`, not `0`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FRAME_BUDGET").is_some_and(|v| v != "0");
        if on {
            start();
        }
        on
    })
}

/// Microseconds since the first call.
fn now_us() -> u64 {
    epoch().elapsed().as_micros() as u64
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

// ---------------------------------------------------------------------------
// Spans and the tag each thread is in.

/// Count and nanoseconds by kind, since the last report.
static SPANS: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];

/// Threads' tags for the sampler: thread id and the span (or list call
/// line, with the top bit) the thread is in now.
const SLOTS: usize = 1024;
static SLOT_THREAD: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static SLOT_TAG: [AtomicU16; SLOTS] = [const { AtomicU16::new(0) }; SLOTS];
static SLOTS_USED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn slot() -> usize {
    SLOT.with(|s| {
        if s.get() == usize::MAX {
            let i = SLOTS_USED.fetch_add(1, Relaxed);
            if i < SLOTS {
                SLOT_THREAD[i].store(thread_id(), Relaxed);
            }
            s.set(i);
        }
        s.get()
    })
}

/// A timed step; ends when dropped.
pub(crate) struct Span {
    kind: u16,
    prev: u16,
    slot: usize,
    started: Instant,
}

/// Times `kind` until the guard is dropped (nothing with the switch off).
#[inline]
pub(crate) fn span(kind: K) -> Option<Span> {
    if !on() {
        return None;
    }
    Some(begin(kind as u16))
}

fn begin(tag: u16) -> Span {
    let slot = slot();
    let prev = if slot < SLOTS {
        SLOT_TAG[slot].swap(tag, Relaxed)
    } else {
        0
    };
    Span {
        kind: tag,
        prev,
        slot,
        started: Instant::now(),
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let ended = Instant::now();
        let ns = (ended - self.started).as_nanos() as u64;
        if self.slot < SLOTS {
            SLOT_TAG[self.slot].store(self.prev, Relaxed);
        }
        if self.kind & LINE_TAG != 0 {
            list_call_ended(self.kind & !LINE_TAG, self.started, ns);
            return;
        }
        let k = usize::from(self.kind).min(KINDS - 1);
        SPANS[k][0].fetch_add(1, Relaxed);
        SPANS[k][1].fetch_add(ns, Relaxed);
        if ns >= 20_000 && trace_on() {
            push(Ev {
                thread: thread_id(),
                kind: self.kind,
                at: (self.started - epoch()).as_micros() as u64,
                us: (ns / 1000) as u32,
            });
        }
    }
}

/// The tag bit of a list call (its `list.rs` line below it).
const LINE_TAG: u16 = 0x8000;

/// A title list call that came through `list.rs` line `line`; timed until
/// the guard is dropped.
#[inline]
pub(crate) fn list_call(line: u32) -> Option<Span> {
    if !on() {
        return None;
    }
    Some(begin(LINE_TAG | (line as u16 & !LINE_TAG)))
}

/// List-call time by line (nanoseconds, calls), all threads, since the
/// last report.
static LINES: Mutex<Option<HashMap<u16, (u64, u64)>>> = Mutex::new(None);

thread_local! {
    /// This thread's list calls not yet added to [`LINES`], and the
    /// nanoseconds in them.
    static UNSENT: RefCell<(Vec<(u16, u64, u64)>, u64)> = const { RefCell::new((Vec::new(), 0)) };
    /// The burst of list calls under way on this thread (for the
    /// timeline): its start and end, microseconds, and calls.
    static BURST: Cell<(u64, u64, u32)> = const { Cell::new((0, 0, 0)) };
}

fn list_call_ended(line: u16, started: Instant, ns: u64) {
    UNSENT.with(|u| {
        let mut u = u.borrow_mut();
        match u.0.iter_mut().find(|e| e.0 == line) {
            Some(e) => (e.1, e.2) = (e.1 + ns, e.2 + 1),
            None => u.0.push((line, ns, 1)),
        }
        u.1 += ns;
        if u.1 >= 2_000_000 {
            let mut all = LINES.lock().unwrap_or_else(|e| e.into_inner());
            let all = all.get_or_insert_with(HashMap::new);
            for (line, ns, n) in u.0.drain(..) {
                let e = all.entry(line).or_insert((0, 0));
                (e.0, e.1) = (e.0 + ns, e.1 + n);
            }
            u.1 = 0;
        }
    });
    if !trace_on() {
        return;
    }
    // Calls closer than 30 microseconds apart are one burst.
    let at = (started - epoch()).as_micros() as u64;
    let end = at + ns / 1000;
    BURST.with(|b| {
        let (from, to, n) = b.get();
        if n > 0 && at <= to + 30 {
            b.set((from, end.max(to), n + 1));
            return;
        }
        if n > 0 {
            push(Ev {
                thread: thread_id(),
                kind: BURST_KIND,
                at: from,
                us: (to - from) as u32,
            });
        }
        b.set((at, end, 1));
    });
}

// ---------------------------------------------------------------------------
// The card's busy time (each fence value of our queue, in order).

/// What a submission was: the title's lists sent ahead, our present's copy
/// sent ahead, or a submission waited for at once.
#[derive(Clone, Copy)]
pub(crate) enum G {
    Late = 0,
    Own = 1,
    Sync = 2,
}

/// Microseconds the card was busy by [`G`], submissions by [`G`], and the
/// microseconds from a send to the card starting it (queued behind
/// earlier work) summed.
static CARD: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

struct Sent {
    fence: Option<windows::Win32::Graphics::Direct3D12::ID3D12Fence>,
    line: std::collections::VecDeque<(u64, u64, G)>,
}

// SAFETY: a free-threaded fence behind a lock.
unsafe impl Send for Sent {}

static SENT: Mutex<Sent> = Mutex::new(Sent {
    fence: None,
    line: std::collections::VecDeque::new(),
});
static SENT_MOVED: Condvar = Condvar::new();

/// Our queue was told to signal `fence` to `value` behind work of kind
/// `what` (just after `ExecuteCommandLists`).
pub(crate) fn card_sent(
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
    what: G,
) {
    if !on() {
        return;
    }
    let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
    if sent.fence.is_none() {
        sent.fence = Some(fence.clone());
        let _ = std::thread::Builder::new()
            .name("victory-budget-card".into())
            .spawn(card_watch);
    }
    sent.line.push_back((value, now_us(), what));
    SENT_MOVED.notify_one();
}

fn card_watch() {
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut last_done = 0u64;
    loop {
        let (fence, (value, sent_at, what)) = {
            let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(next) = sent.line.pop_front() {
                    break (sent.fence.clone(), next);
                }
                sent = SENT_MOVED.wait(sent).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(fence) = fence else { continue };
        // SAFETY: the queue's fence and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok()
            {
                WaitForSingleObject(event, 5000);
            }
        }
        let done = now_us();
        let start = sent_at.max(last_done);
        CARD[what as usize].fetch_add(done.saturating_sub(start), Relaxed);
        CARD[3 + what as usize].fetch_add(1, Relaxed);
        CARD[6].fetch_add(start.saturating_sub(sent_at), Relaxed);
        last_done = done;
        if trace_on() {
            push(Ev {
                thread: CARD_THREAD,
                kind: CARD_KIND + what as u16,
                at: start,
                us: done.saturating_sub(start) as u32,
            });
        }
    }
}

thread_local! {
    /// The next submission on this thread is our present's copy.
    static OWN_NEXT: Cell<bool> = const { Cell::new(false) };
}

/// The next submission sent ahead on this thread is our present's copy.
pub(crate) fn next_is_own() {
    OWN_NEXT.with(|o| o.set(true));
}

/// What a submission sent ahead is: [`G::Own`] after [`next_is_own`].
pub(crate) fn late_kind() -> G {
    if OWN_NEXT.with(|o| o.replace(false)) {
        G::Own
    } else {
        G::Late
    }
}

// ---------------------------------------------------------------------------
// The timeline.

#[derive(Clone, Copy)]
struct Ev {
    thread: u32,
    kind: u16,
    at: u64,
    us: u32,
}

/// Event kinds beside the spans: a burst of list calls, a present, the
/// card busy with each [`G`].
const BURST_KIND: u16 = 200;
const PRESENT_KIND: u16 = 201;
const CARD_KIND: u16 = 210;
/// The timeline's thread for the card.
const CARD_THREAD: u32 = 1;

const RING: usize = 1 << 19;

struct Ring {
    events: Vec<Ev>,
    next: usize,
}

static TRACE: Mutex<Ring> = Mutex::new(Ring {
    events: Vec::new(),
    next: 0,
});

fn trace_dir() -> Option<&'static std::path::PathBuf> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("VICTORY_FRAME_BUDGET_DIR").map(std::path::PathBuf::from))
        .as_ref()
}

fn trace_on() -> bool {
    trace_dir().is_some()
}

fn push(ev: Ev) {
    let mut ring = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    if ring.events.len() < RING {
        ring.events.push(ev);
    } else {
        let at = ring.next;
        ring.events[at] = ev;
    }
    ring.next = (ring.next + 1) % RING;
}

/// Frames presented since the last report.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// A frame was presented.
pub(crate) fn presented() {
    if !on() {
        return;
    }
    FRAMES.fetch_add(1, Relaxed);
    if trace_on() {
        push(Ev {
            thread: thread_id(),
            kind: PRESENT_KIND,
            at: now_us(),
            us: 0,
        });
    }
}

fn kind_name(kind: u16) -> String {
    match kind {
        BURST_KIND => "list calls".into(),
        PRESENT_KIND => "present".into(),
        k if k >= CARD_KIND => ["card: title lists", "card: present copy", "card: sync"]
            [usize::from(k - CARD_KIND).min(2)]
        .into(),
        k => NAMES[usize::from(k).min(KINDS - 1)].into(),
    }
}

/// Writes the last three seconds of the timeline as a Chrome trace file in
/// the trace folder, keeping the newest four files.
fn write_trace(names: &HashMap<u32, String>) {
    let Some(dir) = trace_dir() else { return };
    let events: Vec<Ev> = {
        let ring = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        let from = now_us().saturating_sub(3_000_000);
        ring.events
            .iter()
            .copied()
            .filter(|e| e.at >= from)
            .collect()
    };
    if events.is_empty() {
        return;
    }
    use std::fmt::Write;
    let mut text = String::with_capacity(events.len() * 96 + 4096);
    text.push_str("{\"traceEvents\":[\n");
    let mut threads: Vec<u32> = events.iter().map(|e| e.thread).collect();
    threads.sort_unstable();
    threads.dedup();
    for t in &threads {
        let name = if *t == CARD_THREAD {
            "the card (our queue)".to_owned()
        } else {
            names.get(t).cloned().unwrap_or_default()
        };
        let _ = writeln!(
            text,
            "{{\"ph\":\"M\",\"pid\":1,\"tid\":{t},\"name\":\"thread_name\",\"args\":{{\"name\":\"{} {}\"}}}},",
            t,
            name.replace(['"', '\\'], "")
        );
    }
    for e in &events {
        if e.kind == PRESENT_KIND {
            let _ = writeln!(
                text,
                "{{\"ph\":\"i\",\"s\":\"g\",\"pid\":1,\"tid\":{},\"ts\":{},\"name\":\"present\"}},",
                e.thread, e.at
            );
        } else {
            let _ = writeln!(
                text,
                "{{\"ph\":\"X\",\"pid\":1,\"tid\":{},\"ts\":{},\"dur\":{},\"name\":\"{}\"}},",
                e.thread,
                e.at,
                e.us.max(1),
                kind_name(e.kind)
            );
        }
    }
    text.push_str(
        "{\"ph\":\"M\",\"pid\":1,\"name\":\"process_name\",\"args\":{\"name\":\"victory\"}}\n]}\n",
    );
    let _ = std::fs::create_dir_all(dir);
    let file = dir.join(format!("trace-{:06}.json", now_us() / 1_000_000));
    let _ = std::fs::write(&file, text);
    // The newest four.
    if let Ok(read) = std::fs::read_dir(dir) {
        let mut files: Vec<_> = read
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("trace-") && n.ends_with(".json"))
            })
            .collect();
        files.sort();
        let excess = files.len().saturating_sub(4);
        for f in files.into_iter().take(excess) {
            let _ = std::fs::remove_file(f);
        }
    }
}

// ---------------------------------------------------------------------------
// Code addresses: whose code is it.

/// The title's images, ours, the graphics driver, the D3D12 runtime and
/// shader compilers, the system, code in no module.
const CLASSES: usize = 6;
const TITLE: usize = 0;
const OURS: usize = 1;
const DRIVER: usize = 2;
const RUNTIME: usize = 3;
const SYSTEM: usize = 4;
const NOWHERE: usize = 5;
const CLASS_NAMES: [&str; CLASSES] = ["title", "ours", "driver", "runtime", "system", "no module"];

struct Module {
    start: usize,
    end: usize,
    class: usize,
    name: String,
    path: String,
    /// Its symbols were loaded ([`Symbols`]).
    symbols: bool,
}

#[derive(Default)]
struct Modules {
    known: Vec<Module>,
    nowhere: std::collections::HashSet<usize>,
}

impl Modules {
    fn find(&mut self, address: usize) -> Option<&Module> {
        if address == 0 {
            return None;
        }
        if let Some(i) = self
            .known
            .iter()
            .position(|m| m.start <= address && address < m.end)
        {
            return self.known.get(i);
        }
        if self.nowhere.contains(&(address >> 16)) {
            return None;
        }
        match module_at(address) {
            Some(m) => {
                self.known.push(m);
                self.known.last()
            }
            None => {
                self.nowhere.insert(address >> 16);
                None
            }
        }
    }

    fn class(&mut self, address: usize) -> usize {
        self.find(address).map_or(NOWHERE, |m| m.class)
    }

    fn name(&mut self, address: usize) -> String {
        match self.find(address) {
            Some(m) => format!("{}+{:#x}", m.name, address - m.start),
            None => format!("{address:#x}"),
        }
    }
}

fn module_at(address: usize) -> Option<Module> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW,
    };
    use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut module = std::ptr::null_mut();
    // SAFETY: looks up the module holding `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut info = MODULEINFO {
        lpBaseOfDll: std::ptr::null_mut(),
        SizeOfImage: 0,
        EntryPoint: std::ptr::null_mut(),
    };
    // SAFETY: our process, a loaded module, a sized structure.
    unsafe {
        K32GetModuleInformation(
            GetCurrentProcess(),
            module,
            &mut info,
            size_of::<MODULEINFO>() as u32,
        )
    };
    let mut path = [0u16; 520];
    // SAFETY: a loaded module; the buffer's length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let lower = path.to_ascii_lowercase();
    let name = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned();
    let file = name.to_ascii_lowercase();
    // SAFETY: no arguments: our executable.
    let host = unsafe { GetModuleHandleW(std::ptr::null()) } == module;
    let class = if host {
        OURS
    } else if lower.contains("driverstore") || lower.contains("\\nvidia") || file.starts_with("nv")
    {
        DRIVER
    } else if file.starts_with("d3d12")
        || file.starts_with("dxgi")
        || file.starts_with("dxcore")
        || file.starts_with("dxcompiler")
        || file.starts_with("dxil")
        || file.starts_with("d3dcompiler")
    {
        RUNTIME
    } else if lower.contains("\\windows\\") {
        SYSTEM
    } else {
        TITLE
    };
    let start = module as usize;
    Some(Module {
        start,
        end: start + (info.SizeOfImage as usize).max(1),
        class,
        name,
        path,
        symbols: false,
    })
}

// ---------------------------------------------------------------------------
// The sampler.

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` and the unwinder want a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);

const DEPTH: usize = 48;

/// One frame of a walked stack: the address, and the start of its function
/// (0 without unwind data).
#[derive(Clone, Copy, Default)]
struct Frame {
    pc: u64,
    function: u64,
}

/// Walks a suspended thread's stack (`low..high`) from `context` into
/// `frames` (no allocation: its capacity is [`DEPTH`]).
fn unwind(
    context: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
    low: usize,
    high: usize,
    known: &[(usize, usize, usize)],
    frames: &mut Vec<Frame>,
) {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
    };
    let mut aligned = Aligned(*context);
    let context = &mut aligned.0;
    // The walk is kept short: every frame unwound is a read of a suspended
    // thread's stack that nothing guards (runs 58 and 63 died in it). It
    // stops at the first title frame (whose behalf the sample is), and
    // after our own frames end; `known` holds module ranges and classes
    // (looked up before the thread was suspended: no loader lock here).
    let class_of = |pc: u64| {
        known
            .iter()
            .find(|m| m.0 <= pc as usize && (pc as usize) < m.1)
            .map(|m| m.2)
    };
    let (mut seen_ours, mut stop) = (false, false);
    while frames.len() < DEPTH {
        match class_of(context.Rip) {
            Some(TITLE) => stop = true,
            Some(OURS) => seen_ours = true,
            _ if seen_ours => break,
            _ => {}
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry =
            unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, std::ptr::null_mut()) };
        let function = if entry.is_null() {
            0
        } else {
            // SAFETY: a valid entry of `image`'s table.
            image + u64::from(unsafe { (*entry).BeginAddress })
        };
        frames.push(Frame {
            pc: context.Rip,
            function,
        });
        if stop {
            break;
        }
        let rsp = context.Rsp as usize;
        // Room above: an unwind reads saved registers and the return
        // address above `Rsp`, and a wrong frame near the top read past it.
        if rsp < low || rsp + 4096 > high {
            break;
        }
        if entry.is_null() {
            // SAFETY: `rsp` is inside the thread's stack.
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            // A function with a frame register is unwound from that
            // register: one that does not point into the stack (a frame
            // mid-prologue, or one the walk got wrong) would be read
            // through, and was (run 58: a read of all ones killed the
            // game). The walk stops there instead.
            // SAFETY: `entry` belongs to `image`; its unwind information is
            // in the image (4 header bytes; byte 3 is the frame register
            // and its offset).
            let frame_register = unsafe {
                *((image + u64::from((*entry).Anonymous.UnwindData)) as *const u8).add(3)
            } & 0x0f;
            if frame_register != 0 {
                let value = match frame_register {
                    3 => context.Rbx,
                    5 => context.Rbp,
                    6 => context.Rsi,
                    7 => context.Rdi,
                    12 => context.R12,
                    13 => context.R13,
                    14 => context.R14,
                    15 => context.R15,
                    _ => 0,
                } as usize;
                if value < low || value >= high {
                    break;
                }
            }
            let (mut data, mut frame) = (std::ptr::null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
    }
}

/// What the sampler knows of a thread.
struct Thread {
    id: u32,
    handle: windows_sys::Win32::Foundation::HANDLE,
    name: String,
    /// The thread's stack (low, high).
    stack: (usize, usize),
    cycles: u64,
    /// Cycles run since the last report (`QueryThreadCycleTime`: exact,
    /// where `GetThreadTimes` moves in clock ticks of 15.6 ms).
    ran: u64,
    /// Processor time at the last report (user, kernel), microseconds.
    times: (u64, u64),
    /// Since the last report: processor time (user, kernel), and samples by
    /// the class of the code running (leaf) and of whose behalf (owner).
    spent: (u64, u64),
    samples: [[u32; CLASSES]; CLASSES],
    alive: bool,
}

/// What the samples since the last report say beyond the threads' table.
#[derive(Default)]
struct Tally {
    /// Our functions: samples with the function running (self: the first
    /// frame of ours; leaf class below it) and on the stack at all.
    ours_self: HashMap<u64, [u32; CLASSES]>,
    ours_all: HashMap<u64, u32>,
    /// The title's functions with the title running or calling down
    /// (self: the first title frame), and the samples by leaf class.
    title_self: HashMap<u64, [u32; CLASSES]>,
    /// The function running when it is not ours (system, driver, runtime,
    /// title), by whose behalf: what the title's "system" time is.
    leaf: HashMap<(u64, u8), u32>,
    /// Samples by the tag of the thread (span or list call line), by
    /// thread kind: the submitting thread, recording threads, others.
    tags: HashMap<u16, u32>,
    /// Samples taken, and the microseconds threads stood suspended.
    taken: u64,
    suspended_us: u64,
}

fn thread_name(handle: windows_sys::Win32::Foundation::HANDLE) -> String {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::GetThreadDescription;
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(handle, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast());
        text
    }
}

fn stack_of(handle: windows_sys::Win32::Foundation::HANDLE) -> (usize, usize) {
    use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadBasicInformation};
    let mut info = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            handle,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        return (0, 0);
    }
    // SAFETY: the TEB of a live thread of this process: its NT_TIB holds
    // the stack base at +8 and the stack limit at +0x10.
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    (low, high)
}

fn times_of(handle: windows_sys::Win32::Foundation::HANDLE) -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetThreadTimes;
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: an open thread handle and four valid out pointers.
    unsafe { GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) };
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    (us(user), us(kernel))
}

fn process_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four valid out pointers.
    unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    (us(user), us(kernel))
}

/// Adds threads started since the last look and marks those gone.
fn refresh_threads(threads: &mut Vec<Thread>, me: u32) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
        THREAD_SUSPEND_RESUME,
    };
    // SAFETY: plain queries and a snapshot of the system's threads.
    let (process, snapshot) = unsafe {
        (
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return;
    }
    let mut seen = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            seen.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    for t in threads.iter_mut() {
        t.alive = seen.contains(&t.id);
    }
    for id in seen {
        if let Some(t) = threads.iter_mut().find(|t| t.id == id) {
            if t.name.is_empty() {
                t.name = thread_name(t.handle);
            }
            continue;
        }
        // SAFETY: opens a thread of our own process.
        let handle = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if handle.is_null() {
            continue;
        }
        threads.push(Thread {
            id,
            handle,
            name: thread_name(handle),
            stack: stack_of(handle),
            cycles: 0,
            ran: 0,
            times: times_of(handle),
            spent: (0, 0),
            samples: [[0; CLASSES]; CLASSES],
            alive: true,
        });
    }
}

/// Samples the threads that ran since the last look.
fn sample(
    threads: &mut [Thread],
    modules: &mut Modules,
    tally: &mut Tally,
    frames: &mut Vec<Frame>,
) {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT_FULL_AMD64, GetThreadContext};
    use windows_sys::Win32::System::Threading::{ResumeThread, SuspendThread};
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let used = SLOTS_USED.load(Relaxed).min(SLOTS);
    for t in threads.iter_mut().filter(|t| t.alive) {
        let mut cycles = 0u64;
        // SAFETY: an open thread handle.
        if unsafe { QueryThreadCycleTime(t.handle, &mut cycles) } == 0 {
            continue;
        }
        let ran = if t.cycles == 0 {
            0
        } else {
            cycles.saturating_sub(t.cycles)
        };
        t.cycles = cycles;
        t.ran += ran;
        // A thread that ran less than about 20 microseconds since the last
        // look counts as idle.
        if ran < 80_000 {
            continue;
        }
        if t.stack.1 == 0 {
            t.stack = stack_of(t.handle);
        }
        // SAFETY: zeroed is a valid CONTEXT.
        let mut context = Aligned(unsafe { std::mem::zeroed() });
        context.0.ContextFlags = CONTEXT_FULL_AMD64;
        frames.clear();
        let known: Vec<(usize, usize, usize)> = modules
            .known
            .iter()
            .map(|m| (m.start, m.end, m.class))
            .collect();
        let held = Instant::now();
        // SAFETY: suspends, reads and resumes a thread that is not this
        // one; nothing in between allocates (`frames` has its capacity) or
        // takes a lock of ours.
        unsafe {
            if SuspendThread(t.handle) == u32::MAX {
                continue;
            }
            if GetThreadContext(t.handle, &mut context.0) != 0 {
                unwind(&context.0, t.stack.0, t.stack.1, &known, frames);
            }
            ResumeThread(t.handle);
        }
        tally.suspended_us += held.elapsed().as_micros() as u64;
        if frames.is_empty() {
            continue;
        }
        tally.taken += 1;
        let leaf = modules.class(frames[0].pc as usize);
        let mut owner = leaf;
        let mut first_ours = None;
        let mut first_title = None;
        let mut on_stack: [u64; DEPTH] = [0; DEPTH];
        let mut n = 0;
        for f in frames.iter() {
            let class = modules.class(f.pc as usize);
            if class == OURS {
                if first_ours.is_none() {
                    first_ours = Some(f.function.max(f.pc));
                    if first_title.is_none() {
                        owner = OURS;
                    }
                }
                let key = f.function.max(f.pc);
                if f.function != 0 && !on_stack[..n].contains(&key) {
                    on_stack[n] = key;
                    n += 1;
                }
            } else if class == TITLE && first_title.is_none() {
                first_title = Some(f.function.max(f.pc));
                if first_ours.is_none() {
                    owner = TITLE;
                }
            }
        }
        t.samples[leaf][owner] += 1;
        if leaf != OURS {
            *tally
                .leaf
                .entry((frames[0].function.max(frames[0].pc), owner as u8))
                .or_insert(0) += 1;
        }
        if let Some(f) = first_ours
            && owner == OURS
        {
            tally.ours_self.entry(f).or_insert([0; CLASSES])[leaf] += 1;
        }
        for &f in &on_stack[..n] {
            *tally.ours_all.entry(f).or_insert(0) += 1;
        }
        if let Some(f) = first_title
            && owner == TITLE
        {
            tally.title_self.entry(f).or_insert([0; CLASSES])[leaf] += 1;
        }
        let tag = (0..used)
            .find(|&i| SLOT_THREAD[i].load(Relaxed) == t.id)
            .map_or(0, |i| SLOT_TAG[i].load(Relaxed));
        *tally.tags.entry(tag).or_insert(0) += 1;
    }
}

/// Names of our functions (by address), from our program database.
struct Symbols {
    ready: bool,
    names: HashMap<u64, String>,
}

impl Symbols {
    fn name(&mut self, address: u64, modules: &mut Modules) -> String {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            SYMBOL_INFOW, SYMOPT_DEFERRED_LOADS, SYMOPT_UNDNAME, SymFromAddrW, SymInitializeW,
            SymSetOptions,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if let Some(n) = self.names.get(&address) {
            return n.clone();
        }
        if !self.ready {
            self.ready = true;
            // SAFETY: plain setup of the symbol handler for this process,
            // used by this thread only.
            unsafe {
                SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
                // `VICTORY_FRAME_BUDGET_SYMBOLS`: a folder holding the
                // run's `victory.pdb` (the build folder's may be newer).
                let path: Option<Vec<u16>> = std::env::var("VICTORY_FRAME_BUDGET_SYMBOLS")
                    .ok()
                    .map(|p| p.encode_utf16().chain([0]).collect());
                SymInitializeW(
                    GetCurrentProcess(),
                    path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                    1,
                );
            }
        }
        // The module's symbols, once (the invading initialisation did not
        // load our executable's).
        if let Some(i) = modules
            .known
            .iter()
            .position(|m| m.start <= address as usize && (address as usize) < m.end)
            .or_else(|| {
                modules.find(address as usize)?;
                Some(modules.known.len() - 1)
            })
            && !modules.known[i].symbols
        {
            use windows_sys::Win32::System::Diagnostics::Debug::SymLoadModuleExW;
            use windows_sys::Win32::System::Diagnostics::Debug::SymSetSearchPathW;
            let m = &mut modules.known[i];
            m.symbols = true;
            // Where to look: the module's folder, and the switch's.
            let folder = m.path.rsplit_once(['\\', '/']).map_or("", |p| p.0);
            let search: Vec<u16> = std::env::var("VICTORY_FRAME_BUDGET_SYMBOLS")
                .map_or_else(|_| folder.to_owned(), |s| format!("{s};{folder}"))
                .encode_utf16()
                .chain([0])
                .collect();
            // SAFETY: a NUL-terminated path list.
            unsafe { SymSetSearchPathW(GetCurrentProcess(), search.as_ptr()) };
            let path: Vec<u16> = m.path.encode_utf16().chain([0]).collect();
            // SAFETY: a loaded module's file, base and size.
            unsafe {
                SymLoadModuleExW(
                    GetCurrentProcess(),
                    std::ptr::null_mut(),
                    path.as_ptr(),
                    std::ptr::null(),
                    m.start as u64,
                    (m.end - m.start) as u32,
                    std::ptr::null(),
                    0,
                )
            };
        }
        #[repr(C)]
        struct Info {
            info: SYMBOL_INFOW,
            more: [u16; 512],
        }
        // SAFETY: zeroed is valid for the plain structure.
        let mut info: Info = unsafe { std::mem::zeroed() };
        info.info.SizeOfStruct = size_of::<SYMBOL_INFOW>() as u32;
        info.info.MaxNameLen = 512;
        let mut displacement = 0u64;
        // SAFETY: a sized structure with room for the name.
        let found = unsafe {
            SymFromAddrW(
                GetCurrentProcess(),
                address,
                &mut displacement,
                &mut info.info,
            )
        } != 0;
        let name = if found {
            let len = (info.info.NameLen as usize).min(512);
            // SAFETY: the name runs on past the structure into `more`.
            let name = unsafe { std::slice::from_raw_parts(info.info.Name.as_ptr(), len) };
            String::from_utf16_lossy(name)
        } else {
            modules.name(address as usize)
        };
        self.names.insert(address, name.clone());
        name
    }
}

fn start() {
    let _ = epoch();
    let _ = std::thread::Builder::new()
        .name("victory-budget-sampler".into())
        .spawn(sampler);
}

fn sampler() {
    let hz: u64 = std::env::var("VICTORY_FRAME_BUDGET_HZ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(500)
        .min(5000);
    // `VICTORY_FRAME_BUDGET_HZ=0`: no sampling (it suspends threads and
    // walks their stacks); the spans, the card and the timeline stay.
    let sampling = hz > 0;
    let tick = std::time::Duration::from_micros(1_000_000 / hz.max(10));
    let me = thread_id();
    let mut threads: Vec<Thread> = Vec::new();
    let mut modules = Modules::default();
    let mut tally = Tally::default();
    let mut symbols = Symbols {
        ready: false,
        names: HashMap::new(),
    };
    let mut frames: Vec<Frame> = Vec::with_capacity(DEPTH);
    let mut listed = Instant::now() - std::time::Duration::from_secs(10);
    let mut reported = Instant::now();
    let mut traced = Instant::now();
    let mut process = process_times();
    let mut own = times_of_current();
    // SAFETY: reads the time-stamp counter.
    let mut tsc = unsafe { core::arch::x86_64::_rdtsc() };
    loop {
        let next = Instant::now() + tick;
        if listed.elapsed() >= std::time::Duration::from_secs(1) {
            refresh_threads(&mut threads, me);
            listed = Instant::now();
        }
        if sampling {
            sample(&mut threads, &mut modules, &mut tally, &mut frames);
        }
        if reported.elapsed() >= std::time::Duration::from_secs(5) {
            let wall = reported.elapsed();
            reported = Instant::now();
            let now = process_times();
            let spent = (now.0 - process.0, now.1 - process.1);
            process = now;
            let mine = times_of_current();
            let sampler_us = (mine.0 + mine.1).saturating_sub(own.0 + own.1);
            own = mine;
            for t in threads.iter_mut() {
                let now = times_of(t.handle);
                t.spent = (
                    now.0.saturating_sub(t.times.0),
                    now.1.saturating_sub(t.times.1),
                );
                t.times = now;
            }
            // Thread cycles count at the time-stamp counter's rate.
            // SAFETY: reads the time-stamp counter.
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let per_us = (now_tsc - tsc) as f64 / wall.as_micros().max(1) as f64;
            tsc = now_tsc;
            report(
                &mut threads,
                &mut modules,
                &mut symbols,
                std::mem::take(&mut tally),
                wall,
                spent,
                sampler_us,
                per_us,
            );
            for t in threads.iter_mut() {
                t.samples = [[0; CLASSES]; CLASSES];
                t.ran = 0;
            }
            // Threads gone: let them go.
            threads.retain(|t| {
                if !t.alive {
                    // SAFETY: we opened it.
                    unsafe { windows_sys::Win32::Foundation::CloseHandle(t.handle) };
                }
                t.alive
            });
        }
        if trace_on() && traced.elapsed() >= std::time::Duration::from_secs(20) {
            traced = Instant::now();
            let names: HashMap<u32, String> =
                threads.iter().map(|t| (t.id, t.name.clone())).collect();
            write_trace(&names);
        }
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        }
    }
}

fn times_of_current() -> (u64, u64) {
    // SAFETY: a pseudo handle of this thread.
    times_of(unsafe { windows_sys::Win32::System::Threading::GetCurrentThread() })
}

fn tag_name(tag: u16) -> String {
    if tag & LINE_TAG != 0 {
        format!("list call (list.rs:{})", tag & !LINE_TAG)
    } else if tag == 0 {
        "no span".into()
    } else {
        NAMES[usize::from(tag).min(KINDS - 1)].into()
    }
}

fn report(
    threads: &mut [Thread],
    modules: &mut Modules,
    symbols: &mut Symbols,
    tally: Tally,
    wall: std::time::Duration,
    spent: (u64, u64),
    sampler_us: u64,
    cycles_per_us: f64,
) {
    let frames = FRAMES.swap(0, Relaxed).max(1) as f64;
    let ms_frame = wall.as_secs_f64() * 1e3 / frames;
    let per = |us: u64| us as f64 / 1e3 / frames;
    // 1. Spans.
    let mut spans: Vec<(usize, u64, u64)> = (1..KINDS)
        .map(|k| {
            (
                k,
                SPANS[k][0].swap(0, Relaxed),
                SPANS[k][1].swap(0, Relaxed),
            )
        })
        .filter(|s| s.1 > 0)
        .collect();
    spans.sort_by_key(|s| std::cmp::Reverse(s.2));
    let text: Vec<String> = spans
        .iter()
        .map(|&(k, n, ns)| {
            format!(
                "{} {:.2} ms in {:.0}",
                NAMES[k],
                ns as f64 / 1e6 / frames,
                n as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "frame budget: {frames:.0} frames, {ms_frame:.1} ms/frame; the process ran {:.1} ms user + {:.1} ms kernel a frame ({:.2} cores busy); spans per frame: {}",
        per(spent.0),
        per(spent.1),
        (spent.0 + spent.1) as f64 / 1e3 / (wall.as_secs_f64() * 1e3),
        text.join("; ")
    );
    // List calls by line.
    let lines = LINES.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut lines: Vec<(u16, (u64, u64))> = lines.into_iter().flatten().collect();
    lines.sort_by_key(|l| std::cmp::Reverse(l.1.0));
    let all: u64 = lines.iter().map(|l| l.1.0).sum();
    let text: Vec<String> = lines
        .iter()
        .take(30)
        .map(|(line, (ns, n))| {
            format!(
                "list.rs:{line} {:.2} ms in {:.0}",
                *ns as f64 / 1e6 / frames,
                *n as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "frame budget, list calls by place: {:.1} ms a frame in all; {}",
        all as f64 / 1e6 / frames,
        text.join(", ")
    );
    // 2. Threads: processor time, and of it by whose code (samples).
    let mut by_class = [[0f64; CLASSES]; CLASSES];
    threads.sort_by_key(|t| std::cmp::Reverse(t.ran));
    let us_of = |cycles: u64| cycles as f64 / cycles_per_us.max(1.0);
    let mut lines = Vec::new();
    for t in threads.iter() {
        let cpu = us_of(t.ran);
        let n: u32 = t.samples.iter().flatten().sum();
        if n > 0 {
            for (leaf, row) in t.samples.iter().enumerate() {
                for (owner, &s) in row.iter().enumerate() {
                    by_class[leaf][owner] += cpu * f64::from(s) / f64::from(n);
                }
            }
        }
        if lines.len() < 28 && cpu > 0.0 {
            let mut owners = [0u32; CLASSES];
            let mut leaves = [0u32; CLASSES];
            for (leaf, row) in t.samples.iter().enumerate() {
                for (owner, &s) in row.iter().enumerate() {
                    owners[owner] += s;
                    leaves[leaf] += s;
                }
            }
            let shares = |v: &[u32; CLASSES]| -> String {
                v.iter()
                    .enumerate()
                    .filter(|(_, s)| **s > 0)
                    .map(|(c, s)| {
                        format!(
                            "{} {:.0}%",
                            CLASS_NAMES[c],
                            100.0 * f64::from(*s) / f64::from(n)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            lines.push(format!(
                "thread {} \"{}\" {:.1} ms by cycles (clock ticks: {:.1} user + {:.1} kernel), {n} samples, for: {}; running: {}",
                t.id,
                t.name,
                cpu / 1e3 / frames,
                per(t.spent.0),
                per(t.spent.1),
                shares(&owners),
                shares(&leaves)
            ));
        }
    }
    let busy: f64 = threads.iter().map(|t| us_of(t.ran)).sum();
    let owner_ms: Vec<String> = (0..CLASSES)
        .map(|o| {
            let ms: f64 = (0..CLASSES).map(|l| by_class[l][o]).sum::<f64>() / 1e3 / frames;
            let leaves: Vec<String> = (0..CLASSES)
                .filter(|&l| by_class[l][o] > 0.0)
                .map(|l| format!("{} {:.1}", CLASS_NAMES[l], by_class[l][o] / 1e3 / frames))
                .collect();
            format!(
                "{} {ms:.1} ms (running: {})",
                CLASS_NAMES[o],
                leaves.join(", ")
            )
        })
        .collect();
    tracing::info!(
        "frame budget, processor time by whose behalf (samples x each thread's time): {:.1} ms a frame over {} threads; {}",
        busy / 1e3 / frames,
        threads.len(),
        owner_ms.join("; ")
    );
    for line in lines {
        tracing::info!("frame budget, thread: {line}");
    }
    // 3. Our functions and the title's.
    let taken = tally.taken.max(1) as f64;
    let ms_of = |s: f64| s / taken * busy / 1e3 / frames;
    let mut ours: Vec<(u64, [u32; CLASSES])> = tally.ours_self.into_iter().collect();
    ours.sort_by_key(|o| std::cmp::Reverse(o.1.iter().sum::<u32>()));
    for (f, leaves) in ours.into_iter().take(45) {
        let n: u32 = leaves.iter().sum();
        let under: Vec<String> = (0..CLASSES)
            .filter(|&c| leaves[c] > 0 && c != OURS)
            .map(|c| {
                format!(
                    "{} {:.0}%",
                    CLASS_NAMES[c],
                    100.0 * f64::from(leaves[c]) / f64::from(n)
                )
            })
            .collect();
        tracing::info!(
            "frame budget, ours (self, the first frame of ours): {:.2} ms a frame ({n} samples) {}{}",
            ms_of(f64::from(n)),
            symbols.name(f, modules),
            if under.is_empty() {
                String::new()
            } else {
                format!(" (in calls down: {})", under.join(", "))
            }
        );
    }
    let mut all: Vec<(u64, u32)> = tally.ours_all.into_iter().collect();
    all.sort_by_key(|o| std::cmp::Reverse(o.1));
    for (f, n) in all.into_iter().take(45) {
        tracing::info!(
            "frame budget, ours (on the stack): {:.2} ms a frame ({n} samples) {}",
            ms_of(f64::from(n)),
            symbols.name(f, modules)
        );
    }
    let mut title: Vec<(u64, [u32; CLASSES])> = tally.title_self.into_iter().collect();
    title.sort_by_key(|o| std::cmp::Reverse(o.1.iter().sum::<u32>()));
    for (f, leaves) in title.into_iter().take(25) {
        let n: u32 = leaves.iter().sum();
        let under: Vec<String> = (0..CLASSES)
            .filter(|&c| leaves[c] > 0)
            .map(|c| {
                format!(
                    "{} {:.0}%",
                    CLASS_NAMES[c],
                    100.0 * f64::from(leaves[c]) / f64::from(n)
                )
            })
            .collect();
        tracing::info!(
            "frame budget, title (self, the first title frame): {:.2} ms a frame ({n} samples) {} (running: {})",
            ms_of(f64::from(n)),
            modules.name(f as usize),
            under.join(", ")
        );
    }
    let mut leaf: Vec<((u64, u8), u32)> = tally.leaf.into_iter().collect();
    leaf.sort_by_key(|l| std::cmp::Reverse(l.1));
    for ((f, owner), n) in leaf.into_iter().take(40) {
        let class = modules.class(f as usize);
        tracing::info!(
            "frame budget, running not ours: {:.2} ms a frame ({n} samples) {} {} for {}",
            ms_of(f64::from(n)),
            CLASS_NAMES[class],
            symbols.name(f, modules),
            CLASS_NAMES[usize::from(owner)]
        );
    }
    let mut tags: Vec<(u16, u32)> = tally.tags.into_iter().collect();
    tags.sort_by_key(|t| std::cmp::Reverse(t.1));
    let text: Vec<String> = tags
        .iter()
        .take(30)
        .map(|(tag, n)| format!("{} {:.1} ms", tag_name(*tag), ms_of(f64::from(*n))))
        .collect();
    tracing::info!("frame budget, samples by span: {}", text.join("; "));
    // 4. The card.
    let card: Vec<u64> = CARD.iter().map(|c| c.swap(0, Relaxed)).collect();
    tracing::info!(
        "frame budget, the card per frame: busy {:.1} ms with the title's lists ({:.1} submissions), {:.1} ms with present copies ({:.1}), {:.1} ms with submissions waited for at once ({:.1}); busy in all {:.1} of {ms_frame:.1} ms; sends waited {:.1} ms behind earlier work",
        per(card[0]),
        card[3] as f64 / frames,
        per(card[1]),
        card[4] as f64 / frames,
        per(card[2]),
        card[5] as f64 / frames,
        per(card[0] + card[1] + card[2]),
        per(card[6]),
    );
    tracing::info!(
        "frame budget, its own cost per frame: the sampler {:.1} ms of processor time, {} samples ({:.0} a frame), threads stood suspended {:.2} ms in all",
        per(sampler_us),
        tally.taken,
        tally.taken as f64 / frames,
        per(tally.suspended_us)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The timeline file: spans, a card stretch and presents, as Chrome
    /// trace events (`analyze_trace.py` reads it).
    #[test]
    fn writes_a_trace_of_the_last_seconds() {
        let dir = std::env::temp_dir().join(format!("victory-budget-{}", std::process::id()));
        // SAFETY: set before any thread reads it (the first read caches it).
        unsafe { std::env::set_var("VICTORY_FRAME_BUDGET_DIR", &dir) };
        assert!(trace_on());
        let now = now_us() + 10_000;
        let me = thread_id();
        for (i, f) in [0u64, 100_000, 200_000].iter().enumerate() {
            push(Ev {
                thread: me,
                kind: PRESENT_KIND,
                at: now + f,
                us: 0,
            });
            push(Ev {
                thread: me,
                kind: K::Submit as u16,
                at: now + f + 1_000,
                us: 40_000,
            });
            push(Ev {
                thread: me,
                kind: K::SettleWait as u16,
                at: now + f + 20_000,
                us: 15_000,
            });
            push(Ev {
                thread: CARD_THREAD,
                kind: CARD_KIND,
                at: now + f + 30_000,
                us: 30_000,
            });
            push(Ev {
                thread: 77,
                kind: BURST_KIND,
                at: now + f + 5_000,
                us: 9_000 + i as u32,
            });
        }
        write_trace(&HashMap::from([(me, "submit".to_owned())]));
        let file = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .next()
            .unwrap()
            .path();
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(
            text.contains("\"name\":\"settle: waiting for the card\""),
            "{text}"
        );
        assert!(text.contains("\"ph\":\"i\""));
        eprintln!("trace: {}", file.display());
    }

    /// The sampler's parts on this test's own threads: a busy thread is
    /// found, suspended, walked to a function of ours and named.
    #[test]
    fn serial_samples_a_busy_thread_and_names_its_function() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut x = 1u64;
                while !stop.load(Relaxed) {
                    x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                }
                x
            })
        };
        let mut threads = Vec::new();
        let mut modules = Modules::default();
        let mut tally = Tally::default();
        let mut frames = Vec::with_capacity(DEPTH);
        refresh_threads(&mut threads, thread_id());
        for _ in 0..200 {
            sample(&mut threads, &mut modules, &mut tally, &mut frames);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        stop.store(true, Relaxed);
        busy.join().unwrap();
        assert!(tally.taken > 50, "{} samples", tally.taken);
        let ours: u32 = threads
            .iter()
            .map(|t| t.samples.iter().map(|r| r[OURS]).sum::<u32>())
            .sum();
        assert!(ours > 50, "{ours} samples on behalf of ours");
        let mut symbols = Symbols {
            ready: false,
            names: HashMap::new(),
        };
        let top = tally
            .ours_self
            .iter()
            .max_by_key(|(_, v)| v.iter().sum::<u32>())
            .map(|(f, _)| *f)
            .unwrap();
        let name = symbols.name(top, &mut modules);
        eprintln!("busiest function: {name}");
        assert!(name.contains("samples_a_busy_thread"), "{name}");
    }
}
