//! `victory replay <file.vtrace>`: the captured frames, run again in a
//! loop on the real backend, without the game.
//!
//! **Start-up** follows the file: the replay keeps the capture's address
//! ranges free (`Kind::Ranges`), makes xmem's reservations and physical
//! pages again in the capture's order with the device at its place among
//! them (`Kind::Xmem`), maps the views (`Kind::Views`), makes the vk
//! heap's regions and pieces (`Kind::Heap`), creates every object live at
//! the window's start (`Kind::Object`: the creation calls, with the
//! allocations they made forced to the capture's addresses), sets the
//! fences, closes the lists that were closed, writes the descriptor heaps
//! (`desc`) and title memory (`Kind::Page`). The calls (the prologue, then
//! the window's) are kept, with each frame's memory changes.
//!
//! **Loops** run the calls on one thread per capture thread, in seq order
//! where it matters ([`sched`]): a call waits for the one before it on its
//! own thread, for the last call before it on the same object, for every
//! creation before it, and the submitting, signalling and presenting calls
//! wait for every call before them. Each loop shifts every fence's values
//! by what one window moved them, so the waits of loop N meet the signals
//! of loop N. After the present ending frame k, frame k+1's memory changes
//! are written (title memory through the real guards, descriptors through
//! `descriptor::record`).
//!
//! **What it says:** wall ms a frame over the measured loops (mean, p50,
//! p90, p99), the card's queued and idle time, frames, and whether the
//! device was lost; the backend's 10 s lines are flushed after it with
//! the measured loops' totals.

pub(crate) mod counters;
pub(crate) mod sched;

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::Instant;

use super::args::Rx;
use super::capture::STATE_CALL;
use super::format::{self, Dec, Kind, Short};
use super::methods as m;
use super::{REPLAY, STATE};
use crate::object::This;

pub use super::{Hooks, Options, Summary};

/// Whether this process is a replay.
pub fn running() -> bool {
    super::replay_running()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---- forced allocations -----------------------------------------------------------

thread_local! {
    static FORCE: Cell<Option<u64>> = const { Cell::new(None) };
    static LOOP: Cell<u64> = const { Cell::new(0) };
    static EVENT: Cell<usize> = const { Cell::new(0) };
}

/// The address the next allocation on this thread must return (the
/// capture's), taken by whichever allocation comes first.
pub(crate) fn take_forced() -> Option<u64> {
    FORCE.with(Cell::take)
}

static NO_FORCE: AtomicU64 = AtomicU64::new(0);

/// The title's allocator, as the replay has it: the forced address.
extern "system" fn replay_alloc(_size: usize, _attributes: u64) -> *mut std::ffi::c_void {
    match take_forced() {
        Some(at) => at as *mut _,
        None => {
            if NO_FORCE.fetch_add(1, Relaxed) < 8 {
                tracing::warn!("replay: an allocation with no address from the capture (null)");
            }
            std::ptr::null_mut()
        }
    }
}

extern "system" fn replay_free(_at: *mut std::ffi::c_void, _attributes: u64) {}

// ---- the context the methods' replays get ----------------------------------------

/// The replay's state shared by its threads.
pub(crate) struct Ctx {
    /// Objects by id while starting up; [`Ctx::freeze`] moves them into
    /// `table`.
    objs: Mutex<HashMap<u32, usize>>,
    table: OnceLock<Box<[AtomicUsize]>>,
    /// Ids live at the window's start (never released by the replay).
    pre: RwLock<HashSet<u32>>,
    /// Objects made in a loop, by id: `(object, its release)`.
    made: Mutex<HashMap<u32, (usize, Option<extern "system" fn(This) -> u32>)>>,
    /// Addresses of ours the title named: `(capture start, len, replay start)`.
    ranges: RwLock<Vec<(u64, u64, u64)>>,
    /// Per fence id: what one window moves it by.
    fence_step: RwLock<HashMap<u32, u64>>,
    /// Fences by their capture address (`counters`).
    fence_at: Mutex<HashMap<u64, u32>>,
    /// The values that grow each loop, by capture address ([`counters`]).
    counters: OnceLock<BTreeMap<u64, counters::Counter>>,
    /// `(capture address, value)` the card writes in the window (list
    /// writes, queue signals): a counter the capture saw take one of these
    /// is the card's write, not the title's ([`Ctx::counter_write`]).
    card_values: OnceLock<HashSet<(u64, u64)>>,
    /// Each fence's last value a queue was asked to signal, and those at
    /// each of the last presents ([`Ctx::pace`]).
    signaled: Mutex<HashMap<usize, u64>>,
    paced: Mutex<std::collections::VecDeque<Vec<(usize, u64)>>>,
    containers: Mutex<HashMap<String, Arc<Vec<u8>>>>,
    containers_dir: Option<PathBuf>,
    counts: Counts,
    /// The loops run (objects made from now on are the window's).
    pub(crate) looping: std::sync::atomic::AtomicBool,
}

#[derive(Default)]
struct Counts {
    forced_wrong: AtomicU64,
    missing_containers: AtomicU64,
    not_made: AtomicU64,
    fence_timeouts: AtomicU64,
    lists_executed: AtomicU64,
    /// `m::COUNTER_WRITE`s written, and left out as the card's.
    counter_writes: AtomicU64,
    card_counters: AtomicU64,
}

impl Rx for Ctx {
    fn obj(&self, id: u32) -> This {
        if id == 0 || id == super::capture::UNKNOWN {
            return std::ptr::null();
        }
        if id == super::capture::DEVICE_ID {
            return crate::device::device();
        }
        if id == SPARE_ALLOCATOR {
            return spare_allocator();
        }
        if let Some(t) = self.table.get()
            && let Some(a) = t.get(id as usize)
        {
            return a.load(Relaxed) as This;
        }
        lock(&self.objs).get(&id).copied().unwrap_or(0) as This
    }

    fn addr(&self, at: u64) -> u64 {
        let r = self.ranges.read().unwrap_or_else(|e| e.into_inner());
        if r.is_empty() {
            return at;
        }
        let i = r.partition_point(|&(s, _, _)| s <= at);
        if i > 0 {
            let (s, l, to) = r[i - 1];
            if at < s + l {
                return to + (at - s);
            }
        }
        at
    }
}

impl Ctx {
    fn new(containers_dir: Option<PathBuf>) -> Ctx {
        Ctx {
            objs: Mutex::new(HashMap::new()),
            table: OnceLock::new(),
            pre: RwLock::new(HashSet::new()),
            made: Mutex::new(HashMap::new()),
            ranges: RwLock::new(Vec::new()),
            fence_step: RwLock::new(HashMap::new()),
            fence_at: Mutex::new(HashMap::new()),
            counters: OnceLock::new(),
            card_values: OnceLock::new(),
            signaled: Mutex::new(HashMap::new()),
            paced: Mutex::new(std::collections::VecDeque::new()),
            containers: Mutex::new(HashMap::new()),
            containers_dir,
            counts: Counts::default(),
            looping: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Object `id` is `p` from now on.
    pub(crate) fn bind(&self, id: u32, p: This) {
        if let Some(t) = self.table.get()
            && let Some(a) = t.get(id as usize)
        {
            a.store(p as usize, Relaxed);
            return;
        }
        lock(&self.objs).insert(id, p as usize);
    }

    /// Bound as made by `method` within a loop: an object of the same id
    /// still alive from the loop before (never released there) goes now.
    pub(crate) fn bind_made(&self, method: u16, id: u32, p: This) {
        let was = lock(&self.made).insert(id, (p as usize, release_of(method)));
        if let Some((old, Some(release))) = was
            && old != p as usize
        {
            release(old as This);
        }
        self.bind(id, p);
    }

    /// Moves the objects into the lock-free table (`max_id` the largest id
    /// any record names).
    fn freeze(&self, max_id: u32) {
        // Ids past the table (a trace without its last id) stay in the map.
        let len = (max_id as usize + 1).max(1 << 22);
        let t: Box<[AtomicUsize]> = (0..len).map(|_| AtomicUsize::new(0)).collect();
        for (&id, &p) in lock(&self.objs).iter() {
            if let Some(a) = t.get(id as usize) {
                a.store(p, Relaxed);
            }
        }
        let _ = self.table.set(t);
    }

    pub(crate) fn map_range(&self, capture: u64, len: u64, now: u64) {
        if capture == now || len == 0 {
            return;
        }
        let mut r = self.ranges.write().unwrap_or_else(|e| e.into_inner());
        r.retain(|&(s, l, _)| s + l <= capture || s >= capture + len);
        let i = r.partition_point(|&(s, _, _)| s < capture);
        r.insert(i, (capture, len, now));
    }

    /// A fence made at start-up or in a loop lives at `at` in the capture.
    pub(crate) fn note_fence(&self, at: u64, id: u32) {
        lock(&self.fence_at).insert(at, id);
    }

    /// The title's CPU set a counter (`m::COUNTER_WRITE`): written here,
    /// moved up this loop's steps, never below what is there.
    pub(crate) fn counter_write(&self, at: u64, value: u64, wide: bool) {
        if self
            .card_values
            .get()
            .is_some_and(|c| c.contains(&(at, value)))
        {
            self.counts.card_counters.fetch_add(1, Relaxed);
            return;
        }
        let l = LOOP.with(Cell::get);
        let v = value.wrapping_add(l * self.counter(at).map_or(0, |c| c.step));
        let to = Rx::addr(self, at);
        let now = read_counter(to, wide).unwrap_or(0);
        if v > now {
            if wide {
                write_memory(to, &v.to_le_bytes());
            } else {
                write_memory(to, &(v as u32).to_le_bytes());
            }
        }
        self.counts.counter_writes.fetch_add(1, Relaxed);
    }

    /// Waits until every fence holds the last value a queue was asked to
    /// signal (the card has run all it was handed).
    pub(crate) fn wait_all_signaled(&self) {
        let now: Vec<(usize, u64)> = lock(&self.signaled).iter().map(|(&f, &v)| (f, v)).collect();
        for (f, v) in now {
            self.wait_fence(f as This, v);
        }
    }

    /// Every queue the window submits to has run all it was given: a
    /// fence of the replay's own signalled on each, then waited for. A loop
    /// ends with work after the title's last signals (12-08: the card was
    /// still running frame 6's lists while the wrap remapped title pages,
    /// and faulted).
    pub(crate) fn drain_queues(&self, l: &Loaded) {
        static FENCE: OnceLock<usize> = OnceLock::new();
        static VALUE: AtomicU64 = AtomicU64::new(0);
        let fence = *FENCE.get_or_init(|| {
            let mut f: This = std::ptr::null_mut();
            let hr = crate::fence::create(
                std::ptr::null_mut(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut f,
            );
            if hr < 0 {
                tracing::error!(hr, "replay: the replay's own fence was not made");
            }
            f as usize
        });
        if fence == 0 {
            return;
        }
        let mut queues: Vec<u32> = l
            .calls
            .iter()
            .filter(|c| {
                matches!(
                    c.method,
                    m::Q_EXECUTE | m::Q_EXECUTE_X | m::Q_SIGNAL | m::Q_SIGNAL2 | m::Q_WAIT
                )
            })
            .map(|c| c.this)
            .collect();
        queues.sort_unstable();
        queues.dedup();
        for id in queues {
            let q = self.obj(id);
            if q.is_null() {
                continue;
            }
            let v = VALUE.fetch_add(1, Relaxed) + 1;
            crate::queue::signal(q, fence as This, v);
            self.wait_fence(fence as This, v);
        }
    }

    pub(crate) fn queue_signaled(&self, fence: This, value: u64) {
        let mut s = lock(&self.signaled);
        let e = s.entry(fence as usize).or_insert(0);
        *e = (*e).max(value);
    }

    /// A present: the title's pacing, which the trace does not hold (it
    /// polls fence memory). The replay waits here until the queues' work up
    /// to the present `VICTORY_REPLAY_AHEAD` (2) presents ago is done:
    /// without it the replay ran frames ahead of the card and reset lists
    /// the card had not run (12-08: a queue waited for a value a re-recorded
    /// list no longer wrote).
    pub(crate) fn pace(&self) {
        static AHEAD: OnceLock<usize> = OnceLock::new();
        let ahead = *AHEAD.get_or_init(|| {
            std::env::var("VICTORY_REPLAY_AHEAD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2)
        });
        let now: Vec<(usize, u64)> = lock(&self.signaled).iter().map(|(&f, &v)| (f, v)).collect();
        let due = {
            let mut p = lock(&self.paced);
            p.push_back(now);
            if p.len() > ahead { p.pop_front() } else { None }
        };
        for (f, v) in due.into_iter().flatten() {
            self.wait_fence(f as This, v);
        }
    }

    /// `VICTORY_REPLAY_AHEAD` unset or `0` (the default): the card idle at
    /// every present (each queue drained, [`Ctx::drain_queues`]) before the
    /// next frame's memory goes in. The trace's memory changes are a
    /// frame's, written at its start: with the card still on the frame
    /// before, its passes read the next frame's bytes (12-08: a GPU-driven
    /// compute pass ran off its buffers at frame 2-3 of every 48-frame
    /// trace; serial, all 48 frames ran, 0 DEVICE_LOST). `N > 0` lets the
    /// card run up to N presents behind ([`Ctx::pace`]).
    pub(crate) fn serial(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            matches!(
                std::env::var("VICTORY_REPLAY_AHEAD").as_deref(),
                Err(_) | Ok("0")
            )
        })
    }

    /// The counter at capture address `at` ([`counters`]).
    pub(crate) fn counter(&self, at: u64) -> Option<counters::Counter> {
        self.counters.get()?.get(&at).copied()
    }

    pub(crate) fn addr_of_heap(&self, at: u64) -> u64 {
        self.addr(at)
    }

    /// A fence value of this loop.
    pub(crate) fn fence_value(&self, fence: u32, v: u64) -> u64 {
        let l = LOOP.with(Cell::get);
        if l == 0 {
            return v;
        }
        let step = self
            .fence_step
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&fence)
            .copied()
            .unwrap_or(0);
        v + l * step
    }

    pub(crate) fn force_alloc(&self, at: u64) {
        FORCE.with(|f| f.set(Some(at)));
    }

    /// After a forced allocation: whether it came back where it was.
    pub(crate) fn forced_result(&self, want: u64, got: u64, what: &str) {
        FORCE.with(|f| f.set(None));
        if want != got {
            let n = self.counts.forced_wrong.fetch_add(1, Relaxed);
            if n < 8 {
                tracing::warn!(
                    what,
                    want = format_args!("{want:#x}"),
                    got = format_args!("{got:#x}"),
                    "replay: an allocation came back elsewhere than in the capture"
                );
            }
        }
    }

    /// A shader container by its hash: the trace's, else the cache's.
    pub(crate) fn container(&self, hash: &str) -> Option<Arc<Vec<u8>>> {
        let mut c = lock(&self.containers);
        if let Some(b) = c.get(hash) {
            return Some(b.clone());
        }
        let b = std::fs::read(self.containers_dir.as_ref()?.join(format!("{hash}.cdxil"))).ok()?;
        let b = Arc::new(b);
        c.insert(hash.to_owned(), b.clone());
        Some(b)
    }

    pub(crate) fn missing_container(&self, hash: &str) {
        if self.counts.missing_containers.fetch_add(1, Relaxed) < 8 {
            tracing::error!(
                hash,
                "replay: a shader container is in neither the trace nor the cache"
            );
        }
    }

    pub(crate) fn not_made(&self, method: u16, id: u32) {
        if self.counts.not_made.fetch_add(1, Relaxed) < 8 {
            tracing::warn!(method, id, "replay: a creation made nothing");
        }
    }

    /// A release that freed the object at capture: whether to release it
    /// here (objects live at the window's start stay for every loop).
    pub(crate) fn release_final(&self, id: u32) -> bool {
        if self
            .pre
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&id)
        {
            return false;
        }
        lock(&self.made).remove(&id).is_some()
    }

    pub(crate) fn executed(&self, lists: u32) {
        self.counts
            .lists_executed
            .fetch_add(u64::from(lists), Relaxed);
    }

    /// The title waits for a fence on the CPU: the replay waits at once.
    pub(crate) fn wait_fence(&self, fence: This, value: u64) {
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        let event = EVENT.with(|e| {
            if e.get() == 0 {
                // SAFETY: a plain auto-reset event of this thread's.
                e.set(unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) } as usize);
            }
            e.get()
        });
        if fence.is_null() || event == 0 {
            return;
        }
        let hr = crate::fence::set_event_on_completion(fence, value, event as *mut _);
        if hr < 0 {
            return;
        }
        // SAFETY: our event.
        let r = unsafe { WaitForSingleObject(event as _, 10_000) };
        if r != 0 && self.counts.fence_timeouts.fetch_add(1, Relaxed) < 8 {
            tracing::error!(
                value,
                "replay: a fence wait passed 10 s (the card or a held queue never got there)"
            );
        }
    }

    pub(crate) fn xmem_event(&self, payload: &[u8]) {
        if let Some(h) = HOOKS.get() {
            (h.xmem_event)(payload);
        }
    }

    pub(crate) fn heap_event(&self, kind: u8, purpose: u8, at: u64, len: u64, watch: bool) {
        heap_restore(kind, purpose, at, len, watch);
    }
}

/// The release method of what `method` makes.
fn release_of(method: u16) -> Option<extern "system" fn(This) -> u32> {
    Some(match method {
        m::D_CREATE_QUEUE | m::D_CREATE_QUEUE_X => crate::queue::release,
        m::D_CREATE_ALLOCATOR => crate::list::allocator_release,
        m::D_CREATE_LIST | m::D_CREATE_LIST_X => crate::list::list_release,
        m::D_CREATE_GRAPHICS | m::D_CREATE_COMPUTE | m::D_CREATE_COMPUTE_X | m::D_CREATE_STREAM => {
            crate::pipeline::release
        }
        m::D_CREATE_DESC_HEAP => crate::descriptor::release,
        m::D_CREATE_ROOT => crate::root::release,
        m::D_CREATE_COMMITTED
        | m::D_CREATE_COMMITTED3
        | m::D_CREATE_PLACED
        | m::D_CREATE_AT_ADDRESS => crate::resource::resource_release,
        m::D_CREATE_HEAP => crate::resource::heap_release,
        m::D_CREATE_FENCE => crate::fence::release,
        m::D_CREATE_QUERY_HEAP => crate::query::release,
        m::D_CREATE_SIGNATURE => crate::signature::release,
        _ => return None,
    })
}

static HOOKS: OnceLock<Hooks> = OnceLock::new();

/// A vk heap region or piece made again (start-up, or an event within the
/// window).
fn heap_restore(kind: u8, purpose: u8, at: u64, len: u64, watch: bool) {
    if let Some(h) = HOOKS.get() {
        (h.release_guard)(at as usize);
    }
    crate::vk_heap::replay_event(kind, purpose, at, len, watch);
}

// ---- reading the trace -------------------------------------------------------------

/// One call kept for the loops.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Call {
    pub(crate) seq: u64,
    pub(crate) tid: u16,
    pub(crate) method: u16,
    pub(crate) this: u32,
    pub(crate) flags: u8,
    /// The arguments' bytes in [`Loaded::bytes`].
    pub(crate) at: usize,
    pub(crate) len: usize,
}

/// What the loops need, read from the trace.
pub(crate) struct Loaded {
    pub(crate) calls: Vec<Call>,
    pub(crate) bytes: Vec<u8>,
    /// Per frame of the window (1-based): title memory changes `(address,
    /// bytes)` and descriptor payloads.
    pub(crate) deltas: BTreeMap<u32, Vec<(u64, std::ops::Range<usize>)>>,
    pub(crate) desc_deltas: BTreeMap<u32, Vec<std::ops::Range<usize>>>,
    /// The present calls' seqs, by frame.
    pub(crate) frames: BTreeMap<u32, u64>,
    pub(crate) end_seq: u64,
    /// The trace has the title's counter writes as calls.
    pub(crate) counter_calls: bool,
    /// The recordings of the lists closed at the window's start (start-up
    /// calls), recorded again before each later loop.
    pub(crate) restart: Vec<Call>,
    /// Descriptor changes come per ExecuteCommandLists (`m::DESC_SYNC`,
    /// keyed by sync in `desc_deltas`), not per frame.
    pub(crate) desc_sync: bool,
    /// The window's start's title memory (`Kind::Page`), written back before
    /// each later loop: the card's writes in a loop (copied back into title
    /// memory) are no capture's. Off with `VICTORY_REPLAY_RESET_PAGES=0`.
    pub(crate) pages: Vec<(u64, std::ops::Range<usize>)>,
    /// The views at the window's start (`Kind::Views` payloads).
    pub(crate) views: Vec<std::ops::Range<usize>>,
}

/// The call head (`capture::enter`): `seq, tid, method, this, flags`.
fn head(p: &[u8]) -> Result<(Call, &[u8]), Short> {
    let mut d = Dec::new(p);
    let c = Call {
        seq: d.u64()?,
        tid: d.u16()?,
        method: d.u16()?,
        this: d.u32()?,
        flags: d.u8()?,
        at: 0,
        len: 0,
    };
    Ok((c, d.rest()))
}

/// Runs one recorded call now, on this thread; returns the id a creation
/// bound.
pub(crate) fn run_call(cx: &Ctx, c: &Call, args: &[u8]) -> Option<u32> {
    let this = if c.this == 0 {
        std::ptr::null()
    } else {
        cx.obj(c.this)
    };
    let patched = patch_allocator(cx, c.method, args);
    let args = patched.as_deref().unwrap_or(args);
    let shifted = counters::shifted_args(cx, c.method, args, LOOP.with(Cell::get));
    let args = shifted.as_deref().unwrap_or(args);
    let mut d = Dec::new(args);
    if m::is_list_method(c.method) && this.is_null() && c.method != m::L_RT_OP {
        return None;
    }
    LAST_CREATED.with(|l| l.set(None));
    if let Err(e) = m::replay(c.method, c.this, this, &mut d, cx) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            tracing::error!(method = c.method, seq = c.seq, %e, "replay: a call's record could not be read");
        }
    }
    let created = LAST_CREATED.with(Cell::take);
    if let Some(id) = created
        && cx.looping.load(Relaxed)
    {
        let p = cx.obj(id);
        if !p.is_null()
            && !cx
                .pre
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&id)
        {
            cx.bind_made(c.method, id, p);
        }
    }
    if matches!(c.method, m::Q_EXECUTE | m::Q_EXECUTE_X) {
        let n = args
            .get(..4)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4")));
        cx.executed(n);
    }
    created
}

/// The id that stands for [`spare_allocator`] in a patched record.
const SPARE_ALLOCATOR: u32 = u32::MAX - 1;

/// An allocator for lists whose own the title released before the window
/// (a list's reset and creation refuse a null one).
fn spare_allocator() -> This {
    static SPARE: OnceLock<usize> = OnceLock::new();
    *SPARE.get_or_init(|| {
        let mut out: This = std::ptr::null();
        crate::list::create_allocator(
            crate::device::device(),
            0,
            &crate::list::ALLOCATOR_IIDS[0],
            &mut out,
        );
        out as usize
    }) as This
}

/// A list creation's or reset's record whose allocator is not here: the
/// same with the spare allocator's id.
fn patch_allocator(cx: &Ctx, method: u16, args: &[u8]) -> Option<Vec<u8>> {
    let at = match method {
        m::L_RESET | m::L_RESET_X => 0,
        m::D_CREATE_LIST => 8,
        m::D_CREATE_LIST_X => {
            if args.first() == Some(&1) {
                17
            } else {
                1
            }
        }
        _ => return None,
    };
    let id = u32::from_le_bytes(args.get(at..at + 4)?.try_into().ok()?);
    if id == 0 || !cx.obj(id).is_null() {
        return None;
    }
    let mut v = args.to_vec();
    v[at..at + 4].copy_from_slice(&SPARE_ALLOCATOR.to_le_bytes());
    Some(v)
}

/// The pipelines the window's calls set (and its lists' creations and
/// resets name): the only live pipelines the replay makes.
fn used_pipelines(path: &Path) -> anyhow::Result<HashSet<u32>> {
    let file = std::fs::File::open(path)?;
    let mut r = std::io::BufReader::with_capacity(4 << 20, file);
    format::read_magic(&mut r)?;
    let mut used = HashSet::new();
    while let Some(raw) = format::read_chunk(&mut r)? {
        for rec in format::records(&raw) {
            let (kind, p) = rec?;
            if !matches!(kind, Kind::Call | Kind::Object) {
                continue;
            }
            let (c, args) = head(p)?;
            let at = match c.method {
                m::L_SET_PIPELINE => 0,
                m::L_RESET | m::L_RESET_X => 4,
                m::D_CREATE_LIST => 12,
                m::D_CREATE_LIST_X => {
                    if args.first() == Some(&1) {
                        21
                    } else {
                        5
                    }
                }
                _ => continue,
            };
            if let Some(b) = args.get(at..at + 4) {
                used.insert(u32::from_le_bytes(b.try_into().expect("4")));
            }
        }
    }
    Ok(used)
}

/// Whether `method` makes a pipeline.
fn makes_pipeline(method: u16) -> bool {
    matches!(
        method,
        m::D_CREATE_GRAPHICS | m::D_CREATE_COMPUTE | m::D_CREATE_COMPUTE_X | m::D_CREATE_STREAM
    )
}

thread_local! {
    /// The id the last creation on this thread bound ([`note_created`]).
    static LAST_CREATED: Cell<Option<u32>> = const { Cell::new(None) };
}

/// A creation's replay bound `id` (`custom::after_create`).
pub(crate) fn note_created(id: u32) {
    LAST_CREATED.with(|c| c.set(Some(id)));
}

/// Title memory writes the replay could not make (the range is not
/// committed here: a view or piece that was not made again).
pub(crate) static UNWRITTEN: AtomicU64 = AtomicU64::new(0);

/// Writes title memory at the start: through the kernel (no fault, no
/// guard: nothing is guarded yet), refused where nothing is committed.
fn write_start(at: u64, b: &[u8]) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut n = 0usize;
    // SAFETY: our own process; the kernel checks the target range.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            b.as_ptr().cast(),
            b.len(),
            &mut n,
        )
    };
    if ok == 0 || n != b.len() {
        UNWRITTEN.fetch_add(1, Relaxed);
    }
}

/// Writes title memory as the title did (a frame's changes, a descriptor
/// slot): a store, which faults into the engine on a guarded page; skipped
/// where the range is not committed here.
pub(crate) fn write_memory(at: u64, b: &[u8]) {
    if !committed(at, b.len()) {
        UNWRITTEN.fetch_add(1, Relaxed);
        return;
    }
    // SAFETY: committed title memory the replay made again at the
    // capture's address.
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len()) };
}

/// A counter's value in this process's memory (none if not committed).
fn read_counter(at: u64, wide: bool) -> Option<u64> {
    if !committed(at, if wide { 8 } else { 4 }) {
        return None;
    }
    // SAFETY: committed memory, read whole.
    Some(unsafe {
        if wide {
            std::ptr::read_unaligned(at as *const u64)
        } else {
            u64::from(std::ptr::read_unaligned(at as *const u32))
        }
    })
}

/// Whether `[at, at + len)` is committed memory.
fn committed(at: u64, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // VirtualQuery costs ~0.5 ms a call in this process (12-08: 138k xmem
    // views; descriptor heaps' raw slots took 520 us each): this thread's
    // last committed region answers the sequential writes inside it.
    thread_local!(static LAST: Cell<(usize, usize)> = const { Cell::new((0, 0)) });
    let mut a = at as usize;
    let end = at as usize + len;
    let (lo, hi) = LAST.with(Cell::get);
    if a >= lo && end <= hi {
        return true;
    }
    while a < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        let got = unsafe {
            VirtualQuery(
                a as *const _,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || mbi.State != MEM_COMMIT {
            return false;
        }
        // Nothing is freed while a replay runs (`replay_free` keeps all):
        // a region seen committed stays so.
        let base = mbi.BaseAddress as usize;
        LAST.with(|l| l.set((base, base + mbi.RegionSize)));
        a = base + mbi.RegionSize;
    }
    true
}

/// Runs a trace. Returns once every loop is done.
pub fn run(path: &Path, opts: Options, hooks: Hooks) -> anyhow::Result<Summary> {
    PASSES.store(u64::from(opts.loops), Relaxed);
    use anyhow::Context;
    STATE.store(REPLAY, Relaxed);
    (hooks.init)();
    crate::resource::use_allocator(replay_alloc, replay_free);
    crate::resource::use_page_mapper(hooks.page_mapper);
    let _ = HOOKS.set(hooks);
    let hooks = HOOKS.get().expect("set above");
    let t0 = Instant::now();
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = std::io::BufReader::with_capacity(4 << 20, file);
    format::read_magic(&mut r)?;
    let cx = Arc::new(Ctx::new(m::containers_dir()));
    watch_startup();
    let mut st = Startup {
        used: used_pipelines(path)?,
        ..Startup::default()
    };
    tracing::info!(
        pipelines = st.used.len(),
        ms = t0.elapsed().as_millis() as u64,
        "replay: the pipelines the window uses are known"
    );
    let mut loaded = Loaded {
        calls: Vec::new(),
        bytes: Vec::new(),
        deltas: BTreeMap::new(),
        desc_deltas: BTreeMap::new(),
        frames: BTreeMap::new(),
        end_seq: u64::MAX,
        counter_calls: false,
        desc_sync: false,
        restart: Vec::new(),
        pages: Vec::new(),
        views: Vec::new(),
    };
    while let Some(raw) = format::read_chunk(&mut r)? {
        for rec in format::records(&raw) {
            let (kind, p) = rec?;
            st.record(kind, p, &cx, hooks, &mut loaded)
                .with_context(|| format!("trace record {kind:?}"))?;
        }
    }
    st.progress(None);
    st.make_pipelines(&cx);
    if !st.ended {
        anyhow::bail!("the trace has no end record (the capture did not finish)");
    }
    tracing::info!(
        objects = st.objects,
        pages = st.pages,
        page_mb = st.page_bytes >> 20,
        desc_slots = st.desc_slots,
        calls = loaded.calls.len(),
        frames = loaded.frames.len(),
        ms = t0.elapsed().as_millis() as u64,
        "replay: the trace is loaded and the window's start is set up"
    );
    // Fences: what one window moves each.
    let mut steps = HashMap::new();
    for c in &loaded.calls {
        if c.seq > loaded.end_seq {
            continue;
        }
        let args = &loaded.bytes[c.at..c.at + c.len];
        let mut d = Dec::new(args);
        let (fid, v) = match c.method {
            m::Q_SIGNAL | m::Q_SIGNAL2 => match (d.u32(), d.u64()) {
                (Ok(f), Ok(v)) => (f, v),
                _ => continue,
            },
            m::F_SIGNAL => match d.u64() {
                Ok(v) => (c.this, v),
                _ => continue,
            },
            _ => continue,
        };
        let start = st.fence_start.get(&fid).copied().unwrap_or(0);
        let e: &mut u64 = steps.entry(fid).or_insert(0);
        *e = (*e).max(v.saturating_sub(start));
    }
    // Where the memory deltas land (bytes per GiB of address), for
    // `VICTORY_REPLAY_DELTA_SKIP`.
    let mut buckets: BTreeMap<u64, u64> = BTreeMap::new();
    for v in loaded.deltas.values() {
        for (at, r) in v {
            *buckets.entry(at >> 30).or_default() += r.len() as u64;
        }
    }
    let line: Vec<String> = buckets
        .iter()
        .map(|(g, b)| format!("{:#x}:{}KB", g << 30, b >> 10))
        .collect();
    tracing::info!(frames = loaded.deltas.len(), by_gib = %line.join(" "), "replay: memory deltas by address");
    // Counters: fences and the memory lists wait on, one step a loop each.
    let fence_at = lock(&cx.fence_at).clone();
    let fence_addr: HashMap<u32, u64> = fence_at.iter().map(|(&a, &id)| (id, a)).collect();
    let mut card_values = HashSet::new();
    for c in &loaded.calls {
        let args = &loaded.bytes[c.at..c.at + c.len];
        let mut d = Dec::new(args);
        match c.method {
            m::L_WRITE32 | m::L_WRITE64 => {
                if let Some((at, v, _, _)) = counters::value_op(c.method, args) {
                    card_values.insert((at, v));
                }
            }
            m::Q_SIGNAL | m::Q_SIGNAL2 => {
                if let (Ok(f), Ok(v)) = (d.u32(), d.u64())
                    && let Some(&at) = fence_addr.get(&f)
                {
                    card_values.insert((at, v));
                }
            }
            m::F_SIGNAL => {
                if let (Ok(v), Some(&at)) = (d.u64(), fence_addr.get(&c.this)) {
                    card_values.insert((at, v));
                }
            }
            _ => {}
        }
    }
    let _ = cx.card_values.set(card_values);
    let counters = counters::find(
        &loaded,
        &fence_at,
        &st.fence_start,
        &mut steps,
        |a, wide| read_counter(Rx::addr(&*cx, a), wide),
    );
    tracing::info!(
        counters = counters.len(),
        fences = fence_at.len(),
        largest_step = counters.values().map(|c| c.step).max().unwrap_or(0),
        "replay: the values that grow each loop"
    );
    let _ = cx.counters.set(counters);
    *cx.fence_step.write().unwrap_or_else(|e| e.into_inner()) = steps;
    cx.freeze(st.max_id);
    STARTUP_DONE.store(true, Relaxed);
    let summary = sched::run_loops(&cx, &loaded, &opts);
    print_summary(&cx, &summary, &opts, &loaded);
    Ok(summary)
}

/// The start-up's record kind and records read so far, for the start-up
/// watch (a record that blocks shows here, not in [`Startup::progress`]).
static STAGE_KIND: AtomicU8 = AtomicU8::new(0);
static STAGE_RECORDS: AtomicU64 = AtomicU64::new(0);
static STARTUP_DONE: AtomicBool = AtomicBool::new(false);

/// Every 15 s until the loops start: the record kind and count start-up is at.
fn watch_startup() {
    std::thread::spawn(|| {
        let t = Instant::now();
        let mut last = u64::MAX;
        while !STARTUP_DONE.load(Relaxed) {
            std::thread::sleep(std::time::Duration::from_secs(15));
            if STARTUP_DONE.load(Relaxed) {
                break;
            }
            let n = STAGE_RECORDS.load(Relaxed);
            tracing::info!(
                kind = STAGE_KIND.load(Relaxed),
                records = n,
                moved = n != last,
                s = t.elapsed().as_secs(),
                "replay: start-up watch"
            );
            last = n;
        }
    });
}

/// The start-up's progress through the file.
#[derive(Default)]
struct Startup {
    guarded: bool,
    device: bool,
    heap: Vec<(u8, u8, u64, u64, bool)>,
    heap_done: bool,
    objects: usize,
    pages: usize,
    page_bytes: u64,
    desc_slots: usize,
    fence_start: HashMap<u32, u64>,
    max_id: u32,
    ended: bool,
    newer: bool,
    /// Pipelines the window uses ([`used_pipelines`]), and the live ones
    /// kept to be made together.
    used: HashSet<u32>,
    pipelines: Vec<Vec<u8>>,
    pipelines_skipped: usize,
    /// The stage (record kind) being read, its records and start, and the
    /// last progress line: start-up says where its time goes.
    stage: Option<(Kind, u64, Instant, Instant)>,
}

impl Startup {
    /// Logs a stage when the kind of record changes, and every 10 s within
    /// one (`None` ends the last stage).
    fn progress(&mut self, kind: Option<Kind>) {
        let now = Instant::now();
        STAGE_RECORDS.fetch_add(1, Relaxed);
        if let Some((k, n, start, last)) = &mut self.stage {
            if Some(*k) == kind {
                *n += 1;
                if now.duration_since(*last).as_secs() >= 10 {
                    *last = now;
                    tracing::info!(stage = ?k, records = *n, s = start.elapsed().as_secs(), "replay: start-up still at");
                }
                return;
            }
            // Short stages (and the record-by-record interleaving of a few
            // kinds) stay quiet.
            if now.duration_since(*start).as_millis() >= 500 {
                tracing::info!(
                    stage = ?k,
                    records = *n,
                    ms = now.duration_since(*start).as_millis() as u64,
                    "replay: start-up stage done"
                );
            }
        }
        STAGE_KIND.store(kind.map_or(0, |k| k as u8), Relaxed);
        self.stage = kind.map(|k| (k, 1, now, now));
    }

    fn record(
        &mut self,
        kind: Kind,
        p: &[u8],
        cx: &Ctx,
        hooks: &Hooks,
        loaded: &mut Loaded,
    ) -> anyhow::Result<()> {
        self.progress(Some(kind));
        if !matches!(
            kind,
            Kind::Object
                | Kind::Blob
                | Kind::Meta
                | Kind::Heap
                | Kind::Xmem
                | Kind::Views
                | Kind::Ranges
        ) {
            self.make_pipelines(cx);
        }
        match kind {
            Kind::Ranges => {
                let mut d = Dec::new(p);
                let mut ranges = Vec::new();
                while d.left() >= 16 {
                    ranges.push((d.u64()?, d.u64()?));
                }
                let failed = (hooks.reserve_guards)(&ranges);
                for (at, len) in &failed {
                    tracing::error!(
                        at = format_args!("{at:#x}"),
                        mb = len >> 20,
                        "replay: a range the title used is taken in this process"
                    );
                }
                if !failed.is_empty() {
                    anyhow::bail!(
                        "{} of the title's ranges are taken in this process",
                        failed.len()
                    );
                }
                self.guarded = true;
            }
            Kind::Meta => {
                let s = Dec::new(p).str()?;
                if let Some(v) = s.strip_prefix("newer=") {
                    self.newer = v == "true";
                }
                tracing::info!(meta = s, "replay: trace");
            }
            Kind::Heap => {
                let mut d = Dec::new(p);
                self.heap
                    .push((d.u8()?, d.u8()?, d.u64()?, d.u64()?, d.u8()? != 0));
            }
            Kind::Xmem => {
                let mut d = Dec::new(p);
                let (_seq, src) = (d.u64()?, d.u8()?);
                let rest = d.rest();
                if src == 1 {
                    self.make_device(rest)?;
                } else {
                    (hooks.xmem_event)(rest);
                }
            }
            Kind::Views => {
                if !self.device {
                    anyhow::bail!("the trace's views come before its device");
                }
                (hooks.views)(p);
                let r = loaded.bytes.len()..loaded.bytes.len() + p.len();
                loaded.bytes.extend_from_slice(p);
                loaded.views.push(r);
            }
            Kind::Blob => {
                let mut d = Dec::new(p);
                let hash = d.str()?.to_owned();
                let bytes = d.bytes()?.to_vec();
                lock(&cx.containers).insert(hash, Arc::new(bytes));
            }
            Kind::Object => {
                self.heap_first();
                let (c, args) = head(p)?;
                if makes_pipeline(c.method) {
                    // The new id ends the record (pipelines add nothing
                    // after it): made later, in parallel, if the window
                    // uses it.
                    let id = args
                        .get(args.len().saturating_sub(4)..)
                        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                    self.max_id = self.max_id.max(id);
                    if self.used.contains(&id) {
                        self.pipelines.push(p.to_vec());
                    } else {
                        self.pipelines_skipped += 1;
                    }
                    return Ok(());
                }
                if let Some(id) = run_call(cx, &c, args) {
                    cx.pre.write().unwrap_or_else(|e| e.into_inner()).insert(id);
                    self.max_id = self.max_id.max(id);
                }
                self.objects += 1;
            }
            Kind::Fence => {
                let mut d = Dec::new(p);
                let (id, value) = (d.u32()?, d.u64()?);
                let f = cx.obj(id);
                if !f.is_null() {
                    crate::fence::signal(f, value);
                }
                self.fence_start.insert(id, value);
            }
            Kind::ListState => {
                let mut d = Dec::new(p);
                let (id, open) = (d.u32()?, d.u8()? != 0);
                let l = cx.obj(id);
                if !open && !l.is_null() {
                    crate::list::close(l);
                }
            }
            Kind::Desc => {
                self.heap_first();
                self.desc_slots += super::desc::apply(&mut Dec::new(p), cx)?;
            }
            Kind::Page => {
                let mut d = Dec::new(p);
                let at = d.u64()?;
                let b = d.rest();
                write_start(at, b);
                if reset_pages() {
                    let r = loaded.bytes.len()..loaded.bytes.len() + b.len();
                    loaded.bytes.extend_from_slice(b);
                    loaded.pages.push((at, r));
                }
                self.pages += 1;
                self.page_bytes += b.len() as u64;
            }
            Kind::Call => {
                let (mut c, args) = head(p)?;
                loaded.counter_calls |= c.method == m::COUNTER_WRITE;
                loaded.desc_sync |= c.method == m::DESC_SYNC;
                if c.flags & STATE_CALL != 0 {
                    self.heap_first();
                    run_call(cx, &c, args);
                    if m::is_list_method(c.method) {
                        c.at = loaded.bytes.len();
                        c.len = args.len();
                        loaded.bytes.extend_from_slice(args);
                        loaded.restart.push(c);
                    }
                    return Ok(());
                }
                c.at = loaded.bytes.len();
                c.len = args.len();
                loaded.bytes.extend_from_slice(args);
                loaded.calls.push(c);
            }
            Kind::Delta => {
                let mut d = Dec::new(p);
                let (frame, at) = (d.u32()?, d.u64()?);
                let b = d.rest();
                let r = loaded.bytes.len()..loaded.bytes.len() + b.len();
                loaded.bytes.extend_from_slice(b);
                loaded.deltas.entry(frame).or_default().push((at, r));
            }
            Kind::DescDelta => {
                let mut d = Dec::new(p);
                let frame = d.u32()?;
                let b = d.rest();
                let r = loaded.bytes.len()..loaded.bytes.len() + b.len();
                loaded.bytes.extend_from_slice(b);
                loaded.desc_deltas.entry(frame).or_default().push(r);
            }
            Kind::Frame => {
                let mut d = Dec::new(p);
                let (k, seq) = (d.u32()?, d.u64()?);
                loaded.frames.insert(k, seq);
            }
            Kind::End => {
                let mut d = Dec::new(p);
                let (_start, end, _calls, _unknown) = (d.u64()?, d.u64()?, d.u64()?, d.u64()?);
                loaded.end_seq = end;
                // Every id the capture handed out is below this.
                self.max_id = self.max_id.max(d.u64().unwrap_or(0) as u32);
                self.ended = true;
            }
        }
        Ok(())
    }

    /// The device, at its place in xmem's history (its backend made at
    /// once, as the title's first use would).
    fn make_device(&mut self, iid: &[u8]) -> anyhow::Result<()> {
        let iid: crate::object::Iid = iid
            .try_into()
            .map_err(|_| anyhow::anyhow!("a device record without an interface id"))?;
        let version = crate::device::CHECKED_VERSION;
        let mut out: This = std::ptr::null();
        let hr = crate::device::create(std::ptr::null(), &version, &iid, &mut out);
        if hr < 0 || out.is_null() {
            anyhow::bail!("the device could not be made ({hr:#x})");
        }
        if crate::backend::vk().is_none() {
            anyhow::bail!(
                "no vk backend (set VICTORY_BACKEND=vk; the trace was captured under vk)"
            );
        }
        self.device = true;
        Ok(())
    }

    /// The live pipelines the window uses, made on every core (their
    /// shaders translated and their compute pipelines compiled now, as at
    /// the title's creation).
    fn make_pipelines(&mut self, cx: &Ctx) {
        if self.pipelines.is_empty() {
            return;
        }
        let t = Instant::now();
        let recs = std::mem::take(&mut self.pipelines);
        let next = AtomicUsize::new(0);
        let made: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some(p) = recs.get(i) else { return };
                        let Ok((c, args)) = head(p) else { continue };
                        if let Some(id) = run_call(cx, &c, args) {
                            lock(&made).push(id);
                        }
                    }
                });
            }
        });
        let made = made.into_inner().unwrap_or_else(|e| e.into_inner());
        cx.pre
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .extend(made.iter().copied());
        self.objects += made.len();
        tracing::info!(
            made = made.len(),
            asked = recs.len(),
            left_out = self.pipelines_skipped,
            ms = t.elapsed().as_millis() as u64,
            "replay: the live pipelines the window uses are made (the rest are left out)"
        );
    }

    /// The vk heap's regions and pieces, once, before the first object.
    fn heap_first(&mut self) {
        if self.heap_done {
            return;
        }
        self.heap_done = true;
        for &(kind, purpose, at, len, watch) in &self.heap {
            heap_restore(kind, purpose, at, len, watch);
        }
    }
}

fn print_summary(cx: &Ctx, s: &Summary, opts: &Options, l: &Loaded) {
    let c = &cx.counts;
    let lost = victory_vk::sync::is_lost();
    tracing::info!(
        frames = s.frames,
        loops = opts.loops,
        warm = opts.warm,
        window_frames = l.frames.len(),
        mean_ms = %format_args!("{:.2}", s.mean_ms),
        p50_ms = %format_args!("{:.2}", s.p50_ms),
        p90_ms = %format_args!("{:.2}", s.p90_ms),
        p99_ms = %format_args!("{:.2}", s.p99_ms),
        gpu_queued_ms = %format_args!("{:.2}", (s.mean_ms - s.card_idle_ms).max(0.0)),
        card_idle_ms = %format_args!("{:.2}", s.card_idle_ms),
        lists_executed = c.lists_executed.load(Relaxed),
        device_lost = u8::from(lost),
        forced_wrong = c.forced_wrong.load(Relaxed),
        missing_containers = c.missing_containers.load(Relaxed),
        fence_timeouts = c.fence_timeouts.load(Relaxed),
        counter_writes = c.counter_writes.load(Relaxed),
        card_counters = c.card_counters.load(Relaxed),
        memory_writes_skipped = UNWRITTEN.load(Relaxed),
        "replay summary"
    );
    println!(
        "replay: {} frames measured ({} pass(es) of {} frames, after {} warm-up frames): wall ms/frame mean {:.2} p50 {:.2} p90 {:.2} p99 {:.2}; GPU queued {:.2} ms/frame (card idle {:.2}); {} DEVICE_LOST",
        s.frames,
        opts.loops,
        l.frames.len(),
        opts.warm,
        s.mean_ms,
        s.p50_ms,
        s.p90_ms,
        s.p99_ms,
        (s.mean_ms - s.card_idle_ms).max(0.0),
        s.card_idle_ms,
        u8::from(lost)
    );
}

/// Frame `k`'s memory changes (title memory, then descriptors).
pub(crate) fn apply_frame(cx: &Ctx, l: &Loaded, k: u32, loop_: u64) {
    // `VICTORY_REPLAY_DELTAS`: `0` none (the window's start's memory and
    // descriptors every frame), `mem` title memory only, `desc` descriptor
    // slots only, `counters` descriptor slots and the memory deltas' fence
    // and counter values only (no other title bytes); all otherwise.
    // `VICTORY_REPLAY_DELTA_SKIP=lo-hi` (hex): memory deltas in `[lo, hi)`
    // are left out (their counters still apply).
    static ON: OnceLock<(bool, bool, bool)> = OnceLock::new();
    let (mem, desc, raw) =
        *ON.get_or_init(|| match std::env::var("VICTORY_REPLAY_DELTAS").as_deref() {
            Ok("0") => (false, false, false),
            Ok("mem") => (true, false, true),
            Ok("desc") => (false, true, false),
            Ok("counters") => (true, true, false),
            _ => (true, true, true),
        });
    static SKIP: OnceLock<(u64, u64)> = OnceLock::new();
    let skip = *SKIP.get_or_init(|| {
        std::env::var("VICTORY_REPLAY_DELTA_SKIP")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once('-')?;
                let h = |x: &str| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok();
                Some((h(a)?, h(b)?))
            })
            .unwrap_or((0, 0))
    });
    if let Some(v) = l.deltas.get(&k).filter(|_| mem) {
        let counters = cx.counters.get();
        for (at, r) in v {
            let b = &l.bytes[r.clone()];
            // Counters in this range: the delta's value moved up this
            // loop's steps, and never below what the card or a list has
            // written there already.
            let mut keep: Vec<(u64, u64, bool)> = Vec::new();
            if let Some(cs) = counters.filter(|_| !l.counter_calls) {
                for (&a, c) in cs.range(*at..*at + b.len() as u64) {
                    if let Some(v) = counters::read_in(*at, b, a, c.wide) {
                        let to = Rx::addr(cx, a);
                        let now = read_counter(to, c.wide).unwrap_or(0);
                        // A trace with the title's counter writes in its
                        // calls (`m::COUNTER_WRITE`): those set counters, at
                        // their place; a frame's memory leaves them alone.
                        keep.push((to, now.max(v.wrapping_add(loop_ * c.step)), c.wide));
                    }
                }
            }
            if raw && !(*at >= skip.0 && *at < skip.1) {
                save_first(*at, b.len(), super::content::BLOCK);
                if l.counter_calls {
                    // A trace with the title's counter writes in its calls
                    // (`m::COUNTER_WRITE`): those set counters, at their
                    // place; a frame's memory never touches them (a read,
                    // write and write-back lost the card's write between:
                    // 12-08, a counter went back and a queue waited for good).
                    write_except_counters(cx, *at, b);
                } else {
                    write_memory(*at, b);
                }
            }
            for (to, v, wide) in keep {
                if wide {
                    write_memory(to, &v.to_le_bytes());
                } else {
                    write_memory(to, &(v as u32).to_le_bytes());
                }
            }
        }
    }
    if let Some(v) = l.desc_deltas.get(&k).filter(|_| desc && !l.desc_sync) {
        for r in v {
            let mut d = Dec::new(&l.bytes[r.clone()]);
            if super::desc::apply(&mut d, cx).is_err() {
                tracing::error!(frame = k, "replay: a descriptor change could not be read");
            }
        }
    }
}

/// A descriptor sync (`m::DESC_SYNC`): its slots, at its place.
pub(crate) fn apply_desc(cx: &Ctx, l: &Loaded, k: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_REPLAY_DELTAS").as_deref(),
            Ok("0" | "mem")
        )
    });
    if !on {
        return;
    }
    for r in l.desc_deltas.get(&k).into_iter().flatten() {
        let mut d = Dec::new(&l.bytes[r.clone()]);
        if super::desc::apply(&mut d, cx).is_err() {
            tracing::error!(sync = k, "replay: a descriptor change could not be read");
        }
    }
}

// ---- the window's start, again each loop ----------------------------------------

/// While on (the first loop): the bytes a delta is about to change, at its
/// first change of each granule (memory blocks, descriptor slots), are kept
/// ([`restore_start`] writes them back before each later loop).
static SAVING: AtomicBool = AtomicBool::new(false);
static SAVED: Mutex<BTreeMap<u64, Vec<u8>>> = Mutex::new(BTreeMap::new());

pub(crate) fn saving_start(on: bool) {
    SAVING.store(on, Relaxed);
}

/// Keeps `[at, at + len)`'s bytes now, in granules of `gran` bytes, unless
/// kept before.
pub(crate) fn save_first(at: u64, len: usize, gran: usize) {
    if !SAVING.load(Relaxed) || gran == 0 {
        return;
    }
    let mut saved = lock(&SAVED);
    let mut a = at;
    while a < at + len as u64 {
        if let std::collections::btree_map::Entry::Vacant(e) = saved.entry(a) {
            let mut b = vec![0u8; gran];
            if super::content::read_bytes(a, &mut b) {
                e.insert(b);
            }
        }
        a += gran as u64;
    }
}

/// A loop ends: what the deltas changed goes back to the window's start
/// (counters keep their values: they only grow).
pub(crate) fn restore_start(cx: &Ctx, l: &Loaded) {
    SAVING.store(false, Relaxed);
    let t = Instant::now();
    // The window's start's views over what the window's maps touched.
    let mapped = mapped_ranges(l);
    if !mapped.is_empty()
        && let Some(h) = HOOKS.get()
    {
        for r in &l.views {
            (h.restore_views)(&l.bytes[r.clone()], &mapped);
        }
    }
    let views_ms = t.elapsed().as_millis() as u64;
    // The window's start's pages next (what the card wrote in the loop:
    // 12-08, loop 1 read loop 0's card-written indices and faulted below
    // the title buffer), then what the deltas changed outside them.
    for (at, r) in &l.pages {
        write_except_counters(cx, *at, &l.bytes[r.clone()]);
    }
    let saved = lock(&SAVED);
    for (&at, b) in saved.iter() {
        write_except_counters(cx, at, b);
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            pages = l.pages.len(),
            saved = saved.len(),
            mapped = mapped.len(),
            views_ms,
            ms = t.elapsed().as_millis() as u64,
            "replay: the window's start written back for the next loop (said once)"
        );
    }
}

/// The pages the window's xmem maps touch, as `(address, pages)` runs.
fn mapped_ranges(l: &Loaded) -> Vec<(u64, u64)> {
    const PAGE: u64 = 64 << 10;
    let mut pages = std::collections::BTreeSet::new();
    for c in &l.calls {
        if c.method != m::XMEM_EVENT || c.seq > l.end_seq {
            continue;
        }
        let mut d = Dec::new(&l.bytes[c.at..c.at + c.len]);
        // `(4, address, n, ...)`: a map (victory-hle's xmem trace).
        if let (Ok(4), Ok(at), Ok(n)) = (d.u8(), d.u64(), d.u64()) {
            for k in 0..n {
                pages.insert(at + k * PAGE);
            }
        }
    }
    let mut out: Vec<(u64, u64)> = Vec::new();
    for p in pages {
        match out.last_mut() {
            Some((at, n)) if *at + *n * PAGE == p => *n += 1,
            _ => out.push((p, 1)),
        }
    }
    out
}

/// Whether the window's start's pages are kept and written back each loop
/// (`VICTORY_REPLAY_RESET_PAGES`, on unless `0`).
/// Kept only for more than one pass (`PASSES`, set by [`run`]).
fn reset_pages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        PASSES.load(Relaxed) > 1
            && std::env::var("VICTORY_REPLAY_RESET_PAGES").as_deref() != Ok("0")
    })
}

/// The passes `victory replay` asked for.
static PASSES: AtomicU64 = AtomicU64::new(1);

/// Writes `b` at `at` but for the counters' bytes in it (the card and the
/// counter calls own those).
fn write_except_counters(cx: &Ctx, at: u64, b: &[u8]) {
    let Some(cs) = cx.counters.get() else {
        write_memory(at, b);
        return;
    };
    let end = at + b.len() as u64;
    // A counter starting up to 7 bytes before `at` may reach into it.
    let mut from = at;
    for (&a, c) in cs.range(at.saturating_sub(7)..end) {
        let w = if c.wide { 8 } else { 4 };
        if a + w <= at {
            continue;
        }
        if a > from {
            write_memory(from, &b[(from - at) as usize..(a - at) as usize]);
        }
        from = from.max(a + w);
    }
    if from < end {
        write_memory(from, &b[(from - at) as usize..]);
    }
}

/// Sets the loop the calls on this thread belong to (fence values).
pub(crate) fn set_loop(l: u64) {
    LOOP.with(|c| c.set(l));
}
