//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

pub(crate) const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
pub(crate) const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// `VICTORY_DEFER_LISTS`: the calls recorded since the reset.
    #[cfg(windows)]
    deferred: crate::list_defer::Deferred,
    /// `VICTORY_LIST_LAZY` ([`lazy_lists`]), latched at the list's making and
    /// at each reset: the list holds a host list only from its close until
    /// its submission takes it.
    #[cfg(windows)]
    lazy: std::sync::atomic::AtomicBool,
    /// `VICTORY_BACKEND=vk`: the list's recording (`crate::vklist`, P5);
    /// none when the list was made on another backend.
    #[cfg(all(windows, feature = "vk"))]
    vk: Option<std::sync::Mutex<crate::vklist::Side>>,
}

/// The vk recording of list `this` (locked), when it has one: every list
/// method under `VICTORY_BACKEND=vk` begins with this, before `defer!`.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn vk_side<'a>(this: This) -> Option<std::sync::MutexGuard<'a, crate::vklist::Side>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists, alive for the call.
    let list = unsafe { &*this.cast::<List>() };
    list.vk
        .as_ref()
        .map(|side| side.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The [`crate::list_defer::Deferred`] of list `this`.
#[cfg(windows)]
pub(crate) fn deferred_of<'a>(this: This) -> Option<&'a crate::list_defer::Deferred> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    Some(unsafe { &(*this.cast::<List>()).deferred })
}

/// Tests: list `this` records its calls (`recording`) or runs them as they
/// come, latched as a reset latches it, [`lazy_lists`] with it: a list that
/// runs its calls as they come holds a host list.
#[cfg(all(windows, test))]
pub(crate) fn begin_as_for_test(this: This, recording: bool) {
    deferred_of(this).unwrap().begin_as(recording);
    // SAFETY: the test's own list, not recording on another thread.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let lazy = recording && lazy_lists();
    list.lazy.store(lazy, std::sync::atomic::Ordering::Relaxed);
    if !lazy && list.host.is_none() {
        list.host = fresh_list();
    }
}

/// A block of upload memory (`allocate_upload`), kept by its list until
/// its submission has run or its reset.
/// Under vk the block is the title heap's (`heap`: its address, WP-M18),
/// below 2^40 and homed for the card; it goes back there when dropped.
pub(crate) struct Upload {
    #[allow(dead_code)]
    block: Vec<u8>,
    #[allow(dead_code)]
    heap: Option<u64>,
}

impl Drop for Upload {
    fn drop(&mut self) {
        // Diagnostics: the block is gone (`crate::upload_watch`).
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::upload_watch::freed(
            self.heap
                .map_or(self.block.as_ptr() as usize, |a| a as usize),
        );
        #[cfg(all(windows, feature = "vk"))]
        if let Some(at) = self.heap {
            crate::vk_heap::free(at);
        }
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// `VICTORY_DEFER_LISTS` (`crate::list_defer`): when the list records its
/// calls, this one is recorded instead of run: its arguments by value, what
/// its pointers point to as owned copies (`ptrs`, each with its count),
/// then `$call` runs on a thread of ours with pointers to those copies, and
/// the title gets `$ret` now.
macro_rules! defer {
    ($this:ident => $ret:expr; [$($a:ident),*]; [$($p:ident * $n:expr),*]; $call:expr) => {
        #[cfg(windows)]
        if crate::list_defer::recording($this) {
            $( let $p = crate::list_defer::copy($p, ($n) as usize); )*
            let args = crate::list_defer::Own::new(($this, $($a,)* $($p,)*));
            crate::list_defer::push($this, move || {
                #[allow(unused_variables)]
                let ($this, $($a,)* $($p,)*) = args.take();
                $( let $p = crate::list_defer::ptr(&$p); )*
                $call;
            });
            return $ret;
        }
    };
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
#[track_caller]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    // Diagnostics: the frame budget's list calls by the line they came by.
    #[cfg(feature = "diagnostics")]
    let _budget = crate::budget::list_call(std::panic::Location::caller().line());
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
    #[cfg(feature = "diagnostics")]
    crate::profile::seen(crate::profile::Seen::Record);
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    /// A closed list of ours, to run among a title's.
    pub(crate) fn ours(host: crate::host::HostList) -> Self {
        Detached {
            host,
            _uploads: Vec::new(),
            _state: Default::default(),
        }
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
// (512 since run 221: with submissions prepared by a thread of ours the
// title has its lists back at once and resets them while the flights of
// the frame before are still in the air, so more than 128 are out at a
// time: 80 host lists were made and as many thrown away every frame,
// 8 ms to make and more to free, on the thread that submits.)
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
pub(crate) fn fresh_list() -> Option<crate::host::HostList> {
    fresh_list_as().0
}

/// [`fresh_list`], and whether it was made new (none idle).
#[cfg(windows)]
fn fresh_list_as() -> (Option<crate::host::HostList>, bool) {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _)) => (Some(list), false),
        None => (crate::host::host().and_then(|h| h.new_list().ok()), true),
    }
}

/// Whether title lists that record their calls (`VICTORY_DEFER_LISTS`)
/// hold a host list only from their close until their submission takes it
/// (`VICTORY_LIST_LAZY`; on by default since run 636, `=0` off; latched
/// per list at its making). Run 636 against 635: host lists alive
/// 1,141-1,185 -> 770-824, system commit -1.4 to -1.9 GB, game private
/// -1.1 GB, wall not worse (frame log 63 -> 61). Without it every title list
/// holds one at all times: at its making, and a fresh one handed back at
/// each submission, idle until its next close. The title keeps ~1.1k
/// lists, so ~1.1k host lists (each two allocators, which keep their peak
/// memory) against ~170 in the air (run 635; cpath/C6-LIST-POOL.md).
#[cfg(windows)]
pub(crate) fn lazy_lists() -> bool {
    crate::toggled!("VICTORY_LIST_LAZY", on)
}

/// [`lazy_lists`] per frame: host lists taken at a close, of them made new
/// (none idle: `new_list` on the title's thread), the microseconds taking
/// them, host lists given back at a reset, submissions that left the list
/// none.
#[cfg(windows)]
static LAZY: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: [`LAZY`] per frame. Nothing while none counted.
#[cfg(windows)]
pub(crate) fn lazy_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [taken, made, us, given, left] = [0, 1, 2, 3, 4].map(|i| LAZY[i].swap(0, Relaxed));
    if frames <= 0.0 || taken + given + left == 0 {
        return;
    }
    let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len();
    tracing::info!(
        "host lists taken at a close (VICTORY_LIST_LAZY={}) per frame: {:.1}, {:.2} of them made new (none idle), {:.3} ms taking them (on the title's threads); {:.1} given back at a reset, {:.1} submissions left the list none; {idle} idle now",
        u8::from(lazy_lists()),
        taken as f64 / frames,
        made as f64 / frames,
        us as f64 / 1000.0 / frames,
        given as f64 / frames,
        left as f64 / frames,
    );
}

/// A host list a lazy title list holds no longer, reset already: kept idle
/// for [`fresh_list`] within the caps, as [`recycle`] keeps them.
#[cfg(windows)]
fn keep_idle(host: crate::host::HostList) {
    LAZY[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !pools() {
        return;
    }
    let bytes = host.scratch_kept();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
        idle.0.push(Idle(host, bytes));
        idle.1 += bytes;
    }
}

/// A lazy list about to record into its host list (at its close, or a
/// recording run at its reset): one is taken if it holds none.
#[cfg(windows)]
fn take_host(list: &mut List) {
    if list.host.is_some() {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let started = std::time::Instant::now();
    let (host, made) = fresh_list_as();
    LAZY[0].fetch_add(1, Relaxed);
    LAZY[1].fetch_add(u64::from(made), Relaxed);
    LAZY[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    list.host = host;
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    for (
        i,
        Detached {
            host,
            _uploads,
            _state,
        },
    ) in lists.into_iter().enumerate()
    {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i)
            || IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0
        {
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            idle.0.push(Idle(host, bytes));
            idle.1 += bytes;
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "no host list for the part after a wait: the wait moves to the part's start"
            )
        });
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(
            parts = list.earlier.len() + 2,
            "a list is cut at a wait for a memory value"
        );
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Before an indirect draw, with `VICTORY_HOIST_CLAMPS=2`
/// (`crate::indirect_hoist`): a host list whose shaders have written title
/// memory can no longer take the clamps of its draws ahead of it, so the
/// recording is cut here as at a wait ([`cut`]) but with no wait: the host
/// list so far becomes a part of its own, and the draws from here on go to
/// a new one, whose clamp prelude takes their clamps. (Belobug's ccab973
/// cuts the same way at the first draw of a run.)
#[cfg(windows)]
fn hoist_cut(this: This, site: usize, reads: &[(u64, u64)]) {
    if this.is_null() || !crate::indirect_hoist::cuts() || !crate::queue::cuts() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    // (`VICTORY_HOIST_RANGES`: nor while the part so far can still take
    // this draw's clamp.)
    if crate::indirect_hoist::hoists_reading(current, reads) || current.untouched() {
        return;
    }
    let Some(fresh) = fresh_list() else {
        return;
    };
    crate::indirect_hoist::cut_made();
    current.close();
    // `VICTORY_CUT_MEMOS` (on; `=0` off): what the part so far noted is not
    // noted again by the part after it (run 542: ~200 cuts a frame cost
    // ~22 ms of recording and ~7 ms of the submit thread's preparing).
    if crate::toggled!("VICTORY_CUT_MEMOS", on) {
        current.hand_memos(&fresh);
    }
    if site != 0 {
        crate::indirect_hoist::cut_at(&fresh, site);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectHoistCuts, 1);
    if let Some(done) = list.host.replace(fresh) {
        // The waits before it stay before it.
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    detach_parts_with(lists, None)
}

/// [`detach_parts`]; with `given`, the lists' upload memory was taken
/// before (`crate::ecl_async`, [`take_uploads`]): that goes with the last
/// part instead, and what the lists hold now stays theirs.
#[cfg(windows)]
pub(crate) fn detach_parts_with(lists: &[This], given: Option<Vec<Upload>>) -> Parts {
    let keep_uploads = given.is_some();
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = take_submitted(list) else {
            continue;
        };
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = if keep_uploads {
            Vec::new()
        } else {
            std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()))
        };
        let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    if let Some(given) = given
        && let Some(last) = parts.last_mut().and_then(|(_, taken, _)| taken.last_mut())
    {
        last._uploads.extend(given);
    }
    parts
}

/// `crate::ecl_async`: the upload memory of submitted list `this`, taken
/// at the submission (the list is closed: the title allocates no more in
/// it until its reset).
#[cfg(windows)]
pub(crate) fn take_uploads(this: This) -> Vec<Upload> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The host list of a submitted list, taken: a lazy list ([`lazy_lists`])
/// is left none, another a new, closed one for its next reset (`None`: no
/// host list to take, or none to leave).
#[cfg(windows)]
fn take_submitted(list: &mut List) -> Option<crate::host::HostList> {
    if list.lazy.load(std::sync::atomic::Ordering::Relaxed) {
        let host = list.host.take();
        if host.is_some() {
            LAZY[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return host;
    }
    let fresh = fresh_list()?;
    // A new host list is open; the title's next call on its list is a
    // reset, which wants it closed.
    fresh.close();
    list.host.replace(fresh)
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = take_submitted(&mut *list) else {
                continue;
            };
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state =
                std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()));
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    let deferred = crate::list_defer::Deferred::new();
    // `VICTORY_LIST_LAZY`: a list that records its calls takes its host
    // list at its close.
    #[cfg(windows)]
    let lazy = deferred.is_recording() && lazy_lists();
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: if lazy { None } else { make_host() },
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        deferred,
        #[cfg(windows)]
        lazy: std::sync::atomic::AtomicBool::new(lazy),
        #[cfg(all(windows, feature = "vk"))]
        vk: crate::vklist::new_side(pipeline, kind).map(std::sync::Mutex::new),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
pub(crate) extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
pub(crate) extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
pub(crate) extern "system" fn list_release(this: This) -> u32 {
    // `VICTORY_DEFER_LISTS`: nothing of ours still runs its calls when the
    // title lets the list go (its last reference or not: a wait is cheap).
    #[cfg(windows)]
    crate::list_defer::before_reset(this);
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
pub(crate) extern "system" fn close(this: This) -> HRESULT {
    // Under vk the recording is finished (P5); a failure stays on the list
    // and its Execute skips it.
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.close();
        return S_OK;
    }
    // `VICTORY_DEFER_LISTS`: the recorded calls and this close go to our
    // threads.
    #[cfg(windows)]
    {
        // `VICTORY_LIST_LAZY`: the host list the recorded calls go into.
        if !this.is_null() {
            // SAFETY: the title passes one of our lists, and records into
            // it on this thread only.
            let list = unsafe { &mut *this.cast_mut().cast::<List>() };
            // (`VICTORY_RESET_DEFER`: a recording that begins with a
            // deferred reset takes its host list there, on our thread: the
            // list's last recording may still be running.)
            if list.lazy.load(std::sync::atomic::Ordering::Relaxed)
                && !crate::list_defer::reset_pending(this)
            {
                take_host(list);
            }
        }
        let me = crate::list_defer::Own::new(this);
        if crate::list_defer::close(this, move || {
            let _ = close(me.take());
        }) {
            return S_OK;
        }
    }
    crate::defer_note!(this, "close", [], []);
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
pub(crate) extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // Under vk the old recording is dropped (its arena goes back) and a new
    // one begins (P5); the upload memory of the old one goes as it does
    // below.
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.reset(pipeline);
        // SAFETY: the title passes one of our lists.
        let uploads = unsafe { &(*this.cast::<List>()).uploads };
        uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
        return S_OK;
    }
    // `VICTORY_LIST_LAZY`: a recording never closed runs at the reset
    // (`before_reset`), into a host list.
    #[cfg(windows)]
    if !this.is_null() && crate::list_defer::recording(this) {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.lazy.load(std::sync::atomic::Ordering::Relaxed) {
            take_host(list);
        }
    }
    // `VICTORY_RESET_DEFER`: a list still busy (its last recording running,
    // or its submission not taken apart) is reset on our thread when it is
    // free, as the first call of its next recording, which the title makes
    // at once.
    #[cfg(windows)]
    if !this.is_null() && crate::list_defer::reset_defer() && crate::list_defer::busy(this) {
        // Upload memory of a recording never submitted goes when the reset
        // runs (its recording may still read it); what the title allocates
        // from now on is the next recording's.
        // SAFETY: the title passes one of our lists.
        let stale = take_uploads(this);
        let me = crate::list_defer::Own::new((this, pipeline));
        let upto = crate::ecl_async::next();
        if crate::list_defer::defer_reset(this, upto, move || {
            let (this, pipeline) = me.take();
            drop(stale);
            reset_now(this, pipeline, true);
        }) {
            return S_OK;
        }
    }
    // `VICTORY_DEFER_LISTS`: what the list recorded has run first.
    #[cfg(windows)]
    crate::list_defer::before_reset(this);
    reset_now(this, pipeline, false);
    S_OK
}

/// The reset's own work on the list, once nothing of ours uses it: at the
/// title's call, or (`deferred`, `VICTORY_RESET_DEFER`) on our thread as
/// the first call of its next recording, which then keeps recording.
fn reset_now(this: This, pipeline: This, deferred: bool) {
    crate::defer_note!(this, "reset", [pipeline as usize], []);
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // (Deferred: what the list holds now is the next recording's; the old
    // was taken at the title's reset.)
    if !deferred {
        // SAFETY: the title passes one of our lists.
        let uploads = unsafe { &(*this.cast::<List>()).uploads };
        uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
    }
    #[cfg(windows)]
    {
        // SAFETY: as above.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        // The draw state is reset with a host list or without one (a lazy
        // list holds none between its submission and its close).
        if let Some(host) = list.host.as_ref() {
            host.reset();
        }
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset(pipeline);
        // (Deferred: the title records already.)
        if !deferred {
            crate::list_defer::after_reset(this);
        }
        // `VICTORY_LIST_LAZY`, latched again: a lazy list gives back the host
        // list it still holds (closed and never submitted, or held before
        // the latch); another takes one if it holds none.
        let lazy = (deferred || list.deferred.is_recording()) && lazy_lists();
        list.lazy.store(lazy, std::sync::atomic::Ordering::Relaxed);
        if lazy {
            if let Some(host) = list.host.take() {
                keep_idle(host);
            }
            // Deferred: the recording runs on from here, closed already,
            // and takes the host list its close would have.
            if deferred {
                take_host(list);
            }
        } else if list.host.is_none() {
            list.host = fresh_list();
        }
    }
    #[cfg(not(windows))]
    let _ = (this, pipeline, deferred);
}

/// A host list open for recording, for a title list that is not lazy (as
/// at its making before [`lazy_lists`]: a new one).
#[cfg(windows)]
fn make_host() -> Option<crate::host::HostList> {
    crate::host::host().and_then(|h| match h.new_list() {
        Ok(list) => Some(list),
        Err(e) => {
            tracing::warn!(error = %e, "no host command list");
            None
        }
    })
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

#[cfg(windows)]
impl Barrier {
    /// The barrier with its resource as an address, for victory-decode.
    fn title(&self) -> victory_decode::barrier::Barrier {
        victory_decode::barrier::Barrier {
            kind: self.kind,
            flags: self.flags,
            first: self.first as usize as u64,
            second: self.second,
            last: self.last,
        }
    }
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use victory_decode::barrier::{ALL_SUBRESOURCES, Decoded, transition_words};
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.title().decode() {
        Decoded::Transition {
            begin_only, after, ..
        } => {
            // A split barrier's first half: its second half transitions.
            if begin_only {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(after);
            let (texture, before, legal) = list.transition(b.first, wanted)?;
            let (second, last) = transition_words(ALL_SUBRESOURCES, before, legal);
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second,
                last,
            })
        }
        Decoded::Aliasing { .. } => {
            // Counted for the pool of targets (`crate::alias_targets`).
            crate::alias_targets::title_aliasing();
            Some(Barrier {
                first: if b.first.is_null() {
                    b.first
                } else {
                    host(b.first)?
                },
                second: if b.second == 0 {
                    0
                } else {
                    host(b.second as This)? as u64
                },
                ..*b
            })
        }
        Decoded::Unordered { .. } => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        Decoded::Unknown(_) => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
pub(crate) extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        if !barriers.is_null() {
            // SAFETY: the title passes `count` barriers.
            let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
            side.resource_barriers(barriers.iter().map(Barrier::title));
        }
        return 0;
    }
    defer!(this => 0; [count]; [barriers * count]; barrier(this, count, barriers));
    crate::ei_runs::other();
    // (Counted where it runs, not where a deferred call is queued.)
    crate::indirect_hoist::barrier_made(2);
    crate::indirect_hoist::barriers_asked(count);
    crate::defer_note!(this, "barrier", [count], [(barriers, count)]);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        // The host barriers, and room for one more: on the stack for the
        // few a title passes at a time, no allocation per call (after
        // upstream #3297).
        let mut inline = [UAV_BARRIER; 8];
        let mut spilled = Vec::new();
        let room: &mut [Barrier] = if barriers.len() < inline.len() {
            &mut inline
        } else {
            spilled.resize(barriers.len() + 1, UAV_BARRIER);
            &mut spilled
        };
        let mut len = 0;
        for b in barriers {
            if let Some(h) = host_barrier(list, b) {
                room[len] = h;
                len += 1;
            }
        }
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.title().orders_writes_to().is_some()
                && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            room[len] = UAV_BARRIER;
            len += 1;
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        let host = &room[..len];
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    budget!(EnsureState);
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before, state)) = list.transition(resource, state) {
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// Buffer to buffer: both are host memory, copied at submission.
pub(crate) extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.copy_buffer_region(dst, dst_offset, src, src_offset, len);
        return;
    }
    defer!(this => (); [dst, dst_offset, src, src_offset, len]; []; copy_buffer_region(this, dst, dst_offset, src, src_offset, len));
    crate::barrier_census::command();
    crate::ei_runs::other();
    crate::defer_note!(
        this,
        "copy_buffer_region",
        [dst as usize, dst_offset, src as usize, src_offset, len],
        []
    );
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
        && !crate::home_consts::copy(list, to as usize, from as usize, len as usize)
    {
        list.defer_copy(to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                ?dst,
                ?src,
                "copy between a stand-in target and title-format texels skipped"
            )
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.copy_resource(dst, src);
        return;
    }
    defer!(this => (); [dst, src]; []; copy_resource(this, dst, src));
    crate::defer_note!(this, "copy_resource", [dst as usize, src as usize], []);
    crate::barrier_census::command();
    crate::ei_runs::other();
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same =
                windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from, None) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) && !crate::home_consts::copy(
            list,
            to as usize,
            from as usize,
            a.min(b) as usize,
        ) {
            list.defer_copy(to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

pub(crate) extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
pub(crate) extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        // SAFETY: the title passes both locations (null is tolerated) and a
        // box or null.
        let (dst, src, source_box) = unsafe { (dst.as_ref(), src.as_ref(), source_box.as_ref()) };
        if let (Some(&dst), Some(&src)) = (dst, src) {
            let location = |l: CopyLocation| crate::vklist::copies::Location {
                resource: l.resource,
                kind: l.kind,
                footprint: l.footprint,
            };
            side.copy_texture_region(location(dst), [x, y, z], location(src), source_box.copied());
        }
        return;
    }
    defer!(this => (); [x, y, z]; [dst * 1, src * 1, source_box * 1]; copy_texture_region(this, dst, x, y, z, src, source_box));
    crate::defer_note!(
        this,
        "copy_texture_region",
        [x, y, z],
        [(dst, 1), (src, 1), (source_box, 1)]
    );
    crate::barrier_census::command();
    crate::ei_runs::other();
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16
                {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    let d = crate::desc_cache::resource_desc!(&r);
                    format!(
                        "{}x{} f{} mips {}",
                        d.Width, d.Height, d.Format.0, d.MipLevels
                    )
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize);
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture, None) {
                crate::texture::upload(list, src.resource, texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) =
                    unsafe { (crate::desc_cache::resource_desc!(&to), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) =
        dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes)
        .ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = match list.pooled_read_back(host, size) {
        Some(buffer) => buffer,
        None => host.read_back_buffer(size).ok_or("no read-back buffer")?,
    };
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture, None) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list.CopyTextureRegion(
            (&raw const to).cast(),
            0,
            0,
            0,
            (&raw const from).cast(),
            host_box,
        )
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

pub(crate) extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.resolve_subresource(dst, dst_sub, src, src_sub, format);
        return;
    }
    defer!(this => (); [dst, dst_sub, src, src_sub, format]; []; resolve(this, dst, dst_sub, src, src_sub, format));
    crate::barrier_census::command();
    crate::ei_runs::other();
    crate::defer_note!(
        this,
        "resolve",
        [dst as usize, dst_sub, src as usize, src_sub, format],
        []
    );
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (
                crate::desc_cache::resource_desc!(&to),
                crate::desc_cache::resource_desc!(&from),
            );
            let format = if crate::resource::stands_in(dst) {
                a.Format
            } else {
                DXGI_FORMAT(format as i32)
            };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// `count` of the title's rectangles at `rects` as `RECT`s (same layout);
/// none when there are none.
///
/// # Safety
/// `rects` is null or points to `count` rectangles, alive for `'a`.
#[cfg(all(windows, feature = "vk"))]
unsafe fn rect_slice<'a>(rects: *const Rect, count: u32) -> &'a [windows::Win32::Foundation::RECT] {
    if rects.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the caller's contract; the same layout as `RECT`.
    unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
}

pub(crate) extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        // SAFETY: the title passes four floats (null is tolerated) and
        // `count` rectangles, laid out as `RECT`s.
        let (color, rects) = unsafe { (color.as_ref(), rect_slice(rects, count)) };
        side.clear_rtv(handle, color, rects);
        return;
    }
    defer!(this => (); [handle, count]; [color * 1, rects * count]; clear_rtv(this, handle, color, count, rects));
    crate::ei_runs::other();
    crate::defer_note!(
        this,
        "clear_rtv",
        [handle, count],
        [(color, 1), (rects, count)]
    );
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before, _)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
pub(crate) extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        // SAFETY: the title passes `count` rectangles, laid out as `RECT`s.
        let rects = unsafe { rect_slice(rects, count) };
        side.clear_dsv(handle, flags, depth, stencil, rects);
        return;
    }
    defer!(this => (); [handle, flags, depth, stencil, count]; [rects * count]; clear_dsv(this, handle, flags, depth, stencil, count, rects));
    crate::ei_runs::other();
    crate::defer_note!(
        this,
        "clear_dsv",
        [handle, flags, depth.to_bits(), stencil, count],
        [(rects, count)]
    );
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list.ClearDepthStencilView(
                dsv,
                D3D12_CLEAR_FLAGS(flags as i32 & 3),
                depth,
                stencil,
                rects,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
pub(crate) extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.copy_memory(dst, src, len);
        return;
    }
    defer!(this => (); [dst, src, len, _flags]; []; copy_memory(this, dst, src, len, _flags));
    crate::defer_note!(this, "copy_memory", [dst, src, len], []);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, which the
/// host has no use for (the ray-tracing builder dispatches this way).
pub(crate) extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    #[cfg(windows)]
    state::dispatch(this, x, y, z);
    #[cfg(not(windows))]
    {
        let _ = (this, x, y, z);
        count_dispatch();
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `EndQuery`: [`query_mark`] on the D3D12 path; under vk it ends the query
/// (an occlusion one) or writes the timestamp (P7).
pub(crate) extern "system" fn query_end(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.query_end(heap, kind, index);
        return;
    }
    query_mark(this, heap, kind, index);
}

/// `BeginQuery`: as [`query_mark`], counted by type (diagnostics).
pub(crate) extern "system" fn query_begin(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.query_begin(heap, kind, index);
        return;
    }
    defer!(this => (); [heap, kind, index]; []; query_begin(this, heap, kind, index));
    crate::defer_note!(this, "query_begin", [heap as usize, kind, index], []);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if kind <= 1 {
            crate::copystat::C::QueryBeginOcclusion
        } else {
            crate::copystat::C::QueryBeginOther
        },
        1,
    );
    query_mark(this, heap, kind, index);
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
pub(crate) extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.resolve_queries(_heap, kind, _first, count, buffer, offset);
        return;
    }
    defer!(this => (); [_heap, kind, _first, count, buffer, offset]; []; resolve_queries(this, _heap, kind, _first, count, buffer, offset));
    crate::defer_note!(
        this,
        "resolve_queries",
        [kind, count, buffer as usize, offset],
        []
    );
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match victory_decode::misc::resolved(kind) {
        (victory_decode::misc::Resolved::Value(v), bytes) => (Written::Value(v), bytes),
        (victory_decode::misc::Resolved::GpuTimestamp, bytes) => (Written::GpuTimestamp, bytes),
    };
    if offset + u64::from(count) * bytes > size {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        match kind {
            victory_decode::misc::OCCLUSION | victory_decode::misc::BINARY => {
                crate::copystat::C::QueryResolvedOcclusion
            }
            victory_decode::misc::TIMESTAMP => crate::copystat::C::QueryResolvedTimestamp,
            _ => crate::copystat::C::QueryResolvedOther,
        },
        u64::from(count),
    );
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
pub(crate) static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

pub(crate) extern "system" fn set_pipeline(this: This, pipeline: This) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        crate::pipeline::bound(pipeline);
        side.set_pipeline(pipeline);
        return;
    }
    defer!(this => (); [pipeline]; []; set_pipeline(this, pipeline));
    crate::defer_note!(this, "set_pipeline", [pipeline as usize], []);
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. Host lists order
/// their own work and every submission is waited for, so there is nothing
/// to do.
extern "system" fn sync(_: This, _flags: u32, _control: u32, _address: u64, _size: u64) {}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
pub(crate) extern "system" fn reset_x(
    this: This,
    allocator: This,
    pipeline: This,
    _flags: u32,
) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
/// Tests: [`allocate_upload`].
#[cfg(all(windows, test))]
pub(crate) fn allocate_upload_for_test(this: This, size: u64, alignment: u64) -> *mut u8 {
    allocate_upload(this, size, alignment)
}

pub(crate) extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size)
        .ok()
        .and_then(|s| s.checked_add(align))
    else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::active() {
        crate::vk_tex::note_allocate_upload(size);
        // The title heap's memory, below 2^40 and homed (WP-M18); zero as
        // the vector would be.
        if let Some(b) = crate::vk_heap::alloc(size, align as u64, crate::vk_heap::Purpose::Buffer)
        {
            if !b.fresh {
                // SAFETY: the heap handed out `size` bytes at `b.at`.
                unsafe { (b.at as *mut u8).write_bytes(0, size as usize) };
            }
            crate::vk_heap::note(crate::vk_heap::Probe::AllocateUpload, size, b.at, 0, true);
            #[cfg(feature = "diagnostics")]
            crate::upload_watch::made(b.at as usize, (b.at + b.len) as usize, this as usize);
            // SAFETY: the title passes one of our lists.
            let uploads = unsafe { &(*this.cast::<List>()).uploads };
            uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Upload {
                    block: Vec::new(),
                    heap: Some(b.at),
                });
            return b.at as *mut u8;
        }
    }
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::upload_watch::made(start as usize, start as usize + len, this as usize);
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    // Moving the vector keeps its heap block where it is.
    uploads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Upload { block, heap: None });
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
pub(crate) mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(crate) extern "system" fn topology(this: This, topology: u32) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_topology(topology);
            return;
        }
        defer!(this => (); [topology]; []; self::topology(this, topology));
        crate::defer_note!(this, "topology", [topology], []);
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(crate) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_viewports(items(viewports, count));
            return;
        }
        defer!(this => (); [count]; [viewports * count]; self::viewports(this, count, viewports));
        crate::defer_note!(this, "viewports", [count], [(viewports, count)]);
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| {
            s.set_viewports(list, items(viewports, count))
        });
    }
    pub(crate) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_scissors(items(rects, count));
            return;
        }
        defer!(this => (); [count]; [rects * count]; scissors(this, count, rects));
        crate::defer_note!(this, "scissors", [count], [(rects, count)]);
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(crate) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            // SAFETY: the title passes four floats or null.
            side.set_blend_factor(unsafe { factor.as_ref() });
            return;
        }
        defer!(this => (); []; [factor * 1]; blend_factor(this, factor));
        crate::defer_note!(this, "blend_factor", [], [(factor, 1)]);
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(crate) extern "system" fn stencil_ref(this: This, reference: u32) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_stencil_ref(reference);
            return;
        }
        defer!(this => (); [reference]; []; stencil_ref(this, reference));
        crate::defer_note!(this, "stencil_ref", [reference], []);
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(crate) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_depth_bounds(min, max);
            return;
        }
        defer!(this => (); [min, max]; []; depth_bounds(this, min, max));
        crate::defer_note!(this, "depth_bounds", [min.to_bits(), max.to_bits()], []);
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(crate) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_heaps(items(heaps, count));
            return;
        }
        defer!(this => (); [count]; [heaps * count]; self::heaps(this, count, heaps));
        crate::defer_note!(this, "heaps", [count], [(heaps, count)]);
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(crate) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_table(true, slot, handle);
            return;
        }
        defer!(this => (); [slot, handle]; []; compute_table(this, slot, handle));
        crate::defer_note!(this, "compute_table", [slot, handle], []);
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(crate) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_table(false, slot, handle);
            return;
        }
        defer!(this => (); [slot, handle]; []; graphics_table(this, slot, handle));
        crate::defer_note!(this, "graphics_table", [slot, handle], []);
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(crate) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(true, slot, &[value], offset);
            return;
        }
        defer!(this => (); [slot, value, offset]; []; compute_constant(this, slot, value, offset));
        crate::defer_note!(this, "compute_constant", [slot, value, offset], []);
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(crate) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(false, slot, &[value], offset);
            return;
        }
        defer!(this => (); [slot, value, offset]; []; graphics_constant(this, slot, value, offset));
        crate::defer_note!(this, "graphics_constant", [slot, value, offset], []);
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(crate) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(true, slot, items(values, count), offset);
            return;
        }
        defer!(this => (); [slot, count, offset]; [values * count]; compute_constants(this, slot, count, values, offset));
        crate::defer_note!(
            this,
            "compute_constants",
            [slot, count, offset],
            [(values, count)]
        );
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(crate) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_constants(false, slot, items(values, count), offset);
            return;
        }
        defer!(this => (); [slot, count, offset]; [values * count]; graphics_constants(this, slot, count, values, offset));
        crate::defer_note!(
            this,
            "graphics_constants",
            [slot, count, offset],
            [(values, count)]
        );
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(crate) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_view(true, slot, address);
            return;
        }
        defer!(this => (); [slot, address]; []; compute_view(this, slot, address));
        crate::defer_note!(this, "compute_view", [slot, address], []);
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(crate) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            side.set_view(false, slot, address);
            return;
        }
        defer!(this => (); [slot, address]; []; graphics_view(this, slot, address));
        crate::defer_note!(this, "graphics_view", [slot, address], []);
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(crate) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            // SAFETY: the title passes a view or null.
            side.set_index_buffer(unsafe { view.as_ref() });
            return;
        }
        defer!(this => (); []; [view * 1]; index_buffer(this, view));
        crate::defer_note!(this, "index_buffer", [], [(view, 1)]);
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(crate) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            if views.is_null() {
                side.clear_vertex_buffers(start, count);
            } else {
                side.set_vertex_buffers(start, items(views, count));
            }
            return;
        }
        defer!(this => (); [start, count]; [views * count]; vertex_buffers(this, start, count, views));
        crate::defer_note!(this, "vertex_buffers", [start, count], [(views, count)]);
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(crate) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
                // SAFETY: the title passes the first handle.
                let first = unsafe { *handles };
                (0..u64::from(count)).map(|i| first + 128 * i).collect()
            } else {
                items(handles, count).to_vec()
            };
            // SAFETY: the title passes a handle or null.
            let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
            side.set_targets(&handles, depth);
            return;
        }
        defer!(this => (); [count, one_range]; [handles * (if one_range != 0 { 1 } else { count }), depth * 1]; targets(this, count, handles, one_range, depth));
        crate::defer_note!(
            this,
            "targets",
            [count, one_range],
            [
                (handles, if one_range != 0 { 1 } else { count }),
                (depth, 1)
            ]
        );
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(crate) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            side.draw(crate::vklist::Draw::Plain {
                vertices,
                instances,
                first,
                first_instance,
            });
            return;
        }
        defer!(this => (); [vertices, instances, first, first_instance]; []; draw(this, vertices, instances, first, first_instance));
        crate::defer_note!(
            this,
            "draw",
            [vertices, instances, first, first_instance],
            []
        );
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(crate) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            super::count_dispatch();
            side.dispatch(x, y, z);
            return;
        }
        defer!(this => (); [x, y, z]; []; dispatch(this, x, y, z));
        crate::defer_note!(this, "dispatch", [x, y, z], []);
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(crate) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            if y * z != 1 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
            }
            side.draw(crate::vklist::Draw::Mesh { x });
            return;
        }
        defer!(this => (); [x, y, z]; []; dispatch_mesh(this, x, y, z));
        crate::defer_note!(this, "dispatch_mesh", [x, y, z], []);
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(crate) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            if indirect != 0 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
                return;
            }
            side.draw(crate::vklist::Draw::Mesh { x });
            return;
        }
        defer!(this => (); [x, _flags, indirect, _payload]; []; dispatch_mesh_x(this, x, _flags, indirect, _payload));
        crate::defer_note!(this, "dispatch_mesh_x", [x, indirect], []);
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(crate) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(all(windows, feature = "vk"))]
        if let Some(mut side) = super::vk_side(this) {
            super::count_draw();
            side.draw(crate::vklist::Draw::Indexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            });
            return;
        }
        defer!(this => (); [indices, instances, first, base, first_instance]; []; draw_indexed(this, indices, instances, first, base, first_instance));
        crate::defer_note!(
            this,
            "draw_indexed",
            [indices, instances, first, base, first_instance],
            []
        );
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    std::thread_local! {
        static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    count_batched(&DRAWS, &HERE);
    crate::barrier_census::command();
    crate::ei_runs::other();
}

/// Adds one to `sum` through this thread's `here`, 64 at a time (T2.7:
/// every draw, dispatch and ExecuteIndirect of the five render workers
/// added to one shared line, which bounced between them; the counts are
/// for the log line at power-of-two frames).
fn count_batched(
    sum: &'static std::sync::atomic::AtomicU64,
    here: &'static std::thread::LocalKey<std::cell::Cell<u64>>,
) {
    const EVERY: u64 = 64;
    let flush = here.try_with(|h| {
        let n = h.get() + 1;
        if n >= EVERY {
            h.set(0);
            n
        } else {
            h.set(n);
            0
        }
    });
    // A thread being torn down counts at once.
    let n = flush.unwrap_or(1);
    if n != 0 {
        sum.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
pub(crate) extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        count_draw();
        side.execute_indirect(signature, max, arguments, offset, count, count_offset);
        return;
    }
    defer!(this => (); [signature, max, arguments, offset, count, count_offset]; []; execute_indirect(this, signature, max, arguments, offset, count, count_offset));
    crate::defer_note!(
        this,
        "execute_indirect",
        [
            signature as usize,
            max,
            arguments as usize,
            offset,
            count as usize,
            count_offset
        ],
        []
    );
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    // `VICTORY_EI_RUNS`: its run key.
    let mut run = None;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        let kind = victory_decode::misc::fold_single_dispatch(*kind);
        // The title ranges its clamp reads (`VICTORY_HOIST_RANGES`).
        let len = u64::from(stride) * u64::from(max.max(1));
        let reads = [
            (address, address + len),
            counter.map_or((0, 0), |at| (at, at + 4)),
        ];
        // `VICTORY_HOIST_DISPATCH_CUT=0`: a dispatch takes the prelude only
        // while nothing in its list has written, with no cut for it (run
        // 542: ~200 cuts a frame cost ~22 ms of recording summed over
        // threads, more than the clamps they saved on the card).
        if kind != DISPATCH {
            hoist_cut(this, 0, &reads);
        } else if crate::indirect_hoist::dispatches()
            && crate::toggled!("VICTORY_HOIST_DISPATCH_CUT", on)
        {
            // The cut site: the pipeline of the dispatch that would cut
            // (`VICTORY_HOIST_MIN_BURST`).
            let mut site = 0;
            with_state(this, |_, s| site = s.pipeline_key());
            if site != 0 && crate::indirect_hoist::cut_pays(site) {
                hoist_cut(this, site, &reads);
            }
        }
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
            if crate::ei_runs::on() {
                run = Some(s.run_key(kind == DISPATCH));
            }
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    crate::ei_runs::indirect(this as usize, run.filter(|_| ran));
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    std::thread_local! {
        static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    count_batched(&DISPATCHES, &HERE);
    crate::barrier_census::command();
    crate::ei_runs::other();
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// The address waited on (diagnostics: the held-line dump's owner).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        victory_decode::misc::holds(self.comparison, self.reference, value, self.wide)
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(
        |&(list, wait)| match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        },
    );
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
pub(crate) extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.wait_value(address, comparison, reference, false);
        return;
    }
    defer!(this => (); [address, comparison, reference]; []; wait_value(this, address, comparison, reference));
    crate::defer_note!(this, "wait_value", [address, comparison, reference], []);
    wait_for(this, address, comparison, reference, false);
}
pub(crate) extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.wait_value(address, comparison, reference, true);
        return;
    }
    defer!(this => (); [address, comparison, reference]; []; wait_value64(this, address, comparison, reference));
    crate::defer_note!(this, "wait_value64", [address, comparison, reference], []);
    wait_for(this, address, comparison, reference, true);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
pub(crate) extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.barrier_groups(count, groups);
        return;
    }
    defer!(this => (); [count, groups]; []; barrier_groups(this, count, groups));
    crate::defer_note!(this, "barrier_groups", [count], []);
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        // SAFETY: the same layout; no resource named.
        let barrier =
            unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = (this, count);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
pub(crate) extern "system" fn write32(
    this: This,
    address: u64,
    value: u32,
    _flush: u32,
    _flags: u32,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.write32(address, value);
        return;
    }
    defer!(this => (); [address, value, _flush, _flags]; []; write32(this, address, value, _flush, _flags));
    crate::defer_note!(this, "write32", [address, value, _flags], []);
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
pub(crate) extern "system" fn write64(
    this: This,
    address: u64,
    value: u64,
    _flush: u32,
    flags: u32,
) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = vk_side(this) {
        side.write64(address, value, flags);
        return;
    }
    defer!(this => (); [address, value, _flush, flags]; []; write64(this, address, value, _flush, flags));
    crate::defer_note!(this, "write64", [address, value, flags], []);
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_begin as *const ()),            // 0xe0 BeginQuery
    (29, query_end as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
pub(crate) static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
pub(crate) static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn gpu_every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(
            allocate_upload(list, 8, 0x30).is_null(),
            "not a power of two"
        );
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(
            unsafe { &(*list.cast::<List>()).uploads }
                .lock()
                .unwrap()
                .is_empty()
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// `VICTORY_LIST_LAZY`: a list that records its calls holds no host list
    /// until its close; the calls land in the one it takes then; its
    /// submission takes that one and leaves it none; its reset leaves it
    /// none and resets its draw state. Without the switch it holds one
    /// throughout, as before.
    #[cfg(windows)]
    #[test]
    fn gpu_lazy_lists_take_a_host_list_at_close() {
        if crate::host::host().is_none() {
            eprintln!("lazy lists: no host device");
            return;
        }
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut this = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut this),
            S_OK
        );
        let lazy = crate::list_defer::on() && lazy_lists();
        // SAFETY: the list is ours; looked at between the calls only.
        let list = || unsafe { &*this.cast::<List>() };
        assert_eq!(
            list().host.is_none(),
            lazy,
            "a lazy list is made without one"
        );
        let source: Vec<u8> = (0..64u8).map(|i| i ^ 0x33).collect();
        let landed = vec![0u8; 64];
        state::stencil_ref(this, 7);
        copy_memory(this, landed.as_ptr() as u64, source.as_ptr() as u64, 64, 0);
        if lazy {
            assert!(list().host.is_none(), "recording takes none");
        }
        assert_eq!(close(this), S_OK);
        crate::list_defer::wait(this);
        let host = list().host.as_ref().expect("a host list after the close");
        assert_eq!(host.run_steps_for_test(), ["run"]);
        assert_eq!(
            landed, source,
            "the calls ran into the list taken at the close"
        );
        let (taken, order) = detach(&[this]);
        assert_eq!((taken.len(), order), (1, vec![0]));
        assert_eq!(
            list().host.is_none(),
            lazy,
            "the submission leaves a lazy list none"
        );
        drop(taken);
        assert_eq!(reset(this, allocator, null), S_OK);
        assert_eq!(
            list().host.is_none(),
            lazy,
            "a lazy list holds none after its reset"
        );
        // Recorded and closed again: a host list is taken again.
        state::stencil_ref(this, 9);
        assert_eq!(close(this), S_OK);
        crate::list_defer::wait(this);
        assert!(list().host.is_some());
        // A reset of a list closed and never submitted gives its host list
        // back (lazy) or keeps it.
        assert_eq!(reset(this, allocator, null), S_OK);
        assert_eq!(list().host.is_none(), lazy);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(this), 0);
        assert_eq!(release(allocator), 0);
    }

    /// `VICTORY_DEFER_LISTS`: a list that records its calls and runs them
    /// on our threads at close receives what a list that runs them at once
    /// receives: the same calls in the same order, with the same values and
    /// the same bytes behind every pointer, although the title's arrays
    /// change right after each call (as its stack does). Its host side
    /// comes out the same: the same parts after a wait, the same steps at
    /// submission, the same title memory copied.
    #[cfg(windows)]
    #[test]
    fn gpu_deferred_lists_run_the_calls_they_were_given() {
        use crate::list_defer::journal;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

        /// What the title's stack holds after a call: something else.
        fn scramble<T>(items: &mut [T], with: u8) {
            // SAFETY: plain old data of the test's own.
            unsafe {
                std::ptr::write_bytes(items.as_mut_ptr().cast::<u8>(), with, size_of_val(items))
            };
        }

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let make = || {
            let mut list = null;
            assert_eq!(
                create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
                S_OK
            );
            list
        };
        let (now, later) = (make(), make());
        // An indirect signature: one dispatch, 12-byte records.
        #[repr(C)]
        struct Desc {
            stride: u32,
            count: u32,
            arguments: *const [u32; 4],
            nodes: u32,
        }
        let dispatch_arg = [[2u32, 0, 0, 0]];
        let desc = Desc {
            stride: 12,
            count: 1,
            arguments: dispatch_arg.as_ptr(),
            nodes: 1,
        };
        let mut signature = null;
        assert_eq!(
            crate::signature::create(
                null,
                std::ptr::from_ref(&desc).cast(),
                null,
                &crate::signature::SIGNATURE_IIDS[0],
                &mut signature
            ),
            S_OK
        );
        // Title memory a list copies at submission, and where it lands.
        let source: Vec<u8> = (0..64u8).collect();
        let mut landed = vec![0u8; 64];
        let value = [0u64; 2];
        // Descriptor slots (CPU handles are addresses): none recorded.
        let slots = vec![0u64; 128];
        let slot_at = |i: usize| slots[i * 16..].as_ptr() as u64;

        journal::start();
        begin_as_for_test(now, false);
        begin_as_for_test(later, true);
        let landed_at = landed.as_ptr() as u64;
        let record = |l: This| {
            set_pipeline(l, null);
            state::topology(l, 4);
            let mut viewports = [
                D3D12_VIEWPORT {
                    TopLeftX: 1.0,
                    TopLeftY: 2.0,
                    Width: 640.0,
                    Height: 360.0,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                },
                D3D12_VIEWPORT {
                    TopLeftX: 3.0,
                    TopLeftY: 4.0,
                    Width: 320.0,
                    Height: 180.0,
                    MinDepth: 0.25,
                    MaxDepth: 0.75,
                },
            ];
            state::viewports(l, 2, viewports.as_ptr());
            scramble(&mut viewports, 0xee);
            let mut rects = [
                RECT {
                    left: 1,
                    top: 2,
                    right: 300,
                    bottom: 200,
                },
                RECT {
                    left: 5,
                    top: 6,
                    right: 70,
                    bottom: 80,
                },
            ];
            state::scissors(l, 2, rects.as_ptr());
            scramble(&mut rects, 0xee);
            let mut factor = [[0.25f32, 0.5, 0.75, 1.0]];
            state::blend_factor(l, factor.as_ptr());
            scramble(&mut factor, 0xee);
            state::stencil_ref(l, 0x5a);
            state::depth_bounds(l, 0.125, 0.875);
            let mut heaps = [null; 2];
            state::heaps(l, 2, heaps.as_ptr());
            scramble(&mut heaps, 0xee);
            state::compute_table(l, 1, slot_at(0));
            state::graphics_table(l, 2, slot_at(1));
            state::compute_constant(l, 0, 0xdead_beef, 3);
            state::graphics_constant(l, 1, 0xfeed_f00d, 1);
            let mut constants: [u32; 8] = std::array::from_fn(|i| 0x100 + i as u32);
            state::compute_constants(l, 0, 8, constants.as_ptr(), 0);
            scramble(&mut constants, 0xee);
            let mut constants: [u32; 5] = std::array::from_fn(|i| 0x200 + i as u32);
            state::graphics_constants(l, 1, 5, constants.as_ptr(), 2);
            scramble(&mut constants, 0xee);
            state::compute_view(l, 3, 0);
            state::graphics_view(l, 4, 0);
            let mut index = [crate::draw::IndexView::default()];
            scramble(&mut index, 0x11);
            state::index_buffer(l, index.as_ptr());
            scramble(&mut index, 0xee);
            let mut vertices = [crate::draw::VertexView::default(); 3];
            scramble(&mut vertices, 0x22);
            state::vertex_buffers(l, 1, 3, vertices.as_ptr());
            scramble(&mut vertices, 0xee);
            let mut handles = [slot_at(0), slot_at(1), slot_at(2)];
            let mut depth = [slot_at(3)];
            state::targets(l, 3, handles.as_ptr(), 0, depth.as_ptr());
            scramble(&mut handles, 0xee);
            scramble(&mut depth, 0xee);
            let mut first = [slot_at(2)];
            state::targets(l, 4, first.as_ptr(), 1, std::ptr::null());
            scramble(&mut first, 0xee);
            state::draw(l, 3, 2, 1, 0);
            state::draw_indexed(l, 6, 1, 2, -3, 4);
            state::dispatch(l, 4, 5, 6);
            state::dispatch_mesh(l, 1, 2, 3);
            let mut barriers = [
                Barrier {
                    kind: 2,
                    flags: 0,
                    first: null,
                    second: 0,
                    last: 0,
                },
                Barrier {
                    kind: 2,
                    flags: 0,
                    first: null,
                    second: 7,
                    last: 9,
                },
            ];
            assert_eq!(barrier(l, 2, barriers.as_ptr()), 0);
            scramble(&mut barriers, 0xee);
            barrier_groups(l, 0, std::ptr::null());
            let mut color = [[0.1f32, 0.2, 0.3, 0.4]];
            let mut rects = [
                Rect {
                    left: 0,
                    top: 0,
                    right: 8,
                    bottom: 8,
                },
                Rect {
                    left: 8,
                    top: 8,
                    right: 16,
                    bottom: 16,
                },
            ];
            clear_rtv(l, slot_at(4), color.as_ptr(), 2, rects.as_ptr());
            scramble(&mut color, 0xee);
            clear_dsv(l, slot_at(5), 3, 0.5, 0x7f, 2, rects.as_ptr());
            scramble(&mut rects, 0xee);
            // SAFETY: plain old data.
            let mut location: CopyLocation = unsafe { std::mem::zeroed() };
            location.footprint.offset = 0x80;
            let (mut to, mut from) = ([location], [location]);
            from[0].footprint.offset = 0x90;
            let mut region = [[1u32, 2, 3, 4, 5, 6]];
            copy_texture_region(l, to.as_ptr(), 1, 2, 3, from.as_ptr(), region.as_ptr());
            scramble(&mut to, 0xee);
            scramble(&mut from, 0xee);
            scramble(&mut region, 0xee);
            copy_buffer_region(l, null, 16, null, 32, 64);
            copy_resource(l, null, null);
            resolve(l, null, 1, null, 2, 28);
            query_begin(l, null, 2, 5);
            resolve_queries(l, null, 2, 5, 1, null, 8);
            execute_indirect(l, signature, 8, null, 24, null, 0);
            copy_memory(l, landed_at, source.as_ptr() as u64, 64, 0);
            write32(l, value.as_ptr() as u64, 0x3333, 0, 0);
            write64(l, value[1..].as_ptr() as u64, 0x4444_5555, 0, 0);
            // A wait for memory: the list is cut there.
            wait_value(l, value.as_ptr() as u64, 3, 0x3333);
            state::dispatch(l, 7, 8, 9);
            wait_value64(l, value[1..].as_ptr() as u64, 3, 0x4444_5555);
            state::draw(l, 30, 1, 0, 0);
        };
        record(now);
        let mut ran_now = journal::take(now);
        assert!(ran_now.len() > 40, "{}", ran_now.len());
        record(later);
        assert!(
            journal::take(later).is_empty(),
            "a recording list runs nothing on the title's thread"
        );
        assert_eq!(close(now), S_OK);
        // (The close is a call too: noted when it runs.)
        ran_now.extend(journal::take(now));
        assert_eq!(close(later), S_OK);
        crate::list_defer::wait(later);
        let ran_later = journal::take(later);
        assert_eq!(ran_now.len(), ran_later.len());
        for (a, b) in ran_now.iter().zip(&ran_later) {
            assert_eq!(a, b);
        }
        // The host side: the same parts and waits, the same steps, and the
        // same title memory copied.
        // SAFETY: both lists are ours, closed and run.
        let (a, b): (&'static List, &'static List) = unsafe { (&*now.cast(), &*later.cast()) };
        assert_eq!(a.earlier.len(), b.earlier.len());
        assert_eq!(a.gate.len(), b.gate.len());
        assert_eq!(a.host.is_some(), b.host.is_some());
        let parts = |l: &'static List| {
            l.earlier
                .iter()
                .map(|p| (p.waits.len(), &p.host))
                .chain(l.host.as_ref().map(|h| (0, h)))
                .collect::<Vec<_>>()
        };
        let mut copies = 0;
        for ((waits_a, x), (waits_b, y)) in parts(a).into_iter().zip(parts(b)) {
            assert_eq!(waits_a, waits_b);
            assert_eq!(x.untouched(), y.untouched());
            let steps = x.run_steps_for_test();
            let copied = landed.clone();
            landed.fill(0);
            assert_eq!(steps, y.run_steps_for_test());
            assert_eq!(copied, landed);
            if steps.contains(&"run") && copied == source {
                copies += 1;
            }
            landed.fill(0);
        }
        if a.host.is_some() {
            assert_eq!(copies, 1, "the title memory copy ran in one part");
        } else {
            eprintln!("deferred_lists: no host device, host sides not compared");
        }

        // Calls recorded but never closed run at the reset; after it the
        // list follows the switch (latched at reset): off, it runs its
        // calls as they come; on, it records them until its close.
        begin_as_for_test(later, true);
        state::stencil_ref(later, 1);
        assert!(journal::take(later).is_empty());
        assert_eq!(reset(later, allocator, null), S_OK);
        assert_eq!(journal::take(later), ["stencil_ref [1] []", "reset [0] []"]);
        state::stencil_ref(later, 2);
        if crate::list_defer::on() {
            assert!(journal::take(later).is_empty());
            assert_eq!(close(later), S_OK);
            crate::list_defer::wait(later);
            assert_eq!(journal::take(later), ["stencil_ref [2] []", "close [] []"]);
        } else {
            assert_eq!(journal::take(later), ["stencil_ref [2] []"]);
        }
        journal::stop();

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(now), 0);
        assert_eq!(release(later), 0);
        assert_eq!(release(signature), 0);
        assert_eq!(release(allocator), 0);
    }
}

#[cfg(all(test, windows))]
#[path = "flip_run_tests.rs"]
mod flip_run_tests;
